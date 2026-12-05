"""Round-trip checks of the ``wedit`` toolset against known results of the ``hold2`` edit (``docs/weight_map.md``
§9), writing only under ``--out`` (default ``runs/weight-edits/tools-demo``).

    learn/.venv/bin/python learn/weight_edits/wedit_check.py class   # task 3's class direction refitted
    learn/.venv/bin/python learn/weight_edits/wedit_check.py hold    # a hold pair installed on a scratch copy
    learn/.venv/bin/python learn/weight_edits/wedit_check.py smoke   # the embedding shift and the attention edit run

``class``: task 3's cast-row states (``hold2/t3/states.pt``, the ``src`` state of every cast row of the
evaluation set's ``cast`` subset on ``attn.pt``, read only) refitted with ``wedit.reads``: the same labels (the
sixteen class cards of task 3, ``hold2.json``'s class without Doorkeeper Thrull), weights (every card the same,
a quarter of it on its opponent's-turn rows), L2 chosen on the fit split's own validation fifth by file, and
scale; then the same read fitted from a fresh ``wedit.collect`` sample on the same network, its cast rows scored
out of fold by match.

``hold``: on the unedited network, a fresh sample selected for the class cards' cast rows at a priority decision
other than the opponent's end step with an empty stack (the hold rows); one read of the pointer head's whole
input fitted for those rows against every other row (task 5's group shares), a smoothed step of -3 written on
two idle units (``wedit.locate.idle_pointer_units``) of a copy of the network, and the copy checked by a real
forward on the held-out matches' decisions: hold rows within ±1 of -3, every other row's change, policy KL and
value change, the weight difference confined to the two units, reload, export.

``smoke``: the other two installers run end to end on a few recorded decisions, not tuned and not saved: an
embedding shift of Brainstorm's id row moving a read of its cast rows' ``src`` below -0.5 (``install.fit_shift``,
40 steps), and a +3 layer-1 query / key addition from menu rows to the turn token (``install.attention_qk``);
each checked for what it moved (the read's scores, the realised centred bonus), its policy KL and value change
(``checks.compare``) and its weight difference."""
import argparse
import json
import os
import sys
import time
import zlib

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import wedit

HOLD2 = "runs/weight-edits/hold2"
DEFAULT_OUT = "runs/weight-edits/tools-demo"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("check", choices=("class", "hold", "smoke"))
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--decisions", type=int, default=24000)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()
    wedit.use_run(out=args.out)
    os.makedirs(args.out, exist_ok=True)
    {"class": check_class, "hold": check_hold, "smoke": check_smoke}[args.check](args)


def log(*a):
    print(*a, flush=True)


def task3_class():
    import lab
    return [n for n in lab.EDIT["class"] if n != "Doorkeeper Thrull"]


# ── class ────────────────────────────────────────────────────────────────────────────────────

def check_class(args):
    import numpy as np
    import torch
    import lab
    from wedit import collect, reads, select as S
    t0 = time.time()
    members = S.cards(task3_class()).card
    shift = S.cards(lab.EDIT["embedding_shift"]).card
    st = torch.load(os.path.join(HOLD2, "t3", "states.pt"), weights_only=False)
    data = torch.load(os.path.join(HOLD2, "evalset.pt"), weights_only=False)
    card = st["card"].astype(np.int64)
    y = np.where(members[card], 1.0, -1.0)
    opp = st["moment"] != 0
    fit_rows = st["split"] == 0
    test = st["split"] == 1
    files = data["table"]["file"][st["decision"]]
    inner = np.array([zlib.crc32(f.encode()) % 5 for f in data["files"]])[files]
    tr, val = fit_rows & (inner != 0), fit_rows & (inner == 0)

    def weight_fn(rows):
        return reads.card_balanced(card, rows, within=opp, share=0.25)

    log("== task 3's states (%d cast rows), refitted with wedit.reads ==" % len(card))
    lam, table = reads.choose_lambda(st["src"], y, weight_fn, tr, val,
                                     reads.card_misses(card, members, 0.90, 0.10, skip=shift), log=log)
    r = reads.fit_rows(st["src"], y, weight_fn(fit_rows), fit_rows, lam)
    r = r.scaled(reads.member_scale(r.score(st["src"]), card, fit_rows, members))
    s = r.score(st["src"])
    states_rep = class_report(s, card, y, test, members, shift)
    states_rep.update({"lambda": lam, "lambda_table": table})
    log("L2 %.0e  %.0fs" % (lam, time.time() - t0))

    log("\n== a fresh wedit.collect sample on attn.pt, scored out of fold ==")
    sel = S.Selector(None, S.menu_categories("CAST_SPELL"), S.PriorityDecision(), name="cast rows at priority decisions")
    col = collect.collect(os.path.join(HOLD2, "attn.pt"), sel, decisions=args.decisions, workers=args.workers,
                          threads=args.threads, pos_cap=40, neg_cap=0, attention=False, log=log)
    rows = col["sel"] & col["linked"]
    rc = col["card"].astype(np.int64)
    yc = np.where(members[np.clip(rc, 0, None)], 1.0, -1.0)
    ropp = col["active"][col["dec"]] == lab.OPPONENT
    fold = col["fold"][col["dec"]]

    def wfn(m):
        return reads.card_balanced(rc, m, within=ropp, share=0.25)

    oof, final = reads.cross_fit(col["src"], yc, wfn, fold, lam, rows=rows)
    on = rows & np.isfinite(oof)
    oof = oof * reads.member_scale(np.nan_to_num(oof), rc, on, members)
    fresh_rep = class_report(oof, rc, yc, on, members, shift)
    fresh_rep.update({"decisions": int(len(col["menu"])), "cast_rows": int(rows.sum()), "max_diff": col["max_diff"],
                      "lambda": lam})
    out = {"task3_states": states_rep, "fresh_sample": fresh_rep}
    path = os.path.join(args.out, "check_class.json")
    json.dump(out, open(path, "w"), indent=1)
    log("wrote %s  %.0fs" % (path, time.time() - t0))


def class_report(s, card, y, rows, members, shift):
    """Members' and non-members' flagged shares per card on `rows`, and the crispness of task 3 (shift cards
    aside)."""
    import numpy as np
    import lab
    from wedit import reads
    pc = reads.per_card(s, card, rows, lab.VOCAB)
    mem = {n: p for n, p in pc.items() if members[lab.CARD_ID[n]]}
    non = {n: p for n, p in pc.items() if not members[lab.CARD_ID[n]] and not shift[lab.CARD_ID[n]]}
    keep = rows & ~shift[card]
    sep = reads.separation(s, y, keep)
    worst_member = min(mem.items(), key=lambda kv: kv[1]["flagged"])
    over = sorted([(n, p) for n, p in non.items() if p["flagged"] > 0.10], key=lambda kv: -kv[1]["flagged"])
    at_most = sum(1 for p in non.values() if p["flagged"] <= 0.033)
    log("members %d: lowest flagged %s %.1f%% of %d; all >= 90%%: %s" % (
        len(mem), worst_member[0], 100 * worst_member[1]["flagged"], worst_member[1]["rows"],
        all(p["flagged"] >= 0.9 for p in mem.values())))
    log("non-members %d (shift cards aside): flagged <= 3.3%% %d; above 10%%: %s" % (
        len(non), at_most, ", ".join("%s %d of %d" % (n, round(p["flagged"] * p["rows"]), p["rows"]) for n, p in over)
        or "none"))
    log("member rows %d: > 0 %.1f%%, > 0.5 %.1f%% | non-member rows %d: < -0.5 %.1f%%, > 0 %.2f%% | d' %.2f, AUC %.4f" % (
        sep["pos"], 100 * sep["pos_flagged"], 100 * sep["pos_above_0.5"], sep["neg"], 100 * sep["neg_below_-0.5"],
        100 * sep["neg_flagged"], sep["dprime"], sep["auc"]))
    return {"members": mem, "non_members_over_10pct": [n for n, _ in over], "non_members": len(non),
            "non_members_at_most_3.3pct": at_most, "separation": sep}


# ── hold ─────────────────────────────────────────────────────────────────────────────────────

BASE = "runs/pointer-links-12h-2/ckpt/rnad-final.pt"
HOLD = -3.0
HOLD_STEP = (-0.4, 0.6)
HOLD_SHARES = {"hold": 0.35, "class_other": 0.15, "other_cast": 0.25, "rest": 0.25}


def hold_selector():
    from wedit import select as S
    release = S.Turn("opp") & S.Step(["END_STEP"]) & S.Stack("empty")
    import lab
    return S.Selector(S.cards(lab.EDIT["class"]), S.menu_categories("CAST_SPELL"), S.PriorityDecision() & ~release,
                      name="hold rows: class cards' cast rows at priority decisions but the release moment")


def check_hold(args):
    import numpy as np
    import torch
    import lab
    from wedit import checks, collect, install, locate, reads
    from wedit import select as S
    t0 = time.time()
    torch.set_num_threads(24)
    sel = hold_selector()
    log("selector:", sel.describe())
    st = collect.collect(BASE, sel, decisions=args.decisions, workers=args.workers, threads=args.threads,
                         pos_cap=20, neg_cap=12, attention=False, log=log)
    net, sd = lab.load_model(BASE)
    idle = locate.idle_pointer_units(st)
    units = [u for u, _ in idle[:2]]
    log("decisions %d, rows %d, hold rows %d; idle pointer units %s; using %s  %.0fs" % (
        len(st["menu"]), len(st["dec"]), int(st["sel"].sum()), [u for u, _ in idle], units, time.time() - t0))
    split = st["split"][st["dec"]]
    fit = split == 0
    cls = sel.cardset.of(st["card"])
    cast = st["category"] == S.ROW_CATEGORIES.index("CAST_SPELL")
    groups = {"hold": st["sel"], "class_other": cls & ~st["sel"], "other_cast": cast & ~cls, "rest": ~cls & ~cast}
    w = reads.balanced({k: m & fit for k, m in groups.items()}, HOLD_SHARES)
    D = reads.Design(collect.head_x(st), fit, sd_floor=0.05, dtype=torch.float32)
    read = reads.fit(D, np.where(st["sel"], 1.0, -1.0), w, rows=fit, lam=1e-4)
    del D
    W, b, v = install.smoothed_step(read, HOLD, *HOLD_STEP)
    X = collect.head_x(st)
    pred = install.units_out(X, W, b, v)
    del X
    test = ~fit
    predicted = {"hold_within_1": float((np.abs(pred[st["sel"] & test] - HOLD) <= 1).mean()),
                 "other_within_0.25": float((np.abs(pred[~st["sel"] & test]) <= 0.25).mean())}
    log("predicted on held-out rows: hold rows within 1 of %.0f %.4f, other rows |out| <= 0.25 %.5f" % (
        HOLD, predicted["hold_within_1"], predicted["other_within_0.25"]))
    edited = install.copy_net(net)
    install.write_units(edited, units, W, b, v)
    held = np.nonzero(st["split"] == 1)[0]
    cmp = checks.compare(net, edited, collect.decision_batches(st, held), sel)
    summ = checks.summary(cmp)
    within = checks.within(cmp, HOLD, 1.0)
    diff = checks.weight_diff(net, edited)
    bad = checks.unexpected(diff, {"pointer.fc1.weight": (0, units), "pointer.fc1.bias": (0, units),
                                   "pointer.fc2.weight": (1, units)})
    paths = checks.save(edited, sd, "hold-demo", {"what": "wedit_check hold: a -3 step on the hold rows",
                                                   "units": units}, base=BASE)
    reload = checks.reload_check(os.path.join(args.out, "hold-demo.pt"), edited,
                                 collect.decision_batches(st, held[:256]))
    log("realised on %d held-out decisions: hold rows within 1 of -3 %.4f (%d rows; mean %+.3f); %s" % (
        len(held), within, summ["selected_rows"]["rows"], summ["selected_rows"]["mean"], json.dumps(summ)))
    log("weight diff: %s; unexpected: %s; reload max |diff| %.2g; exported %s" % (
        {k: d["changed"] for k, d in diff.items()}, bad or "none", reload, paths))
    out = {"selector": sel.describe(), "base": BASE, "units": units, "idle_units": idle, "decisions": int(len(st["menu"])),
           "hold_rows": int(st["sel"].sum()), "read": read.info, "predicted_held_out": predicted,
           "realised_held_out": dict(summ, hold_within_1=within), "weight_diff": diff, "unexpected": bad,
           "reload_max_diff": reload, "max_diff": st["max_diff"]}
    path = os.path.join(args.out, "check_hold.json")
    json.dump(out, open(path, "w"), indent=1, default=str)
    log("wrote %s  %.0fs" % (path, time.time() - t0))


# ── smoke ────────────────────────────────────────────────────────────────────────────────────

def smoke_batches(n_files=24, per_file=64):
    """(torch inputs, Batch) of the first `per_file` eligible decisions of `n_files` recent episodes."""
    import lab
    from wedit import collect
    out = []
    for path in lab.recent_files(n_files, seed=5):
        ep = lab.E.read_episode(path)
        steps = collect.eligible_steps(ep)[:per_file]
        for _, b in collect.labelled(ep, steps, 64):
            out.append((list(collect.torch_inputs(b.x).values()), b))
    return out


def check_smoke(args):
    import numpy as np
    import torch
    import lab
    from wedit import checks, install, reads
    from wedit import select as S
    torch.set_num_threads(24)
    t0 = time.time()
    net, _ = lab.load_model(BASE)
    batches = smoke_batches()
    out = {}

    log("== embedding shift: Brainstorm ==")
    cid = S.card_id("Brainstorm")
    cast = S.Selector(None, S.menu_categories("CAST_SPELL"), S.PriorityDecision())
    edited = install.copy_net(net)
    probe = install.ShiftProbe(edited)
    X, y, target = [], [], []
    with torch.no_grad():
        for inputs, b in batches:
            rows = cast.rows(b) & (b.rows["card"] >= 0)
            _, _, src, link = probe(inputs)
            m = torch.from_numpy(rows) & (link >= 0)
            X.append(src[m].numpy())
            y.append(np.where(b.rows["card"][m.numpy()] == cid, 1.0, -1.0))
            target.append((inputs, torch.from_numpy(rows & (b.rows["card"] == cid))))
    X, y = np.concatenate(X), np.concatenate(y)
    read = reads.fit_rows(X, y, reads.balanced({"p": y > 0, "n": y < 0}, {"p": 0.5, "n": 0.5}), np.ones(len(y), bool), 1e-3)
    target = [t for t in target if bool(t[1].any())]
    side = [inp for inp, _ in batches[::3]]
    before = install.target_scores(probe, cid, None, target, read)
    delta, _ = install.fit_shift(probe, cid, target, side, read, side_to="below", margin=-0.5, steps=40, log=log)
    after = install.target_scores(probe, cid, delta, target, read)
    probe.close()
    install.apply_shift(edited, cid, delta)
    cmp = checks.summary(checks.compare(net, edited, batches))
    diff = checks.weight_diff(net, edited)
    bad = checks.unexpected(diff, {"cards.card_id.weight": (0, [cid])})
    out["shift"] = {"rows": int(len(before)), "score_before": reads.card_stats(before), "score_after": reads.card_stats(after),
                    "delta_norm": float(delta.norm()), "compare": cmp, "weight_diff": diff, "unexpected": bad}
    log("Brainstorm cast rows %d: read mean %+.2f -> %+.2f, flagged %.1f%% -> %.1f%%; |delta| %.3f; KL mean %.2e; "
        "unexpected %s" % (len(before), before.mean(), after.mean(), 100 * (before > 0).mean(), 100 * (after > 0).mean(),
                           float(delta.norm()), cmp["without_selected_rows"]["kl_mean"], bad or "none"))

    log("== attention: layer 1, menu rows to the turn token, +3 ==")
    fit = install.qk_fit_batches(net, 1, batches[::2], lambda b: (b.tok["type"] == lab.T_MENU) & b.tok["mask"],
                                 lambda b: (b.tok["type"] == lab.T_TURN) & b.tok["mask"])
    parts, info = install.attention_qk(net, 1, fit, 3.0, log=log)
    edited = install.copy_net(net)
    install.apply_parts(edited, 1, parts)
    held = install.qk_fit_batches(net, 1, batches[1::2], lambda b: (b.tok["type"] == lab.T_MENU) & b.tok["mask"],
                                  lambda b: (b.tok["type"] == lab.T_TURN) & b.tok["mask"])
    realised = install.centred_bonus(net, 1, parts, held)
    cmp = checks.summary(checks.compare(net, edited, batches[1::2]))
    diff = checks.weight_diff(net, edited)
    bad = checks.unexpected(diff, {"encoder.layers.1.qkv.weight": None, "encoder.layers.1.qkv.bias": None})
    out["attention"] = {"bonus_fit": info["bonus"], "bonus_held": realised.tolist(), "compare": cmp,
                        "changed": {k: d["changed"] for k, d in diff.items()}, "unexpected": bad}
    log("realised centred bonus on other decisions per head %s; KL mean %.2e, argmax changed %.2f%%, |value change| "
        "%.4f; unexpected %s" % (" ".join("%.2f" % v for v in realised.tolist()), cmp["without_selected_rows"]["kl_mean"],
                                 100 * cmp["without_selected_rows"]["argmax_changed"],
                                 cmp["without_selected_rows"]["value_abs_mean"], bad or "none"))
    path = os.path.join(args.out, "check_smoke.json")
    json.dump(out, open(path, "w"), indent=1, default=str)
    log("wrote %s  %.0fs" % (path, time.time() - t0))


if __name__ == "__main__":
    main()
