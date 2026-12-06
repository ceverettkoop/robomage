"""reserve, part 4: the pointer head's keep term (``PointerHead.keep_weight``, docs/plan_input_plan.md §2 and §6) on
the seeded network, sized and checked.

    learn/.venv/bin/python learn/weight_edits/reserve_keep.py flip --set seeded_argmax       # weights vs flips
    learn/.venv/bin/python learn/weight_edits/reserve_keep.py release --set keep1_argmax --net N.pt
    learn/.venv/bin/python learn/weight_edits/reserve_keep.py report                          # report_tables.md

- ``flip``: every decision with a plan in force on the seat's own turn of a recorded set, under the network without
  the keep term (``--net``, default ``seed/v2-nokeep/seeded.pt``): the rows with a gate (``model.keep_gate``), and per
  keep weight of ``--weights`` the share of those decisions whose engine argmax is a gated row and moves to another
  row, and what that row is (its action category); a weight w here is the keep weight −w.
- ``release``: the release unit (``units.json``) at the release rows of a set (a plan in force, the opponent's end step,
  an empty stack, the reserved card's cast row): its pre-activation, the cast row's logit lead it lacks, and whether
  the cast row is the engine argmax, under ``--net``; beside the same on the held-out rows the unit was fitted on.
- ``report``: ``OUT/keep/report_tables.md`` from the benchmark's summary, the flip, release, diagnosis and check
  outputs under ``OUT/keep``.

Writes ``OUT/keep/<stage>-<set>.json`` (and ``.md``)."""
import argparse
import collections
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import reserve_common as R  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

DIR = os.path.join(R.OUT, "keep")
NOKEEP = os.path.join(R.OUT, "v2-nokeep", "seeded.pt")
BENCH = os.path.join(R.PLAN, "benchrun", "bench", "reserve-vs-base-widened.ts.pt")
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def save(name, doc, md=None):
    os.makedirs(DIR, exist_ok=True)
    json.dump(R.json_safe(doc), open(os.path.join(DIR, name + ".json"), "w"), indent=1)
    if md is not None:
        open(os.path.join(DIR, name + ".md"), "w").write(md + "\n")
    log("wrote %s" % os.path.join(DIR, name + ".json"))


def own_turn_plan(ep, d):
    return R.keep_plan(ep, d)


# ── flip ─────────────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def flip(a):
    weights = [float(w) for w in a.weights.split(",")]
    net = R.load_net(a.net, DEV)
    p = net.pointer
    files = R.episode_files(a.set, "all", drop_capped=True)
    steps = R.steps_of(files, R.keep_plan, limit=a.limit or None, seed=7)
    n_dec = n_gated = 0
    flips = {w: collections.Counter() for w in weights}
    gate_q = []
    lead_q = []
    for items, x, L in R.batches_par(steps, 64):
        t = R.to_torch(x, DEV)
        o = R.forward(net, t)
        am = t["act_mask"]
        gate = R.M.keep_gate(t["tok_type"], t["tok_num"], t["act_tok"], am, t["rel"], t["rel_mask"],
                             p.keep_menu_type, p.keep_margin_slot, p.keep_plan_type, p.keep_own_slot,
                             p.keep_source_rel, p.keep_card_rel)
        base = o["logits"] - p.keep_term(t["tok_type"], t["tok_num"], t["act_tok"], am, t["rel"], t["rel_mask"])
        pick0 = R.engine_argmax(base, am)
        g0 = gate.gather(1, pick0.unsqueeze(1))[:, 0]
        own = torch.from_numpy(np.asarray(L["own"])).to(DEV)
        n_dec += int(own.sum())
        hit = own & (g0 > 0)
        n_gated += int(hit.sum())
        cat = torch.from_numpy(np.asarray(L["cat"])).to(DEV)
        if bool(hit.any()):
            gate_q += g0[hit].cpu().tolist()
            # the lead of the argmax over the best row with no more gate than it
            other = torch.where(am & (gate < g0.unsqueeze(1)), base, torch.full_like(base, -1e9)).max(1).values
            top = base.gather(1, pick0.unsqueeze(1))[:, 0]
            lead_q += ((top - other) / g0)[hit].cpu().tolist()
        for w in weights:
            pick = R.engine_argmax(base - w * gate, am)
            moved = hit & (pick != pick0)
            for i in torch.nonzero(moved).flatten().tolist():
                flips[w][R.CATS[int(cat[i, int(pick[i])])]] += 1
            flips[w]["_moved"] += int(moved.sum())
    doc = {"set": a.set, "net": a.net, "decisions_own_turn": n_dec, "argmax_gated": n_gated,
           "gate_quantiles": np.quantile(gate_q, [0.1, 0.5, 0.9]).tolist() if gate_q else None,
           "weight_to_flip_quantiles": np.quantile(lead_q, [0.1, 0.25, 0.5, 0.75, 0.9]).tolist() if lead_q else None,
           "flips": {str(w): dict(flips[w]) for w in weights}}
    md = ["%d decisions with a plan in force on the seat's own turn (%s); the argmax a row with a gate at %d (%s). "
          "Gate (margin points short) at those rows: q10 / median / q90 %s. Keep weight that moves the argmax off "
          "it (its lead over the best row with a smaller gate, per gate point): q10 / q25 / median / q75 / q90 %s." % (
              n_dec, a.set, n_gated, "%.1f%%" % (100.0 * n_gated / max(1, n_dec)),
              " / ".join("%.2f" % v for v in doc["gate_quantiles"] or []),
              " / ".join("%.2f" % v for v in doc["weight_to_flip_quantiles"] or [])), "",
          "| keep weight | argmax moved off a gated row | share of those | to PASS_PRIORITY | to another category |",
          "|---|---|---|---|---|"]
    for w in weights:
        f = flips[w]
        other = ", ".join("%s %d" % (k, v) for k, v in f.most_common() if k not in ("_moved", "PASS_PRIORITY"))[:200]
        md.append("| %g | %d | %s | %d | %s |" % (w, f["_moved"], "%.1f%%" % (100.0 * f["_moved"] / max(1, n_gated)),
                                                  f["PASS_PRIORITY"], other or "-"))
    save("flip-%s" % a.set, doc, "\n".join(md))
    print("\n".join(md))


# ── release ──────────────────────────────────────────────────────────────────────────────────

def release_rows(L):
    """[B, A] bool: the release class's rows (reserve_units.row_classes)."""
    inforce = (np.asarray(L["plan_tok"]) >= 0) & ~np.asarray(L["plan_step"]) & ~np.asarray(L["sb"])
    dec = inforce & ~np.asarray(L["own"]) & (np.asarray(L["step"]) == R.STEP["END_STEP"]) & (np.asarray(L["stack"]) == 0)
    return dec[:, None] & np.asarray(L["reserved"]) & (np.asarray(L["cat"]) == R.CAT["CAST_SPELL"])


@torch.no_grad()
def release(a):
    units = json.load(open(os.path.join(R.OUT, "units", "units.json")))
    u, v = units["units"]["release"], units["magnitudes"]["release"]
    net = R.load_net(a.net, DEV)
    files = R.episode_files(a.set, "all", drop_capped=True)
    steps = R.steps_of(files, R.keep_plan)
    pre, need, argmax, p_cast, chosen = [], [], [], [], []
    for items, x, L in R.batches_par(steps, 64):
        rr = release_rows(L)
        if not rr.any():
            continue
        t = R.to_torch(x, DEV)
        o = R.forward(net, t)
        am = t["act_mask"]
        pick = R.engine_argmax(o["logits"], am).cpu().numpy()
        lp = R.log_policy(o["logits"], am).cpu().numpy()
        lg = o["logits"].cpu().numpy()
        pr = o["pre"][:, :, u].cpu().numpy()
        for b, r in zip(*np.nonzero(rr)):
            other = np.where(np.asarray(L["mask"])[b], lg[b], -1e9)
            other[r] = -1e9
            pre.append(float(pr[b, r]))
            need.append(float(max(0.0, other.max() - lg[b, r])))
            argmax.append(int(pick[b]) == int(r))
            p_cast.append(float(np.exp(lp[b, r])))
            chosen.append(int(np.asarray(L["chosen"])[b]) == int(r))
    q = lambda vv: np.quantile(vv, [0.1, 0.5, 0.9]).tolist() if vv else None  # noqa: E731
    doc = {"set": a.set, "net": a.net, "unit": u, "weight": v, "rows": len(pre), "pre": q(pre), "need": q(need),
           "argmax": float(np.mean(argmax)) if pre else None, "chosen": float(np.mean(chosen)) if pre else None,
           "p_cast": q(p_cast), "pre_above_0": float(np.mean(np.asarray(pre) > 0)) if pre else None}
    # the rows the unit was fitted on (the near and sampled sets, held out)
    import reserve_units as RU
    he = RU.gather(["near", "sampled"], "held")
    pr = RU.pre_of(he["x"], torch.tensor(net.pointer.fc1.weight[u].float().cpu()),
                   torch.tensor(net.pointer.fc1.bias[u].float().cpu()))
    pos = he["cls"]["release"]
    doc["fit_sets_held"] = {"rows": int(pos.sum()), "pre": q(pr[pos].tolist()),
                            "pre_above_0": float((pr[pos] > 0).float().mean())}
    md = ["| rows | release rows | pre q10 / median / q90 | pre > 0 | lead lacked q10 / median / q90 | cast row the "
          "argmax | chosen | π(cast) q10 / median / q90 |", "|---|---|---|---|---|---|---|---|",
          "| %s under %s | %d | %s | %s | %s | %s | %s | %s |" % (
              a.set, os.path.basename(a.net), len(pre), fmt(doc["pre"]), fmt1(doc["pre_above_0"]), fmt(doc["need"]),
              fmt1(doc["argmax"]), fmt1(doc["chosen"]), fmt(doc["p_cast"])),
          "| near + sampled, held out (the fit's) | %d | %s | %s | - | - | - | - |" % (
              doc["fit_sets_held"]["rows"], fmt(doc["fit_sets_held"]["pre"]), fmt1(doc["fit_sets_held"]["pre_above_0"]))]
    save("release-%s" % a.set, doc, "\n".join(md))
    print("\n".join(md))


def fmt(v):
    return "-" if v is None else " / ".join("%.2f" % x for x in v)


def fmt1(v):
    return "-" if v is None else "%.1f%%" % (100.0 * v)


def bench_summary(labels):
    """The benchmark's summary (``benchmark.summarize``, paired by match against the first label) of the policies of
    `labels` already played under ``BENCH`` (the others left out)."""
    from rmlearn import benchmark as B
    from rmlearn import plans as PL
    names = PL.card_names(os.path.join(R.REPO, R.TABLES))
    opponent = os.path.join(R.REPO, R.PLAN, "base-widened.ts.pt")
    reports, records, plans = {}, {}, {}
    for lab in labels:
        d = os.path.join(BENCH, lab)
        if not os.path.exists(os.path.join(d, "report.json")):
            continue
        reports[lab] = json.load(open(os.path.join(d, "report.json")))
        records[lab] = B.match_records(d)
        plans[lab] = B.plan_summary(d, names, opponent)
    return B.summarize(reports, matches=records, plans=plans)


# ── main ─────────────────────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("flip", "release", "report"))
    ap.add_argument("--set", default="seeded_argmax")
    ap.add_argument("--net", default=NOKEEP)
    ap.add_argument("--weights", default="0.5,1,2,3,4,6,8,12")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    {"flip": flip, "release": release, "report": report}[a.stage](a)


def report(a):
    """``OUT/keep/report_tables.md``: the frontier (the benchmark's policies by keep weight: win rate and the paired
    difference from the mirror, plans, reserve share, outcomes), the self-play diagnoses (both countings), the release
    unit at end steps, the flips, the game checks (casts per game) and the exact check, from the files under
    ``OUT/keep``."""
    out = ["# The keep term on the seeded network", "",
           "Written by `learn/weight_edits/reserve_keep.py report` from the files under `runs/plan-input/seed/keep/` "
           "and the benchmark `%s`." % os.path.relpath(BENCH, R.REPO), ""]
    weights = json.load(open(os.path.join(DIR, "weights.json")))
    pol = bench_summary(["mirror"] + [k for k in weights if k != "mirror"])["policies"]
    out += ["## Frontier: against base-widened, 2,400 matches (argmax, both decks and seats)", "",
            "| policy | keep weight | release | games | win rate | Δ vs mirror ± 2 SE (paired) | same | plans / game | "
            "reserve share | end step | response | own turn | dropped | left hand | end step or response |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for k in sorted(pol, key=lambda k: (k != "mirror", k != "seeded", weights.get(k, {}).get("order", 0), k)):
        p = pol[k]
        al, d, pl = p["all"], p.get("delta_all") or {}, (p.get("plans") or {}).get("policy") or {}
        oc = pl.get("outcomes") or {}
        w = weights.get(k, {})
        out.append("| %s | %s | %s | %d | %.3f | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
            k, w.get("keep", "0" if k == "seeded" else "-"), w.get("release", "v2" if k == "seeded" else "-"),
            al["games"], al["win_rate"],
            "%+.3f ± %.3f" % (d["delta"], d["two_se"]) if d else "baseline",
            "%.0f%%" % (100 * d["identical"]) if d else "-",
            "%.2f" % pl["plans_per_game"] if pl else "-", "%.3f" % pl["reserve_share"] if pl else "-",
            *["%.3f" % oc[o] if oc.get(o) is not None else "-" for o in ("cast_end_step", "cast_response", "cast_own_turn",
                                                           "dropped", "left_hand")],
            "%.3f" % (oc["cast_end_step"] + oc["cast_response"]) if oc.get("cast_end_step") is not None else "-"))
    U = json.load(open(os.path.join(R.HERE, "reserve.json")))["units"]
    out += ["", "Installed as `runs/plan-input/seeded.pt`: keep weight %g, the release unit refitted over %s "
            "(`reserve.json` `keep_weight`, `release_refit_sets`): the strongest keep benched whose paired difference "
            "stays within the −0.010 limit." % (U["keep_weight"], U["release_refit_sets"]), ""]
    diag = sorted(d for d in os.listdir(DIR) if d.startswith("diagnose-") and
                  os.path.exists(os.path.join(DIR, d, "report.json")))
    v2 = os.path.join(R.OUT, "v2-nokeep", "diagnose", "report.json")
    rows = [("seeded_argmax (v2, no keep)", v2)] if os.path.exists(v2) else []
    rows += [(d[len("diagnose-"):], os.path.join(DIR, d, "report.json")) for d in diag]
    if rows:
        import reserve_diagnose as D
        out += ["## Self-play at argmax: plans cast at the opponent's end step or in response, both countings", "",
                "Counted: the plans left out are those the game ended with in force, those short of the card's mana at "
                "the plan step (colours included; a counted land drop then played makes up for it), those never "
                "castable or asked with the mana (buckets 4 and 6) and pure reactions never offered with an object of "
                "the opponent's on the stack (`reserve_diagnose.py`).", "",
                "| set | plans | end step | response | share (all) | counted plans | share (counted) | buckets 1 / 2 / 3 "
                "/ 4 / 5 / 6 / 7 | left out |", "|---|---|---|---|---|---|---|---|---|"]
        for name, path in rows:
            r = json.load(open(path))
            cs = r.get("counted_share") or D.counted_share(r["rows"])
            b = r["buckets"]
            n = max(1, r["plans"])
            out.append("| %s | %d | %d | %d | %.1f%% | %d | %.1f%% | %s | %s |" % (
                name, cs["all"]["plans"], cs["all"]["cast_end_step"], cs["all"]["cast_response"],
                100.0 * cs["all"]["hits"] / max(1, cs["all"]["plans"]), cs["counted"]["plans"],
                100.0 * cs["counted"]["hits"] / max(1, cs["counted"]["plans"]),
                " / ".join("%.0f%%" % (100.0 * b.get(k, 0) / n) for k in "1234567"),
                ", ".join("%s %d" % kv for kv in cs["left_out"].items())))
        out.append("")
    for prefix, title in (("release-", "The release unit at the opponent's end step (empty stack, plan in force, the "
                                       "reserved card's cast row)"),
                          ("flip-", "Keep weight against the argmax at the seat's own turn (no keep: the v2 seeded "
                                    "network's games)")):
        files = sorted(f for f in os.listdir(DIR) if f.startswith(prefix) and f.endswith(".md"))
        if files:
            out += ["## " + title, ""]
            for f in files:
                out += ["`%s`:" % f[:-3], "", open(os.path.join(DIR, f)).read().strip(), ""]
    ref = os.path.join(R.OUT, "units", "release-refit.json")
    if os.path.exists(ref):
        r = json.load(open(ref))
        out += ["## The release unit refitted", "",
                "Sets %s, unit %d, output weight %.3f; the cast row the engine argmax at %.1f%% of %s's held-out release "
                "rows (%.1f%% with the unit before), %.1f%% of its fit rows. Held out, after: %s; rows without a plan: "
                "largest pre-activation %s (GELU is exactly 0 below about −5.3); mined rows' largest %s." % (
                    ", ".join(r["sets"]), r["unit"], r["weight"], 100 * (r["argmax_share_held_last"] or 0),
                    r["sets"][-1], 100 * (r["argmax_share_held_last_before"] or 0), 100 * r["argmax_share_fit_last"],
                    json.dumps(r["after"]["held_last"]), r["after"]["held"]["free_max"], r["after"].get("mined_max")),
                ""]
    chk = os.path.join(DIR, "check")
    if os.path.isdir(chk):
        for f in sorted(os.listdir(chk)):
            if f.endswith(".md"):
                out += ["## Check `%s`" % f[:-3], "", open(os.path.join(chk, f)).read().strip(), ""]
    open(os.path.join(DIR, "report_tables.md"), "w").write("\n".join(out) + "\n")
    log("wrote %s" % os.path.join(DIR, "report_tables.md"))


if __name__ == "__main__":
    main()
