"""reserve, part 3: the checks of the control and the seeded network against the base (docs/plan_input_plan.md §6;
limits in ``reserve.json`` ``limits``), on recorded sets nothing was fitted on.

    learn/.venv/bin/python learn/weight_edits/reserve_check.py exact --set test [--min 50000]
    learn/.venv/bin/python learn/weight_edits/reserve_check.py distance --set test     # control vs base under a plan
    learn/.venv/bin/python learn/weight_edits/reserve_check.py rows --set test         # seeded vs control, by row kind
    learn/.venv/bin/python learn/weight_edits/reserve_check.py plansteps --set test    # reserve rates at plan steps
    learn/.venv/bin/python learn/weight_edits/reserve_check.py logs --bench DIR …      # plans' outcomes from PLAN lines

- ``exact``: every decision with no plan in force (and no plan step) of the set, the three TorchScript exports
  (``base-widened``, ``control``, ``seeded``; what the engine plays) on the CPU: logits and value compared bit for
  bit (``torch.equal``), batch by batch.
- ``distance``: the control against the base at decisions with a plan in force: KL(base ‖ control), argmax flips,
  |value change|; and at plan steps, KL(uniform ‖ control) and the largest logit gap.
- ``rows``: the seeded network against the control at decisions with a plan in force: each rule's rows (their
  logit change, centred within the decision) and every other row by its action category (largest |change| and the
  share above 0.5).
- ``plansteps``: per plan step with a candidate the seeded network's probability of reserving (sampled play) and
  whether its argmax reserves; by candidate count, deck and card.

Each writes ``OUT/check/<what>-<set>.json`` and a markdown table beside it."""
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

DIR = os.path.join(R.OUT, "check")
EXPORTS = {"base": R.PLAN + "/base-widened.ts.pt", "control": R.PLAN + "/control.ts.pt",
           "seeded": R.PLAN + "/seeded.ts.pt"}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def save(name, doc, md=None):
    os.makedirs(DIR, exist_ok=True)
    json.dump(R.json_safe(doc), open(os.path.join(DIR, name + ".json"), "w"), indent=1)
    if md is not None:
        open(os.path.join(DIR, name + ".md"), "w").write(md + "\n")
    log("wrote %s" % os.path.join(DIR, name + ".json"))


def load_ts(path):
    m = torch.jit.load(path, map_location="cpu")
    m.eval()
    return m


def run_ts(m, t):
    with torch.no_grad():
        lg, v = m(*[t[k] for k in R.E.INPUTS])
    return lg, v


# ── exact ────────────────────────────────────────────────────────────────────────────────────

def exact(a):
    torch.set_num_threads(a.threads)
    files = R.episode_files(a.set, a.split, drop_capped=True)
    steps = R.steps_of(files, R.keep_noplan, limit=a.limit or None, seed=5)
    log("%s: %d files, %d decisions with no plan in force" % (a.set, len(files), len(steps)))
    nets = {k: load_ts(p) for k, p in EXPORTS.items() if k in a.nets.split(",")}
    n = rows = 0
    bad = collections.Counter()
    first = {}
    for items, x, L in R.batches_par(steps, 64, workers=a.workers):
        t = R.to_torch(x)
        out = {k: run_ts(m, t) for k, m in nets.items()}
        ref = out["base"]
        for k, (lg, v) in out.items():
            if k == "base":
                continue
            same_l = torch.equal(lg, ref[0])
            same_v = torch.equal(v, ref[1])
            if not (same_l and same_v):
                bad[k] += 1
                if k not in first:
                    first[k] = {"logit_diff": float((lg - ref[0])[t["act_mask"]].abs().max()),
                                "value_diff": float((v - ref[1]).abs().max()), "batch": n}
        n += len(items)
        rows += int(t["act_mask"].sum())
        if n % 6400 < 64:
            log("  %d decisions, batches differing %s" % (n, dict(bad)))
    doc = {"set": a.set, "split": a.split, "decisions": n, "rows": rows, "batches_differing": dict(bad),
           "first_difference": first, "nets": list(nets)}
    ok = all(bad[k] == 0 for k in nets if k != "base") and n >= a.min
    doc["pass"] = ok
    md = "| set | decisions (no plan) | rows | %s |\n|---|---|---|%s\n| %s | %d | %d | %s |" % (
        " | ".join("%s = base" % k for k in nets if k != "base"), "---|" * (len(nets) - 1), a.set, n, rows,
        " | ".join("bit-identical" if bad[k] == 0 else "DIFFERS (%d batches)" % bad[k] for k in nets if k != "base"))
    save("exact-%s" % a.set, doc, md)
    log("exact: %s" % json.dumps(doc))


# ── distance, rows, plan steps ───────────────────────────────────────────────────────────────

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def deck_of(path, seat):
    """The deck the seat played in the match of episode `path` (``<A>__<B>__s<seed>``)."""
    name = os.path.basename(os.path.dirname(path))
    a, b = name.split("__")[:2]
    return a if seat == 0 else b


def rules_targets():
    U = json.load(open(os.path.join(R.HERE, "reserve.json")))["units"]
    return {"hold": U["hold"], "keep": U["keep"], "respond": U["respond"]}


@torch.no_grad()
def plan_pass(a):
    """Over every plan-in-force decision and plan step of the set: base, control and seeded on the GPU."""
    import reserve_open as O
    files = R.episode_files(a.set, a.split, drop_capped=True)
    steps = R.steps_of(files, R.keep_plan)
    log("%s: %d files, %d plan-in-force decisions and plan steps" % (a.set, len(files), len(steps)))
    nets = {k: R.load_net(p, DEV) for k, p in (("base", R.BASE), ("control", R.CONTROL), ("seeded", R.SEEDED))}
    cls_ids = O.class_ids().to(DEV)
    acc = collections.defaultdict(list)
    names = None
    for items, x, L in R.batches_par(steps, 64):
        t = R.to_torch(x, DEV)
        m = t["act_mask"]
        o = {k: n_(t) for k, n_ in ((k, lambda tt, n=n: R.forward(n, tt)) for k, n in nets.items())}
        Lt = {k: torch.from_numpy(np.asarray(v)).to(DEV) for k, v in L.items() if isinstance(v, np.ndarray)}
        rows = O.rule_rows(Lt, m, cls_ids)
        ps = Lt["plan_step"]
        inforce = (Lt["plan_tok"] >= 0) & ~ps
        # control vs base at plan-in-force decisions
        lb, lc, ls = (R.log_policy(o[k]["logits"], m) for k in ("base", "control", "seeded"))
        ab, ac, as_ = (R.engine_argmax(o[k]["logits"], m) for k in ("base", "control", "seeded"))
        acc["inforce"].append(inforce.cpu().numpy())
        acc["kl_cb"].append(R.kl_rows(lb, lc, m).cpu().numpy())
        acc["flip_cb"].append((ab != ac).cpu().numpy())
        lbb = torch.where(m, o["base"]["logits"].double(), torch.full_like(o["base"]["logits"].double(), -1e18))
        mxb = lbb.max(1, keepdim=True).values
        acc["base_tie"].append(((lbb >= mxb - R.ARGMAX_TIE * (1 + mxb.abs())).sum(1) >= 2).cpu().numpy())
        acc["flip_cb_untied"].append(R.untied_flip(o["base"]["logits"], m, ac).cpu().numpy())
        acc["dv_cb"].append((o["control"]["value"] - o["base"]["value"]).abs().cpu().numpy())
        acc["dv_sc"].append((o["seeded"]["value"] - o["control"]["value"]).abs().cpu().numpy())
        acc["ku_c"].append(O.kl_uniform(o["control"]["logits"], m).cpu().numpy())
        lg = o["control"]["logits"]
        acc["gap_c"].append((torch.where(m, lg, torch.full_like(lg, -1e30)).max(1).values -
                             torch.where(m, lg, torch.full_like(lg, 1e30)).min(1).values).cpu().numpy())
        acc["flip_sc"].append((ac != as_).cpu().numpy())
        # rows: the seeded network's change from the control, centred on the decision's rule-free rows
        dl = o["seeded"]["logits"] - o["control"]["logits"]
        free = m & ~torch.stack(list(rows.values())).any(0)
        acc["row_dl"].append(dl[m].cpu().numpy())
        acc["row_rule"].append(np.stack([rows[k][m].cpu().numpy() for k in O.RULES], 1))
        acc["row_free"].append(free[m].cpu().numpy())
        acc["row_cat"].append(Lt["cat"][m].cpu().numpy())
        acc["row_inforce"].append(inforce.unsqueeze(1).expand_as(m)[m].cpu().numpy())
        acc["row_step"].append(ps.unsqueeze(1).expand_as(m)[m].cpu().numpy())
        acc["row_margin"].append(Lt["margin"][m].cpu().numpy())
        # release / respond decisions: the reserved card's cast row the argmax?
        for k in ("release", "respond", "hold"):
            hit = rows[k].any(1)
            if hit.any():
                r = rows[k].float().argmax(1)
                for net in ("base", "control", "seeded"):
                    a_ = R.engine_argmax(o[net]["logits"], m)
                    acc["%s_top_%s" % (k, net)].append((a_ == r)[hit].cpu().numpy())
        # plan steps: the seeded network's reserve probability and argmax, by candidate count, deck and card
        for j in torch.nonzero(ps).flatten().tolist():
            cand = (Lt["opt_card"][j] >= 0) & m[j]
            if not cand.any():
                continue
            f, d = items[j]
            for net in ("control", "seeded"):
                p = torch.softmax(o[net]["logits"][j].double().masked_fill(~m[j], -1e30), 0)
                top = int(R.engine_argmax(o[net]["logits"][j:j + 1], m[j:j + 1])[0])
                acc["ps_%s" % net].append((float(p[cand].sum()), bool(cand[top]),
                                           int(Lt["opt_card"][j][top]) if cand[top] else -1))
            acc["ps_meta"].append((int(cand.sum()), deck_of(f, int(L["seat"][j])),
                                   [int(c) for c in Lt["opt_card"][j][cand].tolist()]))
    out = {k: (np.concatenate(v) if k not in ("ps_control", "ps_seeded", "ps_meta") else v) for k, v in acc.items()}
    return out, len(steps)


def distance_rows_plansteps(a):
    import reserve_open as O
    d, n = plan_pass(a)
    U = json.load(open(os.path.join(R.HERE, "reserve.json")))
    lim = U["limits"]["control"]
    inf = d["inforce"]
    dist = {"decisions": int(inf.sum()), "kl_mean": float(d["kl_cb"][inf].mean()), "kl_q99": float(np.quantile(d["kl_cb"][inf], .99)),
            "flips": float(d["flip_cb"][inf].mean()), "flips_untied": float(d["flip_cb_untied"][inf].mean()),
            "base_ties": float(d["base_tie"][inf].mean()), "dv_mean": float(d["dv_cb"][inf].mean()),
            "dv_max": float(d["dv_cb"][inf].max()), "plan_steps": int((~inf).sum()),
            "ku_mean": float(d["ku_c"][~inf].mean()), "gap_mean": float(d["gap_c"][~inf].mean()),
            "gap_max": float(d["gap_c"][~inf].max())}
    dist["pass"] = dist["kl_mean"] <= lim["kl_mean"] and dist["flips"] <= lim["argmax_flips"] and \
        dist["dv_mean"] <= lim["value_change_mean"]
    md = ["| set | decisions with a plan in force | KL(base‖control) mean | q99 | argmax flips (engine rule) | flips "
          "off the base's ties | mean abs value change | max | plan steps | KL(uniform‖control) | logit range mean / max |",
          "|---|---|---|---|---|---|---|---|---|---|---|",
          "| %s | %d | %.2e | %.2e | %.4f | %.4f | %.4f | %.3f | %d | %.4f | %.3f / %.3f |" % (
              a.set, dist["decisions"], dist["kl_mean"], dist["kl_q99"], dist["flips"], dist["flips_untied"],
              dist["dv_mean"], dist["dv_max"],
              dist["plan_steps"], dist["ku_mean"], dist["gap_mean"], dist["gap_max"])]
    save("distance-%s" % a.set, dist, "\n".join(md))
    # rows
    dl, rr, free, cat = d["row_dl"], d["row_rule"], d["row_free"], d["row_cat"]
    rows = {}
    tgt = rules_targets()
    md = ["| rows | n | change mean | q10 | median | q90 | hit (abs change ≥ half the target) |", "|---|---|---|---|---|---|---|"]
    for i, k in enumerate(O.RULES):
        v = dl[rr[:, i]]
        if not len(v):
            continue
        h = float((np.abs(v) >= 0.5 * abs(tgt[k])).mean()) if k in tgt else None
        rows[k] = {"n": int(len(v)), "mean": float(v.mean()), "q10": float(np.quantile(v, .1)),
                   "median": float(np.median(v)), "q90": float(np.quantile(v, .9)), "hit": h}
        md.append("| %s | %d | %.3f | %.3f | %.3f | %.3f | %s |" % (k, len(v), v.mean(), np.quantile(v, .1), np.median(v),
                                                                  np.quantile(v, .9), "-" if h is None else "%.3f" % h))
    fr = free & d["row_inforce"]
    v = dl[fr]
    rows["rule_free"] = {"n": int(len(v)), "max_abs": float(np.abs(v).max()), "above_0.5": float((np.abs(v) > 0.5).mean()),
                         "above_0.1": float((np.abs(v) > 0.1).mean())}
    md += ["", "Rule-free rows under a plan (every row of a plan-in-force decision no rule names): n %d, max |change| "
           "%.3f, share above 0.5 %.5f, above 0.1 %.5f." % (len(v), np.abs(v).max(), (np.abs(v) > 0.5).mean(),
                                                              (np.abs(v) > 0.1).mean()), "",
           "| category | rows | max abs change | share above 0.5 |", "|---|---|---|---|"]
    rows["by_category"] = {}
    for c in np.unique(cat[fr]):
        vv = dl[fr & (cat == c)]
        name = R.CATS[c] if 0 <= c < len(R.CATS) else str(c)
        rows["by_category"][name] = {"n": int(len(vv)), "max_abs": float(np.abs(vv).max()),
                                     "above_0.5": float((np.abs(vv) > 0.5).mean())}
        md.append("| %s | %d | %.3f | %.4f |" % (name, len(vv), np.abs(vv).max(), (np.abs(vv) > 0.5).mean()))
    md += ["", "The reserved card's cast row the argmax (engine rule):", "", "| rule decisions | n | base | control | seeded |",
           "|---|---|---|---|---|"]
    rows["argmax"] = {}
    for k in ("hold", "release", "respond"):
        if "%s_top_seeded" % k in d:
            r_ = {net: float(d["%s_top_%s" % (k, net)].mean()) for net in ("base", "control", "seeded")}
            r_["n"] = int(len(d["%s_top_seeded" % k]))
            rows["argmax"][k] = r_
            md.append("| %s | %d | %.3f | %.3f | %.3f |" % (k, r_["n"], r_["base"], r_["control"], r_["seeded"]))
    rows["seeded_vs_control_flips_inforce"] = float(d["flip_sc"][inf].mean())
    rows["seeded_vs_control_dv_mean"] = float(d["dv_sc"][inf].mean())
    save("rows-%s" % a.set, rows, "\n".join(md))
    # plan steps
    ps = {}
    for net in ("control", "seeded"):
        res = d["ps_%s" % net]
        meta = d["ps_meta"]
        t = {"plan_steps": len(res), "sampled": float(np.mean([r[0] for r in res])),
             "argmax": float(np.mean([r[1] for r in res]))}
        bn = collections.defaultdict(list)
        bd = collections.defaultdict(list)
        bc = collections.Counter()
        offered = collections.Counter()
        for r, mm in zip(res, meta):
            bn[min(mm[0], 4)].append(r)
            bd[mm[1]].append(r)
            for c in mm[2]:
                offered[c] += 1
            if r[2] >= 0:
                bc[r[2]] += 1
        t["by_candidates"] = {("4+" if k == 4 else str(k)): {"n": len(v), "sampled": float(np.mean([x[0] for x in v])),
                                                              "argmax": float(np.mean([x[1] for x in v]))}
                              for k, v in sorted(bn.items())}
        t["by_deck"] = {k: {"n": len(v), "sampled": float(np.mean([x[0] for x in v])),
                            "argmax": float(np.mean([x[1] for x in v]))} for k, v in sorted(bd.items())}
        t["argmax_reserves_by_card"] = sorted(((lab_name(c), n, offered[c]) for c, n in bc.items()), key=lambda x: -x[1])
        ps[net] = t
    md = ["| network | plan steps with a candidate | reserve share, sampled | at argmax |", "|---|---|---|---|"]
    for net, t in ps.items():
        md.append("| %s | %d | %.3f | %.3f |" % (net, t["plan_steps"], t["sampled"], t["argmax"]))
    md += ["", "Seeded, by candidates offered:", "", "| candidates | plan steps | sampled | argmax |", "|---|---|---|---|"]
    for k, v in ps["seeded"]["by_candidates"].items():
        md.append("| %s | %d | %.3f | %.3f |" % (k, v["n"], v["sampled"], v["argmax"]))
    md += ["", "Seeded, by deck:", "", "| deck | plan steps | sampled | argmax |", "|---|---|---|---|"]
    for k, v in ps["seeded"]["by_deck"].items():
        md.append("| %s | %d | %.3f | %.3f |" % (k, v["n"], v["sampled"], v["argmax"]))
    md += ["", "Seeded argmax reserves by card (reserved / plan steps offering it): " + ", ".join(
        "%s %d/%d" % c for c in ps["seeded"]["argmax_reserves_by_card"][:30])]
    save("plansteps-%s" % a.set, ps, "\n".join(md))


# ── games ────────────────────────────────────────────────────────────────────────────────────

OUTCOMES = ("cast_end_step", "cast_response", "cast_own_turn", "dropped", "left_hand")


def _casts_chunk(part):
    """(per seat-game key: Counter of cards cast at its decisions, per seat-game: plan in force at its last decision
    (the reserved card's id or -1)) for a list of episode files."""
    casts = collections.defaultdict(collections.Counter)
    last = {}
    for f in part:
        ep = R.E.read_episode(f)
        steps = R.eligible(ep)
        if not steps:
            continue
        x = R.E.expand([(ep, d) for d in steps])
        ctx, rows = R.lab.decode(x)
        cat = x["tok_cat"][np.arange(len(steps))[:, None], x["act_tok"], R.CAT_COL] - R.CAT_OFF - 1
        for i, d in enumerate(steps):
            c = int(ep.chosen[d])
            key = (f, int(ep.seat[d]))
            if not ep.plan_step[d] and cat[i, c] == R.CAT["CAST_SPELL"]:
                casts[key][int(rows["card"][i, c])] += 1
        for seat in (0, 1):
            ds = [d for d in range(ep.steps) if int(ep.seat[d]) == seat]
            if ds:
                d = ds[-1]
                last[(f, seat)] = int(ep.plan_card[d]) >= 0
    return dict(casts), last


def plan_lines(match_dir):
    """[(seat 0/1, game, row, card)] of the match's PLAN lines (docs/game_running.md)."""
    out = []
    for line in open(os.path.join(match_dir, "match.rmlog")):
        if line.startswith("PLAN "):
            p = line.split()
            out.append((0 if p[1] == "A" else 1, int(p[2]), int(p[5]), int(p[6])))
    return out


def game_set(name, workers):
    import concurrent.futures as cf
    import multiprocessing as mp
    summ = json.load(open(os.path.join(R.OUT, "games", name, "summary.json")))["matches"]
    dirs = R.match_dirs(name)
    res = {"matches": len(dirs), "seat_games": 0, "plan_steps": 0, "plans": 0, "outcomes": collections.Counter(),
           "held_to_end": 0, "by_deck": collections.defaultdict(lambda: collections.Counter()),
           "reserved": collections.Counter(), "offered": collections.Counter(), "casts": collections.Counter(),
           "casts_by_deck": collections.defaultdict(collections.Counter)}
    files, deck_of_key = [], {}
    for d in dirs:
        m = summ[os.path.basename(d)]
        decks = (m["deck_a"], m["deck_b"])
        for seat, x in ((0, "A"), (1, "B")):
            st = m["stats"].get(x, {})
            for o in OUTCOMES:
                res["outcomes"][o] += int(st.get("plans_" + o, 0))
                res["by_deck"][decks[seat]]["outcome_" + o] += int(st.get("plans_" + o, 0))
        for seat, game, row, card in plan_lines(d):
            dk = decks[seat]
            res["plan_steps"] += 1
            res["by_deck"][dk]["plan_steps"] += 1
            if row != 0:
                res["plans"] += 1
                res["by_deck"][dk]["plans"] += 1
                res["reserved"][card] += 1
        for f in sorted(os.listdir(d)):
            if f.endswith(".rmtraj"):
                files.append(os.path.join(d, f))
                for seat in (0, 1):
                    deck_of_key[(os.path.join(d, f), seat)] = decks[seat]
    res["seat_games"] = 2 * len(files)
    for k, dk in deck_of_key.items():
        res["by_deck"][dk]["seat_games"] += 1
    parts = [files[i:i + 8] for i in range(0, len(files), 8)]
    casts = {}
    with cf.ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as ex:
        for c, last in ex.map(_casts_chunk, parts):
            casts.update(c)
            for k, held in last.items():
                if held:
                    res["held_to_end"] += 1
                    res["by_deck"][deck_of_key[k]]["held_to_end"] += 1
    for k, c in casts.items():
        res["casts"].update(c)
        res["casts_by_deck"][deck_of_key[k]].update(c)
    return res


def games(a):
    """Plans and casts over recorded game sets: `--subject` (the seeded network's) against `--reference` (the base's
    over the same matches): plans per seat-game, the reserve share of plan steps (``PLAN`` lines: row 0 is "no plan"),
    how plans ended (the seats' NN-STATS), seat-games ending with a plan in force (the card held to the game's end),
    and casts per seat-game of the cards the subject reserved; overall, per deck and per card."""
    sub, ref = game_set(a.subject, a.workers), game_set(a.reference, a.workers)
    cards = set(sub["reserved"])
    doc = {"subject": a.subject, "reference": a.reference}
    for lab_, r in (("subject", sub), ("reference", ref)):
        n = r["seat_games"]
        plans_out = sum(r["outcomes"].values())
        doc[lab_] = {"matches": r["matches"], "seat_games": n, "plans_per_game": r["plans"] / n,
                     "plan_steps": r["plan_steps"], "reserve_share": r["plans"] / max(1, r["plan_steps"]),
                     "outcomes": {o: r["outcomes"][o] / max(1, plans_out) for o in OUTCOMES},
                     "end_step_or_response": (r["outcomes"]["cast_end_step"] + r["outcomes"]["cast_response"]) /
                     max(1, plans_out),
                     "held_to_end_per_game": r["held_to_end"] / n,
                     "reserved_cards_casts_per_game": sum(r["casts"][c] for c in cards) / n,
                     "other_casts_per_game": sum(v for c, v in r["casts"].items() if c not in cards) / n}
    ratio = doc["subject"]["reserved_cards_casts_per_game"] / max(1e-9, doc["reference"]["reserved_cards_casts_per_game"])
    doc["casts_ratio"] = ratio
    doc["casts_within_10pct"] = abs(ratio - 1) <= 0.10
    decks = sorted(set(sub["by_deck"]) | set(ref["by_deck"]))
    doc["by_deck"] = {}
    for dk in decks:
        s_, r_ = sub["by_deck"][dk], ref["by_deck"][dk]
        po = sum(s_["outcome_" + o] for o in OUTCOMES)
        doc["by_deck"][dk] = {
            "seat_games": s_["seat_games"], "plans_per_game": s_["plans"] / max(1, s_["seat_games"]),
            "reserve_share": s_["plans"] / max(1, s_["plan_steps"]),
            "end_step_or_response": (s_["outcome_cast_end_step"] + s_["outcome_cast_response"]) / po if po else None,
            "held_to_end_per_game": s_["held_to_end"] / max(1, s_["seat_games"]),
            "casts_per_game": sum(sub["casts_by_deck"][dk][c] for c in cards) / max(1, s_["seat_games"]),
            "casts_per_game_reference": sum(ref["casts_by_deck"][dk][c] for c in cards) / max(1, r_["seat_games"])}
    doc["by_card"] = []
    for c in sorted(cards, key=lambda c: -sub["reserved"][c]):
        doc["by_card"].append({"card": lab_name(c), "reserved": sub["reserved"][c],
                               "casts_per_game": sub["casts"][c] / sub["seat_games"],
                               "casts_per_game_reference": ref["casts"][c] / ref["seat_games"]})
    S_, F_ = doc["subject"], doc["reference"]
    md = ["| set | matches | seat-games | plans / game | plan steps | reserve share | " + " | ".join(OUTCOMES) +
          " | end step or response | held to game end / game | reserved cards' casts / game |",
          "|---|---|---|---|---|---|" + "---|" * len(OUTCOMES) + "---|---|---|"]
    for lab_, nm in (("subject", a.subject), ("reference", a.reference)):
        t = doc[lab_]
        md.append("| %s | %d | %d | %.3f | %d | %.3f | %s | %.3f | %.3f | %.3f |" % (
            nm, t["matches"], t["seat_games"], t["plans_per_game"], t["plan_steps"], t["reserve_share"],
            " | ".join("%.3f" % t["outcomes"][o] for o in OUTCOMES), t["end_step_or_response"],
            t["held_to_end_per_game"], t["reserved_cards_casts_per_game"]))
    md += ["", "Casts per game of the reserved cards: %s %.3f, %s %.3f (ratio %.3f, %s 10%%)." % (
        a.subject, S_["reserved_cards_casts_per_game"], a.reference, F_["reserved_cards_casts_per_game"], ratio,
        "within" if doc["casts_within_10pct"] else "NOT within"),
        "Casts per game of every other spell: %s %.3f, %s %.3f (ratio %.3f)." % (
        a.subject, S_["other_casts_per_game"], a.reference, F_["other_casts_per_game"],
        S_["other_casts_per_game"] / max(1e-9, F_["other_casts_per_game"])), "",
        "| deck | seat-games | plans / game | reserve share | end step or response | held to end / game | "
        "reserved cards' casts / game | reference |", "|---|---|---|---|---|---|---|---|"]
    for dk, t in doc["by_deck"].items():
        md.append("| %s | %d | %.3f | %.3f | %s | %.3f | %.3f | %.3f |" % (
            dk, t["seat_games"], t["plans_per_game"], t["reserve_share"],
            "-" if t["end_step_or_response"] is None else "%.3f" % t["end_step_or_response"], t["held_to_end_per_game"],
            t["casts_per_game"], t["casts_per_game_reference"]))
    md += ["", "| card | reserved | casts / game | reference |", "|---|---|---|---|"]
    for t in doc["by_card"][:40]:
        md.append("| %s | %d | %.4f | %.4f |" % (t["card"], t["reserved"], t["casts_per_game"],
                                                   t["casts_per_game_reference"]))
    save("games-%s-vs-%s" % (a.subject, a.reference), doc, "\n".join(md))


# ── learner ──────────────────────────────────────────────────────────────────────────────────

def learner(a):
    """For the control and the seeded network: a learner started as ``run.start_from`` starts one (B3,
    ``RNaDLearner.from_bc_checkpoint`` with the run's model keys, plan input and pointer links on) holds the
    checkpoint's network unchanged (no re-widening, the key biases not closed, the keep strength the checkpoint's, in
    the network, target and regularisation networks); the gradient of one learner step's loss over recorded episodes
    with plan steps reaches the plan inputs, the keep strength (the direct block's keep unit's output weight; and the
    seeded units); one step moves them."""
    from rmlearn import model as M
    KEEP_FC2 = M.DIRECT_PARAMS[2]
    from rmlearn import replay as RP
    from rmlearn import rnad_learner as RL
    import reserve_open as O
    files = R.episode_files(a.set, a.split, drop_capped=True)
    eps = []
    for f in files:
        ep = R.E.read_episode(f)
        if any(ep.plan_step) and any(int(c) >= 0 for c in ep.plan_card):
            eps.append(ep)
        if len(eps) >= a.episodes:
            break
    eps, dropped = RL.trainable_episodes(eps)
    base_cfg = torch.load(R.BASE, map_location="cpu", weights_only=True)["config"]
    run_cfg = {"omniscient_critic": bool(base_cfg.get("omniscient_critic", False)),
               "critic_layers": int(base_cfg.get("critic_layers", 2)), "id_dropout": 0.1, "pointer_links": True,
               "plan_input": True}
    units = json.load(open(os.path.join(R.OUT, "units", "units.json")))["units"] if os.path.exists(
        os.path.join(R.OUT, "units", "units.json")) else {}
    doc = {"episodes": len(eps), "dropped": dropped, "run_model": run_cfg}
    for name, path in (("control", R.CONTROL), ("seeded", R.SEEDED)):
        cfg = RL.RNaDConfig(chunk_len=32, learning_rate=5e-5)
        s_ = RL.RNaDLearner.from_bc_checkpoint(path, R.lab.tables, cfg, device=DEV, model_cfg=run_cfg)
        ref = M.load_checkpoint(path, R.lab.tables)
        rs, ls = ref.state_dict(), s_.model.state_dict()
        diff = [k for k in rs if k in ls and not torch.equal(rs[k].cpu(), ls[k].cpu())]
        kb = s_.model.encoder.plan_key_bias.detach()
        r = {"same_as_checkpoint": not diff, "differing": diff[:10], "key_bias_min": float(kb.min()),
             "key_bias_max": float(kb.max()), "key_bias_closed": float(kb.max()) == M.PLAN_KEY_CLOSED,
             "targets_same": all(torch.equal(s_.target.state_dict()[k].cpu(), rs[k]) for k in rs
                                 if k in s_.target.state_dict()),
             "keep_weight": [R.keep_strength(x) for x in (ref, s_.model, s_.target, s_.regs[0].model)]}
        batch = RP.TrajectoryBatch(eps, chunk_len=cfg.chunk_len, policies=cfg.reg_policy_ids)
        alpha, _ = s_.schedule(s_.learner_steps)
        s_.accumulate_gradients(batch, alpha, False)
        P = dict(s_.model.named_parameters())
        g = lambda k: P[k].grad if P[k].grad is not None else torch.zeros_like(P[k])  # noqa: E731
        grads = {"plan_key_bias": float(g("encoder.plan_key_bias").norm()),
                 "type_emb plan": float(g("encoder.embed.type_emb.weight")[R.T_PLAN].norm()),
                 "type_emb plan_option": float(g("encoder.embed.type_emb.weight")[R.T_OPT].norm()),
                 "cat_emb option kinds": float(g("encoder.embed.cat_emb.weight")[[O.KIND_NONE, O.KIND_RESERVE]].norm()),
                 "num_proj own_turn": float(g("encoder.embed.num_proj.weight")[:, O.OWN_COL].norm()),
                 "num_proj reserve_margin": float(g("encoder.embed.num_proj.weight")[:, R.MARGIN_COL].norm()),
                 "rel_bias plan.card (layer 3)": float(g("encoder.layers.3.rel_bias.weight")[[R.REL_PLAN, R.REL_PLAN + R.N_REL]].norm()),
                 "keep_weight": float(g(KEEP_FC2)[0, M.KEEP_UNIT].abs())}
        if units:
            us = sorted(units.values())
            grads["seeded units fc1"] = float(g("pointer.fc1.weight")[us].norm())
            grads["seeded units fc2"] = float(g("pointer.fc2.weight")[0, us].norm())
        r["grad_norms"] = grads
        before = {k: P[k].detach().clone() for k in ("encoder.plan_key_bias", "encoder.embed.type_emb.weight",
                                                      KEEP_FC2)}
        m = s_.step(batch)
        r["step_moved"] = {"plan_key_bias": float((P["encoder.plan_key_bias"].detach() - before["encoder.plan_key_bias"]).abs().max()),
                           "type_emb plan": float((P["encoder.embed.type_emb.weight"].detach()[R.T_PLAN] -
                                                   before["encoder.embed.type_emb.weight"][R.T_PLAN]).abs().max()),
                           "keep_weight": float((P[KEEP_FC2].detach() - before[KEEP_FC2])[0, M.KEEP_UNIT].abs())}
        r["step_plan_block"] = m.get("plan")
        r["pass"] = r["same_as_checkpoint"] and not r["key_bias_closed"] and grads["plan_key_bias"] > 0 and \
            grads["type_emb plan"] > 0 and len(set(r["keep_weight"])) == 1 and \
            (grads["keep_weight"] > 0 or r["keep_weight"][0] == 0.0)
        doc[name] = r
        log("%s: %s" % (name, json.dumps(R.json_safe(r))))
    md = ["| network | start_from keeps it | keep weight (checkpoint, network, target, π_reg) | key bias (min / max) | "
          "grad: key bias | grad: plan embedding | grad: option embedding | grad: margin column | grad: keep weight | "
          "moved by one step (key bias / plan embedding / keep weight) |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for name in ("control", "seeded"):
        r = doc[name]
        md.append("| %s | %s | %s | %.1f / %.1f | %.3g | %.3g | %.3g | %.3g | %.3g | %.3g / %.3g / %.3g |" % (
            name, "yes" if r["same_as_checkpoint"] else "NO", " / ".join("%g" % v for v in r["keep_weight"]),
            r["key_bias_min"], r["key_bias_max"],
            r["grad_norms"]["plan_key_bias"], r["grad_norms"]["type_emb plan"], r["grad_norms"]["type_emb plan_option"],
            r["grad_norms"]["num_proj reserve_margin"], r["grad_norms"]["keep_weight"], r["step_moved"]["plan_key_bias"],
            r["step_moved"]["type_emb plan"], r["step_moved"]["keep_weight"]))
    save("learner", doc, "\n".join(md))


def lab_name(cid):
    return R.lab.VOCAB.get(int(cid), str(cid))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("exact", "plan", "learner", "games"))
    ap.add_argument("--subject", default="seeded_sampled")
    ap.add_argument("--reference", default="sampled")
    ap.add_argument("--episodes", type=int, default=24)
    ap.add_argument("--set", default="test")
    ap.add_argument("--split", default="all")
    ap.add_argument("--nets", default="base,control,seeded")
    ap.add_argument("--min", type=int, default=50000)
    ap.add_argument("--limit", type=int, default=0, help="exact: a seeded sample of this many decisions (0 all)")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--out", default="", help="the directory the results go to (default OUT/check)")
    a = ap.parse_args()
    if a.out:
        global DIR
        DIR = a.out
    {"exact": exact, "plan": distance_rows_plansteps, "learner": learner, "games": games}[a.what](a)


if __name__ == "__main__":
    main()
