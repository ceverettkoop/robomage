"""reserve, the second seed: the hold, release and respond rules in the pointer head's direct block (``model.install_rule``,
docs/rmtrain.md §1.3 and docs/weight_map.md §9) of plan-reserve-12h-2's final network, sized by self-play and checked. Settings are
``reserve_direct.json`` beside this file; outputs go to its ``out`` (``runs/plan-input/seed2``).

    learn/.venv/bin/python learn/weight_edits/reserve_direct.py build           # unseeded and every grid arm
    learn/.venv/bin/python learn/weight_edits/reserve_direct.py final           # the chosen arm as `seeded`
    learn/.venv/bin/python learn/weight_edits/reserve_direct.py exact --sets S,… [--parts noplan,plan]
    learn/.venv/bin/python learn/weight_edits/reserve_direct.py report          # report_tables.md

- ``build``: the source checkpoint's online network loaded with today's code (its keep strength migrated into the
  direct block's keep unit) saved as ``<out>/unseeded.pt`` with its TorchScript export, and per arm of ``grid`` the
  same network with hold, release and respond installed at the arm's strengths as ``<out>/nets/<arm>.pt`` / ``.ts.pt``.
- ``final``: the ``chosen`` arm saved as ``seeded`` (``runs/plan-input/seeded2.pt``, a model checkpoint
  ``run.start_from`` takes) and its TorchScript export beside it.
- ``exact``: at every decision with no plan in force (and no plan step) of the sets (``<out>/games/<set>``), the
  seeded export and the unseeded one on the CPU, logits and value compared bit for bit; at decisions with a plan in
  force, the rows no rule's condition holds on (``model.DIRECT_CONJUNCTIONS``) compared the same way.
- ``report``: ``<out>/report_tables.md``: per self-play set (``reserve_games.py --out <out>``) the engine's plan
  counters (NN-STATS: plans per seat-game, the reserve share of plan steps, the outcomes) and the diagnosis's
  counted share (``reserve_diagnose.py --root <out> --out <out>/diagnose/<set>``); the benchmark's summary; the
  exact check.

Self-play sets are named ``<mode>_<arm>`` (``sampled_unseeded``, ``argmax_h2r2p1``, …)."""
import argparse
import glob
import json
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import reserve_common as R  # noqa: E402
import torch  # noqa: E402

CONFIG = json.load(open(os.path.join(R.HERE, "reserve_direct.json")))
OUT = CONFIG["out"]
UNSEEDED = os.path.join(OUT, "unseeded.pt")
OUTCOMES = ("cast_end_step", "cast_response", "cast_own_turn", "left_hand", "dropped")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def source_net():
    """The source checkpoint's online network over the run's tables (``ablation.load_network``), and its
    learner step and policy version."""
    from rmlearn import ablation as AB
    from rmlearn import spec as S
    tables = S.load_tables(CONFIG["tables"])
    net = AB.load_network(CONFIG["source"], tables).eval()
    raw = torch.load(CONFIG["source"], map_location="cpu", weights_only=False)
    lr = raw["learner"]
    return net, int(lr["learner_steps"]), int(lr["policy_version"])


def seed(net, strengths):
    """`net` with each rule of `strengths` ({rule: strength}) installed in its direct block, in place."""
    block = R.M.direct_block(net.pointer)
    for rule, w in strengths.items():
        R.M.install_rule(block, rule, float(w))
    return net


def save_network(net, path, extra, version):
    """`net` as a model checkpoint at `path` (``model.save_checkpoint``) read back equal, and its TorchScript export
    beside it (``<path without .pt>.ts.pt``)."""
    from rmlearn import export as X
    from rmlearn import spec as S
    net = net.cpu().eval()
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    R.M.save_checkpoint(net, path, R.json_safe(extra))
    back = R.M.load_checkpoint(path, S.load_tables(CONFIG["tables"])).eval()
    for (k, v), (k2, v2) in zip(net.state_dict().items(), back.state_dict().items()):
        if k != k2 or not torch.equal(v, v2):
            raise SystemExit("%s: %s does not read back equal" % (path, k))
    X.export_policy(back, path[:-len(".pt")], version=version, formats=("ts",))
    log("saved %s and %s.ts.pt" % (path, path[:-len(".pt")]))


def extra_of(net, steps, version, strengths):
    """The checkpoint's ``extra``: the source, its learner step and version, the rules' and keep's strengths."""
    return {"source": CONFIG["source"], "learner_steps": steps, "version": version, "edit": CONFIG["name"],
            "rules": strengths, "keep": float(net.pointer.direct_fc2.weight[0, R.M.KEEP_UNIT].detach())}


def build(a):
    for name, strengths in [("unseeded", {})] + sorted(CONFIG["grid"].items()):
        if a.arm and name != a.arm:
            continue
        net, steps, version = source_net()
        seed(net, strengths)
        save_network(net, UNSEEDED if name == "unseeded" else os.path.join(OUT, "nets", name + ".pt"),
                     extra_of(net, steps, version, strengths), version)


def final(a):
    name = a.arm or CONFIG["chosen"]
    if not name:
        raise SystemExit("final: no arm chosen (reserve_direct.json `chosen`, or --arm)")
    net, steps, version = source_net()
    seed(net, CONFIG["grid"][name])
    ex = dict(extra_of(net, steps, version, CONFIG["grid"][name]), arm=name)
    save_network(net, CONFIG["seeded"], ex, version)


# ── exact ────────────────────────────────────────────────────────────────────────────────────

def rule_free_rows(net, t):
    """[B, A] bool: the real rows no rule's condition holds on (every rule unit of `net`'s direct block 0; `net` the
    seeded network, whose rule units are the conditions' indicators)."""
    h = net.pointer.direct_hidden(t["tok_type"], t["tok_num"], t["tok_cat"], t["tok_mask"], t["act_tok"],
                                  t["act_mask"], t["rel"], t["rel_mask"])
    units = [R.M.DIRECT_CONJUNCTIONS[r][0] for r in R.M.DIRECT_CONJUNCTIONS]
    return t["act_mask"] & (h[:, :, units] == 0).all(-1)


def exact(a):
    import reserve_check as C
    torch.set_num_threads(a.threads)
    seeded = a.net or CONFIG["seeded"][:-len(".pt")] + ".ts.pt"
    ref, sub = C.load_ts(UNSEEDED[:-len(".pt")] + ".ts.pt"), C.load_ts(seeded)
    net = R.load_net(seeded[:-len(".ts.pt")] + ".pt")
    path = os.path.join(OUT, "exact.json")
    doc = json.load(open(path)) if os.path.exists(path) else {}
    doc.update({"seeded": seeded, "sets": a.sets.split(",")})
    for what, keep in (("noplan", R.keep_noplan), ("plan", R.keep_plan)):
        if what not in a.parts.split(","):
            continue
        files = [f for s in doc["sets"] for f in R.episode_files(s, "all", root=OUT)]
        steps = R.steps_of(files, keep, limit=(a.limit or None) if what == "noplan" else None, seed=5)
        log("%s: %d decisions from %d files" % (what, len(steps), len(files)))
        n = rows = bad = 0
        free_rows = free_bad = rule_rows = 0
        dmax = 0.0
        for items, x, L in R.batches_par(steps, 64, workers=a.workers):
            t = R.to_torch(x)
            lg0, v0 = C.run_ts(ref, t)
            lg1, v1 = C.run_ts(sub, t)
            n += len(items)
            am = t["act_mask"]
            rows += int(am.sum())
            if what == "noplan":
                if not (torch.equal(lg0, lg1) and torch.equal(v0, v1)):
                    bad += 1
                    dmax = max(dmax, float((lg0 - lg1)[am].abs().max()))
            else:
                free = rule_free_rows(net, t)
                free_rows += int(free.sum())
                rule_rows += int((am & ~free).sum())
                free_bad += int((free & (lg0 != lg1)).sum())
                if not torch.equal(v0, v1):
                    bad += 1
        if what == "noplan":
            doc[what] = {"decisions": n, "rows": rows, "batches_differing": bad, "max_abs_diff": dmax,
                         "pass": bad == 0 and n >= a.min}
            log("no plan: %d decisions, %d rows, %d batches differ (max %.3g): %s" % (
                n, rows, bad, dmax, "PASS" if doc[what]["pass"] else "FAIL"))
        else:
            doc[what] = {"decisions": n, "rows": rows, "rule_rows": rule_rows, "rule_free_rows": free_rows,
                         "rule_free_rows_differing": free_bad, "values_differing_batches": bad}
            log("plan in force: %d decisions, %d rule rows, %d rule-free rows of which %d differ; value batches "
                "differing %d" % (n, rule_rows, free_rows, free_bad, bad))
    os.makedirs(OUT, exist_ok=True)
    json.dump(R.json_safe(doc), open(path, "w"), indent=1)


# ── report ───────────────────────────────────────────────────────────────────────────────────

def set_counters(name):
    """The engine's plan counters summed over set `name`'s matches (its ``summary.json``, both seats)."""
    s = json.load(open(os.path.join(OUT, "games", name, "summary.json")))
    c = {"matches": len(s["matches"]), "games": 0, "plan_steps": 0, "plans": 0}
    c.update({k: 0 for k in OUTCOMES})
    wins = {"A": 0, "B": 0}
    for m in s["matches"].values():
        c["games"] += m["games"]
        if m["winner"]:
            wins[m["winner"]] += 1
        for st in m["stats"].values():
            c["plan_steps"] += int(st.get("plan_steps", 0))
            c["plans"] += int(st.get("plans", 0))
            for k in OUTCOMES:
                c[k] += int(st.get("plans_" + k, 0))
    c["wins"] = wins
    return c


def pct(n, d):
    return "%.1f%%" % (100.0 * n / d) if d else "-"


def two_se(n, d):
    if not d:
        return "-"
    p = n / d
    return "±%.1f" % (200.0 * math.sqrt(p * (1 - p) / d))


def report(a):
    names = sorted(os.path.basename(d) for d in glob.glob(os.path.join(OUT, "games", "*"))
                   if os.path.exists(os.path.join(d, "summary.json")))
    grid = dict(CONFIG["grid"], unseeded={})
    md = ["# The second seed: hold, release and respond in the direct block", "",
          "Written by `learn/weight_edits/reserve_direct.py report` from `%s`. Source `%s` (keep at its trained "
          "strength); strengths per arm in `learn/weight_edits/reserve_direct.json`." % (OUT, CONFIG["source"]), "",
          "## Self-play sets", "",
          "Engine counters (NN-STATS, both seats): plans per seat-game, the reserve share of plan steps, each "
          "outcome's share of plans. The diagnosis (`reserve_diagnose.py`): the plans cast at the opponent's end step "
          "or in response, over all plans and over the plans that could have been (counted; ± two SEs).", "",
          "| set | hold | release | respond | matches | games | plans / seat-game | reserve share | end step | response "
          "| own turn | dropped | left hand | end step or response (all) | counted plans | end step or response "
          "(counted) |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    doc = {}
    for name in names:
        mode, arm = name.split("_", 1)
        c = set_counters(name)
        g = grid.get(arm, {})
        dg = os.path.join(OUT, "diagnose", name, "report.json")
        cs = json.load(open(dg))["counted_share"] if os.path.exists(dg) else None
        doc[name] = {"counters": c, "counted_share": cs, "strengths": g}
        n = c["plans"]
        md.append("| %s | %s | %s | %s | %d | %d | %.2f | %.3f | %s | %s | %s | %s | %s | %s | %s | %s |" % (
            name, g.get("hold", 0), g.get("release", 0), g.get("respond", 0), c["matches"], c["games"],
            n / max(1, 2 * c["games"]), n / max(1, c["plan_steps"]), *[pct(c[k], n) for k in OUTCOMES],
            "%s %s" % (pct(cs["all"]["hits"], cs["all"]["plans"]), two_se(cs["all"]["hits"], cs["all"]["plans"]))
            if cs else pct(c["cast_end_step"] + c["cast_response"], n),
            cs["counted"]["plans"] if cs else "-",
            "%s %s" % (pct(cs["counted"]["hits"], cs["counted"]["plans"]),
                       two_se(cs["counted"]["hits"], cs["counted"]["plans"])) if cs else "-"))
    md.append("")
    ex = os.path.join(OUT, "exact.json")
    if os.path.exists(ex):
        e = json.load(open(ex))
        md += ["## Exact check (`%s` against `unseeded.ts.pt`, TorchScript on the CPU)" % e["seeded"], "",
               "- No plan in force: %d decisions (%d rows) from %s; batches differing %d (max |Δ| %g): **%s**." % (
                   e["noplan"]["decisions"], e["noplan"]["rows"], ", ".join(e["sets"]), e["noplan"]["batches_differing"],
                   e["noplan"]["max_abs_diff"], "pass" if e["noplan"]["pass"] else "fail"),
               "- A plan in force: %d decisions; %d rows a rule's condition holds on; %d rule-free rows, of which %d "
               "differ; value outputs differing in %d batches." % (
                   e["plan"]["decisions"], e["plan"]["rule_rows"], e["plan"]["rule_free_rows"],
                   e["plan"]["rule_free_rows_differing"], e["plan"]["values_differing_batches"]), ""]
    sm = os.path.join(a.bench, "summary.md") if a.bench else ""
    if sm and os.path.exists(sm):
        md += ["## Benchmark (`%s`)" % os.path.relpath(sm, R.REPO), "", open(sm).read(), ""]
    open(os.path.join(OUT, "report_tables.md"), "w").write("\n".join(md) + "\n")
    json.dump(R.json_safe(doc), open(os.path.join(OUT, "report.json"), "w"), indent=1)
    log("wrote %s" % os.path.join(OUT, "report_tables.md"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("build", "final", "exact", "report"))
    ap.add_argument("--arm", default="", help="build: this arm only; final: this arm instead of `chosen`")
    ap.add_argument("--sets", default="", help="exact: the self-play sets read")
    ap.add_argument("--net", default="", help="exact: the export checked (default the seeded network's)")
    ap.add_argument("--parts", default="noplan,plan", help="exact: which parts are run (the others kept from exact.json)")
    ap.add_argument("--limit", type=int, default=0, help="exact: a seeded sample of this many no-plan decisions")
    ap.add_argument("--min", type=int, default=50000, help="exact: the fewest no-plan decisions that pass")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--bench", default="", help="report: the benchmark directory whose summary.md is appended")
    a = ap.parse_args()
    {"build": build, "final": final, "exact": exact, "report": report}[a.stage](a)


if __name__ == "__main__":
    main()
