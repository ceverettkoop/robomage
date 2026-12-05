#!/usr/bin/env python3
"""The plan input's widening on recorded matches (docs/plan_input_plan.md §5 and §8 stage 3).

    learn/.venv/bin/python learn/plan_input_acceptance.py --source runs/hold2-12h/final-model.pt \
        --widened runs/plan-input/base-widened.pt --base-tables runs/hold2-12h/tables \
        --plan-tables runs/plan-input/tables \
        --logs 'runs/hold2-12h/bench/end-vs-final.ts.pt/final/rmlog/*.rmlog' --limit 200 \
        --results runs/hold2-12h/bench/end-vs-final.ts.pt/final [--work DIR] [--jobs 12] [--threads 16]

Per decision log (the first `--limit` in name order): the log replayed into a dump (``--replay
--rmstate-dump``), and each seat's decisions featurized three ways (``rmfeat --featurize``): on the source's
spec (``--base-tables``), and on the plan spec (``--plan-tables``) with no plan made (``--plan-policy
none``) and with the first candidate reserved at every plan point (``first``: a plan in force at many
decisions, the ``plan`` token and ``reserve_margin`` set). The source network runs on the first, the widened
network (``model.widen_plan_input``) on the other two, fp32 on the CPU, the three featurizations of a
decision padded alike (one forward per group of decisions, the same N, R and A).

- **(a) Invariance**: per featurization the decisions whose logits or value differ from the source's in
  any bit, and the largest difference; the plan spec's inputs with no plan are checked equal to the
  source spec's first (the option adds nothing then).
- **(c) Identity by replay** (with ``--results``: the benchmark's results files, which seat the benched
  policy sat in, ``side_a_seat``): at that seat's decisions the argmax row (the ``nn:`` agent's tie rule:
  the first row within 1e-5 absolute plus relative of the largest logit) of the source and of the widened
  network under none and first, each against the logged reply.

A log the engine's ``--replay`` does not reproduce ("replay diverged") is left out and listed. The last
line is ``PLAN-INPUT-ACCEPTANCE: ok …`` or ``… N failure(s)`` (exit 1): a failure is a decision of (a)
that differs, a log whose decisions do not line up with its replies, or any other engine or rmfeat failure.
"""

import os

os.environ["HIP_VISIBLE_DEVICES"] = ""
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse  # noqa: E402
import concurrent.futures as CF  # noqa: E402
import glob  # noqa: E402
import json  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

from rmlearn import batch as B  # noqa: E402
from rmlearn import model as M  # noqa: E402
from rmlearn import spec as S  # noqa: E402

KINDS = ("base", "none", "first")
TIE = 1e-5
MAX_TOKENS = 1 << 16


def log(msg):
    print(msg, flush=True)


def run(argv, cwd):
    r = subprocess.run(argv, cwd=cwd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError("%s: exit %d: %s" % (" ".join(argv[:3]), r.returncode, r.stderr[-500:]))


def replies(path):
    """The logged replies of an RMLOG v3 file, in order (its DECISIONS section; PLAN lines skipped)."""
    out, on = [], False
    with open(path) as fp:
        for line in fp:
            line = line.strip()
            if line == "DECISIONS":
                on = True
            elif on and line and not line.startswith("PLAN ") and not line.startswith("QUIT"):
                out.append(int(line))
    return out


def featurize(a, name, rmlog):
    """{(kind, seat): tensors path} of one log."""
    d = os.path.join(a.work, name)
    os.makedirs(d, exist_ok=True)
    dump = os.path.join(d, "dump.rms")
    run([a.engine, "--replay", os.path.abspath(rmlog), "--machine", "--rmstate-dump", dump], a.bin_dir)
    out = {}
    for seat in "AB":
        for kind in KINDS:
            t = os.path.join(d, "%s.%s.rmtb" % (kind, seat))
            argv = [a.rmfeat, "--featurize", dump, "--viewer", seat, "--out", t, "--cards", a.cards]
            if kind == "base":
                argv += ["--tables", a.base_tables]
            else:
                argv += ["--tables", a.plan_tables, "--plan", "--plan-policy", kind]
            run(argv, a.bin_dir)
            out[(kind, seat)] = t
    os.unlink(dump)
    return out


def key(decs, i):
    f = decs.fields
    return int(f["game"][i]), 1 - int(f["sideboarding"][i]), int(f["decision"][i])


def tie_argmax(logits, a):
    """The nn: agent's argmax: the first of the rows within TIE (absolute plus relative) of the largest."""
    lg = logits[:a].astype(np.float64)
    m = lg.max()
    return int(np.nonzero(lg >= m - (TIE + TIE * abs(m)))[0][0])


@torch.no_grad()
def forward(model, decs_list, spec_dims):
    """Per Decisions of `decs_list` (the same decisions, featurized several ways) the network's (value [D],
    logits [D, A]) of `model[k]`, each group of decisions padded alike across the featurizations."""
    n = np.max([d.sizes["n"] for d in decs_list], 0)
    order = np.argsort(n, kind="stable")
    D = len(n)
    A = B.padded(int(max(d.sizes["a"].max() for d in decs_list)))
    outs = [(np.zeros(D, np.float32), np.full((D, A), -np.inf, np.float32)) for _ in decs_list]
    for rows in B.forward_groups(n, order, max_tokens=MAX_TOKENS):
        rows = np.asarray(rows)
        subs = [d.select(rows) for d in decs_list]
        md = {"N": B.padded(int(max(s.sizes["n"].max() for s in subs))),
              "R": B.padded(int(max(s.sizes["r"].max() for s in subs))), "A": A}
        for k, (s, net) in enumerate(zip(subs, model)):
            x = B.pad(s, spec_dims, md)
            lg, v = net(*B.to_torch(x))
            outs[k][0][rows] = v.numpy()
            outs[k][1][rows] = lg.numpy()
    return outs


def results_seats(results_dir):
    """{rmlog basename: the benched policy's seat} from a benchmark's results files."""
    out = {}
    for f in glob.glob(os.path.join(results_dir, "a*.results.jsonl")):
        with open(f) as fp:
            for line in fp:
                ln = json.loads(line)
                out[os.path.basename(str(ln.get("rmlog", "")))] = ln.get("side_a_seat", "A")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--source", required=True, help="the model checkpoint without the plan input")
    ap.add_argument("--widened", required=True, help="its widened model checkpoint (rmlearn.migrate --plan-input)")
    ap.add_argument("--base-tables", required=True, help="the source's tables")
    ap.add_argument("--plan-tables", required=True, help="the plan spec's tables (rmfeat --export-tables --plan)")
    ap.add_argument("--logs", required=True, help="a glob of decision logs")
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--results", help="the benchmark's results directory (the benched seat of each log): (c)")
    ap.add_argument("--work", default=os.path.join(REPO_ROOT, "runs", "plan-input", "acceptance"))
    ap.add_argument("--engine", default=os.path.join(REPO_ROOT, "bin", "release", "robomage"))
    ap.add_argument("--rmfeat", default=os.path.join(REPO_ROOT, "bin", "release", "rmfeat"))
    ap.add_argument("--cards", help="the cards frame (default: beside the plan tables)")
    ap.add_argument("--jobs", type=int, default=12, help="logs featurized at once")
    ap.add_argument("--threads", type=int, default=16, help="torch threads")
    a = ap.parse_args(argv)
    a.bin_dir = os.path.join(REPO_ROOT, "bin")
    a.base_tables, a.plan_tables = os.path.abspath(a.base_tables), os.path.abspath(a.plan_tables)
    a.cards = os.path.abspath(a.cards or os.path.join(os.path.dirname(a.plan_tables), "cards.rmstate"))
    a.work = os.path.abspath(a.work)
    os.makedirs(a.work, exist_ok=True)
    torch.set_num_threads(a.threads)
    t0 = time.time()
    base_t, plan_t = S.load_tables(a.base_tables), S.load_tables(a.plan_tables)
    src = M.load_checkpoint(a.source, base_t).eval().inference_module()
    wide_model = M.load_checkpoint(a.widened, plan_t)
    if not wide_model.cfg.plan_input:
        sys.exit("plan_input_acceptance: %s has no plan input" % a.widened)
    wide = wide_model.eval().inference_module()
    logs = sorted(glob.glob(a.logs))[:a.limit]
    seats = results_seats(a.results) if a.results else {}
    fails = []
    tot = {"decisions": 0, "plan_decisions": 0, "logs": 0}
    diff = {k: {"decisions": 0, "max_dlogit": 0.0, "max_dvalue": 0.0} for k in ("none", "first")}
    argmax = {k: {"decisions": 0, "agree": 0} for k in ("source", "none", "first")}
    inputs_same = 0
    unreplayable = []           # logs the engine's --replay does not reproduce: not featurized, left out
    with CF.ThreadPoolExecutor(a.jobs) as ex:
        futs = [(p, ex.submit(featurize, a, os.path.basename(p)[:-len(".rmlog")], p)) for p in logs]
        for p, fut in futs:
            name = os.path.basename(p)
            try:
                files = fut.result()
            except RuntimeError as err:
                if "replay diverged" in str(err):
                    unreplayable.append(name)
                else:
                    fails.append("%s: %s" % (name, err))
                continue
            got = {k: B.Decisions.from_file(f) for k, f in files.items()}
            keys = sorted([key(got[("base", s)], i) + (s, i) for s in "AB" for i in range(len(got[("base", s)]))])
            rep = replies(p)
            if len(keys) != len(rep):
                fails.append("%s: %d decisions featurized, %d replies logged" % (name, len(keys), len(rep)))
                continue
            reply = {(k[3], k[4]): r for k, r in zip(keys, rep)}
            tot["logs"] += 1
            for s in "AB":
                d = [got[(k, s)] for k in KINDS]
                if not all(len(x) == len(d[0]) and all(key(x, i) == key(d[0], i) for i in range(len(x))) for x in d):
                    fails.append("%s seat %s: the featurizations' decisions differ" % (name, s))
                    continue
                inputs_same += all(np.array_equal(d[0].arrays[t], d[1].arrays[t]) for t, _ in B.TENSORS)
                (vs, ls), (vn, ln), (vf, lf) = forward([src, wide, wide], d, base_t.spec)
                nd = len(vs)
                tot["decisions"] += nd
                tot["plan_decisions"] += int((d[2].sizes["n"] != d[0].sizes["n"]).sum())
                for k, (v, lg) in (("none", (vn, ln)), ("first", (vf, lf))):
                    a_n = d[0].sizes["a"]
                    real = np.arange(ls.shape[1])[None, :] < a_n[:, None]
                    dl = np.where(real, np.abs(lg - ls), 0.0)
                    bad = (v != vs) | (np.where(real, lg != ls, False)).any(1)
                    diff[k]["decisions"] += int(bad.sum())
                    diff[k]["max_dlogit"] = max(diff[k]["max_dlogit"], float(dl.max()) if nd else 0.0)
                    diff[k]["max_dvalue"] = max(diff[k]["max_dvalue"], float(np.abs(v - vs).max()) if nd else 0.0)
                if seats and seats.get(name) == s:
                    for i in range(nd):
                        a_i = int(d[0].sizes["a"][i])
                        r = reply[(s, i)]
                        r = a_i - 1 if r == -1 else r
                        if r < 0:
                            continue
                        for k, lg in (("source", ls), ("none", ln), ("first", lf)):
                            argmax[k]["decisions"] += 1
                            argmax[k]["agree"] += tie_argmax(lg[i], a_i) == r
            if tot["logs"] % 20 == 0:
                log("  %d logs, %d decisions (%d with a plan in force under first), %.0f s"
                    % (tot["logs"], tot["decisions"], tot["plan_decisions"], time.time() - t0))
    log("plan_input_acceptance: %d logs, %d seat decisions, %d of them with a plan in force under first; the plan "
        "spec's inputs without a plan equal the source spec's for %d of %d seat featurizations"
        % (tot["logs"], tot["decisions"], tot["plan_decisions"], inputs_same, 2 * tot["logs"]))
    if unreplayable:
        log("left out: %d log(s) the engine's --replay does not reproduce (%s)" % (len(unreplayable),
                                                                                 ", ".join(unreplayable)))
    for k in ("none", "first"):
        x = diff[k]
        log("(a) %-5s: %d decisions differ from the source in logits or value (max |Δlogit| %.3g, max |Δvalue| %.3g)"
            % (k, x["decisions"], x["max_dlogit"], x["max_dvalue"]))
        if x["decisions"]:
            fails.append("(a) %s: %d decisions differ" % (k, x["decisions"]))
    if inputs_same != 2 * tot["logs"]:
        fails.append("the plan spec's inputs without a plan differ from the source spec's in %d featurizations"
                     % (2 * tot["logs"] - inputs_same))
    if seats:
        for k in ("source", "none", "first"):
            x = argmax[k]
            log("(c) %-6s: argmax = the logged reply at %d of %d benched-seat decisions" % (k, x["agree"],
                                                                                          x["decisions"]))
    for f in fails:
        log("FAIL " + f)
    tail = "%d logs, %d decisions, %.0f s" % (tot["logs"], tot["decisions"], time.time() - t0)
    log("PLAN-INPUT-ACCEPTANCE: " + ("ok, " + tail if not fails else "%d failure(s), %s" % (len(fails), tail)))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
