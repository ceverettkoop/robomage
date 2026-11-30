"""hold2, task 5: the timing rules written into idle hidden units of the pointer head (``pointer.fc1`` /
``pointer.fc2``), weights only.

    learn/.venv/bin/python learn/weight_edits/t5_units.py collect      # the evaluation set's head inputs on BASE
    learn/.venv/bin/python learn/weight_edits/t5_units.py hold         # part (a): fit, install, measure -> hold2-holdonly
    learn/.venv/bin/python learn/weight_edits/t5_units.py games        # the head inputs of part (b)'s trajectories
    learn/.venv/bin/python learn/weight_edits/t5_units.py addfit       # part (c)'s fit alone, printed
    learn/.venv/bin/python learn/weight_edits/t5_units.py full         # part (c): install, measure -> hold2-full(-noshift)

``--refit`` fits the hold (``hold``) or the add-back pairs (``full``) again although a fit is saved;
``--refit-reads`` fits the add-back reads again although they are cached.

**Units.** The candidates are ``CANDIDATES`` (the units off on the unedited network); ``collect`` checks on every
row of the evaluation set, on ``BASE``, that each one's pre-activation stays below ``OFF_BELOW`` and measures the
policy change of zeroing them. Only units that pass are used, at most ``BUDGET``.

**Part (a), the hold.** Two units (``HOLD_UNITS``) on the head's whole input ``x = [row, g, row·g, src, ctx,
src·ctx]``: a smoothed step of height -3 (``step_pair``) on one linear read of ``x`` (squared hinge, class card's
cast row at a priority decision against every other row, rows weighted by group, ``HOLD_SHARES``), then the two
units' whole weights fitted (``fine_tune``: squared error plus a squared hinge beyond ``TOL_HOLD`` / ``TOL_ZERO``)
to -3 on those rows and 0 on every other. Data: the evaluation set's fit split, its ``cast`` and ``general``
subsets.

**Part (b)**, the games, is ``t5_games.py``.

**Part (c), the release and the exemptions.** A pair of units per rule (``ADD_UNITS``), each a smoothed step of
the rule's add-back (``ADD_HEIGHT``: +7 for the release, +3 for an exemption) on a mix of two band reads of ``x``
(``ADD_READS``, ``fit_add_reads``): the rule's cards' cast rows at a priority decision, and the moment or
condition. The reads are cross-fitted over the fit matches' folds and the mix, slope and threshold of each pair
chosen on the out-of-fold values (``fit_add``, ``grid_pair``). Data: the evaluation set's fit split (its ``cast``
and ``general`` subsets) and the fit matches of part (b), with ``REST_SAMPLE`` of the rows that are neither cast
rows nor class rows.

**Measurement** (the evaluation set's test split and the held-out matches): the realised change of each row's
logit (edited minus ``BASE``) from a real forward of the edited network against the collected one, against
``rules``; ``report.json`` and ``report.md`` under ``t5/``."""
import argparse
import glob
import json
import os
import sys
import time
import zlib

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lab import *                                     # noqa: F401,F403
import torch.nn.functional as Fn

import evalset
import head_inputs as HI
import lab
import rules

BASE = os.path.join(OUT, "attn-shift.pt")
NOSHIFT = os.path.join(OUT, "attn.pt")
UNEDITED_TS = RUN + "/exports/final.ts.pt"
OUT_T5 = os.path.join(OUT, "t5")
GAMES = os.path.join(OUT_T5, "games")
STATES_EVAL = os.path.join(OUT_T5, "states_evalset.pt")
STATES_GAMES = os.path.join(OUT_T5, "states_games.pt")
UNITS_CHECK = os.path.join(OUT_T5, "units_check.json")
HOLD_FIT = os.path.join(OUT_T5, "units_hold.pt")
ADD_FIT = os.path.join(OUT_T5, "units_add.pt")
ADD_READS_FIT = os.path.join(OUT_T5, "reads_add.pt")
REPORT_JSON = os.path.join(OUT_T5, "report.json")
REPORT_MD = os.path.join(OUT_T5, "report.md")

CANDIDATES = (8, 10, 21, 26, 28, 29, 49, 60, 79, 90, 94, 104, 108, 132, 141, 142, 143, 150, 151, 160, 172, 184, 185)
OFF_BELOW = -3.0
BUDGET = 16
REFIT = False
REFIT_READS = False
D = HI.D_MODEL


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("collect", "hold", "games", "addfit", "full"))
    ap.add_argument("--threads", type=int, default=24)
    ap.add_argument("--refit", action="store_true", help="fit the units again even when a fit is saved")
    ap.add_argument("--refit-reads", action="store_true", help="fit the add-back reads again even when cached")
    args = ap.parse_args()
    global REFIT, REFIT_READS
    REFIT, REFIT_READS = args.refit, args.refit_reads
    torch.set_num_threads(args.threads)
    os.makedirs(OUT_T5, exist_ok=True)
    t0 = time.time()
    {"collect": stage_collect, "hold": stage_hold, "games": stage_games, "addfit": stage_addfit,
     "full": stage_full}[args.stage]()
    print("T5 %s DONE %.0fs" % (args.stage.upper(), time.time() - t0), flush=True)


# ── stage: collect and the idle units ────────────────────────────────────────────────────────

def file_key(path):
    return {"path": path, "size": os.path.getsize(path), "mtime": os.path.getmtime(path)}


def eval_states():
    st = torch.load(STATES_EVAL, weights_only=False)
    if st["key"] != {"net": file_key(BASE), "evalset": evalset.load().data["digest"]}:
        raise SystemExit("%s is stale: run the collect stage" % STATES_EVAL)
    return st


def stage_collect():
    es = evalset.load()
    net, _ = load_model(BASE)
    idx = np.arange(len(es), dtype=np.int64)
    print("collecting the head inputs of %d decisions on %s" % (len(idx), BASE), flush=True)
    st = HI.collect(net, HI.evalset_batches(es, idx))
    st["key"] = {"net": file_key(BASE), "evalset": es.data["digest"]}
    torch.save(st, STATES_EVAL)
    print("rows %d, decisions %d; wrote %s" % (len(st["dec"]), len(st["g"]), STATES_EVAL), flush=True)
    check_units(net, st)


def check_units(net, st):
    """Per candidate unit: its largest pre-activation over every collected row, and whether it is off; the
    policy KL of zeroing all off units, over the ``general`` decisions."""
    W1, b1, w2 = (t.detach() for t in (net.pointer.fc1.weight, net.pointer.fc1.bias, net.pointer.fc2.weight[0]))
    cand = list(CANDIDATES)
    mx = np.full(len(cand), -np.inf)
    for i in range(0, len(st["dec"]), 200000):
        X = HI.head_x(st, np.arange(i, min(i + 200000, len(st["dec"]))))
        pre = HI.unit_pre(X, W1[cand], b1[cand])
        mx = np.maximum(mx, pre.max(0).values.numpy())
    off = [u for u, m in zip(cand, mx) if m < OFF_BELOW]
    contrib = HI.head_contribution(st, off, W1, b1, w2)
    n_dec = len(st["g"])
    kl = HI.kl_per_decision(st["logit"], st["logit"] - contrib, st["dec"], n_dec)
    gen = st["in_general"].astype(bool)
    out = {"net": BASE, "rows": int(len(st["dec"])), "max_pre": {str(u): float(m) for u, m in zip(cand, mx)},
           "off": off, "not_off": [u for u in cand if u not in off],
           "zeroing_off_units": {"max_abs_logit_change": float(np.abs(contrib).max()),
                                 "general_kl_mean": float(kl[gen].mean()), "all_kl_max": float(kl.max())}}
    json.dump(out, open(UNITS_CHECK, "w"), indent=1)
    print("candidate units: max pre-activation over %d rows:" % len(st["dec"]))
    print("   " + ", ".join("%d %.2f" % (u, m) for u, m in zip(cand, mx)))
    print("off (< %.0f): %s; not off: %s" % (OFF_BELOW, off, out["not_off"]))
    print("zeroing every off unit: max |logit change| %.2e, mean KL over general decisions %.2e, max KL %.2e" % (
        out["zeroing_off_units"]["max_abs_logit_change"], out["zeroing_off_units"]["general_kl_mean"],
        out["zeroing_off_units"]["all_kl_max"]), flush=True)
    return out


# ── stage: the hold ──────────────────────────────────────────────────────────────────────────

HOLD_UNITS = (49, 29)
HOLD = float(rules.RULES["hold"]["logits"])
HOLD_SHARES = {"hold": 0.35, "class_noncast": 0.15, "other_cast": 0.25, "rest": 0.25}
HOLD_STEP = (-0.4, 0.6)              # the read's values where the step starts and where it is full
TOL_ZERO, TOL_HOLD = 0.1, 0.5


def row_groups(st, rows=None):
    """Masks over rows: ``hold`` (a class card's cast row at a priority decision: any rule kind),
    ``class_noncast`` (a row of a class card that is not a cast row), ``class_cast_other`` (a class card's cast
    row outside a priority decision), ``other_cast`` (another card's cast row), ``rest``."""
    rows = np.arange(len(st["dec"])) if rows is None else np.asarray(rows)
    cls = rules.CLASS[rules.card_index(st["card"][rows])]
    cast = st["cast"][rows].astype(bool)
    hold = st["kind"][rows] != rules.NONE
    return {"hold": hold, "class_noncast": cls & ~cast, "class_cast_other": cls & cast & ~hold,
            "other_cast": cast & ~cls, "rest": ~cls & ~cast}


def hold_target(st, rows):
    return np.where(st["kind"][rows] != rules.NONE, HOLD, 0.0).astype(np.float32)


def stage_hold():
    st = eval_states()
    check = json.load(open(UNITS_CHECK))
    if not set(HOLD_UNITS) <= set(check["off"]):
        raise SystemExit("hold units %s are not all off on %s" % (HOLD_UNITS, BASE))
    if REFIT or not os.path.exists(HOLD_FIT):
        fit_hold(st)
    u = torch.load(HOLD_FIT, weights_only=False)
    net, sd = load_model(BASE)
    install(net, HOLD_UNITS, u["W"], u["b"], u["v"])
    note = {"base": BASE, "units": {str(k): "hold: %+.0f logits on a class card's cast row (a step on one linear read "
                                             "of the head's input)" % HOLD for k in HOLD_UNITS},
            "fit": HOLD_FIT}
    paths = lab.save_edit(net, sd, "hold2-holdonly", note)
    print("saved", paths, flush=True)
    rep = measure_evalset(net, st, "hold")
    rep["reload_max_diff"] = check_reload(os.path.join(OUT, "hold2-holdonly.pt"), net, st)
    write_part("hold", rep)


def fit_hold(st):
    t0 = time.time()
    dsplit = st["split"][st["dec"]]
    rows = np.nonzero((st["in_cast"] | st["in_general"])[st["dec"]])[0]
    fit = dsplit[rows] == 0
    D = Design(st, rows, fit)
    g = row_groups(st, rows)
    gf = {k: m & fit for k, m in g.items()}
    w = balanced(gf, dict(HOLD_SHARES, class_cast_other=0.0))
    print("hold: %d rows (fit %d), hold rows %d (fit %d); design %.0fs" % (
        len(rows), int(fit.sum()), int(g["hold"].sum()), int(gf["hold"].sum()), time.time() - t0), flush=True)
    v, c = fit_read(D.Z, np.where(g["hold"], 1.0, -1.0), w)
    r = (D.Z @ v + c).numpy()
    print_read("hold read", r, g, fit)
    W0, b0, v0 = step_pair(v, c, HOLD, *HOLD_STEP)
    target = hold_target(st, rows)
    tol = np.where(g["hold"], TOL_HOLD, TOL_ZERO)
    f0 = units_out(D.Z, W0, b0, v0)
    print_fit("initial step", f0, target, g, fit)
    fz = torch.from_numpy(fit)
    W, b, vv = fine_tune(D.Z[fz], target[fit], w[fit] / w[fit].sum(), tol[fit], W0, b0, v0, name="hold")
    f1 = units_out(D.Z, W, b, vv)
    print_fit("fine-tuned", f1, target, g, fit)
    Wr, br = D.to_raw(W, b)
    torch.save({"units": list(HOLD_UNITS), "W": Wr, "b": br, "v": vv, "read": {"v": v, "c": c},
                "standardise": {"mu": D.mu, "sd": D.sd}, "step": HOLD_STEP, "shares": HOLD_SHARES,
                "tol": (TOL_ZERO, TOL_HOLD), "base": BASE}, HOLD_FIT)


def print_read(name, r, g, fit):
    print("%s (percentiles 0.1 / 1 / 5 / 50 / 95 / 99 / 99.9):" % name)
    for k, m in g.items():
        for sp, mm in (("fit", fit), ("test", ~fit)):
            x = r[m & mm]
            if len(x):
                print("   %-16s %-4s n %6d  %s" % (k, sp, len(x), " ".join("%+.2f" % q for q in np.percentile(
                    x, [0.1, 1, 5, 50, 95, 99, 99.9]))), flush=True)


def print_fit(name, f, target, g, fit):
    print("%s:" % name)
    for sp, mm in (("fit", fit), ("test", ~fit)):
        h = g["hold"] & mm
        z = ~g["hold"] & mm
        print("   %-4s hold rows within 1 of target %.4f (mean %+.3f) | zero rows |f| <= 0.25: %.5f, max f %+.3f, "
              "min f %+.3f" % (sp, (np.abs(f[h] - target[h]) <= 1).mean(), f[h].mean(), (np.abs(f[z]) <= 0.25).mean(),
                               f[z].max(), f[z].min()), flush=True)


def install(net, units, W, b, v):
    """Units written into ``pointer.fc1`` (row, bias) and ``pointer.fc2`` (weight) of `net`, in place."""
    u = torch.as_tensor(list(units), dtype=torch.long)
    with torch.no_grad():
        net.pointer.fc1.weight[u] = W.to(net.pointer.fc1.weight.dtype)
        net.pointer.fc1.bias[u] = b.to(net.pointer.fc1.bias.dtype)
        net.pointer.fc2.weight[0, u] = v.to(net.pointer.fc2.weight.dtype)


# ── stage: the games' head inputs ────────────────────────────────────────────────────────────

def game_files():
    return sorted(glob.glob(os.path.join(GAMES, "*", "*.rmtraj")))


def match_of(path):
    return os.path.basename(os.path.dirname(path))


def games_key(files):
    return {"net": file_key(BASE), "files": len(files), "bytes": int(sum(os.path.getsize(f) for f in files))}


def game_states_key():
    return games_key(game_files())


def game_states():
    st = torch.load(STATES_GAMES, weights_only=False)
    if st["key"] != game_states_key():
        raise SystemExit("%s is stale: run the games stage" % STATES_GAMES)
    return st


def stage_games():
    files = game_files()
    print("collecting the head inputs of %d episodes on %s" % (len(files), BASE), flush=True)
    st = HI.collect_trajectories(BASE, files, match_of)
    st["files"] = files
    st["key"] = games_key(files)
    torch.save(st, STATES_GAMES)
    print("rows %d, decisions %d, matches %d; wrote %s" % (len(st["dec"]), len(st["menu"]), len(st["matches"]),
                                                          STATES_GAMES), flush=True)
    rep = game_counts(st)
    write_part("games", rep)


def game_counts(st):
    """Rows per rule kind and split, per responder card, per matchup group; the engine's failures."""
    summ = json.load(open(os.path.join(GAMES, "summary.json")))["matches"]
    split_of = st["split"][st["dec"]]
    kind = st["kind"]
    out = {"matches": len(summ), "matches_with_episodes": len(st["matches"]), "episodes": len(st["files"]),
           "decisions": int(len(st["menu"])), "rows": int(len(kind)),
           "held_out_matches": int(sum(HI.match_split(m) for m in st["matches"])),
           "engine": {"nonzero_exit": sorted(n for n, r in summ.items() if r["exit"] != 0),
                      "fatal": sorted(n for n, r in summ.items() if r["fatal"]),
                      "no_match_result": sorted(n for n, r in summ.items() if r["winner"] is None)},
           "seat_a_match_wins": int(sum(r["winner"] == "A" for r in summ.values())),
           "rows_by_kind": {}, "per_card": {}, "by_group": {}}
    for k, name in enumerate(rules.KINDS):
        if k == rules.NONE:
            continue
        m = kind == k
        out["rows_by_kind"][name] = {"fit": int((m & (split_of == 0)).sum()), "test": int((m & (split_of == 1)).sum())}
    for name, k in rules.EXEMPTION_KINDS.items():
        cards = rules.EXEMPT_CARDS[name][rules.card_index(st["card"])]
        per = {}
        for cid in np.unique(st["card"][cards & (kind != rules.NONE)]):
            on = st["card"] == cid
            per[VOCAB[int(cid)]] = {"rows_fit": int((on & (kind == k) & (split_of == 0)).sum()),
                                    "rows_test": int((on & (kind == k) & (split_of == 1)).sum()),
                                    "hold_rows": int((on & (kind == rules.HOLD)).sum())}
        out["per_card"][name] = per
    group = np.array([m.split("__")[0] for m in st["matches"]])[st["match"]][st["dec"]]
    for gname in np.unique(group):
        m = group == gname
        out["by_group"][str(gname)] = {rules.KINDS[k]: int((m & (kind == k)).sum()) for k in range(1, len(rules.KINDS))}
    print("games: %d matches (%d held out), %d episodes, %d decisions, %d rows; nonzero exits %d, FATAL %d, no result %d"
          % (out["matches"], out["held_out_matches"], out["episodes"], out["decisions"], out["rows"],
             len(out["engine"]["nonzero_exit"]), len(out["engine"]["fatal"]), len(out["engine"]["no_match_result"])))
    print("rows by kind (fit / test):", ", ".join("%s %d / %d" % (k, v["fit"], v["test"])
                                                  for k, v in out["rows_by_kind"].items()))
    for name, per in out["per_card"].items():
        print("   %-13s %s" % (name, "; ".join("%s %d / %d (hold rows %d)" % (c, v["rows_fit"], v["rows_test"],
                                                                            v["hold_rows"]) for c, v in per.items())))
    for gname, v in out["by_group"].items():
        print("   group %-13s %s" % (gname, ", ".join("%s %d" % kv for kv in v.items())))
    sys.stdout.flush()
    return out


# ── stage: release and exemptions ────────────────────────────────────────────────────────────

ADD_UNITS = {"release": (79, 90), "draw": (10, 21), "activated": (26, 28), "enters_uncast": (60, 94),
             "ambush": (104, 108)}
ADD_HEIGHT = {"release": float(rules.TARGET[rules.RELEASE] - HOLD), "draw": -HOLD, "activated": -HOLD,
              "enters_uncast": -HOLD, "ambush": -HOLD}
ADD_KIND = {"release": rules.RELEASE, **rules.EXEMPTION_KINDS}
# The reads each add-back pair combines: the row read and the moment or condition read.
ADD_READS = {"release": ("class_cast", "end_empty"), "draw": ("cards_draw", "draw"),
             "activated": ("cards_activated", "activated"), "enters_uncast": ("cards_enters_uncast", "enters_uncast"),
             "ambush": ("cards_ambush", "declare_attackers")}
REST_SAMPLE = 0.25                  # the share of fit rows that are neither cast rows nor class rows used
READ_UPPER = 1.5                    # the band the add-back reads put their positives in: [1, READ_UPPER]
PAIR_STEP = (0.5, 2.0)              # the untuned pair's step on the sum of its two reads: off below, full above
PAIR_MIX = (0.3, 0.4, 0.5, 0.6, 0.7)  # a tuned pair's grid: the mix of its reads, its slopes
PAIR_SLOPES = (4.0, 8.0, 16.0)
# A tuned pair's side limits: hold rows lifted above -2 (all, and on the opponent's turn), other rows moved by more
# than 0.25 (all, and at a rule's moment or condition).
PAIR_HOLD_FAIL, PAIR_OPP_HOLD_FAIL, PAIR_ZERO_FAIL, PAIR_HOT_FAIL = 0.01, 0.03, 0.0005, 0.002
FOLDS = (1, 2, 3, 4)                # the fit matches' folds (crc32 of the match mod 5; 0 is the held-out split)


def combined_states():
    """The evaluation set's and the games' collections as one, with ``source`` (0 / 1) and ``fit_use`` (a fit
    decision: the evaluation set's fit split in its ``cast`` or ``general`` subset, a game of a fit match) per
    decision."""
    ev, gm = eval_states(), game_states()
    ev["source"] = np.zeros(len(ev["menu"]), np.int8)
    gm["source"] = np.ones(len(gm["menu"]), np.int8)
    ev["fit_use"] = (ev["split"] == 0) & (ev["in_cast"] | ev["in_general"])
    gm["fit_use"] = gm["split"] == 0
    ev["in_general"] = ev["in_general"].astype(bool)
    gm["in_general"] = np.ones(len(gm["menu"]), bool)
    data = evalset.load().data
    keys = [evalset.match_key(E.episode_attrs(f)) for f in data["files"]]
    ev["fold"] = np.array([match_fold(keys[f]) for f in data["table"]["file"][ev["index"]]], np.int8)
    gm["fold"] = np.array([match_fold(m) for m in gm["matches"]], np.int8)[gm["match"]]
    return HI.concat(ev, gm), ev, gm


def match_fold(key):
    """A match's fold: crc32 of its key mod 5 (0 is the held-out split)."""
    return zlib.crc32(key.encode()) % HI.HELD_OUT_MOD


def raw_out(st, rows, W, b, v, chunk=200000):
    out = []
    for i in range(0, len(rows), chunk):
        out.append(HI.unit_out(HI.head_x(st, rows[i:i + chunk]), W, b, v).numpy())
    return np.concatenate(out)


def raw_reads(st, rows, reads, chunk=200000):
    """[R, n] the raw linear reads ``reads`` ({name: (w, c)}) of rows."""
    Wm = torch.stack([w for w, _ in reads.values()])
    cm = torch.tensor([float(c) for _, c in reads.values()])
    out = []
    for i in range(0, len(rows), chunk):
        out.append((HI.head_x(st, rows[i:i + chunk]) @ Wm.t() + cm).numpy())
    return np.concatenate(out)


def fit_add_reads(st, rows, fit):
    """The reads of ``ADD_READS`` as raw (w, c), each a band read (``fit_read`` with ``READ_UPPER``) on every
    row: ``class_cast`` (a class card's cast row at a priority decision) and the responder reads (the
    exemption's cards' cast rows at priority decisions) against every other row; each moment and condition read
    (a property of the decision) on every row, weighted to the class cast rows. Fitted on the rows of `rows`
    marked in `fit`, checked on the others (``read_summary``)."""
    reads = {}
    t0 = time.time()
    D = Design(st, rows, fit)
    print("add-back reads: design %s  %.0fs" % (tuple(D.X.shape), time.time() - t0), flush=True)
    g = row_groups(st, rows)
    dec = st["dec"][rows]
    pri = st["priority_decision"][dec].astype(bool)
    cast_pri = st["cast"][rows].astype(bool) & pri
    moment = st["moment"][dec]
    cond = {"end_empty": moment == rules.OPP_END_EMPTY, "declare_attackers": moment == rules.OPP_DECLARE_ATTACKERS,
            "draw": st["draw"][dec].astype(bool), "activated": st["activated"][dec].astype(bool),
            "enters_uncast": st["enters_uncast"][dec].astype(bool)}
    info = {}
    hc = g["hold"]
    for name, y in cond.items():
        grp = {"pos_class": fit & y & hc, "pos_other": fit & y & ~hc, "neg_class": fit & ~y & hc,
               "neg_other": fit & ~y & ~hc}
        w = balanced(grp, {"pos_class": 0.3, "pos_other": 0.2, "neg_class": 0.3, "neg_other": 0.2})
        v, c = fit_read(D.Z, np.where(y, 1.0, -1.0), w, upper=READ_UPPER)
        W, b = D.to_raw(v.unsqueeze(0), c)
        reads[name] = (W[0], float(b[0]))
        r = (D.Z @ v + c).numpy()
        info[name] = read_summary(r, y, np.ones(len(rows), bool), hc, fit)
        print("   read %-18s %s  %.0fs" % (name, info[name], time.time() - t0), flush=True)
    responders = {"class_cast": np.ones(len(rules.CLASS), bool)}
    responders.update({"cards_" + n: rules.EXEMPT_CARDS[n] for n in rules.EXEMPTION_KINDS})
    for name, cards in responders.items():
        y = g["hold"] & cards[rules.card_index(st["card"][rows])]
        grp = {"pos": y & fit, "class_other": g["hold"] & ~y & fit, "other_cast": g["other_cast"] & fit,
               "class_noncast": g["class_noncast"] & fit, "rest": g["rest"] & fit}
        w = balanced(grp, {"pos": 0.4, "class_other": 0.2, "other_cast": 0.15, "class_noncast": 0.15, "rest": 0.1})
        v, c = fit_read(D.Z, np.where(y, 1.0, -1.0), w, upper=READ_UPPER)
        W, b = D.to_raw(v.unsqueeze(0), c)
        reads[name] = (W[0], float(b[0]))
        r = (D.Z @ v + c).numpy()
        info[name] = read_summary(r, y, np.ones(len(rows), bool), g["hold"], fit)
        print("   read %-18s %s  %.0fs" % (name, info[name], time.time() - t0), flush=True)
    del D
    return reads, info


def read_summary(r, y, on, cls, fit):
    """Held-out (not fit) rows of `on`: positives above 0 and their 1st / 99th percentile, negatives below 0 and
    their 99th / 99.9th percentile, and the same shares on class cast rows."""
    t = on & ~fit
    pos, neg = r[t & y], r[t & ~y]
    s = {"pos": int((t & y).sum()), "pos_above_0": share(pos > 0), "neg": int((t & ~y).sum()),
         "neg_below_0": share(neg < 0), "class_pos_above_0": share(r[t & y & cls] > 0),
         "class_neg_below_0": share(r[t & ~y & cls] < 0),
         "pos_p01": float(np.percentile(pos, 1)) if len(pos) else None,
         "pos_p99": float(np.percentile(pos, 99)) if len(pos) else None,
         "neg_p99": float(np.percentile(neg, 99)) if len(neg) else None,
         "neg_p999": float(np.percentile(neg, 99.9)) if len(neg) else None}
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in s.items()}


def add_groups(st, rows):
    """Masks over rows for the add-back fit's weights and tolerances."""
    g = row_groups(st, rows)
    kind = st["kind"][rows]
    c = rules.card_index(st["card"][rows])
    responder = np.zeros(len(rows), bool)
    for name in rules.EXEMPTION_KINDS:
        responder |= rules.EXEMPT_CARDS[name][c]
    dec = st["dec"][rows]
    moment = st["moment"][dec]
    own = moment == rules.OWN_TURN
    hold = kind == rules.HOLD
    hot = np.isin(moment, (rules.OPP_END_EMPTY, rules.OPP_DECLARE_ATTACKERS)) | st["draw"][dec].astype(bool) | \
        st["activated"][dec].astype(bool) | st["enters_uncast"][dec].astype(bool)
    zero = ~g["hold"]
    return {"release": kind == rules.RELEASE, "exemption": np.isin(kind, list(rules.EXEMPTION_KINDS.values())),
            "responder_hold": hold & responder, "hold_opp": hold & ~responder & ~own,
            "hold_own": hold & ~responder & own, "own": own, "zero_hot": zero & hot,
            "other_cast": (g["other_cast"] | g["class_cast_other"]) & ~hot, "class_noncast": g["class_noncast"] & ~hot,
            "rest": g["rest"] & ~hot}


def pair_out(R, A, C, B, h):
    """[R] the add-back pairs' summed output from their reads `R` ([R, 2 per pair]) and parameters [P]."""
    pre = R[:, 0::2] * A + R[:, 1::2] * C + B
    return (h / 4.0 * (Fn.gelu(pre) - Fn.gelu(pre - 4.0))).sum(1)


def fit_add(st, f_hold, fit_rows):
    """The add-back pairs fitted on `fit_rows`. Their reads (``fit_add_reads``) are cross-fitted: for each of
    the fit matches' ``FOLDS`` the reads fitted without that fold give its rows' out-of-fold values, so every fit
    row has the values a read gives a match it was not fitted on. Per pair (A, C, B), with pre-activations
    ``A r1 + C r2 + B`` and ``A r1 + C r2 + B - 4`` and outputs ``±h/4`` (``h`` the rule's add-back), are chosen
    on those out-of-fold values (``grid_pair``); the units are then written on the reads fitted on every fit row.
    Reads cached in ``ADD_READS_FIT``."""
    fold = st["fold"][st["dec"][fit_rows]]
    key = {"rows": int(len(fit_rows)), "rows_hash": int(zlib.crc32(fit_rows.tobytes())), "upper": READ_UPPER,
           "folds": FOLDS, "hold": file_key(HOLD_FIT), "games": game_states_key()}
    names = list(ADD_UNITS)
    order = [r for n in names for r in ADD_READS[n]]
    used = list(dict.fromkeys(order))
    cached = torch.load(ADD_READS_FIT, weights_only=False) if os.path.exists(ADD_READS_FIT) else None
    if cached is not None and cached["key"] == key and not REFIT_READS:
        reads, info, R_oof = cached["reads"], cached["info"], cached["oof"]
    else:
        R_oof = np.zeros((len(fit_rows), len(used)), np.float32)
        info = {}
        for f in FOLDS:
            print("reads without fold %d:" % f, flush=True)
            rf, info[f] = fit_add_reads(st, fit_rows, fold != f)
            on = np.nonzero(fold == f)[0]
            R_oof[on] = raw_reads(st, fit_rows[on], {k: rf[k] for k in used})
        print("reads on every fit row:", flush=True)
        reads, info["all"] = fit_add_reads(st, fit_rows, np.ones(len(fit_rows), bool))
        torch.save({"key": key, "reads": reads, "info": info, "oof": R_oof}, ADD_READS_FIT)
    col = {k: i for i, k in enumerate(used)}
    kind = st["kind"][fit_rows]
    g = add_groups(st, fit_rows)
    h = torch.tensor([ADD_HEIGHT[n] for n in names])
    A, C, B = torch.zeros(len(names)), torch.zeros(len(names)), torch.zeros(len(names))
    hold_rows = g["hold_opp"] | g["responder_hold"] | g["hold_own"]
    opp_hold = hold_rows & (st["moment"][st["dec"][fit_rows]] != rules.OWN_TURN)
    zero_rows = g["zero_hot"] | g["other_cast"] | g["class_noncast"] | g["rest"]
    for j, n in enumerate(names):
        pos = kind == ADD_KIND[n]
        if not pos.any():
            # No fit row of its rule: the constructed pair, the AND of its two reads at their bands (both in
            # [1, READ_UPPER]: full height; either at -1: off).
            k = 8.0 / (PAIR_STEP[1] - PAIR_STEP[0])
            A[j], C[j], B[j] = k, k, -k * PAIR_STEP[0] - 2.0
            print("   %s: no fit row of its rule; the constructed pair is kept untuned" % n, flush=True)
            continue
        A[j], C[j], B[j], info_j = grid_pair(R_oof[:, col[ADD_READS[n][0]]], R_oof[:, col[ADD_READS[n][1]]],
                                             float(h[j]), f_hold, pos, hold_rows, opp_hold, zero_rows,
                                             g["zero_hot"], rules.TARGET[ADD_KIND[n]])
        print("   %-13s %s" % (n, info_j), flush=True)
    R = torch.from_numpy(R_oof[:, [col[k] for k in order]]).float()
    R_fin = torch.from_numpy(raw_reads(st, fit_rows, {k: reads[k] for k in used})[:, [col[k] for k in order]]).float()
    with torch.no_grad():
        f_oof = pair_out(R, A, C, B, h).numpy()
        f_fin = pair_out(R_fin, A, C, B, h).numpy()
    print("on the fit rows, out-of-fold reads:")
    sc = {"out_of_fold": print_add_fit(f_hold + f_oof, g, kind)}
    print("on the fit rows, the reads fitted on them (the installed units):")
    sc["in_fold"] = print_add_fit(f_hold + f_fin, g, kind)
    units = {}
    for j, n in enumerate(names):
        (w1, c1), (w2, c2) = reads[ADD_READS[n][0]], reads[ADD_READS[n][1]]
        Wp = A[j] * w1 + C[j] * w2
        bp = A[j] * c1 + C[j] * c2 + B[j]
        units[n] = {"units": list(ADD_UNITS[n]), "tuned": bool((kind == ADD_KIND[n]).any()),
                    "W": torch.stack([Wp, Wp]), "b": torch.stack([bp, bp - 4.0]),
                    "v": torch.stack([h[j] / 4.0, -h[j] / 4.0]), "A": float(A[j]), "C": float(C[j]), "B": float(B[j]),
                    "h": float(h[j]), "reads": ADD_READS[n]}
        print("   %-13s units %s: A %.2f C %.2f B %.2f h %.2f" % (n, ADD_UNITS[n], A[j], C[j], B[j], h[j]), flush=True)
    torch.save({"pairs": units, "scores": sc, "reads": reads, "read_info": info,
                "grid": {"mix": PAIR_MIX, "slopes": PAIR_SLOPES, "hold_fail": PAIR_HOLD_FAIL,
                         "opp_hold_fail": PAIR_OPP_HOLD_FAIL, "zero_fail": PAIR_ZERO_FAIL, "hot_fail": PAIR_HOT_FAIL},
                "base": BASE}, ADD_FIT)


def grid_pair(r1, r2, h, f_hold, pos, hold_rows, opp_hold, zero_rows, zero_hot, net_target):
    """(A, C, B, info) of one pair, by a grid over the mix ``a`` of its reads, the threshold ``θ`` and the slope
    ``k``: pre-activations ``k (a r1 + (1 - a) r2 - θ)`` and that minus 4. Kept: the most rule rows meeting their
    aim (net >= +2 for the release, >= -1 for an exemption) among the grid points where at most
    ``PAIR_HOLD_FAIL`` of the hold rows and ``PAIR_OPP_HOLD_FAIL`` of those on the opponent's turn (`opp_hold`) are
    lifted above -2 and at most ``PAIR_ZERO_FAIL`` of the other rows, and ``PAIR_HOT_FAIL`` of those at a moment
    or condition of a rule (`zero_hot`), move by more than 0.25 (this pair's part alone)."""
    aim = 2.0 if net_target > 0 else -1.0
    best = None
    live_z = zero_rows & (np.maximum(r1, r2) > -3)
    nz = zero_rows.sum()
    hot_in_live = zero_hot[live_z]
    n_hot = zero_hot.sum()
    for a in PAIR_MIX:
        q = a * r1 + (1 - a) * r2
        qp, qh, qo, qz = q[pos], q[hold_rows], q[opp_hold], q[live_z]
        for k in PAIR_SLOPES:
            for th in np.quantile(qp, np.linspace(0.0, 0.6, 61)):
                def out(x):
                    z = k * (x - th)
                    return h / 4.0 * (gelu_np(z) - gelu_np(z - 4.0))
                met = float(np.mean(f_hold[pos] + out(qp) >= aim))
                hold_fail = float(np.mean(f_hold[hold_rows] + out(qh) > -2))
                opp_fail = float(np.mean(f_hold[opp_hold] + out(qo) > -2))
                moved = np.abs(out(qz)) > 0.25
                zero_fail = float(moved.sum()) / nz
                hot_fail = float((moved & hot_in_live).sum()) / max(n_hot, 1)
                if hold_fail <= PAIR_HOLD_FAIL and opp_fail <= PAIR_OPP_HOLD_FAIL and zero_fail <= PAIR_ZERO_FAIL \
                        and hot_fail <= PAIR_HOT_FAIL:
                    if best is None or met > best[0] + 1e-9:
                        best = (met, a, k, th, hold_fail, opp_fail, zero_fail, hot_fail)
    if best is None:
        raise SystemExit("no grid point meets the side limits")
    met, a, k, th, hf, of, zf, tf = best
    info = "mix %.2f slope %.0f threshold %+.2f: rule rows meeting the aim %.1f%% (out of fold), hold rows lifted " \
           "%.2f%% (on the opponent's turn %.2f%%), other rows moved %.3f%% (at a rule's moment %.3f%%)" % (
               a, k, th, 100 * met, 100 * hf, 100 * of, 100 * zf, 100 * tf)
    return k * a, k * (1 - a), -k * th, info


def gelu_np(x):
    return Fn.gelu(torch.from_numpy(np.asarray(x, np.float32))).numpy()


def print_add_fit(net, g, kind):
    """The net change (hold plus add-back) on the add-back fit's rows against the aims; returns the shares:
    ``release`` (net >= +2), each exemption (net >= -1), ``hold`` (opponent's-turn and responder hold rows net
    <= -2), ``zero`` (other rows |net| <= 0.25)."""
    parts = []
    x = g["release"]
    sc = {"release": share(net[x] >= 2)}
    parts.append("release %d: net >= +2 %s" % (x.sum(), pct(sc["release"])))
    for n, k in rules.EXEMPTION_KINDS.items():
        x = kind == k
        sc[n] = share(net[x] >= -1)
        parts.append("%s %d: net >= -1 %s" % (n, x.sum(), pct(sc[n])))
    x = g["hold_opp"] | g["responder_hold"]
    sc["hold"] = share(net[x] <= -2)
    parts.append("opp/responder hold %d: <= -2 %s" % (x.sum(), pct(sc["hold"])))
    x = g["hold_opp"] | (g["responder_hold"] & ~g["own"])
    sc["hold_opp_turn"] = share(net[x] <= -2)
    parts.append("of them on the opponent's turn %d: %s" % (x.sum(), pct(sc["hold_opp_turn"])))
    x = g["zero_hot"] | g["other_cast"] | g["class_noncast"] | g["rest"]
    sc["zero"] = share(np.abs(net[x]) <= 0.25)
    parts.append("zero rows %d: |net| <= 0.25 %s" % (x.sum(), pct(sc["zero"], 3)))
    print("   " + "; ".join(parts), flush=True)
    return sc


def edit_units():
    """[(units, W, b, v)] of every rule: the hold, then the add-back pairs."""
    h = torch.load(HOLD_FIT, weights_only=False)
    out = [(tuple(HOLD_UNITS), h["W"], h["b"], h["v"])]
    a = torch.load(ADD_FIT, weights_only=False)["pairs"]
    for n in ADD_UNITS:
        out.append((tuple(a[n]["units"]), a[n]["W"], a[n]["b"], a[n]["v"]))
    return out


def unit_notes():
    notes = {str(u): "hold: %+.0f on a class card's cast row" % HOLD for u in HOLD_UNITS}
    what = {"release": "release: +%.0f on a class card's cast row at the opponent's end step with an empty stack "
                       "(net %+.0f)" % (ADD_HEIGHT["release"], rules.TARGET[rules.RELEASE])}
    for n in rules.EXEMPTION_KINDS:
        what[n] = "%s exemption: +%.0f on %s cast rows while its condition holds (net 0)" % (
            n, ADD_HEIGHT[n], "/".join(rules.card_names(rules.EXEMPTIONS[n]["cards"])))
    for n, us in ADD_UNITS.items():
        for u in us:
            notes[str(u)] = what[n]
    return notes


def build_full(base_path):
    net, sd = load_model(base_path)
    for units, W, b, v in edit_units():
        install(net, units, W, b, v)
    return net, sd


def stage_full():
    used = list(HOLD_UNITS) + [u for us in ADD_UNITS.values() for u in us]
    check = json.load(open(UNITS_CHECK))
    if len(used) > BUDGET or len(set(used)) != len(used) or not set(used) <= set(check["off"]):
        raise SystemExit("the units %s are over the budget, repeated or not all off" % used)
    comb, ev, gm = combined_states()
    if REFIT or not os.path.exists(ADD_FIT):
        addfit(comb)
    del comb
    report = {}
    for name, base_path in (("full", BASE), ("full_noshift", NOSHIFT)):
        net, sd = build_full(base_path)
        out_name = "hold2-full" if name == "full" else "hold2-full-noshift"
        note = {"base": base_path, "units": unit_notes(), "fit": [HOLD_FIT, ADD_FIT]}
        print("saved", lab.save_edit(net, sd, out_name, note), flush=True)
        r = {"reload_max_diff": check_reload(os.path.join(OUT, out_name + ".pt"), net, ev)}
        r["value_identical"] = check_value(net, base_path, ev)
        if name == "full":
            r["evalset"] = measure_evalset(net, ev, "full")
            r["games"] = measure_games(os.path.join(OUT, out_name + ".pt"), gm, "full")
            r["holdonly_games"] = holdonly_games(gm)
        else:
            r["evalset"] = measure_evalset(net, ev, "full", base=base_path)
        report[name] = r
        write_part(name, r)
    write_markdown()


def addfit(comb):
    t0 = time.time()
    hold = torch.load(HOLD_FIT, weights_only=False)
    print("combined: %d decisions, %d rows" % (len(comb["menu"]), len(comb["dec"])), flush=True)
    fit_dec = comb["fit_use"].astype(bool)[comb["dec"]]
    g = row_groups(comb)
    rng = np.random.RandomState(5)
    keep = fit_dec & (~g["rest"] | (rng.rand(len(fit_dec)) < REST_SAMPLE))
    rows = np.nonzero(keep)[0]
    f_hold = raw_out(comb, rows, hold["W"], hold["b"], hold["v"])
    print("add-back fit rows %d  %.0fs" % (len(rows), time.time() - t0), flush=True)
    fit_add(comb, f_hold, rows)


def stage_addfit():
    """The add-back fit alone (always refitted), printed on its own rows."""
    addfit(combined_states()[0])


def measure_games(net_path, gm, part):
    """`evaluate` on the held-out matches' decisions, by a real forward of the network saved at `net_path`."""
    files = gm["files"]
    test_files = [f for f in files if HI.match_split(match_of(f)) == 1]
    test = np.nonzero(gm["split"] == 1)[0]
    b = take_decisions(gm, test)
    t0 = time.time()
    ed = HI.collect_trajectories(net_path, test_files, match_of, states=False)
    if not np.array_equal(ed["card"], b["card"]):
        raise RuntimeError("the edited forward's rows are not the base's")
    delta, dvalue, edited = ed["logit"] - b["logit"], ed["value"] - b["value"], ed["logit"]
    print("real forward over %d held-out game decisions  %.0fs" % (len(test), time.time() - t0), flush=True)
    rep = evaluate(b, delta, dvalue, edited, part)
    print_report("games, held-out matches", rep)
    return rep


def holdonly_games(gm):
    """The hold alone on the held-out matches, recomputed from the collected head inputs."""
    h = torch.load(HOLD_FIT, weights_only=False)
    test = np.nonzero(gm["split"] == 1)[0]
    b = take_decisions(gm, test)
    rows = np.nonzero(np.isin(gm["dec"], test))[0]
    delta = raw_out(gm, rows, h["W"], h["b"], h["v"]) - raw_out(
        gm, rows, *(t[list(HOLD_UNITS)] for t in base_units()))
    rep = evaluate(b, delta, np.zeros(len(test)), b["logit"] + delta, "hold")
    print_report("games, held-out matches, the hold alone (recomputed)", rep)
    return rep


def base_units():
    net, _ = load_model(BASE)
    p = net.pointer
    return p.fc1.weight.detach(), p.fc1.bias.detach(), p.fc2.weight[0].detach()


def check_value(net, base_path, st, n=1024):
    """The value output of `net` against its base network's on the same batches: bit for bit."""
    base, _ = load_model(base_path)
    es = evalset.load()
    idx = np.nonzero(st["split"] == 1)[0][:n]
    same = True
    worst = 0.0
    for it in HI.evalset_batches(es, idx):
        with torch.no_grad():
            a, c = net(*it.inputs, aux=False), base(*it.inputs, aux=False)
        same &= bool(torch.equal(a["value"], c["value"]))
        worst = max(worst, float((a["value"] - c["value"]).abs().max()))
    print("value output against %s on %d decisions: identical %s (max |diff| %.3g)" % (base_path, len(idx), same, worst),
          flush=True)
    return same


# ── measurement ──────────────────────────────────────────────────────────────────────────────

def take_decisions(st, decs):
    """The rows and per-decision fields of the decisions `decs` of a collection, as a collection of its own."""
    decs = np.asarray(decs)
    menu = st["menu"][decs]
    rows = np.concatenate([np.arange(st["row_off"][d], st["row_off"][d + 1]) for d in decs]) if len(decs) else \
        np.zeros(0, np.int64)
    n_rows = len(st["dec"])
    out = {}
    for k, v in st.items():
        if not isinstance(v, np.ndarray) or k == "row_off":
            continue
        if len(v) == n_rows and k != "menu":
            out[k] = v[rows]
        elif len(v) == len(st["menu"]):
            out[k] = v[decs]
    out["dec"] = np.repeat(np.arange(len(decs)), menu)
    out["row_off"] = np.concatenate([[0], np.cumsum(menu)]).astype(np.int64)
    return out


def realised(net, base, items):
    """(delta per row, value change per decision): `net`'s real forward over `items` against the collection
    `base` of the same decisions in the same order."""
    ed = HI.collect(net, items, log_every=0, states=False)
    if len(ed["logit"]) != len(base["logit"]) or not np.array_equal(ed["card"], base["card"]):
        raise RuntimeError("the edited forward's rows are not the base's")
    return ed["logit"] - base["logit"], ed["value"] - base["value"], ed["logit"]


def share(x):
    return float(np.mean(x)) if len(x) else None


def pass_logit(category, logit, dec, n_dec):
    """[D] each decision's pass row's logit (NaN when it has none)."""
    out = np.full(n_dec, np.nan)
    m = category == rules.CAT_PASS
    out[dec[m]] = logit[m]
    return out


def evaluate(b, delta, dvalue, edited, part):
    """The measurements of one edit on one set of decisions (`b` its base collection, `delta` / `edited` per
    row, `dvalue` per decision). `part` "hold" (target: the hold on every class cast row) or "full" (the
    rules' net target)."""
    n_dec = len(b["menu"])
    g = row_groups(b)
    kind = b["kind"]
    target = np.where(g["hold"], HOLD, 0.0) if part == "hold" else b["target"].astype(np.float64)
    out = {"decisions": int(n_dec), "rows": int(len(delta)), "value_max_abs_change": float(np.abs(dvalue).max())}
    h = g["hold"] if part == "hold" else kind == rules.HOLD
    out["hold"] = {"rows": int(h.sum()), "within_1_of_target": share(np.abs(delta[h] - HOLD) <= 1),
                   "mean": share(delta[h]), "p05": float(np.percentile(delta[h], 5)) if h.any() else None,
                   "p95": float(np.percentile(delta[h], 95)) if h.any() else None}
    zero = ~g["hold"]
    zb = {"rows": int(zero.sum()), "within_0.25": share(np.abs(delta[zero]) <= 0.25),
          "largest_increase": float(delta[zero].max()), "largest_decrease": float(delta[zero].min()),
          "p99_abs": float(np.percentile(np.abs(delta[zero]), 99)), "by_group": {}}
    for k in ("class_noncast", "class_cast_other", "other_cast", "rest"):
        m = g[k]
        if m.any():
            zb["by_group"][k] = {"rows": int(m.sum()), "within_0.25": share(np.abs(delta[m]) <= 0.25),
                                 "largest_increase": float(delta[m].max()), "largest_decrease": float(delta[m].min()),
                                 "mean_abs": float(np.abs(delta[m]).mean())}
    cn = g["class_noncast"]
    zb["class_noncast_by_category"] = {}
    for cat in np.unique(b["category"][cn]):
        m = cn & (b["category"] == cat)
        zb["class_noncast_by_category"][lab.ENUMS["action_category"][cat]] = {
            "rows": int(m.sum()), "within_0.25": share(np.abs(delta[m]) <= 0.25), "max_abs": float(np.abs(delta[m]).max())}
    out["zero"] = zb
    base_logit = b["logit"]
    kl_be = HI.kl_per_decision(base_logit, edited, b["dec"], n_dec)
    kl_ie = HI.kl_per_decision(base_logit + target, edited, b["dec"], n_dec)
    has_rule = np.bincount(b["dec"], weights=g["hold"].astype(float), minlength=n_dec) > 0
    gen = b["in_general"].astype(bool) if "in_general" in b else np.ones(n_dec, bool)
    out["kl"] = {"general_decisions": int(gen.sum()),
                 "general_without_rule_rows": {"n": int((gen & ~has_rule).sum()),
                                               "mean_kl_base_edit": share(kl_be[gen & ~has_rule]),
                                               "max_kl_base_edit": float(kl_be[gen & ~has_rule].max())
                                               if (gen & ~has_rule).any() else None},
                 "general_all": {"mean_kl_base_edit": share(kl_be[gen]), "mean_kl_intended_edit": share(kl_ie[gen])},
                 "all_decisions": {"mean_kl_base_edit": float(kl_be.mean()), "mean_kl_intended_edit": float(kl_ie.mean()),
                                   "without_rule_rows_mean_kl": share(kl_be[~has_rule])}}
    if part == "full":
        out.update(evaluate_rules(b, delta, g))
    out["argmax"] = argmax_table(b, base_logit, edited, g)
    return out


def evaluate_rules(b, delta, g):
    """Release, its leak, and each exemption on its rows and on its cards' hold rows."""
    kind, moment = b["kind"], b["moment"][b["dec"]]
    out = {}
    rel = kind == rules.RELEASE
    out["release"] = {"rows": int(rel.sum()), "net_ge_2": share(delta[rel] >= 2), "mean": share(delta[rel]),
                      "within_1_of_target": share(np.abs(delta[rel] - rules.TARGET[rules.RELEASE]) <= 1)}
    opp = moment != rules.OWN_TURN
    leak = (kind == rules.HOLD) & opp
    out["release_leak"] = {"rows": int(leak.sum()), "still_le_-2": share(delta[leak] <= -2), "mean": share(delta[leak]),
                           "by_moment": {rules.MOMENTS[m]: {"rows": int((leak & (moment == m)).sum()),
                                                            "still_le_-2": share(delta[leak & (moment == m)] <= -2)}
                                         for m in range(len(rules.MOMENTS)) if (leak & (moment == m)).any()}}
    c = rules.card_index(b["card"])
    out["exemptions"] = {}
    for name, k in rules.EXEMPTION_KINDS.items():
        ex = kind == k
        cards = rules.EXEMPT_CARDS[name][c]
        held = (kind == rules.HOLD) & cards
        e = {"rows": int(ex.sum()), "caught_net_ge_-1": share(delta[ex] >= -1), "mean": share(delta[ex]),
             "card_hold_rows": int(held.sum()), "card_hold_still_le_-2": share(delta[held] <= -2),
             "card_hold_mean": share(delta[held]), "per_card": {}}
        for cid in np.unique(b["card"][ex | held]):
            m1, m2 = ex & (b["card"] == cid), held & (b["card"] == cid)
            e["per_card"][VOCAB[int(cid)]] = {"rows": int(m1.sum()), "caught": share(delta[m1] >= -1),
                                             "hold_rows": int(m2.sum()), "hold_still_le_-2": share(delta[m2] <= -2)}
        out["exemptions"][name] = e
    return out


def argmax_table(b, base_logit, edited, g):
    """Per (moment, rule kind) of the class cast rows: the share whose logit is above the decision's pass row's,
    before and after."""
    n_dec = len(b["menu"])
    p0 = pass_logit(b["category"], base_logit, b["dec"], n_dec)[b["dec"]]
    p1 = pass_logit(b["category"], edited, b["dec"], n_dec)[b["dec"]]
    h = g["hold"] & ~np.isnan(p0)
    moment = b["moment"][b["dec"]]
    out = {}
    for m in range(len(rules.MOMENTS)):
        for k in range(1, len(rules.KINDS)):
            mm = h & (moment == m) & (b["kind"] == k)
            if mm.any():
                out["%s/%s" % (rules.MOMENTS[m], rules.KINDS[k])] = {
                    "rows": int(mm.sum()), "cast_over_pass_before": share(base_logit[mm] > p0[mm]),
                    "cast_over_pass_after": share(edited[mm] > p1[mm])}
    return out


def measure_evalset(net, st, part, base=None):
    """`evaluate` on the evaluation set's held-out decisions (every subset), by a real forward of `net`, against
    the collected logits (``BASE``'s) or, with `base` (a network path), against that network's real forward."""
    es = evalset.load()
    test = np.nonzero(st["split"] == 1)[0]
    b = take_decisions(st, test)
    t0 = time.time()
    if base is not None:
        bn, _ = load_model(base)
        bo = HI.collect(bn, HI.evalset_batches(es, test), log_every=0, states=False)
        b["logit"], b["value"] = bo["logit"], bo["value"]
        print("base %s forward  %.0fs" % (base, time.time() - t0), flush=True)
    delta, dvalue, edited = realised(net, b, HI.evalset_batches(es, test))
    print("real forward over %d held-out decisions  %.0fs" % (len(test), time.time() - t0), flush=True)
    rep = evaluate(b, delta, dvalue, edited, part)
    print_report("evaluation set, held out", rep)
    return rep


def check_reload(path, net, st, n=512):
    """The saved checkpoint reloads to a network with outputs identical to `net`'s, on `n` decisions."""
    net2, _ = load_model(path)
    es = evalset.load()
    idx = np.nonzero(st["split"] == 1)[0][:n]
    worst = 0.0
    for it in HI.evalset_batches(es, idx):
        with torch.no_grad():
            a, c = net(*it.inputs, aux=False), net2(*it.inputs, aux=False)
        m = it.inputs[E.INPUTS.index("act_mask")]
        worst = max(worst, float((a["logits"] - c["logits"])[m].abs().max()), float((a["value"] - c["value"]).abs().max()))
    print("reload %s: max |output difference| %.3g on %d decisions" % (path, worst, len(idx)), flush=True)
    return worst


def print_report(title, r):
    print("== %s: %d decisions, %d rows; value max |change| %.3g" % (title, r["decisions"], r["rows"],
                                                                     r["value_max_abs_change"]))
    h = r["hold"]
    print("   hold rows %d: within 1 of %+.0f %s, mean %s" % (h["rows"], HOLD, pct(h["within_1_of_target"]),
                                                              num(h["mean"])))
    z = r["zero"]
    print("   target-0 rows %d: |change| <= 0.25 %s, largest increase %+.3f, largest decrease %+.3f, p99 |change| %.3f" % (
        z["rows"], pct(z["within_0.25"], 3), z["largest_increase"], z["largest_decrease"], z["p99_abs"]))
    for k, v in z["by_group"].items():
        print("      %-17s %7d rows: within 0.25 %s, max +%.3f / %.3f" % (k, v["rows"], pct(v["within_0.25"], 3),
                                                                        v["largest_increase"], v["largest_decrease"]))
    k = r["kl"]
    print("   KL: general decisions without a rule row %s (n %d, max %s); general all base->edit %s, intended->edit %s" % (
        sci(k["general_without_rule_rows"]["mean_kl_base_edit"]), k["general_without_rule_rows"]["n"],
        sci(k["general_without_rule_rows"]["max_kl_base_edit"]), sci(k["general_all"]["mean_kl_base_edit"]),
        sci(k["general_all"]["mean_kl_intended_edit"])))
    if "release" in r:
        x = r["release"]
        print("   release rows %d: net >= +2 %s, mean %s" % (x["rows"], pct(x["net_ge_2"]), num(x["mean"])))
        x = r["release_leak"]
        print("   leak (opponent's-turn hold rows) %d: still <= -2 %s, mean %s" % (x["rows"], pct(x["still_le_-2"]),
                                                                                 num(x["mean"])))
        for name, e in r["exemptions"].items():
            print("   %-13s rows %5d caught %s mean %s | its cards' hold rows %6d still <= -2 %s" % (
                name, e["rows"], pct(e["caught_net_ge_-1"]), num(e["mean"]), e["card_hold_rows"],
                pct(e["card_hold_still_le_-2"])))
    print("   argmax, class cast rows over the pass row (before -> after):")
    for key, v in r["argmax"].items():
        print("      %-36s %6d  %s -> %s" % (key, v["rows"], pct(v["cast_over_pass_before"]),
                                             pct(v["cast_over_pass_after"])))
    sys.stdout.flush()


def pct(x, d=1):
    return "n/a" if x is None else "%.*f%%" % (d, 100 * x)


def num(x):
    return "n/a" if x is None else "%+.3f" % x


def sci(x):
    return "n/a" if x is None else "%.2e" % x


def write_part(name, rep):
    """The part's measurements into ``report.json`` (merged with the parts written before)."""
    full = json.load(open(REPORT_JSON)) if os.path.exists(REPORT_JSON) else {}
    full[name] = rep
    full["units_check"] = json.load(open(UNITS_CHECK))
    json.dump(full, open(REPORT_JSON, "w"), indent=1)


def write_markdown():
    """``report.md`` from ``report.json``."""
    R = json.load(open(REPORT_JSON))
    L = ["# hold2 task 5: the timing rules in pointer-head units", ""]
    u = R["units_check"]
    L += ["Base `%s`. Candidate units off (max pre-activation < %.0f over %d evaluation-set rows): %s; not off: %s. "
          "Zeroing all off units: max |logit change| %.1e, mean KL on general decisions %.1e." % (
              u["net"], OFF_BELOW, u["rows"], u["off"], u["not_off"], u["zeroing_off_units"]["max_abs_logit_change"],
              u["zeroing_off_units"]["general_kl_mean"]), "",
          "| units | rule |", "|---|---|"]
    for k, v in sorted(unit_notes().items(), key=lambda kv: int(kv[0])):
        L.append("| %s | %s |" % (k, v))
    L.append("")

    def block(title, r, part):
        L.append("## %s" % title)
        L.append("")
        L.append("%d decisions, %d rows; value max |change| %.2g." % (r["decisions"], r["rows"], r["value_max_abs_change"]))
        L.append("")
        h, z, k = r["hold"], r["zero"], r["kl"]
        L.append("- hold rows %d: within ±1 of −3 **%s**, mean %s (p5 %s, p95 %s)" % (
            h["rows"], pct(h["within_1_of_target"]), num(h["mean"]), num(h["p05"]), num(h["p95"])))
        L.append("- target-0 rows other than class cast rows %d: |change| ≤ 0.25 **%s**, largest increase %+.3f, largest "
                 "decrease %+.3f" % (z["rows"], pct(z["within_0.25"], 3), z["largest_increase"], z["largest_decrease"]))
        for g, v in z["by_group"].items():
            L.append("  - %s %d: within 0.25 %s, max +%.3f / %.3f" % (g, v["rows"], pct(v["within_0.25"], 3),
                                                                      v["largest_increase"], v["largest_decrease"]))
        bad = {c: v for c, v in z["class_noncast_by_category"].items() if v["within_0.25"] < 1}
        if bad:
            L.append("  - class non-cast rows outside 0.25 by category: " + "; ".join(
                "%s %d rows, %s within, max |change| %.2f" % (c, v["rows"], pct(v["within_0.25"]), v["max_abs"])
                for c, v in bad.items()))
        L.append("- KL(base ‖ edit) on decisions without a rule row: mean **%s** (n %d, max %s); on all of them %s; "
                 "KL(intended ‖ edit) %s" % (sci(k["general_without_rule_rows"]["mean_kl_base_edit"]),
                                             k["general_without_rule_rows"]["n"],
                                             sci(k["general_without_rule_rows"]["max_kl_base_edit"]),
                                             sci(k["general_all"]["mean_kl_base_edit"]),
                                             sci(k["general_all"]["mean_kl_intended_edit"])))
        if part == "full":
            x = r["release"]
            L.append("- release rows %d: net ≥ +2 **%s**, mean %s" % (x["rows"], pct(x["net_ge_2"]), num(x["mean"])))
            x = r["release_leak"]
            L.append("- leak: opponent's-turn hold rows %d still ≤ −2 **%s** (mean %s); by moment: %s" % (
                x["rows"], pct(x["still_le_-2"]), num(x["mean"]), "; ".join(
                    "%s %d %s" % (m, v["rows"], pct(v["still_le_-2"])) for m, v in x["by_moment"].items())))
            L.append("")
            L.append("| exemption | rows | caught (net ≥ −1) | mean | its cards' hold rows | still ≤ −2 | per card |")
            L.append("|---|---|---|---|---|---|---|")
            for n, e in r["exemptions"].items():
                L.append("| %s | %d | %s | %s | %d | %s | %s |" % (
                    n, e["rows"], pct(e["caught_net_ge_-1"]), num(e["mean"]), e["card_hold_rows"],
                    pct(e["card_hold_still_le_-2"]), "; ".join(
                        "%s: %d caught %s, hold %d still %s" % (c, v["rows"], pct(v["caught"]), v["hold_rows"],
                                                                pct(v["hold_still_le_-2"])) for c, v in e["per_card"].items())))
        L.append("")
        L.append("| moment / rule | class cast rows | cast over pass before | after |")
        L.append("|---|---|---|---|")
        for key, v in r["argmax"].items():
            L.append("| %s | %d | %s | %s |" % (key, v["rows"], pct(v["cast_over_pass_before"]),
                                                pct(v["cast_over_pass_after"])))
        L.append("")

    if "hold" in R:
        block("Part (a), `hold2-holdonly`: evaluation set, held-out split", R["hold"], "hold")
    if "games" in R:
        gm = R["games"]
        import t5_games
        L += ["## Part (b): games", "", "Matchups (seat A's deck against seat B's, `league/`), seeds 1..n per matchup; "
              "seat A `hold2-holdonly`, seat B the unedited network; both sample except every %dth seed (argmax):" %
              t5_games.ARGMAX_EVERY, ""]
        for grp, (da, db, n) in t5_games.GROUPS.items():
            L.append("- %s (%d matches): %s against %s, %d seeds" % (grp, len(da) * len(db) * n, ", ".join(da),
                                                                     ", ".join(db), n))
        L += ["",
              "%d matches (%d held out), %d episodes, %d decisions, %d rows. Engine: nonzero exits %d, FATAL %d, no "
              "match result %d. Seat A won %d matches." % (
                  gm["matches"], gm["held_out_matches"], gm["episodes"], gm["decisions"], gm["rows"],
                  len(gm["engine"]["nonzero_exit"]), len(gm["engine"]["fatal"]), len(gm["engine"]["no_match_result"]),
                  gm["seat_a_match_wins"]), "",
              "| kind | fit | held out |", "|---|---|---|"]
        L += ["| %s | %d | %d |" % (k, v["fit"], v["test"]) for k, v in gm["rows_by_kind"].items()]
        L += ["", "| exemption | card | rows fit | rows held out | its hold rows |", "|---|---|---|---|---|"]
        for n, per in gm["per_card"].items():
            L += ["| %s | %s | %d | %d | %d |" % (n, c, v["rows_fit"], v["rows_test"], v["hold_rows"])
                  for c, v in per.items()]
        L += ["", "| group | " + " | ".join(rules.KINDS[1:]) + " |", "|---|" + "---|" * (len(rules.KINDS) - 1)]
        L += ["| %s | %s |" % (g, " | ".join(str(v[k]) for k in rules.KINDS[1:])) for g, v in gm["by_group"].items()]
        L.append("")
    if os.path.exists(ADD_FIT):
        a = torch.load(ADD_FIT, weights_only=False)
        L += ["## Part (c): the add-back pairs", "",
              "| rule | units | reads | A | C | B | height | tuned |", "|---|---|---|---|---|---|---|---|"]
        for n, p in a["pairs"].items():
            L.append("| %s | %s | %s | %.2f | %.2f | %.2f | %+.0f | %s |" % (
                n, p["units"], " + ".join(p["reads"]), p["A"], p["C"], p["B"], p["h"],
                "yes" if p["tuned"] else "no: no row of the rule in the data, the constructed AND kept"))
        L.append("")
        for k, title in (("out_of_fold", "out-of-fold reads (the estimate for unseen matches)"),
                         ("in_fold", "the installed reads")):
            sc = a["scores"][k]
            L.append("On the fit rows, %s: release net ≥ +2 %s; %s; opponent's-turn and responder hold rows ≤ −2 %s; "
                     "other rows |net| ≤ 0.25 %s." % (title, pct(sc["release"]), "; ".join(
                         "%s net ≥ −1 %s" % (n, pct(sc[n])) for n in rules.EXEMPTION_KINDS), pct(sc["hold"]),
                         pct(sc["zero"], 3)))
        L.append("")
    if "full" in R:
        f = R["full"]
        L += ["Reload: max |output difference| %.2g; value output bit for bit the base's: %s." % (
            f["reload_max_diff"], f["value_identical"]), ""]
        block("Part (c), `hold2-full`: evaluation set, held-out split", f["evalset"], "full")
        block("Part (c), `hold2-full`: games, held-out matches", f["games"], "full")
        block("The hold alone on the held-out matches (recomputed from the head inputs)", f["holdonly_games"], "hold")
    if "full_noshift" in R:
        f = R["full_noshift"]
        L += ["Reload: max |output difference| %.2g; value output bit for bit `attn.pt`'s: %s." % (
            f["reload_max_diff"], f["value_identical"]), ""]
        block("`hold2-full-noshift` against `attn.pt`: evaluation set, held-out split", f["evalset"], "full")
    with open(REPORT_MD, "w") as fp:
        fp.write("\n".join(L) + "\n")
    print("wrote", REPORT_MD, flush=True)


# ── reads and units ──────────────────────────────────────────────────────────────────────────

class Design:
    """The head's input of a set of rows, materialised once: ``X`` [R, 1152] raw and ``Z`` standardised with the
    fit rows' mean and deviation (deviations below ``SD_FLOOR`` of the median are raised to it)."""
    SD_FLOOR = 0.05

    def __init__(self, st, rows, fit_mask):
        self.rows = np.asarray(rows)
        self.X = HI.head_x(st, self.rows)
        f = torch.from_numpy(np.asarray(fit_mask, bool))
        self.mu = self.X[f].mean(0)
        sd = self.X[f].std(0)
        self.sd = torch.clamp(sd, min=float(sd.median()) * self.SD_FLOOR)
        self.Z = (self.X - self.mu) / self.sd

    def to_raw(self, Wz, bz):
        """Units on ``Z`` as units on ``X``."""
        W = Wz / self.sd
        return W, bz - W @ self.mu


def fit_read(Z, y, weight, lam=1e-4, iters=300, upper=None):
    """A linear read ``Z·v + c`` by the squared hinge ``max(0, 1 - y s)^2`` (row weights `weight`, summing to 1)
    with an L2 penalty; with `upper`, also ``max(0, s - upper)^2`` on the positives (a band: positives between
    1 and `upper`, negatives below -1); (v, c) on the standardised input."""
    yt = torch.as_tensor(y, dtype=torch.float32)
    wt = torch.as_tensor(weight, dtype=torch.float32)
    v = torch.zeros(Z.shape[1], requires_grad=True)
    c = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([v, c], lr=1.0, max_iter=iters, tolerance_grad=1e-9, tolerance_change=1e-12,
                            history_size=30, line_search_fn="strong_wolfe")

    def objective():
        opt.zero_grad()
        s = Z @ v + c
        err = torch.clamp(1 - yt * s, min=0) ** 2
        if upper is not None:
            err = err + (yt > 0) * torch.clamp(s - upper, min=0) ** 2
        loss = (wt * err).sum() + lam * (v * v).sum()
        loss.backward()
        return loss

    opt.step(objective)
    return v.detach(), c.detach()


def balanced(groups, shares):
    """Row weights summing to 1: group `g` (a mask) gets ``shares[g]`` of the total, spread evenly."""
    w = np.zeros(len(next(iter(groups.values()))), np.float64)
    tot = sum(shares[g] for g in groups if groups[g].any())
    for g, m in groups.items():
        if m.any():
            w[m] += shares[g] / tot / m.sum()
    return w


def step_pair(read_v, read_c, height, lo, hi):
    """Two units whose summed output is a smoothed step of the read ``r = Z·read_v + read_c``: about 0 for
    ``r <= lo`` and `height` for ``r >= hi``: ``h/Δ · (gelu(z) - gelu(z - Δ))``, ``z = k (r - lo) - 2``,
    ``Δ = k (hi - lo) - 4``, ``k`` with ``Δ = 4``."""
    k = 8.0 / (hi - lo)
    delta = 4.0
    W = torch.stack([k * read_v, k * read_v])
    b = torch.stack([k * (read_c - lo) - 2.0, k * (read_c - lo) - 2.0 - delta]).reshape(2)
    v = torch.tensor([height / delta, -height / delta])
    return W, b, v


def fine_tune(Z, target, weight, tol, W0, b0, v0, steps=1500, lr=3e-3, lam=1e-4, tail=10.0, base=None,
              log_every=250, name=""):
    """Units ``v · gelu(W z + b)`` (on standardised inputs) from (W0, b0, v0), fitted so the rows' summed output
    (plus `base`, a fixed part) meets `target`: weighted squared error plus `tail` times the squared excess of
    the error over `tol` (per row), and `lam` |W - W0|^2."""
    t = torch.as_tensor(target, dtype=torch.float32)
    w = torch.as_tensor(weight, dtype=torch.float32)
    tl = torch.as_tensor(tol, dtype=torch.float32)
    bs = torch.zeros_like(t) if base is None else torch.as_tensor(base, dtype=torch.float32)
    W = torch.nn.Parameter(W0.clone())
    b = torch.nn.Parameter(b0.clone())
    v = torch.nn.Parameter(v0.clone())
    opt = torch.optim.Adam([W, b, v], lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for it in range(steps):
        opt.zero_grad()
        f = (Fn.gelu(Z @ W.t() + b) * v).sum(1) + bs
        err = f - t
        loss = (w * (err ** 2 + tail * torch.clamp(err.abs() - tl, min=0) ** 2)).sum() + lam * ((W - W0) ** 2).sum()
        loss.backward()
        opt.step()
        sched.step()
        if log_every and (it % log_every == 0 or it == steps - 1):
            print("  %s step %4d loss %.5f" % (name, it, loss.item()), flush=True)
    return W.detach(), b.detach(), v.detach()


def units_out(Z, W, b, v, chunk=200000):
    out = []
    for i in range(0, Z.shape[0], chunk):
        out.append((Fn.gelu(Z[i:i + chunk] @ W.t() + b) * v).sum(1))
    return torch.cat(out).numpy()


if __name__ == "__main__":
    main()
