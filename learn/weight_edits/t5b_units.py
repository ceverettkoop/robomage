"""hold2, task 5b: the enters_uncast exemption's pair of pointer-head units (60, 94) tuned on the sculpted games of
``t5b_sculpt.py`` and measured; every other unit of ``hold2-full`` is kept.

    learn/.venv/bin/python learn/weight_edits/t5b_units.py collect    # the sculpted games' head inputs on BASE
    learn/.venv/bin/python learn/weight_edits/t5b_units.py reads      # how the pair's two reads separate the rows
    learn/.venv/bin/python learn/weight_edits/t5b_units.py tune       # the grid: the pair's mix, slope, threshold
    learn/.venv/bin/python learn/weight_edits/t5b_units.py full       # install, export, measure -> report
    learn/.venv/bin/python learn/weight_edits/t5b_units.py ambush     # whether the ambush pair can be retuned

**Data.** The sculpted games' episodes (``t5b_sculpt.GAMES``), a setup each (its name is the match key:
``head_inputs.match_split`` holds out a fifth, ``t5_units.match_fold`` gives the fit setups' folds). ``collect``
takes the head's inputs on ``BASE`` (``head_inputs.collect_trajectories``) and names, per decision, the opponent's
stack object (``t5b_sculpt.label_files``: the exemption's listed object when there is one, else the topmost of the
opponent's, else ``empty``), the template and the mode.

**The pair.** Its units keep their form (``t5_units.fit_add``): pre-activations ``A r1 + C r2 + B`` and that minus
4, outputs ``±h/4`` (``h`` +3), on two reads: ``r1`` task 5's ``cards_enters_uncast`` (Containment Priest's cast
row at a priority decision) and ``r2`` the condition read (the opponent controls a listed object). Task 5's
condition read does not separate the sculpted rows (``reads`` prints both reads' percentiles by stack object), so
``refit`` fits it again (``stage_refit``): a band read on task 5's add-back fit rows and the sculpted fit rows, the
Priest cast rows weighted up (``COND_SHARES``), cross-fitted over the folds of both. ``tune`` chooses
``A = k a``, ``C = k (1 - a)``, ``B = -k θ`` on the grid of ``t5_units.grid_pair`` (mix ``a``, slope ``k``,
threshold ``θ`` from quantiles of the sculpted positives); ``r2`` takes its out-of-fold values, ``r1`` task 5's
out-of-fold values on its fit rows and its fitted read on the sculpted rows (none of which it was fitted on).
Kept: the point catching (net >= -1) the largest mean share per stack object of the sculpted fit setups'
enters_uncast rows, among the points that keep task 5's side limits (``t5_units.PAIR_*_FAIL``, this pair alone)
over task 5's add-back fit rows and the sculpted fit rows together, move no more of the other rows (all, and at a
rule's moment) than task 5's pair moves there, and lift at most ``PRIEST_HOLD_FAIL`` of Containment Priest's hold
rows (the sculpted fit rows and task 5's) above -2, and no more of them than task 5's pair, with every other
installed unit counted. Installed on ``r1`` and
the condition read fitted on every fit row.

**full.** The pair written into ``hold2-full`` and ``hold2-full-noshift`` (on ``attn.pt``); the networks before are
copied to ``T5B/before/`` first. Checks: every parameter but the pair's bit for bit the earlier network's; reload;
the value output the base's. Measured by real forwards against ``BASE`` (``attn.pt`` for the noshift network):
the sculpted held-out setups (``t5_units.evaluate`` and, per stack object, enters_uncast caught and Containment
Priest's hold rows), task 5's held-out matches and the evaluation set's test split (``t5_units.measure_games`` /
``measure_evalset``, compared with task 5's ``report.json``). The pair's own change on every row (new pair minus
task 5's pair) is recomputed from the head inputs. ``T5B/report.json`` and ``report.md``.

**ambush.** Whether the ambush pair (``t5_units.ADD_UNITS["ambush"]``) can be retuned on the same grid with the
sculpted games' ambush rows added (recomputed head contributions, task 5's reads: out of fold on its fit rows, out
of sample on the sculpted ones): the grid point catching the most fit rows (task 5's and the sculpted) among those
that leave, on both, the non-flash class cards' declare-attackers hold rows still <= -2, the flash creatures' hold
rows still <= -2 (to 0.2 points) and the other rows moved no worse than the installed pair; then that point and the
installed pair on the held-out rows (task 5's matches, the sculpted setups). Adopted only if it catches at least as
many held-out rows and no measure there is worse; the result is added to the report."""
import argparse
import collections
import glob
import json
import os
import shutil
import sys
import time
import zlib

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lab import *                                     # noqa: F401,F403
import torch.nn.functional as Fn

import head_inputs as HI
import lab
import rules
import t5_units as T5
import t5b_sculpt as SC

BASE, NOSHIFT = T5.BASE, T5.NOSHIFT
OUT_T5B = os.path.join(OUT, "t5b")
BEFORE = os.path.join(OUT_T5B, "before")
STATES = os.path.join(OUT_T5B, "states_sculpt.pt")
PAIR_FIT = os.path.join(OUT_T5B, "units_uncast.pt")
READ_FIT = os.path.join(OUT_T5B, "read_uncast.pt")
REPORT_JSON = os.path.join(OUT_T5B, "report.json")
REPORT_MD = os.path.join(OUT_T5B, "report.md")
NAME = "enters_uncast"
UNITS = T5.ADD_UNITS[NAME]
READS = T5.ADD_READS[NAME]
H = T5.ADD_HEIGHT[NAME]
KIND = rules.EX_ENTERS_UNCAST
PRIEST_ID = lab.CARD_ID[SC.PRIEST]
PRIEST_HOLD_FAIL = 0.10
GRID_MIX = (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8)
GRID_SLOPES = (2.0, 4.0, 8.0, 16.0)
GRID_QUANTILES = np.linspace(0.0, 0.9, 91)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("collect", "reads", "refit", "tune", "full", "ambush"))
    ap.add_argument("--threads", type=int, default=24)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    os.makedirs(OUT_T5B, exist_ok=True)
    t0 = time.time()
    {"collect": stage_collect, "reads": stage_reads, "refit": stage_refit, "tune": stage_tune,
     "full": stage_full, "ambush": stage_ambush}[args.stage]()
    print("T5B %s DONE %.0fs" % (args.stage.upper(), time.time() - t0), flush=True)


# ── the sculpted games' states ───────────────────────────────────────────────────────────────

def sculpt_files():
    return sorted(glob.glob(os.path.join(SC.GAMES, "*", "*.rmtraj")))


def setup_of(path):
    return os.path.basename(os.path.dirname(path))


def stage_collect():
    files = sculpt_files()
    print("collecting the head inputs of %d sculpted episodes on %s" % (len(files), BASE), flush=True)
    raw = STATES + ".raw"
    if os.path.exists(raw) and torch.load(raw, weights_only=False)["key"] == T5.games_key(files):
        st = torch.load(raw, weights_only=False)
    else:
        st = HI.collect_trajectories(BASE, files, setup_of)
        st["key"] = T5.games_key(files)
        torch.save(st, raw)
    decs, _ = SC.label_files(files)
    # Both walk each file's eligible steps in order, so equal file sequences align them decision for decision.
    # (The collection's ``step`` holds the turn token's step and the episode step both, under one key.)
    got = np.array([d[0] for d in decs], np.int64)
    if not np.array_equal(got, st["file"].astype(np.int64)):
        raise RuntimeError("the labelled decisions are not the collected ones: %d / %d" % (len(got), len(st["file"])))
    st["object"] = np.array([d[3] or (d[2][0] if d[2] else "empty") for d in decs])
    st["listed"] = np.array([d[3] is not None for d in decs])
    names = [setup_of(f) for f in files]
    st["template"] = np.array([n.split("__")[0] for n in names])[st["file"]]
    st["mode"] = np.array([n.split("__")[1] for n in names])[st["file"]]
    st["fold"] = np.array([T5.match_fold(m) for m in st["matches"]], np.int8)[st["match"]]
    st["files"] = files
    st["key"] = T5.games_key(files)
    torch.save(st, STATES)
    print("rows %d, decisions %d, setups %d; wrote %s" % (len(st["dec"]), len(st["menu"]), len(st["matches"]), STATES),
          flush=True)


def sculpt_states():
    st = torch.load(STATES, weights_only=False)
    if st["key"] != T5.games_key(sculpt_files()):
        raise SystemExit("%s is stale: run the collect stage" % STATES)
    return st


def priest_cast(st, rows=None):
    """Rows of `rows` that are Containment Priest's cast rows at a priority decision (any rule kind)."""
    rows = np.arange(len(st["dec"])) if rows is None else np.asarray(rows)
    return (st["kind"][rows] != rules.NONE) & (st["card"][rows] == PRIEST_ID)


# ── the pair's reads and the installed units ─────────────────────────────────────────────────

def t5_reads():
    """The two reads task 5 fitted (raw (w, c) each) and its cached out-of-fold values of them on its fit rows."""
    r = torch.load(T5.ADD_READS_FIT, weights_only=False)
    used = list(dict.fromkeys(rr for n in T5.ADD_UNITS for rr in T5.ADD_READS[n]))
    cols = [used.index(k) for k in READS]
    return {k: r["reads"][k] for k in READS}, r["oof"][:, cols], r["key"]


def installed_units():
    """(W, b, v) of every unit task 5 installed but this pair's, as written in ``hold2-full``."""
    out = [u for u in T5.edit_units() if tuple(u[0]) != tuple(UNITS)]
    us = [x for u in out for x in u[0]]
    return us, torch.cat([u[1] for u in out]), torch.cat([u[2] for u in out]), torch.cat([u[3] for u in out])


def t5_pair():
    a = torch.load(T5.ADD_FIT, weights_only=False)["pairs"][NAME]
    return a["A"], a["C"], a["B"]


def pair_np(r1, r2, A, C, B):
    pre = A * r1 + C * r2 + B
    return H / 4.0 * (T5.gelu_np(pre) - T5.gelu_np(pre - 4.0))


def t5_fit_rows(comb):
    """Task 5's add-back fit rows of the combined collection (``t5_units.addfit``'s selection), checked against
    its cached reads' key."""
    fit_dec = comb["fit_use"].astype(bool)[comb["dec"]]
    g = T5.row_groups(comb)
    rng = np.random.RandomState(5)
    keep = fit_dec & (~g["rest"] | (rng.rand(len(fit_dec)) < T5.REST_SAMPLE))
    rows = np.nonzero(keep)[0]
    _, _, key = t5_reads()
    if key["rows"] != len(rows) or key["rows_hash"] != int(zlib.crc32(rows.tobytes())):
        raise RuntimeError("task 5's fit rows could not be rebuilt")
    return rows


# ── stage: reads ─────────────────────────────────────────────────────────────────────────────

def sculpt_reads(st, rows):
    reads, _, _ = t5_reads()
    R = T5.raw_reads(st, rows, reads)
    return R[:, 0], R[:, 1]


def stage_reads():
    st = sculpt_states()
    rows = np.arange(len(st["dec"]))
    r1, r2 = sculpt_reads(st, rows)
    dec = st["dec"]
    kind, obj, moment = st["kind"], st["object"][dec], st["moment"][dec]
    pc = priest_cast(st)
    cond = st["enters_uncast"][dec].astype(bool)
    print("rows %d; Containment Priest cast rows %d (enters_uncast %d, hold %d)" % (
        len(rows), pc.sum(), (kind == KIND).sum(), (pc & (kind == rules.HOLD)).sum()))
    q = [1, 5, 25, 50, 75, 95, 99]

    def show(name, m):
        if m.any():
            print("   %-44s n %6d  r1 %s | r2 %s" % (name, m.sum(), " ".join("%+.2f" % x for x in np.percentile(r1[m], q)),
                                                    " ".join("%+.2f" % x for x in np.percentile(r2[m], q))))
    print("percentiles %s of r1 (%s) | r2 (%s):" % (q, READS[0], READS[1]))
    show("enters_uncast rows", kind == KIND)
    for o in sorted(set(obj[kind == KIND])):
        show("  enters_uncast " + o, (kind == KIND) & (obj == o))
    show("Priest hold rows", pc & (kind == rules.HOLD))
    show("  Priest hold, opponent's stack", pc & (kind == rules.HOLD) & (moment == rules.OPP_STACK))
    show("  Priest hold, empty stack", pc & (kind == rules.HOLD) & (st["stack"][dec] == 0))
    show("other class cast rows, condition holds", (kind != rules.NONE) & ~pc & cond)
    show("other class cast rows, no condition", (kind != rules.NONE) & ~pc & ~cond)
    show("rows the rules leave alone, condition holds", (kind == rules.NONE) & cond)
    show("rows the rules leave alone, no condition", (kind == rules.NONE) & ~cond)
    A, C, B = t5_pair()
    f = pair_np(r1, r2, A, C, B)
    us, W, b, v = installed_units()
    rest = T5.raw_out(st, rows, W, b, v)
    net = rest + f
    for sp in (0, 1):
        m = st["split"][dec] == sp
        e = (kind == KIND) & m
        hld = pc & (kind == rules.HOLD) & m
        print("task 5's pair (recomputed), %s: enters_uncast caught %.1f%% of %d; Priest hold rows <= -2 %.1f%% of %d" % (
            ("fit", "test")[sp], 100 * np.mean(net[e] >= -1), e.sum(), 100 * np.mean(net[hld] <= -2), hld.sum()))


# ── stage: refit ─────────────────────────────────────────────────────────────────────────────

# The condition read's row weights: Containment Priest's cast rows (the rows the pair acts on) with and without the
# condition, the hard ones without it while the opponent has some other stack object, and every other row.
COND_SHARES = {"pos_priest": 0.30, "neg_priest_stack": 0.20, "neg_priest": 0.10, "pos_other": 0.15,
               "neg_other_stack": 0.10, "neg_other": 0.15}


def cond_groups(st, rows):
    dec = st["dec"][rows]
    y = st["enters_uncast"][dec].astype(bool)
    stack = st["opp_stack"][dec].astype(bool)
    pc = priest_cast(st, rows)
    return y, {"pos_priest": y & pc, "neg_priest_stack": ~y & pc & stack, "neg_priest": ~y & pc & ~stack,
               "pos_other": y & ~pc, "neg_other_stack": ~y & ~pc & stack, "neg_other": ~y & ~pc & ~stack}


def stage_refit():
    """The condition read (``enters_uncast``) fitted again on task 5's add-back fit rows and the sculpted fit rows
    (a band read, ``t5_units.fit_read`` with ``READ_UPPER``, weights ``COND_SHARES``), cross-fitted over the folds
    of both (task 5's matches, the sculpted setups): each fold's rows get the read fitted without it. Writes the
    read fitted on every fit row and the out-of-fold values."""
    t0 = time.time()
    st = sculpt_states()
    comb, ev, gm = T5.combined_states()
    del ev, gm
    old = t5_fit_rows(comb)
    sfit = np.nonzero(st["split"][st["dec"]] == 0)[0]
    g = T5.row_groups(st, sfit)
    rng = np.random.RandomState(6)
    snew = sfit[~g["rest"] | (rng.rand(len(sfit)) < T5.REST_SAMPLE)]
    X = torch.cat([HI.head_x(comb, old), HI.head_x(st, snew)])
    fold = np.concatenate([comb["fold"][comb["dec"][old]], st["fold"][st["dec"][snew]]])
    y_o, g_o = cond_groups(comb, old)
    y_n, g_n = cond_groups(st, snew)
    y = np.concatenate([y_o, y_n])
    groups = {k: np.concatenate([g_o[k], g_n[k]]) for k in g_o}
    src = np.concatenate([np.zeros(len(old), bool), np.ones(len(snew), bool)])
    print("refit rows: task 5's %d, sculpted %d (of %d fit rows); design %s  %.0fs" % (
        len(old), len(snew), len(sfit), tuple(X.shape), time.time() - t0), flush=True)
    print("   groups: " + ", ".join("%s %d" % (k, v.sum()) for k, v in groups.items()), flush=True)
    reads = {}
    oof = np.zeros(len(y), np.float32)
    for f in list(T5.FOLDS) + ["all"]:
        on = fold != f if f != "all" else np.ones(len(y), bool)
        w, c = fit_cond(X, y, {k: m & on for k, m in groups.items()}, on)
        reads[str(f)] = (w, c)
        if f != "all":
            at = ~on
            oof[at] = (X[torch.from_numpy(at)] @ w + c).numpy()
            pr = at & (groups["pos_priest"] | groups["neg_priest_stack"] | groups["neg_priest"])
            print("   fold %s: Priest cast rows out of fold: condition above 0 %.1f%% of %d, without it below 0 %.1f%% "
                  "of %d (opponent's stack %.1f%% of %d)  %.0fs" % (
                      f, 100 * np.mean(oof[at & groups["pos_priest"]] > 0), (at & groups["pos_priest"]).sum(),
                      100 * np.mean(oof[at & ~y & pr] < 0), (at & ~y & pr).sum(),
                      100 * np.mean(oof[at & groups["neg_priest_stack"]] < 0), (at & groups["neg_priest_stack"]).sum(),
                      time.time() - t0), flush=True)
    del X
    # Out-of-fold values of every sculpted fit row (the rows left out of the design too: each by its setup's fold).
    w_by_fold = {f: reads[str(f)] for f in T5.FOLDS}
    sf_fold = st["fold"][st["dec"][sfit]]
    r2_sfit = np.zeros(len(sfit), np.float32)
    for f, (w, c) in w_by_fold.items():
        on = sf_fold == f
        r2_sfit[on] = T5.raw_reads(st, sfit[on], {"r": (w, c)})[:, 0]
    torch.save({"reads": reads, "old_rows": old, "oof_old": oof[~src], "sculpt_rows": sfit, "oof_sculpt": r2_sfit,
                "shares": COND_SHARES, "upper": T5.READ_UPPER, "key": T5.games_key(sculpt_files())}, READ_FIT)
    print("wrote %s" % READ_FIT, flush=True)


def fit_cond(X, y, groups, on):
    """One condition read on the rows `on` of the raw design `X`, standardised on them; (w, c) raw."""
    o = torch.from_numpy(on)
    Xo = X[o]
    mu = Xo.mean(0)
    sd = Xo.std(0)
    sd = torch.clamp(sd, min=float(sd.median()) * T5.Design.SD_FLOOR)
    Z = (Xo - mu) / sd
    w = T5.balanced({k: m[on] for k, m in groups.items()}, COND_SHARES)
    v, c = T5.fit_read(Z, np.where(y[on], 1.0, -1.0), w, upper=T5.READ_UPPER)
    del Z, Xo
    W = v / sd
    return W, float(c - W @ mu)


def pair_reads():
    """(the pair's two raw reads (w, c), whether the condition read is the refitted one)."""
    reads, _, _ = t5_reads()
    if os.path.exists(READ_FIT):
        r = torch.load(READ_FIT, weights_only=False)
        reads = {READS[0]: reads[READS[0]], READS[1]: r["reads"]["all"]}
        return reads, True
    return reads, False


# ── stage: tune ──────────────────────────────────────────────────────────────────────────────

def stage_tune():
    t0 = time.time()
    st = sculpt_states()
    comb, ev, gm = T5.combined_states()
    del ev, gm
    old = t5_fit_rows(comb)
    _, R_old, _ = t5_reads()
    us, W, b, v = installed_units()
    rest_old = T5.raw_out(comb, old, W, b, v)
    hold = torch.load(T5.HOLD_FIT, weights_only=False)
    fh_old = T5.raw_out(comb, old, hold["W"], hold["b"], hold["v"])
    g_old = T5.add_groups(comb, old)
    pc_old = priest_cast(comb, old)
    mom_old = comb["moment"][comb["dec"][old]]
    print("task 5's fit rows %d (Priest cast rows %d)  %.0fs" % (len(old), pc_old.sum(), time.time() - t0), flush=True)
    old_part = {"r1": R_old[:, 0], "r2": R_old[:, 1], "f_hold": fh_old, "rest": rest_old, "g": g_old,
                "kind": comb["kind"][old], "priest": pc_old, "moment": mom_old}
    del comb
    srows = np.nonzero(st["split"][st["dec"]] == 0)[0]
    r1, r2 = sculpt_reads(st, srows)
    reads, refitted = pair_reads()
    if refitted:
        rf = torch.load(READ_FIT, weights_only=False)
        if not (np.array_equal(rf["old_rows"], old) and np.array_equal(rf["sculpt_rows"], srows)):
            raise SystemExit("%s does not match the fit rows: run the refit stage" % READ_FIT)
        old_part["r2_t5"], old_part["r2"] = old_part["r2"], rf["oof_old"]
        r2_t5, r2 = r2, rf["oof_sculpt"]
    else:
        old_part["r2_t5"], r2_t5 = old_part["r2"], r2
    print("condition read: %s" % ("refitted (%s), out-of-fold values" % READ_FIT if refitted else "task 5's"), flush=True)
    new_part = {"r1": r1, "r2": r2, "r2_t5": r2_t5, "f_hold": T5.raw_out(st, srows, hold["W"], hold["b"], hold["v"]),
                "rest": T5.raw_out(st, srows, W, b, v), "g": T5.add_groups(st, srows), "kind": st["kind"][srows],
                "priest": priest_cast(st, srows), "moment": st["moment"][st["dec"][srows]],
                "object": st["object"][st["dec"][srows]]}
    best, table = grid(old_part, new_part)
    a, k, th = best["mix"], best["slope"], best["threshold"]
    A, C, B = k * a, k * (1 - a), -k * th
    (w1, c1), (w2, c2) = reads[READS[0]], reads[READS[1]]
    Wp = A * w1 + C * w2
    bp = torch.tensor(float(A * c1 + C * c2 + B), dtype=Wp.dtype)
    pair = {"units": list(UNITS), "W": torch.stack([Wp, Wp]), "b": torch.stack([bp, bp - 4.0]),
            "v": torch.tensor([H / 4.0, -H / 4.0]), "A": float(A), "C": float(C), "B": float(B), "h": H,
            "reads": READS, "condition_read_refitted": refitted, "grid": best, "t5_pair": dict(zip("ACB", t5_pair())),
            "grid_axes": {"mix": GRID_MIX, "slopes": GRID_SLOPES, "quantiles": [float(x) for x in GRID_QUANTILES]},
            "limits": {"hold_fail": T5.PAIR_HOLD_FAIL, "opp_hold_fail": T5.PAIR_OPP_HOLD_FAIL,
                       "zero_fail": T5.PAIR_ZERO_FAIL, "hot_fail": T5.PAIR_HOT_FAIL, "priest_hold_fail": PRIEST_HOLD_FAIL},
            "t5_pair_on_grid_data": table["t5"], "sculpt_fit_rows": int(len(srows)), "t5_fit_rows": int(len(old))}
    torch.save(pair, PAIR_FIT)
    print("pair %s: A %.2f C %.2f B %.2f (mix %.2f slope %.0f threshold %+.3f); wrote %s" % (
        UNITS, A, C, B, a, k, th, PAIR_FIT), flush=True)


def side_masks(p):
    g = p["g"]
    hold_rows = g["hold_opp"] | g["responder_hold"] | g["hold_own"]
    return {"pos": p["kind"] == KIND, "hold": hold_rows, "opp_hold": hold_rows & (p["moment"] != rules.OWN_TURN),
            "zero": g["zero_hot"] | g["other_cast"] | g["class_noncast"] | g["rest"], "hot": g["zero_hot"],
            "priest_hold": p["priest"] & (p["kind"] == rules.HOLD)}


def score(parts, A, C, B):
    """The pair's measures over the parts (task 5's fit rows, the sculpted fit rows), the pair alone against the
    hold for task 5's side limits and with every other installed unit for the rule rows."""
    c = collections.Counter()
    per_obj = collections.defaultdict(lambda: [0, 0])
    for p in parts:
        m = p["masks"]
        f = pair_np(p["r1"], p["r2"], A, C, B)
        c["hold_n"] += m["hold"].sum()
        c["hold_fail"] += (p["f_hold"][m["hold"]] + f[m["hold"]] > -2).sum()
        c["opp_n"] += m["opp_hold"].sum()
        c["opp_fail"] += (p["f_hold"][m["opp_hold"]] + f[m["opp_hold"]] > -2).sum()
        moved = np.abs(f) > 0.25
        c["zero_n"] += m["zero"].sum()
        c["zero_fail"] += (moved & m["zero"]).sum()
        c["hot_n"] += m["hot"].sum()
        c["hot_fail"] += (moved & m["hot"]).sum()
        net = p["rest"] + f
        c["priest_n"] += m["priest_hold"].sum()
        c["priest_fail"] += (net[m["priest_hold"]] > -2).sum()
        if "object" in p:
            pos = m["pos"]
            caught = net >= -1
            c["pos_n"] += pos.sum()
            c["pos_caught"] += (caught & pos).sum()
            for o in np.unique(p["object"][pos]):
                mo = pos & (p["object"] == o)
                per_obj[o][0] += int(mo.sum())
                per_obj[o][1] += int((caught & mo).sum())
    out = {k: int(v) for k, v in c.items()}
    for k in ("hold", "opp", "zero", "hot", "priest"):
        out[k + "_share"] = out[k + "_fail"] / max(out[k + "_n"], 1)
    out["caught"] = out["pos_caught"] / max(out["pos_n"], 1)
    out["per_object"] = {o: {"rows": n, "caught": c_ / n} for o, (n, c_) in sorted(per_obj.items())}
    out["macro"] = float(np.mean([v["caught"] for v in out["per_object"].values()])) if per_obj else 0.0
    return out


def within(s, ref):
    """Task 5's side limits, the Priest hold limit, and no more of the other rows moved (all, and at a rule's
    moment) and of Containment Priest's hold rows lifted above -2 than with task 5's pair `ref` on the same rows."""
    return s["hold_share"] <= T5.PAIR_HOLD_FAIL and s["opp_share"] <= T5.PAIR_OPP_HOLD_FAIL and \
        s["zero_share"] <= T5.PAIR_ZERO_FAIL and s["hot_share"] <= T5.PAIR_HOT_FAIL and \
        s["priest_share"] <= PRIEST_HOLD_FAIL and s["zero_fail"] <= ref["zero_fail"] and s["hot_fail"] <= ref["hot_fail"] \
        and s["priest_fail"] <= ref["priest_fail"]


def grid(old_part, new_part):
    """The best grid point (macro, then micro catch rate) within the limits; the table of task 5's pair and the
    grid's best per slope on the same data."""
    parts = []
    for p in (old_part, new_part):
        q = dict(p)
        q["masks"] = side_masks(p)
        # Rows where neither read is near its band cannot move: kept out of the scan, counted in the totals.
        live = np.maximum(p["r1"], p["r2"]) > -3
        keep = live | (np.maximum(p["r1"], p["r2_t5"]) > -3) | q["masks"]["pos"] | q["masks"]["priest_hold"]
        n_tot = {k: int(v.sum()) for k, v in q["masks"].items()}
        for k in ("r1", "r2", "r2_t5", "f_hold", "rest", "kind", "priest", "moment", "object"):
            if k in q:
                q[k] = q[k][keep]
        q["masks"] = {k: v[keep] for k, v in q["masks"].items()}
        q["n_tot"] = n_tot
        parts.append(q)

    def full_score(A, C, B, ps=None):
        s = score(ps or parts, A, C, B)
        # Totals over every row, not only the scanned ones (an unscanned row never fails).
        for k, mk in (("hold", "hold"), ("opp", "opp_hold"), ("zero", "zero"), ("hot", "hot"), ("priest", "priest_hold")):
            s[k + "_n"] = sum(p["n_tot"][mk] for p in parts)
            s[k + "_share"] = s[k + "_fail"] / max(s[k + "_n"], 1)
        return s
    t5 = full_score(*t5_pair(), ps=[dict(p, r2=p["r2_t5"]) for p in parts])
    print("task 5's pair on this data: caught %.1f%% (macro %.1f%%) of %d; hold lifted %.3f%%, opp %.3f%%, zero moved "
          "%.4f%%, hot %.4f%%, Priest hold lifted %.1f%% of %d" % (
              100 * t5["caught"], 100 * t5["macro"], t5["pos_n"], 100 * t5["hold_share"], 100 * t5["opp_share"],
              100 * t5["zero_share"], 100 * t5["hot_share"], 100 * t5["priest_share"], t5["priest_n"]), flush=True)
    best = None
    per_slope = {}
    for a in GRID_MIX:
        qpos = a * new_part["r1"][new_part["kind"] == KIND] + (1 - a) * new_part["r2"][new_part["kind"] == KIND]
        for k in GRID_SLOPES:
            for th in np.quantile(qpos, GRID_QUANTILES):
                s = full_score(k * a, k * (1 - a), -k * th)
                if not within(s, t5):
                    continue
                key = (round(s["macro"], 9), round(s["caught"], 9), -th)
                if best is None or key > best[0]:
                    best = (key, {"mix": a, "slope": k, "threshold": float(th), "score": s})
                if k not in per_slope or key > per_slope[k][0]:
                    per_slope[k] = (key, {"mix": a, "threshold": float(th), "caught": s["caught"], "macro": s["macro"]})
    if best is None:
        raise SystemExit("no grid point keeps the limits")
    s = best[1]["score"]
    print("best: mix %.2f slope %.0f threshold %+.3f: caught %.1f%% (macro %.1f%%) of %d; hold lifted %.3f%%, opp %.3f%%, "
          "zero moved %.4f%%, hot %.4f%%, Priest hold lifted %.1f%% of %d" % (
              best[1]["mix"], best[1]["slope"], best[1]["threshold"], 100 * s["caught"], 100 * s["macro"], s["pos_n"],
              100 * s["hold_share"], 100 * s["opp_share"], 100 * s["zero_share"], 100 * s["hot_share"],
              100 * s["priest_share"], s["priest_n"]))
    for o, v in s["per_object"].items():
        print("   %-28s %4d caught %.1f%% (task 5's pair %.1f%%)" % (o, v["rows"], 100 * v["caught"],
                                                                   100 * t5["per_object"][o]["caught"]))
    for k, (_, v) in sorted(per_slope.items()):
        print("   best at slope %2.0f: mix %.2f threshold %+.3f caught %.1f%% macro %.1f%%" % (
            k, v["mix"], v["threshold"], 100 * v["caught"], 100 * v["macro"]))
    sys.stdout.flush()
    return best[1], {"t5": t5, "per_slope": {str(k): v for k, (_, v) in per_slope.items()}}


# ── stage: full ──────────────────────────────────────────────────────────────────────────────

def build(base_path):
    """`base_path` with every task 5 unit, this pair tuned."""
    net, sd = T5.build_full(base_path)
    p = torch.load(PAIR_FIT, weights_only=False)
    T5.install(net, UNITS, p["W"], p["b"], p["v"])
    return net, sd


def unit_notes():
    notes = T5.unit_notes()
    p = torch.load(PAIR_FIT, weights_only=False)
    for u in UNITS:
        notes[str(u)] += " (tuned on task 5b's sculpted games: A %.2f, C %.2f, B %.2f)" % (p["A"], p["C"], p["B"])
    return notes


def copy_before():
    os.makedirs(BEFORE, exist_ok=True)
    for n in ("hold2-full", "hold2-full-noshift"):
        for ext in (".pt", ".ts.pt"):
            src, dst = os.path.join(OUT, n + ext), os.path.join(BEFORE, n + ext)
            if not os.path.exists(dst):
                shutil.copy2(src, dst)


def same_but_pair(net, before_path):
    """Every parameter of `net` bit for bit the network at `before_path`'s, except this pair's rows of
    ``pointer.fc1`` and columns of ``pointer.fc2``; returns (identical elsewhere, the names that differ)."""
    old, _ = load_model(before_path)
    a, b = dict(net.named_parameters()), dict(old.named_parameters())
    a.update(dict(net.named_buffers()))
    b.update(dict(old.named_buffers()))
    diff, ok = [], True
    u = list(UNITS)
    for k in a:
        x, y = a[k].detach(), b[k].detach()
        if torch.equal(x, y):
            continue
        diff.append(k)
        if k in ("pointer.fc1.weight", "pointer.fc1.bias"):
            m = torch.ones(x.shape[0], dtype=torch.bool)
            m[u] = False
            ok &= bool(torch.equal(x[m], y[m]))
        elif k == "pointer.fc2.weight":
            m = torch.ones(x.shape[1], dtype=torch.bool)
            m[u] = False
            ok &= bool(torch.equal(x[:, m], y[:, m]))
        else:
            ok = False
    return ok, diff


def measure_sculpt(net_path, st, title):
    """``t5_units.evaluate`` on the sculpted held-out setups by a real forward of `net_path` against the
    collected ``BASE`` logits, with the per-object measures."""
    test_files = [f for f in st["files"] if HI.match_split(setup_of(f)) == 1]
    test = np.nonzero(st["split"] == 1)[0]
    b = T5.take_decisions(st, test)
    t0 = time.time()
    ed = HI.collect_trajectories(net_path, test_files, setup_of, states=False)
    if not np.array_equal(ed["card"], b["card"]):
        raise RuntimeError("the edited forward's rows are not the base's")
    delta, dvalue = ed["logit"] - b["logit"], ed["value"] - b["value"]
    print("real forward of %s over %d sculpted held-out decisions  %.0fs" % (net_path, len(test), time.time() - t0),
          flush=True)
    rep = T5.evaluate(b, delta, dvalue, ed["logit"], "full")
    T5.print_report(title, rep)
    rep["priest"] = priest_measures(b, delta)
    print_priest(rep["priest"])
    return rep, delta


def priest_measures(b, delta):
    """enters_uncast caught (net >= -1), overall and per stack object / template / mode; Containment Priest's hold
    rows still <= -2, overall and per stack object and moment."""
    dec = b["dec"]
    kind = b["kind"]
    obj = b["object"][dec]
    moment = b["moment"][dec]
    pc = (kind != rules.NONE) & (b["card"] == PRIEST_ID)
    ex = kind == KIND
    hold = pc & (kind == rules.HOLD)
    out = {"enters_uncast": {"rows": int(ex.sum()), "caught": T5.share(delta[ex] >= -1), "mean": T5.share(delta[ex])},
           "priest_hold": {"rows": int(hold.sum()), "still_le_-2": T5.share(delta[hold] <= -2),
                           "mean": T5.share(delta[hold])},
           "per_object": {}, "hold_per_object": {}, "hold_per_moment": {}, "per_template": {}, "per_mode": {},
           "other_priest_kinds": {}}
    for o in np.unique(obj[ex]):
        m = ex & (obj == o)
        out["per_object"][str(o)] = {"rows": int(m.sum()), "caught": T5.share(delta[m] >= -1),
                                     "mean": T5.share(delta[m])}
    for o in np.unique(obj[hold]):
        m = hold & (obj == o)
        out["hold_per_object"][str(o)] = {"rows": int(m.sum()), "still_le_-2": T5.share(delta[m] <= -2)}
    for mm in np.unique(moment[hold]):
        m = hold & (moment == mm)
        out["hold_per_moment"][rules.MOMENTS[mm]] = {"rows": int(m.sum()), "still_le_-2": T5.share(delta[m] <= -2)}
    if "template" in b:
        tm = b["template"][dec]
        md = b["mode"][dec]
        for t in np.unique(tm[ex]):
            m = ex & (tm == t)
            out["per_template"][str(t)] = {"rows": int(m.sum()), "caught": T5.share(delta[m] >= -1)}
        for t in np.unique(md[ex]):
            m = ex & (md == t)
            out["per_mode"][str(t)] = {"rows": int(m.sum()), "caught": T5.share(delta[m] >= -1)}
    for k in np.unique(kind[pc]):
        if k in (KIND, rules.HOLD):
            continue
        m = pc & (kind == k)
        out["other_priest_kinds"][rules.KINDS[k]] = {"rows": int(m.sum()), "mean": T5.share(delta[m]),
                                                     "within_1_of_target": T5.share(np.abs(delta[m] - rules.TARGET[k]) <= 1)}
    return out


def print_priest(p):
    e, h = p["enters_uncast"], p["priest_hold"]
    print("   enters_uncast rows %d: caught (net >= -1) %s, mean %s" % (e["rows"], T5.pct(e["caught"]), T5.num(e["mean"])))
    for o, v in p["per_object"].items():
        print("      %-30s %4d caught %s mean %s" % (o, v["rows"], T5.pct(v["caught"]), T5.num(v["mean"])))
    print("   Containment Priest hold rows %d: still <= -2 %s, mean %s" % (h["rows"], T5.pct(h["still_le_-2"]),
                                                                       T5.num(h["mean"])))
    for o, v in p["hold_per_moment"].items():
        print("      moment %-24s %4d still %s" % (o, v["rows"], T5.pct(v["still_le_-2"])))
    sys.stdout.flush()


def pair_change(st, rows=None, chunk=200000):
    """[R] this pair's output now minus task 5's pair's (recomputed from the head inputs)."""
    rows = np.arange(len(st["dec"])) if rows is None else np.asarray(rows)
    p = torch.load(PAIR_FIT, weights_only=False)
    a = torch.load(T5.ADD_FIT, weights_only=False)["pairs"][NAME]
    return T5.raw_out(st, rows, p["W"], p["b"], p["v"], chunk) - T5.raw_out(st, rows, a["W"], a["b"], a["v"], chunk)


def pair_side(st, test_mask, title):
    """Where the pair's change (recomputed) exceeds 0.25 on rows of the decisions in `test_mask`, by rule kind,
    row group and, for rows the rules leave alone, menu category."""
    rows = np.nonzero(test_mask[st["dec"]])[0]
    d = pair_change(st, rows)
    kind = st["kind"][rows]
    g = T5.row_groups(st, rows)
    big = np.abs(d) > 0.25
    out = {"rows": int(len(rows)), "moved_gt_0.25": int(big.sum()), "max_abs": float(np.abs(d).max()) if len(d) else 0.0,
           "by_kind": {}, "none_by_group": {}, "none_by_category": {}}
    for k in range(len(rules.KINDS)):
        m = kind == k
        if m.any():
            out["by_kind"][rules.KINDS[k]] = {"rows": int(m.sum()), "moved": int((big & m).sum()),
                                              "mean": float(d[m].mean()), "max_abs": float(np.abs(d[m]).max())}
    none = kind == rules.NONE
    for gname, m in g.items():
        m = m & none
        if m.any():
            out["none_by_group"][gname] = {"rows": int(m.sum()), "moved": int((big & m).sum()),
                                           "max_abs": float(np.abs(d[m]).max())}
    cat = st["category"][rows]
    for c in np.unique(cat[big & none]):
        m = none & (cat == c)
        out["none_by_category"][lab.ENUMS["action_category"][c]] = {"rows": int(m.sum()), "moved": int((big & m).sum()),
                                                                    "max_abs": float(np.abs(d[m]).max())}
    print("pair change (recomputed), %s: %d rows, %d moved by more than 0.25 (max %.3f); by kind: %s; rows the rules "
          "leave alone, moved by category: %s" % (title, out["rows"], out["moved_gt_0.25"], out["max_abs"], ", ".join(
              "%s %d/%d" % (k, v["moved"], v["rows"]) for k, v in out["by_kind"].items()), ", ".join(
              "%s %d" % (k, v["moved"]) for k, v in out["none_by_category"].items()) or "none"), flush=True)
    return out


def stage_full():
    copy_before()
    st = sculpt_states()
    ev = T5.eval_states()
    gm = T5.game_states()
    report = {"pair": {k: v for k, v in torch.load(PAIR_FIT, weights_only=False).items() if k not in ("W", "b", "v")}}
    for name, base_path in (("full", BASE), ("full_noshift", NOSHIFT)):
        net, sd = build(base_path)
        out_name = "hold2-full" if name == "full" else "hold2-full-noshift"
        ok, diff = same_but_pair(net, os.path.join(BEFORE, out_name + ".pt"))
        print("%s: every parameter but the pair's bit for bit the earlier network's: %s (differing tensors %s)" % (
            out_name, ok, diff), flush=True)
        if not ok:
            raise SystemExit("a parameter outside the pair changed")
        note = {"base": base_path, "units": unit_notes(), "fit": [T5.HOLD_FIT, T5.ADD_FIT, PAIR_FIT]}
        print("saved", lab.save_edit(net, sd, out_name, note), flush=True)
        path = os.path.join(OUT, out_name + ".pt")
        r = {"others_identical": ok, "differing_tensors": diff,
             "reload_max_diff": T5.check_reload(path, net, ev), "value_identical": T5.check_value(net, base_path, ev)}
        if name == "full":
            r["sculpt"], _ = measure_sculpt(path, st, "sculpted held-out setups, hold2-full")
            r["sculpt_before"], _ = measure_sculpt(os.path.join(BEFORE, "hold2-full.pt"), st,
                                                   "sculpted held-out setups, task 5's hold2-full")
            r["evalset"] = T5.measure_evalset(net, ev, "full")
            r["games"] = T5.measure_games(path, gm, "full")
            r["pair_side"] = {"sculpt_test": pair_side(st, st["split"] == 1, "sculpted held-out setups"),
                              "games_test": pair_side(gm, gm["split"] == 1, "task 5's held-out matches"),
                              "evalset_test": pair_side(ev, ev["split"] == 1, "evaluation set, test split")}
        else:
            r["evalset"] = T5.measure_evalset(net, ev, "full", base=base_path)
        report[name] = r
        json.dump(report, open(REPORT_JSON, "w"), indent=1, default=float)
    write_markdown()


# ── stage: ambush ────────────────────────────────────────────────────────────────────────────

def stage_ambush():
    st = sculpt_states()
    comb, ev, gm = T5.combined_states()
    del ev
    old = t5_fit_rows(comb)
    r = torch.load(T5.ADD_READS_FIT, weights_only=False)
    used = list(dict.fromkeys(rr for n in T5.ADD_UNITS for rr in T5.ADD_READS[n]))
    names = T5.ADD_READS["ambush"]
    reads = {k: r["reads"][k] for k in names}
    p = torch.load(PAIR_FIT, weights_only=False)
    eu = T5.edit_units()
    us = [x for u in eu for x in u[0]]
    W, b, v = (torch.cat([u[i] for u in eu]) for i in (1, 2, 3))
    at = [us.index(u) for u in UNITS]
    W[at], b[at], v[at] = p["W"], p["b"], p["v"]
    keep = [i for i, u in enumerate(us) if u not in T5.ADD_UNITS["ambush"]]

    def part(S, rows, R):
        k = S["kind"][rows]
        mom = S["moment"][S["dec"][rows]]
        c = rules.card_index(S["card"][rows])
        g = T5.add_groups(S, rows)
        return {"r1": R[:, 0], "r2": R[:, 1], "rest": T5.raw_out(S, rows, W[keep], b[keep], v[keep]), "kind": k,
                "card": S["card"][rows],
                "nonflash_da_hold": (k == rules.HOLD) & (mom == rules.OPP_DECLARE_ATTACKERS) & ~rules.FLASH_CREATURES[c],
                "flash_hold": (k == rules.HOLD) & rules.FLASH_CREATURES[c],
                "zero": g["zero_hot"] | g["other_cast"] | g["class_noncast"] | g["rest"], "hot": g["zero_hot"]}

    parts = {"t5_fit": part(comb, old, r["oof"][:, [used.index(k) for k in names]])}
    del comb
    for nm, S, sp in (("sculpt_fit", st, 0), ("sculpt_test", st, 1), ("games_test", gm, 1)):
        rows = np.nonzero(S["split"][S["dec"]] == sp)[0]
        parts[nm] = part(S, rows, T5.raw_reads(S, rows, reads))
    del gm
    h = T5.ADD_HEIGHT["ambush"]

    def measure(P, A, C, B):
        pre = A * P["r1"] + C * P["r2"] + B
        f = h / 4.0 * (T5.gelu_np(pre) - T5.gelu_np(pre - 4.0))
        net = P["rest"] + f
        e = P["kind"] == rules.EX_AMBUSH
        return {"rows": int(e.sum()), "caught": int((net[e] >= -1).sum()),
                "nonflash_da_hold": int(P["nonflash_da_hold"].sum()),
                "nonflash_da_hold_le_-2": T5.share(net[P["nonflash_da_hold"]] <= -2),
                "flash_hold_le_-2": T5.share(net[P["flash_hold"]] <= -2),
                "zero_moved": int((np.abs(f[P["zero"]]) > 0.25).sum()), "hot_moved": int((np.abs(f[P["hot"]]) > 0.25).sum()),
                "per_card": {VOCAB[int(cc)]: {"rows": int(((P["card"] == cc) & e).sum()),
                                              "caught": T5.share(net[(P["card"] == cc) & e] >= -1)}
                             for cc in np.unique(P["card"][e])}}
    a = torch.load(T5.ADD_FIT, weights_only=False)["pairs"]["ambush"]
    cur = (a["A"], a["C"], a["B"])
    base = {nm: measure(P, *cur) for nm, P in parts.items()}

    def no_worse(m, ref, tol=0.0):
        return m["nonflash_da_hold_le_-2"] >= ref["nonflash_da_hold_le_-2"] - 1e-12 and \
            m["flash_hold_le_-2"] >= ref["flash_hold_le_-2"] - tol and m["zero_moved"] <= ref["zero_moved"] and \
            m["hot_moved"] <= ref["hot_moved"]
    best = None
    pos = [P for nm, P in parts.items() if nm in ("t5_fit", "sculpt_fit")]
    for mix in T5.PAIR_MIX:
        q = np.concatenate([mix * P["r1"][P["kind"] == rules.EX_AMBUSH] + (1 - mix) * P["r2"][P["kind"] == rules.EX_AMBUSH]
                            for P in pos])
        for k in T5.PAIR_SLOPES:
            for th in np.quantile(q, np.linspace(0.0, 0.6, 61)):
                A, C, B = k * mix, k * (1 - mix), -k * th
                ms = {nm: measure(parts[nm], A, C, B) for nm in ("t5_fit", "sculpt_fit")}
                if not all(no_worse(ms[nm], base[nm], 0.002) for nm in ms):
                    continue
                tot = sum(m["caught"] for m in ms.values())
                if best is None or tot > best[0]:
                    best = (tot, (float(A), float(C), float(B)), ms)
    out = {"installed": {"pair": cur, **base}}
    if best is None:
        out["decision"] = "kept: no grid point keeps the fit rows' measures"
    else:
        cand = {nm: measure(parts[nm], *best[1]) for nm in ("sculpt_test", "games_test")}
        out["candidate"] = {"pair": best[1], "fit": best[2], **cand}
        held = sum(cand[nm]["caught"] for nm in cand) >= sum(base[nm]["caught"] for nm in cand)
        fit_more = best[0] > base["t5_fit"]["caught"] + base["sculpt_fit"]["caught"]
        ok = held and fit_more and all(no_worse(cand[nm], base[nm]) for nm in cand)
        out["decision"] = "adopt" if ok else "kept: the best grid point catches %d fit rows against the installed pair's " \
            "%d, and %d held-out rows against %d" % (best[0], base["t5_fit"]["caught"] + base["sculpt_fit"]["caught"],
                                                    sum(cand[nm]["caught"] for nm in cand),
                                                    sum(base[nm]["caught"] for nm in cand))
    print(json.dumps(out, indent=1, default=float))
    R = json.load(open(REPORT_JSON))
    R["ambush_check"] = out
    json.dump(R, open(REPORT_JSON, "w"), indent=1, default=float)
    write_markdown()


# ── report ───────────────────────────────────────────────────────────────────────────────────

def write_markdown():
    R = json.load(open(REPORT_JSON))
    t5 = json.load(open(T5.REPORT_JSON))
    rows = json.load(open(os.path.join(OUT_T5B, "rows.json")))
    summ = json.load(open(os.path.join(SC.GAMES, "summary.json")))["setups"]
    L = ["# hold2 task 5b: the enters_uncast pair tuned on sculpted games", ""]
    bad = {n: r for n, r in summ.items() if r["exit"] != 0 or r["fatal"]}
    L += ["## The sculpted games", "",
          "%d setups (`t5b_sculpt.py`; %d held out by setup), %d episodes, %d eligible decisions. Setups that ended "
          "with a nonzero exit (each a `--play` script failure of the forced opponent, `FATAL: --play: ...`; no "
          "episode): %d." % (len(summ), sum(HI.match_split(n) for n in summ), rows["episodes"], rows["decisions"],
                             len(bad)), ""]
    L += ["| Containment Priest cast rows by kind | fit | held out |", "|---|---|---|"]
    kinds = sorted({k.split("|")[0] for k in rows["kind"]})
    for k in kinds:
        L.append("| %s | %d | %d |" % (k, rows["kind"].get(k + "|fit", 0), rows["kind"].get(k + "|test", 0)))
    L += ["", "| stack object (enters_uncast rows) | fit | held out |", "|---|---|---|"]
    objs = sorted({k.split("|")[0] for k in rows["object"] if "|enters_uncast|" in k})
    for o in objs:
        L.append("| %s | %d | %d |" % (o, rows["object"].get(o + "|enters_uncast|fit", 0),
                                       rows["object"].get(o + "|enters_uncast|test", 0)))
    p = R["pair"]
    L += ["", "## The pair", "",
          "Units %s on the reads %s: A %.2f, C %.2f, B %.2f (mix %.2f, slope %.0f, threshold %+.3f); task 5's pair "
          "A %.2f, C %.2f, B %.2f." % (p["units"], " + ".join(p["reads"]), p["A"], p["C"], p["B"], p["grid"]["mix"],
                                      p["grid"]["slope"], p["grid"]["threshold"], p["t5_pair"]["A"],
                                      p["t5_pair"]["C"], p["t5_pair"]["B"]), ""]
    s, s0 = p["grid"]["score"], p["t5_pair_on_grid_data"]
    L += ["On the grid's data (%d sculpted fit rows, %d of task 5's fit rows; recomputed head contributions):" % (
        p["sculpt_fit_rows"], p["t5_fit_rows"]), "",
        "| | enters_uncast caught | per-object mean | hold rows lifted | opp's turn | other rows moved | at a rule's moment "
        "| Priest hold lifted |", "|---|---|---|---|---|---|---|---|"]
    for nm, x in (("tuned", s), ("task 5's", s0)):
        L.append("| %s | %s of %d | %s | %s | %s | %s | %s | %s of %d |" % (
            nm, T5.pct(x["caught"]), x["pos_n"], T5.pct(x["macro"]), T5.pct(x["hold_share"], 3),
            T5.pct(x["opp_share"], 3), T5.pct(x["zero_share"], 4), T5.pct(x["hot_share"], 4),
            T5.pct(x["priest_share"]), x["priest_n"]))
    L.append("")
    f = R["full"]
    L += ["## `hold2-full`", "",
          "Parameters other than the pair's bit for bit task 5's network: %s (tensors that differ: %s). Reload: max "
          "|output difference| %.2g; value output bit for bit the base's: %s. `hold2-full-noshift`: others identical "
          "%s, reload %.2g, value identical %s." % (
              f["others_identical"], ", ".join(f["differing_tensors"]), f["reload_max_diff"], f["value_identical"],
              R["full_noshift"]["others_identical"], R["full_noshift"]["reload_max_diff"],
              R["full_noshift"]["value_identical"]), "",
          "Real forwards against `attn-shift.pt`:", ""]
    for key, title in (("sculpt", "tuned pair"), ("sculpt_before", "task 5's pair")):
        q = f[key]["priest"]
        L += ["### Sculpted held-out setups, %s" % title, "",
              "- enters_uncast rows %d: caught (net ≥ −1) **%s**, mean %s" % (
                  q["enters_uncast"]["rows"], T5.pct(q["enters_uncast"]["caught"]), T5.num(q["enters_uncast"]["mean"])),
              "- Containment Priest hold rows %d: still ≤ −2 **%s**, mean %s; by moment: %s" % (
                  q["priest_hold"]["rows"], T5.pct(q["priest_hold"]["still_le_-2"]), T5.num(q["priest_hold"]["mean"]),
                  "; ".join("%s %d %s" % (m, v["rows"], T5.pct(v["still_le_-2"]))
                            for m, v in q["hold_per_moment"].items())), "",
              "| stack object | enters_uncast rows | caught | mean |", "|---|---|---|---|"]
        L += ["| %s | %d | %s | %s |" % (o, v["rows"], T5.pct(v["caught"]), T5.num(v["mean"]))
              for o, v in q["per_object"].items()]
        L += ["", "Per mode: " + "; ".join("%s %d %s" % (m, v["rows"], T5.pct(v["caught"]))
                                          for m, v in q["per_mode"].items()),
              "", "Priest hold rows by the opponent's stack object (top 15 by rows): " + "; ".join(
                  "%s %d %s" % (o, v["rows"], T5.pct(v["still_le_-2"])) for o, v in sorted(
                      q["hold_per_object"].items(), key=lambda kv: -kv[1]["rows"])[:15]), ""]
    L += compare_block("Task 5's held-out matches", f["games"], t5["full"]["games"])
    L += compare_block("Evaluation set, test split", f["evalset"], t5["full"]["evalset"])
    L += compare_block("`hold2-full-noshift` against `attn.pt`, evaluation set, test split",
                       R["full_noshift"]["evalset"], t5["full_noshift"]["evalset"])
    L += ["## The pair's own change (recomputed from the head inputs: new pair minus task 5's)", ""]
    for k, v in f["pair_side"].items():
        L.append("- %s: %d rows, %d moved by more than 0.25 (max %.3f); by kind: %s; rows the rules leave alone moved, by "
                 "category: %s" % (k, v["rows"], v["moved_gt_0.25"], v["max_abs"], ", ".join(
                     "%s %d of %d" % (kk, vv["moved"], vv["rows"]) for kk, vv in v["by_kind"].items()), ", ".join(
                     "%s %d" % (kk, vv["moved"]) for kk, vv in v["none_by_category"].items()) or "none"))
    L.append("")
    if "ambush_check" in R:
        x = R["ambush_check"]
        L += ["## Part 2: the ambush pair (recomputed head contributions)", "",
              "Decision: **%s**." % x["decision"], "",
              "| rows | pair | ambush caught | per card | non-flash declare-attackers holds ≤ −2 | flash holds ≤ −2 | other "
              "rows moved |", "|---|---|---|---|---|---|---|"]
        for nm in ("t5_fit", "sculpt_fit", "sculpt_test", "games_test"):
            for lab_, blk in (("installed", x["installed"]), ("candidate", x.get("candidate", {}))):
                m = blk.get(nm) or blk.get("fit", {}).get(nm)
                if not m:
                    continue
                L.append("| %s | %s %s | %d of %d | %s | %s of %d | %s | %d |" % (
                    nm, lab_, "(%.2f, %.2f, %.2f)" % tuple(blk["pair"]), m["caught"], m["rows"], "; ".join(
                        "%s %d %s" % (c, v["rows"], T5.pct(v["caught"])) for c, v in m["per_card"].items()),
                    T5.pct(m["nonflash_da_hold_le_-2"]), m["nonflash_da_hold"], T5.pct(m["flash_hold_le_-2"]),
                    m["zero_moved"]))
        L.append("")
    with open(REPORT_MD, "w") as fp:
        fp.write("\n".join(L) + "\n")
    print("wrote", REPORT_MD, flush=True)


def compare_block(title, new, old):
    """Task 5's measures and this network's, side by side."""
    L = ["### %s (real forward; task 5's numbers beside)" % title, "",
         "| measure | now | task 5 |", "|---|---|---|"]

    def row(name, a, b, d=1):
        L.append("| %s | %s | %s |" % (name, a if isinstance(a, str) else T5.pct(a, d), b if isinstance(b, str)
                                       else T5.pct(b, d)))
    row("hold rows within ±1 of −3 (%d / %d)" % (new["hold"]["rows"], old["hold"]["rows"]),
        new["hold"]["within_1_of_target"], old["hold"]["within_1_of_target"])
    row("target-0 rows within 0.25", new["zero"]["within_0.25"], old["zero"]["within_0.25"], 3)
    for g in new["zero"]["by_group"]:
        row("  %s within 0.25" % g, new["zero"]["by_group"][g]["within_0.25"],
            old["zero"]["by_group"].get(g, {}).get("within_0.25"), 3)
    row("KL on decisions without a rule row", T5.sci(new["kl"]["general_without_rule_rows"]["mean_kl_base_edit"]),
        T5.sci(old["kl"]["general_without_rule_rows"]["mean_kl_base_edit"]))
    row("release net ≥ +2 (%d)" % new["release"]["rows"], new["release"]["net_ge_2"], old["release"]["net_ge_2"])
    row("leak: opponent's-turn hold rows ≤ −2", new["release_leak"]["still_le_-2"], old["release_leak"]["still_le_-2"])
    for m, v in new["release_leak"]["by_moment"].items():
        row("  %s" % m, v["still_le_-2"], old["release_leak"]["by_moment"].get(m, {}).get("still_le_-2"))
    for n, e in new["exemptions"].items():
        o = old["exemptions"][n]
        row("%s caught (%d)" % (n, e["rows"]), e["caught_net_ge_-1"], o["caught_net_ge_-1"])
        row("%s cards' hold rows ≤ −2 (%d)" % (n, e["card_hold_rows"]), e["card_hold_still_le_-2"],
            o["card_hold_still_le_-2"])
        for c, v in e["per_card"].items():
            ov = o["per_card"].get(c, {})
            if c == SC.PRIEST or v["rows"]:
                row("  %s: caught (%d) / hold ≤ −2 (%d)" % (c, v["rows"], v["hold_rows"]),
                    "%s / %s" % (T5.pct(v["caught"]), T5.pct(v["hold_still_le_-2"])),
                    "%s / %s" % (T5.pct(ov.get("caught")), T5.pct(ov.get("hold_still_le_-2"))))
    for k, v in new["argmax"].items():
        ov = old["argmax"].get(k, {})
        row("argmax %s cast over pass after (%d)" % (k, v["rows"]), v["cast_over_pass_after"],
            ov.get("cast_over_pass_after"))
    L.append("")
    return L


if __name__ == "__main__":
    main()
