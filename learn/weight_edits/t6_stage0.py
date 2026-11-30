"""hold2, task 6 (stage 0): the whole edit measured against the unedited network on recorded held-out states (part
A), and the two weak spots task 5b saw on its sculpted setups examined (part C). Measurement only: no weight is
changed and nothing is fitted.

    learn/.venv/bin/python learn/weight_edits/t6_stage0.py collect [--only evalset games sculpt games_diag] [--workers 28]
    learn/.venv/bin/python learn/weight_edits/t6_stage0.py analyze     # parts A and C -> T6/stage0.json
    learn/.venv/bin/python learn/weight_edits/t6_stage0.py report      # T6/report.md and T6/report.json (with B)

**Networks** (``NETS``): the unedited one and the five edits; every number of part A is an edit against the
unedited network on the same recorded state.

**collect.** One real forward of every network over each set's decisions (``forward_items``; the decisions are
expanded once and every network runs on the same batch), in ``--workers`` processes:

- ``evalset``: the evaluation set's test split (every subset; ``in_cast`` / ``in_shift`` / ``in_general``);
- ``games``: every eligible decision of task 5's held-out matches (``head_inputs.match_split`` of the match name);
- ``sculpt``: every eligible decision of task 5b's held-out sculpted setups.

Kept per row: each network's logit, the row's category, card, cast flag, the rule's target and kind; per decision:
each network's value, ``rules.label_batch``'s context, the source's extras and ``decision_features`` (turn number,
on the play or the draw, battlefield, life, hand, class and shift cards on tokens and rows, the opponent's top stack
object). On the class cards' cast rows, from ``hold2-full``'s own forward (a pre-hook on its pointer head, as
``head_inputs.collect`` takes it): the pre-activation of each of the edit's twelve head units, each pair's output,
and the add-back reads of task 5 (``t5/reads_add.pt``) on the head's input. Written to ``T6/fwd_<set>.pt``.
``--only games_diag`` takes those diagnostic arrays again for an existing ``fwd_games.pt`` (``hold2-full`` alone over
the decisions with a class cast row, matched to its rows: ``add_diag``). Parts are cut by episode bytes.

**analyze, part A** (``part_a``; per edit, per set, the evaluation set's test split and the held-out matches):

1. decisions with no class card's cast row: mean, 95th and 99th percentile of KL(unedited || edited), the argmax
   flip rate, mean |value change|; KL by the decision's category (``decision_category``) and moment; the worst 1%
   of those decisions against all of them, feature by feature (``worst_features``);
2. class cast rows per card x moment x rule kind: rows, mean logit change, share within 1 of the rule's target,
   cast row over the pass row before and after; cards far from the class flagged (``flag_cards``);
3. the eight shifted cards: their cast rows' change (within 0.25 of 0, below -1), KL on decisions where the card has
   a menu row, cast over pass before and after;
4. every other card with at least ``MIN_CAST_ROWS`` cast rows in the two sets together: the share of its cast rows
   whose logit moves by more than 1 (raw, and relative to its decision's pass row), the 15 worst, sorcery-speed
   cards held (moved down by more than 1 on more than ``HELD_SHARE`` of their rows);
5. class cards' non-cast rows: per category the share moved by more than 0.25, the decisions holding them, the
   spread of the change within each decision, argmax flips and KL there.

**analyze, part C** (``part_c``): release rows and ambush rows of ``hold2-full`` against ``attn-shift`` on 5b's
held-out sculpted setups and on task 5's held-out matches (and part B's fresh rows when ``t6_sculpt.py`` has
collected them), broken down by the holder's seat, on the play or the draw, mode, template, turn, the battlefield
and the card; with the pair's two reads and its output (``hold2-full``'s own head inputs) to show which read fails.

**report.** ``T6/report.md``: the pass lines for ``hold2-full`` first, then the findings written by hand in
``T6/notes.md`` (when present), then parts A, B (``T6/partB.json``, written by ``t6_sculpt.py``) and C;
``T6/report.json`` holds every number."""
import argparse
import collections
import glob
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch
import torch.nn.functional as Fn

import head_inputs as HI
import lab
import rules
from lab import E, M

OUT = lab.OUT
T6 = os.path.join(OUT, "t6")
NETS = collections.OrderedDict((
    ("unedited", lab.RUN + "/ckpt/rnad-final.pt"),
    ("attn", os.path.join(OUT, "attn.pt")),
    ("attn-shift", os.path.join(OUT, "attn-shift.pt")),
    ("hold2-holdonly", os.path.join(OUT, "hold2-holdonly.pt")),
    ("hold2-full", os.path.join(OUT, "hold2-full.pt")),
    ("hold2-full-noshift", os.path.join(OUT, "hold2-full-noshift.pt")),
))
NET_NAMES = tuple(NETS)
EDITS = NET_NAMES[1:]
CANDIDATE = "hold2-full"
GAMES_T5 = os.path.join(OUT, "t5/games")
GAMES_T5B = os.path.join(OUT, "t5b/games")
READS_T5 = os.path.join(OUT, "t5/reads_add.pt")
# The edit's head units, per rule (task 5's and 5b's ``ADD_UNITS`` / ``HOLD_UNITS``).
UNITS = collections.OrderedDict((("hold", (49, 29)), ("release", (79, 90)), ("draw", (10, 21)),
                                 ("activated", (26, 28)), ("enters_uncast", (60, 94)), ("ambush", (104, 108))))
UNIT_LIST = [u for us in UNITS.values() for u in us]
READ_NAMES = ("class_cast", "end_empty", "cards_ambush", "declare_attackers", "cards_draw", "draw",
              "cards_activated", "activated")
SHIFT_CARDS = list(lab.EDIT["embedding_shift"]) + list(lab.EDIT["embedding_shift_added"]["cards"])
SHIFT_IDS = np.array([lab.CARD_ID[n] for n in SHIFT_CARDS], np.int64)
MIN_CAST_ROWS = 30
HELD_SHARE = 0.05
KL_PASS = lab.EDIT["limits"]["stage0"]["non_class_policy_kl_max"]
VALUE_PASS = 0.01
OTHER_CARD_PASS = 0.10
ZONE_BATTLEFIELD = lab.ENUMS["zone"].index("BATTLEFIELD")
ZONE_HAND = lab.ENUMS["zone"].index("HAND")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="stage", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--only", nargs="*", default=["evalset", "games", "sculpt"])
    c.add_argument("--workers", type=int, default=28)
    c.add_argument("--threads", type=int, default=1)
    sub.add_parser("analyze")
    sub.add_parser("report")
    args = ap.parse_args()
    if args.stage == "collect":
        stage_collect(args)
    elif args.stage == "analyze":
        stage_analyze()
    else:
        stage_report()


# ── per-decision features ─────────────────────────────────────────────────────────────────────

def decision_features(x):
    """{name: [B]} of an expanded batch (numpy): ``game_turn`` (the game's turn number, from 1: the turn token
    counts from 0), ``on_play`` (1 the deciding seat went first in this game, 0 it did not, -1 before the first
    turn), ``mandatory`` (the turn token's
    mandatory-choice enum), own / opponent's lands, creatures and other permanents on the battlefield, ``life_own``,
    ``life_opp``, ``hand_own``; ``class_token`` (a class card on any token), ``class_hand`` (a class card in the
    deciding seat's hand), ``shift_token`` / ``shift_row`` (bit i: ``SHIFT_CARDS[i]`` on any token / on a menu
    row; the tokens include the knowledge tables' decklist cards, so ``class_token`` and ``shift_token`` hold
    for nearly every decision of a deck with such a card), ``opp_top_card`` / ``opp_top_kind`` (the opponent's first stack token's card and stack kind, -1 none)."""
    tt, tc, tn, mask = x["tok_type"], x["tok_cat"], x["tok_num"], x["tok_mask"]
    b = tt.shape[0]
    bi = np.arange(b)
    tpos = np.argmax((tt == lab.T_TURN) & mask, 1)
    turn = np.rint(np.expm1(tn[bi, tpos, lab.numslot("turn", "turn")])).astype(np.int64) + 1
    acol, aoff = lab.catslot("turn", "active_rel")
    active = tc[bi, tpos, acol] - aoff - 1
    scol, soff = lab.catslot("turn", "step")
    mcol, moff = lab.catslot("turn", "mandatory")
    on_play = np.where(tc[bi, tpos, scol] - soff - 1 >= 0, ((turn % 2 == 1) == (active == lab.SELF)).astype(np.int64),
                       -1)
    zc, zo = lab.catslot("object", "zone")
    cc, co = lab.catslot("object", "controller_rel")
    oc, oo = lab.catslot("object", "owner_rel")
    obj = (tt == lab.T_OBJ) & mask
    zone = tc[:, :, zc] - zo - 1
    ctrl = tc[:, :, cc] - co - 1
    owner = tc[:, :, oc] - oo - 1
    bf = obj & (zone == ZONE_BATTLEFIELD)
    creature = tn[:, :, lab.numslot("object", "types:Creature")] > 0
    land = tn[:, :, lab.numslot("object", "types:Land")] > 0
    card0 = x["tok_card"][:, :, 0]
    cls0 = rules.CLASS[rules.card_index(card0)]
    out = {"game_turn": turn, "on_play": on_play, "mandatory": tc[bi, tpos, mcol] - moff - 1}
    for side, rel in (("own", lab.SELF), ("opp", lab.OPPONENT)):
        mine = bf & (ctrl == rel)
        out[side + "_lands"] = (mine & land).sum(1)
        out[side + "_creatures"] = (mine & creature).sum(1)
        out[side + "_other_perms"] = (mine & ~land & ~creature).sum(1)
    pc, po = lab.catslot("player", "player_rel")
    pl = (tt == lab.TYPES["player"]["id"]) & mask
    prel = tc[:, :, pc] - po - 1
    life = tn[:, :, lab.numslot("player", "life")]
    life = np.sign(life) * np.expm1(np.abs(life))
    hand = np.expm1(tn[:, :, lab.numslot("player", "hand")])
    for side, rel in (("own", lab.SELF), ("opp", lab.OPPONENT)):
        m = pl & (prel == rel)
        out["life_" + side] = np.rint(np.where(m, life, 0).sum(1)).astype(np.int64)
    out["hand_own"] = np.rint(np.where(pl & (prel == lab.SELF), hand, 0).sum(1)).astype(np.int64)
    cards = x["tok_card"]
    out["class_token"] = (rules.CLASS[rules.card_index(cards)] & mask[:, :, None]).any((1, 2))
    out["class_hand"] = (obj & (zone == ZONE_HAND) & (owner == lab.SELF) & cls0).any(1)
    on_tok = (cards[:, :, :, None] == SHIFT_IDS) & mask[:, :, None, None]
    out["shift_token"] = (on_tok.any((1, 2)) * (1 << np.arange(len(SHIFT_IDS)))).sum(1).astype(np.int64)
    at = x["act_tok"]
    row_card = cards[bi[:, None], at, 0]
    on_row = (row_card[:, :, None] == SHIFT_IDS) & x["act_mask"][:, :, None]
    out["shift_row"] = (on_row.any(1) * (1 << np.arange(len(SHIFT_IDS)))).sum(1).astype(np.int64)
    sc, so = lab.catslot("stack", "controller_rel")
    kc, ko = lab.catslot("stack", "kind")
    stk = (tt == lab.T_STACK) & mask & (tc[:, :, sc] - so - 1 == lab.OPPONENT)
    first = np.argmax(stk, 1)
    has = stk.any(1)
    out["opp_top_card"] = np.where(has, card0[bi, first], -1)
    out["opp_top_kind"] = np.where(has, tc[bi, first, kc] - ko - 1, -1)
    return out


# ── the forward ───────────────────────────────────────────────────────────────────────────────

def load_nets(names=NET_NAMES):
    return [lab.load_model(NETS[n])[0] for n in names]


def unit_tensors(net):
    """(W [12, 1152], b [12], v [12]) of the edit's units on `net`'s head, ``UNIT_LIST`` order."""
    p = net.pointer
    u = torch.tensor(UNIT_LIST)
    return p.fc1.weight.detach()[u], p.fc1.bias.detach()[u], p.fc2.weight.detach()[0, u]


def read_tensors():
    r = torch.load(READS_T5, weights_only=False)["reads"]
    return torch.stack([r[k][0] for k in READ_NAMES]), torch.tensor([float(r[k][1]) for k in READ_NAMES])


@torch.no_grad()
def forward_items(nets, names, items, keep=None, diag=CANDIDATE):
    """Every network of `nets` (named `names`) over `items` (``head_inputs.Item``s); `keep(ctx, rows)` -> [B]
    bool selects decisions (default all). Per row: ``logit`` [R, n_nets], ``dec``, ``pos``, ``category``,
    ``card``, ``cast``, ``target``, ``kind``; per decision: ``value`` [D, n_nets], the context, extras and
    ``decision_features``. On the class cards' cast rows, from network `diag`'s own head inputs: ``diag_row``
    (row index), ``diag_pre`` [., 12] (``UNIT_LIST``), ``diag_reads`` [., len(READ_NAMES)]."""
    di_net = names.index(diag) if diag in names else None
    seen = {}
    hook = nets[di_net].pointer.register_forward_pre_hook(lambda mod, a: seen.update(args=a)) \
        if di_net is not None else None
    if di_net is not None:
        Wu, bu, _ = unit_tensors(nets[di_net])
        Wr, cr = read_tensors()
    per_row, per_dec = collections.defaultdict(list), collections.defaultdict(list)
    n_dec = n_row = 0
    try:
        for it in items:
            ctx, rows = dict(it.ctx), dict(it.rows)
            sel = np.ones(len(ctx["step"]), bool) if keep is None else np.asarray(keep(ctx, rows), bool)
            if not sel.any():
                continue
            idx = np.nonzero(sel)[0]
            inputs = [t[torch.from_numpy(idx)] for t in it.inputs]
            x = {k: t.numpy() for k, t in zip(E.INPUTS, inputs)}
            ctx = {k: np.asarray(v)[idx] for k, v in ctx.items()}
            rows = {k: np.asarray(v)[idx] for k, v in rows.items()}
            extra = {k: np.asarray(v)[idx] for k, v in it.extra.items()}
            outs = [net(*inputs, aux=False) for net in nets]
            m = x["act_mask"]
            di, ri = np.nonzero(m)
            per_row["logit"].append(np.stack([o["logits"][di, ri].float().numpy() for o in outs], 1))
            per_row["dec"].append(di + n_dec)
            per_row["pos"].append(ri.astype(np.int16))
            for k in ("category", "card", "cast", "target", "kind"):
                per_row[k].append(rows[k][di, ri])
            per_dec["value"].append(np.stack([o["value"].float().numpy().reshape(len(idx)) for o in outs], 1))
            per_dec["menu"].append(m.sum(1))
            for k, v in ctx.items():
                per_dec[k].append(v)
            for k, v in extra.items():
                per_dec[k].append(v)
            for k, v in decision_features(x).items():
                per_dec["f_" + k].append(v)
            if di_net is not None:
                cls = rows["cast"][di, ri] & rules.CLASS[rules.card_index(rows["card"][di, ri])]
                if cls.any():
                    X = head_input(nets[di_net], seen["args"], di[cls], ri[cls])
                    per_row["diag_row"].append(np.nonzero(cls)[0] + n_row)
                    per_row["diag_pre"].append((X @ Wu.t() + bu).numpy())
                    per_row["diag_reads"].append((X @ Wr.t() + cr).numpy())
            n_dec += len(idx)
            n_row += len(di)
    finally:
        if hook is not None:
            hook.remove()
    if not n_dec:
        return None
    st = {k: np.concatenate(v) for k, v in per_row.items()}
    st.update({k: np.concatenate(v) for k, v in per_dec.items()})
    return st


def head_input(net, args, di, ri):
    """[R, 1152] the pointer head's input ``[row, g, row·g, src, ctx, src·ctx]`` of rows (di, ri), from its
    forward pre-hook's arguments (``head_inputs.collect``'s construction)."""
    x, g, act_tok, act_mask, rel, rel_mask = args
    b, a = act_tok.shape
    row_state = x.gather(1, act_tok.unsqueeze(-1).expand(b, a, x.shape[2]))
    link, ctx_tok = M.link_tokens(act_tok, act_mask, rel, rel_mask, x.shape[1], net.pointer.row_rel,
                                  net.pointer.ctx_rel)
    src = M.linked_states(x, link)
    cx = M.linked_states(x, ctx_tok.unsqueeze(1))[:, 0]
    di_t, ri_t = torch.from_numpy(di), torch.from_numpy(ri)
    r, s = row_state[di_t, ri_t].float(), src[di_t, ri_t].float()
    gg, c = g[di_t].float(), cx[di_t].float()
    return torch.cat([r, gg, r * gg, s, c, s * c], 1)


def join(parts):
    """Collections as one, each one's decisions after the previous ones'."""
    parts = [p for p in parts if p is not None]
    n_dec = np.concatenate([[0], np.cumsum([len(p["menu"]) for p in parts])])
    n_row = np.concatenate([[0], np.cumsum([len(p["dec"]) for p in parts])])
    out = {}
    keys = list(dict.fromkeys(k for p in parts for k in p))
    for k in keys:
        vals = []
        for i, p in enumerate(parts):
            if k not in p:
                if not k.startswith("diag_"):
                    raise KeyError(k)
                continue                       # a part with no class cast row has no diagnosed rows
            v = p[k]
            if k == "dec":
                v = v + n_dec[i]
            elif k == "diag_row":
                v = v + n_row[i]
            vals.append(v)
        out[k] = np.concatenate(vals)
    out["row_off"] = np.concatenate([[0], np.cumsum(out["menu"])]).astype(np.int64)
    return out


# ── sources ───────────────────────────────────────────────────────────────────────────────────

def match_name(path):
    return os.path.basename(os.path.dirname(path))


def held_out_files(games_dir):
    files = sorted(glob.glob(os.path.join(games_dir, "*", "*.rmtraj")))
    return [f for f in files if HI.match_split(match_name(f)) == 1]


_WORKER = {}


def _job(job):
    kind, payload, offset, threads, keep_name, names = job
    torch.set_num_threads(threads)
    if names not in _WORKER:
        _WORKER[names] = load_nets(names)
    nets = _WORKER[names]
    keep = KEEPS[keep_name]
    if kind == "evalset":
        import evalset
        items = HI.evalset_batches(evalset.load(), np.asarray(payload, np.int64))
    else:
        items = HI.trajectory_batches(payload, match_name, log_every=0)
    st = forward_items(nets, list(names), items, keep)
    if st is not None and kind != "evalset":
        st["file"] = st["file"] + offset
        st.pop("match", None)
    return st


def keep_class_cast(ctx, rows):
    """Decisions with a class card's cast row at a priority decision."""
    return (rows["cast"] & rules.CLASS[rules.card_index(rows["card"])]).any(1) & ctx["priority_decision"]


KEEPS = {"all": None, "class_cast": keep_class_cast}


def run_jobs(jobs, workers):
    import multiprocessing as mp
    t0 = time.time()
    parts = []
    with mp.get_context("spawn").Pool(workers) as pool:
        for i, st in enumerate(pool.imap(_job, jobs)):
            parts.append(st)
            print("  part %d / %d done  %.0fs" % (i + 1, len(jobs), time.time() - t0), flush=True)
    return join(parts)


def collect_files(files, workers, threads, keep="all", parts=None, names=NET_NAMES):
    """The forward of networks `names` over the eligible decisions of episode `files` that `keep` selects
    (``file`` indexes `files`)."""
    parts = parts or min(len(files), workers * 4)
    sizes = np.array([os.path.getsize(f) for f in files], np.float64)
    # Cut by bytes, so the parts take about the same time.
    cuts = np.unique(np.searchsorted(np.cumsum(sizes), np.linspace(0, sizes.sum(), parts + 1)[1:-1]))
    cuts = np.concatenate([[0], cuts, [len(files)]]).astype(int)
    jobs = [("traj", files[a:b], int(a), threads, keep, tuple(names)) for a, b in zip(cuts[:-1], cuts[1:]) if b > a]
    st = run_jobs(jobs, workers)
    st["files"] = list(files)
    st["match_names"] = [match_name(f) for f in files]
    return st


def stage_collect(args):
    os.makedirs(T6, exist_ok=True)
    for name in args.only:
        t0 = time.time()
        if name == "games_diag":
            add_diag("games", args)
            continue
        if name == "evalset":
            import evalset
            es = evalset.load()
            allidx = np.unique(np.concatenate([es.data["subsets"][k] for k in evalset.SUBSETS]))
            test = allidx[es.table["split"][allidx] == 1]
            cuts = np.linspace(0, len(test), args.workers * 4 + 1).astype(int)
            jobs = [("evalset", test[a:b], 0, args.threads, "all", NET_NAMES) for a, b in zip(cuts[:-1], cuts[1:]) if b > a]
            st = run_jobs(jobs, min(args.workers, 14))
        else:
            files = held_out_files(GAMES_T5 if name == "games" else GAMES_T5B)
            print("%s: %d held-out episode files" % (name, len(files)), flush=True)
            st = collect_files(files, args.workers, args.threads)
        st["nets"] = list(NET_NAMES)
        path = os.path.join(T6, "fwd_%s.pt" % name)
        torch.save(st, path)
        print("%s: %d decisions, %d rows, %d diagnosed rows; wrote %s  %.0fs" % (
            name, len(st["menu"]), len(st["dec"]), len(st.get("diag_row", [])), path, time.time() - t0), flush=True)


def add_diag(name, args):
    """The ``diag_*`` arrays of an earlier collection of set `name` taken again: ``CANDIDATE`` alone over the
    decisions with a class cast row, matched to the collection's rows by (file, episode step, menu position)."""
    path = os.path.join(T6, "fwd_%s.pt" % name)
    st = torch.load(path, weights_only=False)
    files = st["files"]
    d = collect_files(files, args.workers, args.threads, keep="class_cast", names=(CANDIDATE,))
    key = {(int(f), int(s), int(p)): r for r, (f, s, p) in enumerate(zip(st["file"][st["dec"]], st["ep_step"][st["dec"]],
                                                                         st["pos"]))}
    rows = np.array([key[(int(d["file"][d["dec"][r]]), int(d["ep_step"][d["dec"][r]]), int(d["pos"][r]))]
                     for r in d["diag_row"]], np.int64)
    if not np.array_equal(st["card"][rows], d["card"][d["diag_row"]]) or \
            np.abs(st["logit"][rows, NET_NAMES.index(CANDIDATE)] - d["logit"][d["diag_row"], 0]).max() > 1e-4:
        raise RuntimeError("the diagnosed rows do not match the collection's")
    st["diag_row"], st["diag_pre"], st["diag_reads"] = rows, d["diag_pre"], d["diag_reads"]
    torch.save(st, path)
    print("%s: %d diagnosed rows added; wrote %s" % (name, len(rows), path), flush=True)


# ── analysis: shared ──────────────────────────────────────────────────────────────────────────

def load_fwd(name):
    """A collection written by ``collect`` (or ``t6_sculpt.py collect``), with the fields ``derive`` adds."""
    st = torch.load(os.path.join(T6, "fwd_%s.pt" % name), weights_only=False)
    derive(st)
    return st


def derive(st):
    """Adds ``n_dec``, ``turn1`` (the game's turn from 1), ``on_play1``, ``cls_cast`` (a class card's cast row),
    ``has_cls_cast`` (per decision), ``pass_row`` (per decision, -1 none), ``dcat`` (``decision_category``),
    ``diag_of_row`` (per row, its index in the ``diag_*`` arrays, -1 none)."""
    n = len(st["menu"])
    st["n_dec"] = n
    turn = st["f_game_turn"] if "f_game_turn" in st else st["f_turn"] + 1
    st["turn1"] = turn
    st["on_play1"] = np.where(st["step"] >= 0, ((turn % 2 == 1) == (st["active"] == lab.SELF)).astype(np.int64), -1)
    st["cls_cast"] = st["cast"].astype(bool) & rules.CLASS[rules.card_index(st["card"])]
    st["has_cls_cast"] = np.bincount(st["dec"], weights=st["cls_cast"], minlength=n) > 0
    pr = np.full(n, -1, np.int64)
    m = st["category"] == rules.CAT_PASS
    pr[st["dec"][m]] = np.nonzero(m)[0]
    st["pass_row"] = pr
    st["dcat"] = decision_category(st)
    dr = np.full(len(st["dec"]), -1, np.int64)
    if "diag_row" in st:
        dr[st["diag_row"]] = np.arange(len(st["diag_row"]))
    st["diag_of_row"] = dr


def decision_category(st):
    """Per decision: ``PRIORITY`` (a priority decision), else the turn token's mandatory choice when there is one,
    else the category of the menu's first row."""
    cats = lab.ENUMS["action_category"]
    mand = lab.ENUMS["mandatory_choice"]
    first = st["category"][st["row_off"][:-1]]
    out = []
    for p, mc, c in zip(st["priority_decision"], st["f_mandatory"], first):
        if p:
            out.append("PRIORITY")
        elif 0 < mc < len(mand):
            out.append(mand[mc])
        else:
            out.append(cats[c] if 0 <= c < len(cats) else "?")
    return np.array(out)


def argmax_rows(logit, st):
    """[D] each decision's highest-logit row (rows of a decision are contiguous, in ``row_off``)."""
    order = np.lexsort((-logit, st["dec"]))
    return order[st["row_off"][:-1]]


def view(st, j, ref=0):
    """Network `j` against network `ref` on a collection: per row ``delta`` (logit change), ``lg0`` / ``lg1``; per
    decision ``kl`` (KL(ref || j)), ``flip`` (argmax row changed), ``dv`` (value change), ``am0`` / ``am1``."""
    lg0, lg1 = st["logit"][:, ref].astype(np.float64), st["logit"][:, j].astype(np.float64)
    n = st["n_dec"]
    am0, am1 = argmax_rows(lg0, st), argmax_rows(lg1, st)
    return {"delta": lg1 - lg0, "lg0": lg0, "lg1": lg1, "kl": HI.kl_per_decision(lg0, lg1, st["dec"], n),
            "flip": am0 != am1, "am0": am0, "am1": am1,
            "dv": (st["value"][:, j] - st["value"][:, ref]).astype(np.float64)}


def cast_over_pass(st, v, rows):
    """(before, after, n): over `rows` whose decision has a pass row, the share whose logit is above the pass
    row's, on the reference and on the edit."""
    pr = st["pass_row"][st["dec"][rows]]
    ok = pr >= 0
    r, p = rows[ok], pr[ok]
    if not len(r):
        return None, None, 0
    return float(np.mean(v["lg0"][r] > v["lg0"][p])), float(np.mean(v["lg1"][r] > v["lg1"][p])), int(len(r))


def share(x):
    x = np.asarray(x)
    return float(x.mean()) if x.size else None


def pct(x, d=1):
    return "n/a" if x is None else "%.*f%%" % (d, 100 * x)


def sci(x):
    return "n/a" if x is None else "%.2e" % x


def card_name(c):
    return lab.VOCAB.get(int(c), "none" if c < 0 else str(c))


def card_types(c):
    names = ("Land", "Creature", "Artifact", "Enchantment", "Planeswalker", "Instant", "Sorcery", "Battle")
    t = [n for n in names if lab.card_type(n)[c]]
    if not rules.INSTANT_SPEED[c] and "Instant" not in t:
        t.append("sorcery-speed")
    elif rules.INSTANT_SPEED[c] and "Instant" not in t:
        t.append("flash")
    return "/".join(t)


def bucket(x, edges, labels):
    return np.array([labels[int(np.searchsorted(edges, v, side="right"))] for v in x])


# ── part A ────────────────────────────────────────────────────────────────────────────────────

def a1_non_class(st, v, sel):
    """Decisions `sel` (no class cast row): KL, flips, value change, by category and moment."""
    kl = v["kl"][sel]
    out = {"decisions": int(sel.sum()), "kl_mean": share(kl), "kl_p95": float(np.percentile(kl, 95)),
           "kl_p99": float(np.percentile(kl, 99)), "kl_max": float(kl.max()), "flip_rate": share(v["flip"][sel]),
           "value_abs_mean": share(np.abs(v["dv"][sel])), "value_abs_max": float(np.abs(v["dv"][sel]).max())}
    for key, labels in (("by_category", st["dcat"]), ("by_moment", np.array(rules.MOMENTS)[st["moment"]])):
        out[key] = {}
        for lab_ in np.unique(labels[sel]):
            m = sel & (labels == lab_)
            out[key][str(lab_)] = {"n": int(m.sum()), "kl_mean": share(v["kl"][m]), "flip_rate": share(v["flip"][m]),
                                   "kl_share": float(v["kl"][m].sum() / max(v["kl"][sel].sum(), 1e-30))}
    return out


def decision_labels(st, v):
    """Per decision, categorical features for the worst-decision comparison."""
    n = st["n_dec"]
    clsrow = np.bincount(st["dec"], weights=rules.CLASS[rules.card_index(st["card"])] & ~st["cast"].astype(bool),
                         minlength=n) > 0
    kinds = lab.ENUMS["stack_kind"]
    p0 = HI.softmax_per_decision(v["lg0"], st["dec"], n)
    p1 = HI.softmax_per_decision(v["lg1"], st["dec"], n)
    moved = np.abs(p1 - p0)
    top = np.lexsort((-moved, st["dec"]))[st["row_off"][:-1]]
    cats = np.array(lab.ENUMS["action_category"])
    return {
        "category": st["dcat"], "moment": np.array(rules.MOMENTS)[st["moment"]],
        "stack": np.where(st["stack"] > 0, "stack>0", "stack=0"),
        "opp_top": np.array(["none" if k < 0 else kinds[k] for k in st["f_opp_top_kind"]]),
        "class_card_in_hand": st["f_class_hand"].astype(bool).astype(str),
        "class_card_on_a_non_cast_row": clsrow.astype(str),
        "shift_card_on_a_row": (st["f_shift_row"] > 0).astype(str),
        "menu_size": bucket(st["menu"], [2, 4, 8], ["1", "2-3", "4-7", "8+"]),
        "turn": bucket(st["turn1"], [2, 4, 8], ["1", "2-3", "4-7", "8+"]),
        "opp_creatures": bucket(st["f_opp_creatures"], [1, 2], ["0", "1", "2+"]),
        "most_moved_row_category": cats[st["category"][top]],
        "most_moved_row_card": np.array([card_name(c) for c in st["card"][top]]),
        "argmax_flip": v["flip"].astype(str),
    }


def worst_features(st, v, sel, q=99.0):
    """The decisions of `sel` with KL at or above its `q`-th percentile against all of `sel`: per feature, the
    values over-represented among them (share among the worst, share among all)."""
    thr = np.percentile(v["kl"][sel], q)
    worst = sel & (v["kl"] >= thr)
    labels = decision_labels(st, v)
    out = {"threshold": float(thr), "n": int(worst.sum()), "kl_share": float(v["kl"][worst].sum() / v["kl"][sel].sum()),
           "features": {}}
    for k, lab_ in labels.items():
        vals, cnt_w = np.unique(lab_[worst], return_counts=True)
        rows = []
        for val, cw in zip(vals, cnt_w):
            sw = cw / worst.sum()
            sa = float(np.mean(lab_[sel] == val))
            rows.append({"value": str(val), "worst": float(sw), "all": sa, "count": int(cw)})
        rows.sort(key=lambda r: -r["worst"])
        out["features"][k] = rows[:8]
    cards = collections.Counter()
    cards_all = collections.Counter()
    for d in np.nonzero(sel)[0]:
        cs = set(st["card"][st["row_off"][d]:st["row_off"][d + 1]].tolist()) - {-1}
        cards_all.update(cs)
        if worst[d]:
            cards.update(cs)
    lift = []
    for c, k in cards.items():
        if k >= 5:
            lift.append({"card": card_name(c), "worst": k / worst.sum(), "all": cards_all[c] / sel.sum(), "count": k})
    lift.sort(key=lambda r: -(r["worst"] / max(r["all"], 1e-9)))
    out["menu_cards_by_lift"] = lift[:12]
    return out


def a2_class_rows(st, v):
    """Per (card, moment, kind) of the class cast rows at priority decisions: rows, mean change, share within 1
    of the rule's target, cast over pass before and after; the same pooled over the class per (moment, kind)."""
    rows = np.nonzero(st["cls_cast"] & (st["kind"] != rules.NONE))[0]
    dec = st["dec"][rows]
    out = {"per_card": {}, "class": {}}
    keys = np.stack([st["card"][rows], st["moment"][dec], st["kind"][rows]], 1)
    for key in np.unique(keys[:, 1:], axis=0):
        m = rows[(keys[:, 1] == key[0]) & (keys[:, 2] == key[1])]
        out["class"]["%s/%s" % (rules.MOMENTS[key[0]], rules.KINDS[key[1]])] = row_stats(st, v, m)
    for key in np.unique(keys, axis=0):
        m = rows[(keys[:, 0] == key[0]) & (keys[:, 1] == key[1]) & (keys[:, 2] == key[2])]
        out["per_card"]["%s|%s/%s" % (card_name(key[0]), rules.MOMENTS[key[1]], rules.KINDS[key[2]])] = row_stats(st, v, m)
    return out


def row_stats(st, v, m):
    d = v["delta"][m]
    b, a, n = cast_over_pass(st, v, m)
    return {"rows": int(len(m)), "mean": share(d), "within_1": share(np.abs(d - st["target"][m]) <= 1),
            "cop_before": b, "cop_after": a, "cop_rows": n}


def merge_row_stats(parts):
    """Row statistics of several sets as one (weighted by rows)."""
    out = {}
    for p in parts:
        for k, s in p.items():
            o = out.setdefault(k, {"rows": 0, "mean": 0.0, "within_1": 0.0, "cop_before": 0.0, "cop_after": 0.0,
                                   "cop_rows": 0})
            o["rows"] += s["rows"]
            o["mean"] += s["mean"] * s["rows"]
            o["within_1"] += s["within_1"] * s["rows"]
            o["cop_rows"] += s["cop_rows"]
            if s["cop_rows"]:
                o["cop_before"] += s["cop_before"] * s["cop_rows"]
                o["cop_after"] += s["cop_after"] * s["cop_rows"]
    for o in out.values():
        o["mean"] /= o["rows"]
        o["within_1"] /= o["rows"]
        if o["cop_rows"]:
            o["cop_before"] /= o["cop_rows"]
            o["cop_after"] /= o["cop_rows"]
        else:
            o["cop_before"] = o["cop_after"] = None
    return out


def flag_cards(per_card, cls, min_rows=20, gap=0.15, mean_gap=1.0):
    """Cards whose numbers in a (moment, kind) group are far from the class's: within-1 share more than `gap`
    away, or mean change more than `mean_gap` away, on at least `min_rows` rows."""
    out = []
    for k, s in per_card.items():
        card, mk = k.split("|")
        c = cls.get(mk)
        if c is None or s["rows"] < min_rows:
            continue
        if abs(s["within_1"] - c["within_1"]) > gap or abs(s["mean"] - c["mean"]) > mean_gap:
            out.append({"card": card, "group": mk, "rows": s["rows"], "within_1": s["within_1"],
                        "class_within_1": c["within_1"], "mean": s["mean"], "class_mean": c["mean"],
                        "cop_after": s["cop_after"], "class_cop_after": c["cop_after"]})
    return out


def a3_shift(st, v):
    """Per shifted card: its cast rows' change, KL on decisions where it has a menu row (``kl_mean``: those with no
    class cast row, whose change the rules intend; ``kl_mean_all``: all of them), cast over pass."""
    out = {}
    for i, name in enumerate(SHIFT_CARDS):
        cid = SHIFT_IDS[i]
        rows = np.nonzero(st["cast"].astype(bool) & (st["card"] == cid))[0]
        on = np.zeros(st["n_dec"], bool)
        on[st["dec"][st["card"] == cid]] = True
        d = v["delta"][rows]
        b, a, n = cast_over_pass(st, v, rows)
        out[name] = {"cast_rows": int(len(rows)), "within_0.25": share(np.abs(d) <= 0.25), "below_-1": share(d < -1),
                     "mean": share(d), "decisions_with_a_row": int(on.sum()), "kl_mean_all": share(v["kl"][on]),
                     "decisions_no_class_cast": int((on & ~st["has_cls_cast"]).sum()),
                     "kl_mean": share(v["kl"][on & ~st["has_cls_cast"]]),
                     "flip_rate": share(v["flip"][on & ~st["has_cls_cast"]]), "cop_before": b, "cop_after": a,
                     "cop_rows": n}
    return out


def a4_counts(st, v):
    """Per non-class card, over its cast rows at priority decisions: rows, moved by more than 1 (raw: up, down;
    relative to the decision's pass row: either way)."""
    rows = np.nonzero(st["cast"].astype(bool) & (st["card"] >= 0) & ~rules.CLASS[rules.card_index(st["card"])] &
                      st["priority_decision"][st["dec"]])[0]
    pr = st["pass_row"][st["dec"][rows]]
    d = v["delta"][rows]
    rel = np.where(pr >= 0, d - v["delta"][np.maximum(pr, 0)], np.nan)
    out = {}
    for c in np.unique(st["card"][rows]):
        m = st["card"][rows] == c
        r = rel[m]
        out[int(c)] = {"rows": int(m.sum()), "up": int((d[m] > 1).sum()), "down": int((d[m] < -1).sum()),
                       "rel_rows": int((~np.isnan(r)).sum()), "rel_moved": int((np.abs(r[~np.isnan(r)]) > 1).sum()),
                       "abs_sum": float(np.abs(d[m]).sum())}
    return out


def a4_summary(counts_list):
    tot = {}
    for counts in counts_list:
        for c, s in counts.items():
            o = tot.setdefault(c, {k: 0 for k in s})
            for k in s:
                o[k] += s[k]
    cards = []
    for c, s in tot.items():
        if s["rows"] < MIN_CAST_ROWS:
            continue
        cards.append({"card": card_name(c), "id": c, "type": card_types(c), "sorcery_speed": not rules.INSTANT_SPEED[c],
                      "rows": s["rows"], "moved": (s["up"] + s["down"]) / s["rows"], "up": s["up"] / s["rows"],
                      "down": s["down"] / s["rows"], "rel_moved": s["rel_moved"] / s["rel_rows"] if s["rel_rows"] else None,
                      "mean_abs": s["abs_sum"] / s["rows"]})
    cards.sort(key=lambda r: -r["moved"])
    held = [r for r in cards if r["sorcery_speed"] and r["down"] > HELD_SHARE]
    return {"cards": len(cards), "above_10pct": [r for r in cards if r["moved"] > OTHER_CARD_PASS],
            "worst15": cards[:15], "sorcery_speed_cards": sum(r["sorcery_speed"] for r in cards),
            "sorcery_speed_held": held, "sorcery_speed_max_down": max([r["down"] for r in cards if r["sorcery_speed"]],
                                                                      default=None),
            "worst15_relative": sorted(cards, key=lambda r: -(r["rel_moved"] or 0))[:15]}


def a5_class_noncast(st, v):
    """Class cards' non-cast rows: per category the share moved by more than 0.25; the decisions holding them that
    offer no class cast row (``decisions``; ``decisions_all`` with those): argmax flips, KL, and the spread of the
    change over each decision's rows (max - min)."""
    cls = rules.CLASS[rules.card_index(st["card"])] & ~st["cast"].astype(bool)
    rows = np.nonzero(cls)[0]
    n = st["n_dec"]
    dmax = np.full(n, -np.inf)
    dmin = np.full(n, np.inf)
    np.maximum.at(dmax, st["dec"], v["delta"])
    np.minimum.at(dmin, st["dec"], v["delta"])
    spread = dmax - dmin
    cats = lab.ENUMS["action_category"]
    out = {}
    for c in np.unique(st["category"][rows]):
        m = rows[st["category"][rows] == c]
        decs = np.unique(st["dec"][m])
        moved_dec = np.unique(st["dec"][m[np.abs(v["delta"][m]) > 0.25]])
        all_decs = decs
        decs = decs[~st["has_cls_cast"][decs]]              # a class cast row's own change is the rules'
        moved_dec = moved_dec[~st["has_cls_cast"][moved_dec]]
        out[cats[c]] = {"rows": int(len(m)), "moved_0.25": share(np.abs(v["delta"][m]) > 0.25),
                        "mean_abs": share(np.abs(v["delta"][m])), "decisions_all": int(len(all_decs)),
                        "decisions": int(len(decs)),
                        "decisions_moved": int(len(moved_dec)),
                        "spread_gt_0.25": share(spread[decs] > 0.25), "flips": int(v["flip"][decs].sum()),
                        "flips_in_moved": int(v["flip"][moved_dec].sum()), "kl_mean": share(v["kl"][decs])}
    return out


def part_a(sets):
    """Part A over the collections `sets` ({"evalset": st, "games": st})."""
    out = {"nets": list(EDITS), "sets": {k: {"decisions": int(s["n_dec"]), "rows": int(len(s["dec"]))}
                                         for k, s in sets.items()}}
    for net in EDITS:
        j = NET_NAMES.index(net)
        r = {"a1": {}, "a1_worst": {}, "a2": {}, "a3": {}, "a5": {}}
        a4 = []
        a2_parts, a2_cls = [], []
        for name, st in sets.items():
            v = view(st, j)
            sel = ~st["has_cls_cast"]
            r["a1"][name] = a1_non_class(st, v, sel)
            if name == "evalset":
                g = sel & st["in_general"].astype(bool)
                r["a1"]["evalset_general"] = a1_non_class(st, v, g)
            r["a1_worst"][name] = worst_features(st, v, sel)
            r["a1"][name]["all_decisions"] = {"kl_mean": share(v["kl"]), "value_abs_mean": share(np.abs(v["dv"])),
                                              "flip_rate": share(v["flip"])}
            a2 = a2_class_rows(st, v)
            r["a2"][name] = a2
            a2_parts.append(a2["per_card"])
            a2_cls.append(a2["class"])
            r["a3"][name] = a3_shift(st, v)
            a4.append(a4_counts(st, v))
            r["a5"][name] = a5_class_noncast(st, v)
        pc, cl = merge_row_stats(a2_parts), merge_row_stats(a2_cls)
        r["a2"]["both"] = {"per_card": pc, "class": cl, "flags": flag_cards(pc, cl)}
        r["a4"] = a4_summary(a4)
        out[net] = r
        print("part A %s: mean KL on decisions with no class cast row %s; other cards above 10%%: %d" % (
            net, ", ".join("%s %.2e" % (k, x["kl_mean"]) for k, x in r["a1"].items()), len(r["a4"]["above_10pct"])),
            flush=True)
    return out


# ── part C ────────────────────────────────────────────────────────────────────────────────────

PAIR_READS = {"release": ("class_cast", "end_empty"), "ambush": ("cards_ambush", "declare_attackers")}
AIM = {"release": 2.0, "ambush": -1.0}


def set_labels(name, st):
    """Per decision, what tells a set's decisions apart: the set's own (template, mode; matchup group) and the
    common ones (seat, on the play, turn, battlefield)."""
    mn = np.array(st.get("match_names", [""]))[st["file"]] if "file" in st else np.array([""] * st["n_dec"])
    out = {"seat": np.array(["A", "B"])[np.clip(st["seat"], 0, 1)] if "seat" in st else None,
           "on_play": np.where(st["on_play1"] == 1, "play", np.where(st["on_play1"] == 0, "draw", "?")),
           "turn": bucket(st["turn1"], [2, 3, 4, 5, 7, 9, 13], ["01", "02", "03", "04", "05-06", "07-08", "09-12",
                                                                "13+"]),
           "stack": bucket(st["stack"], [1, 2], ["0", "1", "2+"]),
           "opp_lands": bucket(st["f_opp_lands"], [2, 3, 4, 5], ["0-1", "2", "3", "4", "5+"]),
           "opp_other_perms": bucket(st["f_opp_other_perms"], [1], ["0", "1+"]),
           "own_lands": bucket(st["f_own_lands"], [2, 3, 4, 5], ["0-1", "2", "3", "4", "5+"]),
           "own_creatures": bucket(st["f_own_creatures"], [1, 2], ["0", "1", "2+"]),
           "opp_creatures": bucket(st["f_opp_creatures"], [1, 2], ["0", "1", "2+"]),
           "own_other_perms": bucket(st["f_own_other_perms"], [1], ["0", "1+"]),
           "hand_own": bucket(st["f_hand_own"], [3, 5, 7], ["0-2", "3-4", "5-6", "7+"]),
           "life_own": bucket(st["f_life_own"], [10, 16], ["<10", "10-15", "16+"])}
    if name == "sculpt":
        out["template"] = np.array([m.split("__")[0] for m in mn])
        out["mode"] = np.array([m.split("__")[1] if "__" in m else "" for m in mn])
    elif name == "games":
        out["group"] = np.array([m.split("__")[0] for m in mn])
    elif name == "partB":
        out["template"] = np.array([m.split("__")[0] + "/" + m.split("__")[1] for m in mn])
        out["mode"] = np.array([m.split("__")[2] for m in mn])
        out["holder"] = np.array(st["holder_of_file"])[st["file"]]
    return {k: v for k, v in out.items() if v is not None}


def part_c(sets):
    """Release rows (net >= +2) and ambush rows (net >= -1) of ``hold2-full`` against ``attn-shift`` per set, broken
    down by what differs between the sets; the pair's reads and output on ``hold2-full``'s head inputs."""
    full, ash, une = (NET_NAMES.index(n) for n in (CANDIDATE, "attn-shift", "unedited"))
    _, _, vu = unit_tensors(lab.load_model(NETS[CANDIDATE])[0])
    out = {}
    for rule, kind in (("release", rules.RELEASE), ("ambush", rules.EX_AMBUSH)):
        units = [UNIT_LIST.index(u) for u in UNITS[rule]]
        r1, r2 = (READ_NAMES.index(k) for k in PAIR_READS[rule])
        res = {}
        for name, st in sets.items():
            rows = np.nonzero(st["kind"] == kind)[0]
            if not len(rows):
                continue
            net = st["logit"][rows, full] - st["logit"][rows, ash]
            ok = net >= AIM[rule]
            dec = st["dec"][rows]
            labels = set_labels(name, st)
            labels["card"] = np.array([card_name(c) for c in st["card"]])
            di = st["diag_of_row"][rows]
            pre = st["diag_pre"][di][:, units]
            pair = (Fn.gelu(torch.from_numpy(pre)) * vu[units]).sum(1).numpy()
            hold = (Fn.gelu(torch.from_numpy(st["diag_pre"][di][:, :2])) * vu[:2]).sum(1).numpy()
            rd = st["diag_reads"][di]
            s = {"rows": int(len(rows)), "ok": share(ok), "mean_net": share(net),
                 "net_vs_unedited_mean": share(st["logit"][rows, full] - st["logit"][rows, une]),
                 "pair_out_mean": share(pair), "hold_out_mean": share(hold),
                 "read1": {"ok": quant(rd[ok, r1]), "fail": quant(rd[~ok, r1])},
                 "read2": {"ok": quant(rd[ok, r2]), "fail": quant(rd[~ok, r2])},
                 "fail_read1_below_1": share(rd[~ok, r1] < 1), "fail_read2_below_1": share(rd[~ok, r2] < 1),
                 "fail_both_below_1": share((rd[~ok, r1] < 1) & (rd[~ok, r2] < 1)),
                 "fail_sum_below_1.49": share(rd[~ok, r1] + rd[~ok, r2] < 1.49), "by": {}}
            for k, lab_ in labels.items():
                lv = lab_[rows] if k == "card" else lab_[dec]
                s["by"][k] = {}
                for val in np.unique(lv):
                    m = lv == val
                    s["by"][k][str(val)] = {"rows": int(m.sum()), "ok": share(ok[m]), "read1": share(rd[m, r1]),
                                           "read2": share(rd[m, r2])}
            s["by_card"] = {}
            for cname in np.unique(labels["card"][rows]):
                cm = labels["card"][rows] == cname
                if cm.sum() < 30:
                    continue
                s["by_card"][str(cname)] = {}
                for k, lab_ in labels.items():
                    if k == "card":
                        continue
                    lv = lab_[dec]
                    s["by_card"][str(cname)][k] = {str(val): {"rows": int((cm & (lv == val)).sum()),
                                                              "ok": share(ok[cm & (lv == val)])}
                                                   for val in np.unique(lv[cm])}
            res[name] = s
        out[rule] = res
    return out


def quant(x):
    x = np.asarray(x)
    if not x.size:
        return None
    return {"n": int(x.size), "p10": float(np.percentile(x, 10)), "p50": float(np.percentile(x, 50)),
            "p90": float(np.percentile(x, 90))}


def stage_analyze():
    t0 = time.time()
    sets = {k: load_fwd(k) for k in ("evalset", "games")}
    out = {"part_a": part_a(sets)}
    sc = load_fwd("sculpt")
    c_sets = {"sculpt": sc, "games": sets["games"]}
    if os.path.exists(os.path.join(T6, "fwd_partB.pt")):
        c_sets["partB"] = load_fwd("partB")
    out["part_c"] = part_c(c_sets)
    out["part_c_value_check"] = {k: {"value_abs_max_full_vs_attn_shift": float(np.abs(
        s["value"][:, NET_NAMES.index(CANDIDATE)] - s["value"][:, NET_NAMES.index("attn-shift")]).max())}
        for k, s in c_sets.items()}
    json.dump(out, open(os.path.join(T6, "stage0.json"), "w"), indent=1)
    print("wrote %s  %.0fs" % (os.path.join(T6, "stage0.json"), time.time() - t0), flush=True)


# ── report ────────────────────────────────────────────────────────────────────────────────────

SHIFT_LIMITS = lab.EDIT["limits"]["embedding_shift"]


def pass_lines(a, net=CANDIDATE):
    """[(line, number, pass)] of part A for `net`."""
    r = a[net]
    out = []
    for s in ("evalset", "evalset_general", "games"):
        x = r["a1"][s]
        out.append(("A1 mean KL(unedited ‖ edit), decisions with no class cast row, %s (n %d) ≤ %.2g" % (
            s, x["decisions"], KL_PASS), sci(x["kl_mean"]), x["kl_mean"] <= KL_PASS))
        out.append(("A1 mean |value change|, same decisions, %s ≤ %.2g" % (s, VALUE_PASS), "%.4f" % x["value_abs_mean"],
                    x["value_abs_mean"] <= VALUE_PASS))
    worst = max((s["moved"] for s in r["a4"]["worst15"]), default=0.0)
    out.append(("A4 no other card (≥ %d cast rows, %d cards) with more than 10%% of its cast rows moved by > 1" % (
        MIN_CAST_ROWS, r["a4"]["cards"]), "worst %s; %d above" % (pct(worst), len(r["a4"]["above_10pct"])),
        not r["a4"]["above_10pct"]))
    held = r["a4"]["sorcery_speed_held"]
    same = [x["card"] for x in held if any(y["card"] == x["card"] and abs(y["down"] - x["down"]) < 0.01
                                           for y in a["attn"]["a4"]["sorcery_speed_held"])]
    out.append(("A4 sorcery-speed cards held: cast rows down by > 1 on more than %s (a threshold of this report; "
                "the task sets none)" % pct(HELD_SHARE, 0),
                "%s; largest share down %s%s" % (", ".join("%s %s of %d" % (x["card"], pct(x["down"]), x["rows"])
                                                           for x in held) or "none",
                                                 pct(r["a4"]["sorcery_speed_max_down"]),
                                                 "; the same on `attn` (the attention edit): " + ", ".join(same)
                                                 if same else ""),
                not held))
    for s in ("evalset", "games"):
        bad = []
        worst_kl, worst_below = 0.0, 0.0
        for card, x in r["a3"][s].items():
            if x["cast_rows"]:
                worst_below = max(worst_below, x["below_-1"])
                if x["below_-1"] > SHIFT_LIMITS["flagged_max"]:
                    bad.append(card)
            if x["kl_mean"] is not None:
                worst_kl = max(worst_kl, x["kl_mean"])
                if x["kl_mean"] > SHIFT_LIMITS["policy_kl_max"]:
                    bad.append(card + " (KL)")
        attn_bad = [c for c in bad if c.endswith("(KL)") and
                    (a["attn"]["a3"][s][c[:-5]]["kl_mean"] or 0) > SHIFT_LIMITS["policy_kl_max"]]
        out.append(("A3 shifted cards, %s: per card, cast rows below −1 ≤ %s and KL on the decisions with its row (no "
                    "class cast row) ≤ %.2g (hold2.json limits.embedding_shift; no stage-0 limit)" % (
                        s, pct(SHIFT_LIMITS["flagged_max"], 0), SHIFT_LIMITS["policy_kl_max"]),
                    "worst below −1 %s, worst KL %s%s%s" % (
                        pct(worst_below), sci(worst_kl), "; failing: " + ", ".join(bad) if bad else "",
                        "; of these already on `attn` (the attention edit): " + ", ".join(attn_bad) if attn_bad else ""),
                    not bad))
    return out


def stage_report():
    s0 = json.load(open(os.path.join(T6, "stage0.json")))
    pb_path = os.path.join(T6, "partB.json")
    pb = json.load(open(pb_path)) if os.path.exists(pb_path) else None
    a, c = s0["part_a"], s0["part_c"]
    L = ["# hold2 task 6 (stage 0): the edit against the unedited network", ""]
    L += ["Measurement only: no weight changed, nothing fitted. Every number of parts A and C comes from real forwards "
          "of the six networks (`t6_stage0.py collect`) on the same recorded states, except the read and unit values "
          "of part C, which are computed from `hold2-full`'s own head inputs taken in that forward. Part B's cast rates "
          "are real played games (`played`) and real forwards on their recorded states (`re-scored`).", ""]
    L += ["## Pass lines, `hold2-full`", "", "| line | number | pass |", "|---|---|---|"]
    for line, num, ok in pass_lines(a):
        L.append("| %s | %s | %s |" % (line, num, "pass" if ok else "**FAIL**"))
    if pb is not None:
        for t, r in pb["templates"].items():
            s = r["summary"]
            for k in ("link", "release", "elsewhere", "negatives_held_moment"):
                if not s.get(k):
                    continue
                ra = s[k]["rescored_all_states"]
                L.append("| B %s, %s: cast rate re-scored on all recorded states (n %d): unedited → hold2-full | %s → %s "
                         "| %s |" % (t, k, s[k]["decisions"], pct(ra["unedited"]), pct(ra["hold2-full"]),
                                     b_verdict(k, ra)))
    L.append("")
    notes = os.path.join(T6, "notes.md")
    if os.path.exists(notes):
        L += [open(notes).read().rstrip(), ""]
    L += part_a_md(a)
    if pb is not None:
        L += part_b_md(pb)
    L += part_c_md(c, s0.get("part_c_value_check"))
    open(os.path.join(T6, "report.md"), "w").write("\n".join(L) + "\n")
    json.dump({"stage0": s0, "partB": pb, "pass_lines": [{"line": l, "number": n, "pass": bool(p)}
                                                         for l, n, p in pass_lines(a)]},
              open(os.path.join(T6, "report.json"), "w"), indent=1)
    print("wrote %s and report.json" % os.path.join(T6, "report.md"), flush=True)


def b_verdict(k, ra):
    """Part B's three expectations: at a link moment like the unedited network (within 15 points), at the
    release moment more casting, elsewhere and at the negatives' held moments less."""
    u, f = ra["unedited"], ra["hold2-full"]
    if u is None or f is None:
        return "n/a"
    if k == "link":
        return "as unedited" if abs(f - u) <= 0.15 else ("**below unedited**" if f < u else "above unedited")
    if k == "release":
        return "more" if f > u else "**not more**"
    return "less" if f < u else "**not less**"


def part_a_md(a):
    L = ["## Part A: every edit against the unedited network (recorded held-out states)", ""]
    L += ["Sets: the evaluation set's test split (%d decisions; `evalset_general` its uniform sample) and every "
          "eligible decision of task 5's 320 held-out matches (%d decisions)." % (
              a["sets"]["evalset"]["decisions"], a["sets"]["games"]["decisions"]), ""]
    L += ["### A1. Decisions with no class cast row", "",
          "| edit | set | n | mean KL | p95 | p99 | max | argmax flips | mean |Δvalue| | max |Δvalue| | all decisions: mean KL |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for net in EDITS:
        for s in ("evalset", "evalset_general", "games"):
            x = a[net]["a1"][s]
            alld = x.get("all_decisions", {}).get("kl_mean")
            L.append("| %s | %s | %d | %s | %s | %s | %s | %s | %.4f | %.4f | %s |" % (
                net, s, x["decisions"], sci(x["kl_mean"]), sci(x["kl_p95"]), sci(x["kl_p99"]), sci(x["kl_max"]),
                pct(x["flip_rate"], 2), x["value_abs_mean"], x["value_abs_max"], sci(alld)))
    for s in ("games", "evalset"):
        x = a[CANDIDATE]["a1"][s]
        L += ["", "`hold2-full`, %s, by decision category (share of the KL in brackets):" % s, "",
              "| category | n | mean KL | flips | KL share |", "|---|---|---|---|---|"]
        for k, y in sorted(x["by_category"].items(), key=lambda kv: -kv[1]["kl_share"]):
            L.append("| %s | %d | %s | %s | %s |" % (k, y["n"], sci(y["kl_mean"]), pct(y["flip_rate"], 2),
                                                     pct(y["kl_share"])))
        L += ["", "by moment:", "", "| moment | n | mean KL | flips | KL share |", "|---|---|---|---|---|"]
        for k, y in x["by_moment"].items():
            L.append("| %s | %d | %s | %s | %s |" % (k, y["n"], sci(y["kl_mean"]), pct(y["flip_rate"], 2),
                                                     pct(y["kl_share"])))
        w = a[CANDIDATE]["a1_worst"][s]
        L += ["", "The worst 1%% (%d decisions, KL ≥ %s, %s of all the KL), %s: values over-represented (share among "
              "the worst / among all):" % (w["n"], sci(w["threshold"]), pct(w["kl_share"]), s), ""]
        for k, rows in w["features"].items():
            parts = ["%s %s / %s" % (r["value"], pct(r["worst"], 0), pct(r["all"], 0)) for r in rows[:5]]
            L.append("- %s: %s" % (k, "; ".join(parts)))
        L.append("- menu cards by lift: " + "; ".join("%s %s / %s" % (r["card"], pct(r["worst"], 0), pct(r["all"], 1))
                                                     for r in w["menu_cards_by_lift"][:8]))
    L += ["", "### A2. Class cast rows per card × moment × rule kind (both sets)", ""]
    for net in (CANDIDATE, "hold2-full-noshift", "hold2-holdonly"):
        b = a[net]["a2"]["both"]
        L += ["`%s`, the class pooled:" % net, "", "| moment/kind | rows | mean Δ | within 1 of target | cast over pass "
              "before | after |", "|---|---|---|---|---|---|"]
        for k, s in b["class"].items():
            L.append("| %s | %d | %+.2f | %s | %s | %s |" % (k, s["rows"], s["mean"], pct(s["within_1"]),
                                                             pct(s["cop_before"]), pct(s["cop_after"])))
        L.append("")
    b = a[CANDIDATE]["a2"]["both"]
    L += ["`hold2-full` per card (groups with ≥ 10 rows):", "", "| card | moment/kind | rows | mean Δ | within 1 | cop "
          "before | after |", "|---|---|---|---|---|---|---|"]
    for k, s in sorted(b["per_card"].items()):
        if s["rows"] >= 10:
            card, mk = k.split("|")
            L.append("| %s | %s | %d | %+.2f | %s | %s | %s |" % (card, mk, s["rows"], s["mean"], pct(s["within_1"]),
                                                                  pct(s["cop_before"]), pct(s["cop_after"])))
    L += ["", "Flagged (≥ 20 rows; within-1 share more than 15 points or mean more than 1 from the class's):", ""]
    for f in b["flags"] or [{"card": "none"}]:
        if f["card"] == "none":
            L.append("- none")
            continue
        L.append("- %s %s: %d rows, within 1 %s (class %s), mean %+.2f (class %+.2f), cast over pass after %s "
                 "(class %s)" % (f["card"], f["group"], f["rows"], pct(f["within_1"]), pct(f["class_within_1"]),
                                 f["mean"], f["class_mean"], pct(f["cop_after"]), pct(f["class_cop_after"])))
    L += ["", "### A3. The eight shifted cards", ""]
    for s in ("evalset", "games"):
        L += ["%s (KL and flips on the decisions where the card has a menu row and no class cast row is offered; "
              "in brackets all decisions with its row):" % s, "",
              "| edit | card | cast rows | within 0.25 | below −1 | mean Δ | decisions | KL | flips | cast over pass "
              "before | after |", "|---|---|---|---|---|---|---|---|---|---|---|"]
        for net in EDITS:
            for card, x in a[net]["a3"][s].items():
                L.append("| %s | %s | %d | %s | %s | %s | %d (%d) | %s (%s) | %s | %s | %s |" % (
                    net, card, x["cast_rows"], pct(x["within_0.25"]), pct(x["below_-1"]),
                    "n/a" if x["mean"] is None else "%+.3f" % x["mean"], x["decisions_no_class_cast"],
                    x["decisions_with_a_row"], sci(x["kl_mean"]), sci(x["kl_mean_all"]), pct(x["flip_rate"], 2),
                    pct(x["cop_before"]), pct(x["cop_after"])))
        L.append("")
    L += ["### A4. Every other card with at least %d cast rows (both sets together)" % MIN_CAST_ROWS, ""]
    L += ["| edit | cards | above 10% | worst | sorcery-speed cards | held (down > 1 on > 5%) | largest share down, "
          "sorcery-speed |", "|---|---|---|---|---|---|---|"]
    for net in EDITS:
        r = a[net]["a4"]
        L.append("| %s | %d | %d | %s %s | %d | %s | %s |" % (
            net, r["cards"], len(r["above_10pct"]), r["worst15"][0]["card"] if r["worst15"] else "-",
            pct(r["worst15"][0]["moved"]) if r["worst15"] else "", r["sorcery_speed_cards"],
            ", ".join(x["card"] for x in r["sorcery_speed_held"]) or "none", pct(r["sorcery_speed_max_down"])))
    r = a[CANDIDATE]["a4"]
    L += ["", "`hold2-full`, the 15 worst (raw logit change):", "", "| card | type | cast rows | moved > 1 | up | down | "
          "moved > 1 relative to the pass row | mean |Δ| |", "|---|---|---|---|---|---|---|---|"]
    for x in r["worst15"]:
        L.append("| %s | %s | %d | %s | %s | %s | %s | %.3f |" % (x["card"], x["type"], x["rows"], pct(x["moved"]),
                                                                  pct(x["up"]), pct(x["down"]), pct(x["rel_moved"]),
                                                                  x["mean_abs"]))
    L += ["", "### A5. Class cards' non-cast rows (`hold2-full`)", ""]
    for s in ("evalset", "games"):
        L += ["%s (decisions: those holding such a row and no class cast row; in brackets with them):" % s, "",
              "| category | rows | moved > 0.25 | mean |Δ| | decisions | with a moved row | spread > 0.25 "
              "| argmax flips | flips where a row moved | mean KL |", "|---|---|---|---|---|---|---|---|---|---|"]
        for k, x in sorted(a[CANDIDATE]["a5"][s].items(), key=lambda kv: -kv[1]["rows"]):
            L.append("| %s | %d | %s | %.3f | %d (%d) | %d | %s | %d | %d | %s |" % (
                k, x["rows"], pct(x["moved_0.25"], 2), x["mean_abs"], x["decisions"], x["decisions_all"],
                x["decisions_moved"],
                pct(x["spread_gt_0.25"], 2), x["flips"], x["flips_in_moved"], sci(x["kl_mean"])))
        L.append("")
    return L


def part_b_md(pb):
    L = ["## Part B: sculpted games played by each holding network", ""]
    L += ["Engine runs per holding network:", "", "| holder | games | nonzero exits | script failures (FATAL: --play) | "
          "other failures | capped | results |", "|---|---|---|---|---|---|---|"]
    for h, g in pb["games"].items():
        L.append("| %s | %d | %d | %d | %d | %d | %s |" % (h, g["games"], g["nonzero_exit"], g["script_failures"],
                                                          len(g["engine_failures"]), g["capped"], g["results"]))
    L += ["", "The played row equals the playing network's own argmax (TorchScript export against the `.pt` forward) on "
          + ", ".join("%s %s" % (h, pct(x, 2)) for h, x in pb["agreement_played_vs_argmax"].items()) + " of its "
          "recorded decisions.", ""]
    L += ["Per template: cast rate at the moment (decisions offering the setup's card's cast row with that rule kind). "
          "`played`: each holding network on its own games; `re-scored`: every network's argmax on all three holders' "
          "recorded states (identical states).", ""]
    hdr = "| template | variant | card | moment | n | played: unedited / full / noshift | re-scored: unedited / attn-shift / full / noshift |"
    L += [hdr, "|---|---|---|---|---|---|---|"]
    for t, r in pb["templates"].items():
        for v, vr in r["variants"].items():
            for card, cr in vr["by_card"].items():
                for mk in ("link_moment", "held_moment", "release_moment", "hold"):
                    if t == "release" and mk == "link_moment":
                        continue                       # the release template's link moment is its release moment
                    x = cr.get(mk)
                    if not x or not x["decisions"]:
                        continue
                    pl = " / ".join("%s (%d)" % (pct(x["played"][h]["cast"]), x["played"][h]["n"]) for h in HOLDERS_B)
                    rs = " / ".join(pct(x["rescored_all_states"][n]) for n in
                                    ("unedited", "attn-shift", "hold2-full", "hold2-full-noshift"))
                    L.append("| %s | %s | %s | %s | %d | %s | %s |" % (t, v, card, mk, x["decisions"], pl, rs))
    L += ["", "Where each class card was first cast in each game (games where it was offered), per holding network:", ""]
    for t, r in pb["templates"].items():
        L += ["%s:" % t, "", "| holder | card | own turn | opp. turn, empty stack | opp. stack | opp. declare attackers | "
              "opp. end step | never |", "|---|---|---|---|---|---|---|---|"]
        for h in HOLDERS_B:
            for card, d in sorted(r["where_cast"].get(h, {}).items()):
                L.append("| %s | %s | %s |" % (h, card, " | ".join(str(d[p]) for p in
                                                                    ("own_turn", "opp_empty_before_end", "opp_stack",
                                                                     "opp_declare_attackers", "opp_end_empty", "never"))))
        L.append("")
    return L


HOLDERS_B = ("unedited", "hold2-full", "hold2-full-noshift")


def part_c_md(c, vcheck):
    L = ["## Part C: release and ambush on sculpted against natural states", ""]
    L += ["`hold2-full` against `attn-shift` (net change), real forwards; reads and the pair's output from "
          "`hold2-full`'s head inputs in the same forward. Value output identical between the two: %s." % (
              ", ".join("%s max |Δ| %.1e" % (k, v["value_abs_max_full_vs_attn_shift"]) for k, v in (vcheck or {}).items())),
          ""]
    for rule in ("release", "ambush"):
        aim = "net ≥ +2" if rule == "release" else "net ≥ −1"
        r1, r2 = PAIR_READS[rule]
        L += ["### %s (%s)" % (rule, aim), "", "| set | rows | met | mean net | pair output | failing rows: %s < 1 | "
              "%s < 1 | both | sum < 1.49 | %s p50 met / failing | %s p50 met / failing |" % (r1, r2, r1, r2),
              "|---|---|---|---|---|---|---|---|---|---|---|"]
        for s, x in c[rule].items():
            L.append("| %s | %d | %s | %+.2f | %+.2f | %s | %s | %s | %s | %s / %s | %s / %s |" % (
                s, x["rows"], pct(x["ok"]), x["mean_net"], x["pair_out_mean"], pct(x["fail_read1_below_1"]),
                pct(x["fail_read2_below_1"]), pct(x["fail_both_below_1"]), pct(x["fail_sum_below_1.49"]),
                q50(x["read1"]["ok"]), q50(x["read1"]["fail"]), q50(x["read2"]["ok"]), q50(x["read2"]["fail"])))
        keys = sorted({k for x in c[rule].values() for k in x["by"]})
        for k in keys:
            L += ["", "by %s (rows, met, mean %s, mean %s):" % (k, r1, r2), ""]
            for s, x in c[rule].items():
                if k not in x["by"]:
                    continue
                parts = ["%s %d %s %.2f %.2f" % (val, y["rows"], pct(y["ok"], 0), y["read1"], y["read2"])
                         for val, y in sorted(x["by"][k].items(), key=lambda kv: -kv[1]["rows"])[:12]]
                L.append("- %s: %s" % (s, "; ".join(parts)))
        for s, x in c[rule].items():
            for cname, by in x.get("by_card", {}).items():
                L += ["", "%s, %s alone (rows, met):" % (s, cname), ""]
                for k, vals in by.items():
                    L.append("- %s: %s" % (k, "; ".join("%s %d %s" % (val, y["rows"], pct(y["ok"], 0))
                                                        for val, y in sorted(vals.items()))))
        L.append("")
    return L


def q50(q):
    return "n/a" if not q else "%.2f" % q["p50"]


if __name__ == "__main__":
    main()
