"""hold2, task 4: shifts of a card's ``cards.card_id`` row that put the card on the non-member side of the class
direction (task 3's ``class_direction.pt``), for the cards the direction flags too often, under side-effect limits.

    learn/.venv/bin/python learn/weight_edits/t4_embedding_shift.py [--rescan] [--steps 160]

**Cards.** ``embedding_shift`` (six) and ``embedding_shift_added.cards`` (two). A card is shifted only when the
direction flags (score > 0) at least ``limits.embedding_shift.flagged_max`` of its cast rows on the held-out split
or on the fit split, of its cast sample or (for an added card) of its rows in the evaluation set's ``cast`` subset
alone, which the class direction's pass lines are read on; the others are recorded as needing no shift and left as
they are.

**Data.** For the six listed cards: their cast rows in the evaluation set's ``cast`` subset and their decisions in
its ``shift`` subset. For the two added cards a sample built the same way (``t4/sample.pt``): every self-play episode
of the run is scanned (the evaluation set's 8,000 files first, then the rest by name); the side-effect sample is up
to ``SIDE_CAP`` decisions where the card is on any token, drawn with a fixed seed from the evaluation set's files
only (as its ``shift`` subset); the cast sample is every priority decision offering the card's cast row in any
scanned file. Splits are by match (``evalset.split_of``).

**The fit** (fit split only), per card, a vector ``delta`` [192] added to the card's id row, everything else frozen,
gradients through the whole network. Each Adam step reads the fit cast decisions (at most ``CAST_CHUNKS`` chunks
of them) and ``SIDE_CHUNKS`` chunks of fit side-effect decisions:

    loss = mean over cast rows of max(0, score - MARGIN)^2
         + KL_WEIGHT · mean over decisions of KL(policy before || policy after)
         + VALUE_WEIGHT · mean over decisions of (value after - value before)^2
         + NORM_WEIGHT · |delta|^2

``delta`` starts at 0; the learning rate decays to 0 on a cosine. The shift kept is ``t · delta`` for the smallest ``t`` of ``SCALES`` at which no fit cast
row is flagged and their 95th percentile is at most ``P95_TARGET``.

**Acceptance** (held-out split, ``limits.embedding_shift``): flagged on fewer than ``flagged_max`` of the card's
cast rows (of its cast sample and, for an added card, of its rows in the evaluation set alone), mean policy KL on its side-effect decisions below ``policy_kl_max``, mean |value change| below
``value_abs_max``. A shift that misses one is reported and not applied.

**Joint check.** With every accepted shift applied: the held-out ``cast`` subset's per-card flagged shares against
``limits.class_direction``, and the policy KL and |value change| against ``attn.pt`` over the held-out ``general``
subset.

Writes ``attn-shift.pt`` / ``.ts.pt`` (``lab.save_edit``; a copy of ``attn.pt`` when no shift is accepted),
``t4/shifts.pt``, ``t4/report.json`` and ``t4/report.md``."""
import argparse
import collections
import json
import multiprocessing as mp
import os
import sys
import time
import types

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lab import *                                     # noqa: F401,F403
import evalset
import rules
import t3_class_direction as t3

NET = t3.NET
OUT_T4 = os.path.join(OUT, "t4")
SAMPLE = os.path.join(OUT_T4, "sample.pt")
SHIFTS = os.path.join(OUT_T4, "shifts.pt")
LISTED = EDIT["embedding_shift"]
ADDED = EDIT["embedding_shift_added"]["cards"]
ADDED_IDS = np.array([CARD_ID[n] for n in ADDED], np.int64)
LIMITS = EDIT["limits"]["embedding_shift"]
CLASS_LIMITS = EDIT["limits"]["class_direction"]
SIDE_CAP = evalset.SHIFT_CAP
SAMPLE_SEED = 13
SCAN_WORKERS = 16
CHUNK = 64
MARGIN = -0.5
KL_WEIGHT = 30.0
VALUE_WEIGHT = 30.0
NORM_WEIGHT = 0.05
LR = 0.02
CAST_CHUNKS = 3
SIDE_CHUNKS = 3
FIT_SEED = 3
SCALES = (0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0)
P95_TARGET = -0.3
TIE = 0.01                           # an argmax change counts as real when the rows' probabilities differed by more


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rescan", action="store_true", help="rebuild the added cards' sample even when cached")
    ap.add_argument("--steps", type=int, default=160)
    ap.add_argument("--threads", type=int, default=24)
    args = ap.parse_args()
    t0 = time.time()
    os.makedirs(OUT_T4, exist_ok=True)
    sample = build_sample(args.rescan)                # forks its workers before torch starts its threads
    torch.set_num_threads(args.threads)
    net, meta = load_model(NET)
    for p in net.parameters():
        p.requires_grad_(False)
    cd = torch.load(t3.DIRECTION, weights_only=False)
    direction = (cd["w"].float(), float(cd["b"]))
    probe = Probe(net, direction)
    ev = evalset.load()
    sources = {"evalset": Source(ev.pack, ev.table["split"]), "sample": Source(sample["pack"], sample["split"])}
    cards = card_data(ev, sample)
    print("sample: %s  %.0fs" % ("; ".join("%s cast decisions %d (fit %d), side decisions %d (fit %d)" % (
        n, len(cards[n]["cast"]), int((sample["split"][cards[n]["cast"]] == 0).sum()), len(cards[n]["side"]),
        int((sample["split"][cards[n]["side"]] == 0).sum())) for n in ADDED), time.time() - t0), flush=True)

    print("\n== starting placement on %s ==" % NET, flush=True)
    start = {}
    for name in LISTED + ADDED:
        cd_ = cards[name]
        src = sources[cd_["source"]]
        sc = cast_scores(probe, src, cd_["cast"], CARD_ID[name])
        start[name] = {"placement": placement_stats(sc)}
        if name in ADDED:
            sc_ev = cast_scores(probe, sources["evalset"], evalset_cast_decisions(ev, CARD_ID[name]), CARD_ID[name])
            start[name]["placement_evalset"] = placement_stats(sc_ev)
        start[name]["needs_shift"] = misses(start[name]["placement"]) or (
            name in ADDED and misses(start[name]["placement_evalset"]))
        print("  %-28s %s%s" % (name, fmt_place(start[name]["placement"]), "  -> shift" if start[name]["needs_shift"]
                                else "  -> no shift needed"), flush=True)
        if name in ADDED:
            print("  %-28s (evaluation set only) %s" % ("", fmt_place(start[name]["placement_evalset"])), flush=True)

    results = {}
    for name in LISTED + ADDED:
        if not start[name]["needs_shift"]:
            results[name] = {"shifted": False, "verdict": "no shift needed", "start": start[name]}
            continue
        print("\n== %s ==" % name, flush=True)
        ev_cast = evalset_cast_decisions(ev, CARD_ID[name]) if name in ADDED else None
        results[name] = fit_card(net, probe, sources[cards[name]["source"]], cards[name], name, args.steps,
                                 sources["evalset"], ev_cast)
        results[name]["start"] = start[name]

    accepted = {n: r for n, r in results.items() if r.get("accepted")}
    print("\n== joint check: %d accepted shift(s): %s ==" % (len(accepted), ", ".join(accepted) or "none"), flush=True)
    edited, _ = load_model(NET)
    with torch.no_grad():
        for name, r in accepted.items():
            edited.cards.card_id.weight[CARD_ID[name]] += r["delta"]
    note = {"task": "hold2 task 4: embedding shift", "parent": NET, "parent_edit": meta.get("edit"),
            "shifts": {n: {"card_id": CARD_ID[n], "delta_norm": r["delta_norm"]} for n, r in accepted.items()},
            "not_shifted": {n: r["verdict"] for n, r in results.items() if not r.get("accepted")}}
    save_edit(edited, meta, "attn-shift", note)
    reload_check = verify_saved(edited, ev)
    joint = joint_check(net, edited, direction)
    torch.save({"cards": list(accepted), "card_ids": [CARD_ID[n] for n in accepted],
                "delta": {n: r["delta"] for n, r in accepted.items()},
                "fitted_delta": {n: r["fitted_delta"] for n, r in results.items() if r.get("shifted")},
                "scale": {n: r["scale"] for n, r in results.items() if r.get("shifted")},
                "network": NET, "direction": t3.DIRECTION}, SHIFTS)
    write_reports(results, joint, reload_check, cards, sample)
    print("T4 DONE %.0fs" % (time.time() - t0), flush=True)


# ── the added cards' sample ──────────────────────────────────────────────────────────────────

def scan_file(path):
    """One episode's split and, per added card, its eligible steps where the card is on any token and its
    priority decisions offering the card's cast row."""
    ep = evalset.read_matching(path)
    if ep is None:
        return None
    out = {"split": evalset.split_of(ep.attrs), "on": [[] for _ in ADDED_IDS], "cast": [[] for _ in ADDED_IDS]}
    for part, x, ctx, rows in evalset.labelled_chunks(ep, evalset.eligible_steps(ep)):
        on = (x["tok_card"][:, :, :, None] == ADDED_IDS) & x["tok_mask"][:, :, None, None]
        on = on.any((1, 2))
        cast = rows["cast"] & ctx["priority_decision"][:, None]
        for s, cid in enumerate(ADDED_IDS.tolist()):
            out["on"][s] += part[on[:, s]].tolist()
            out["cast"][s] += part[(cast & (rows["card"] == cid)).any(1)].tolist()
    return out


def scan_files():
    """The evaluation set's files in its order, then every other self-play episode of the run by name."""
    first = list(evalset.load().files)
    have = set(first)
    rest = sorted(f for f in glob.glob(RUN + "/episodes/selfplay/*.rmtraj") if f not in have)
    return first, rest


def build_sample(rescan):
    """The added cards' sample (cached as ``SAMPLE``): ``files``, ``table`` (file, step), ``split``, per card
    ``cast`` and ``side`` (indices of the table), ``pack`` (an ``evalset.Pack``) and the scan's counts."""
    first, rest = scan_files()
    files = first + rest
    key = {"files": len(files), "first": len(first), "cards": ADDED, "cap": SIDE_CAP, "seed": SAMPLE_SEED,
           "evalset": evalset.load().data["digest"]}
    if not rescan and os.path.exists(SAMPLE):
        blob = torch.load(SAMPLE, weights_only=False)
        if blob["key"] == key:
            s = blob["pack"]
            blob["pack"] = evalset.Pack(s["arrays"], s["offsets"], s["dims"], s["widths"], s["menu_type"])
            return blob
    t0 = time.time()
    print("scanning %d episodes (%d of the evaluation set) with %d workers" % (len(files), len(first), SCAN_WORKERS),
          flush=True)
    with mp.get_context("fork").Pool(SCAN_WORKERS) as pool:
        scans = []
        for i, s in enumerate(pool.imap(scan_file, files, chunksize=8)):
            scans.append(s)
            if i % 4000 == 0:
                print("  scanned %d  %.0fs" % (i, time.time() - t0), flush=True)
        rng = np.random.RandomState(SAMPLE_SEED)
        roles = {}
        counts = {}
        for si, name in enumerate(ADDED):
            on = [(fi, d) for fi in range(len(first)) if scans[fi] is not None for d in scans[fi]["on"][si]]
            counts[name] = {"on_token_evalset_files": len(on)}
            if len(on) > SIDE_CAP:
                on = [on[i] for i in sorted(rng.choice(len(on), SIDE_CAP, replace=False))]
            cast = [(fi, d) for fi, s in enumerate(scans) if s is not None for d in s["cast"][si]]
            counts[name].update({"cast_decisions_all_files": len(cast),
                                 "cast_decisions_evalset_files": sum(fi < len(first) for fi, _ in cast)})
            roles[name] = {"side": on, "cast": cast}
        refs = sorted(set(r for v in roles.values() for rs in v.values() for r in rs))
        by_file = collections.defaultdict(list)
        for fi, d in refs:
            by_file[fi].append(d)
        jobs = [(files[fi], by_file[fi]) for fi in sorted(by_file)]
        pieces = pool.map(evalset.pack_file, jobs, chunksize=4)
    index = {r: i for i, r in enumerate(refs)}
    split_by_file = np.array([-1 if s is None else s["split"] for s in scans], np.int8)
    table = {"file": np.array([r[0] for r in refs], np.int32), "episode_step": np.array([r[1] for r in refs], np.int32)}
    ep0 = evalset.read_matching(files[refs[0][0]])
    pack = evalset.Pack.join(pieces, ep0.dims, ep0.widths, ep0.menu_type)
    blob = {"key": key, "files": files, "table": table, "split": split_by_file[table["file"]],
            "cards": {n: {k: np.array(sorted(index[r] for r in v[k]), np.int64) for k in ("side", "cast")}
                      for n, v in roles.items()},
            "counts": counts, "files_unreadable": int(sum(s is None for s in scans))}
    torch.save(dict(blob, pack=pack.state()), SAMPLE)
    blob["pack"] = pack
    print("sample of %d decisions from %d files  %.0fs" % (len(refs), len(jobs), time.time() - t0), flush=True)
    return blob


def evalset_cast_decisions(ev, cid):
    """The ``cast`` subset's decisions with a cast row of card `cid`."""
    t = ev.table
    r = np.nonzero((t["row_card"] == cid) & t["row_cast"])[0]
    dec = np.unique(np.searchsorted(t["row_off"], r, side="right") - 1)
    return np.intersect1d(dec, ev.indices("cast"))


def card_data(ev, sample):
    """Per card: its source (``evalset`` or ``sample``), cast decisions and side-effect decisions."""
    out = {}
    for name in LISTED:
        out[name] = {"source": "evalset", "cast": evalset_cast_decisions(ev, CARD_ID[name]),
                     "side": ev.indices("shift", card=name)}
    for name in ADDED:
        out[name] = {"source": "sample", "cast": sample["cards"][name]["cast"], "side": sample["cards"][name]["side"]}
    return out


# ── forward passes ───────────────────────────────────────────────────────────────────────────

class Source:
    """Packed decisions (``evalset.Pack``) and their splits; ``chunks`` expands them in batches."""

    def __init__(self, pack, split):
        self.pack, self.split = pack, np.asarray(split)

    def chunks(self, idx, size=CHUNK):
        for i in range(0, len(idx), size):
            part = np.asarray(idx[i:i + size], np.int64)
            x = E.expand([(self.pack, int(j)) for j in part])
            yield Chunk(x, part, self.split[part])


class Chunk:
    """An expanded batch: ``inputs`` (torch, ``E.INPUTS`` order), ``x`` (numpy), ``index``, ``split``,
    ``ctx`` / ``rows`` (``rules.label_batch``)."""

    def __init__(self, x, index, split):
        self.x = x
        self.inputs = [torch.from_numpy(np.ascontiguousarray(x[k])) for k in E.INPUTS]
        self.index, self.split = index, split
        self.ctx, self.rows = rules.label_batch(x)
        self.mask = torch.from_numpy(x["act_mask"].astype(bool))

    def cast_rows(self, cid):
        """[B, A] bool: priority-decision cast rows of card `cid`."""
        m = self.rows["cast"] & self.ctx["priority_decision"][:, None] & (self.rows["card"] == cid)
        return torch.from_numpy(m)

    def card_rows(self, cid):
        """[B, A] bool: menu rows whose card is `cid`."""
        return torch.from_numpy((self.rows["card"] == cid) & self.rows["mask"])


class Probe:
    """A forward pass that also returns each menu row's class score (``w·src + b`` over the row's
    ``menu.source`` state, -inf where the row has no link), and the shift ``delta`` of one card's id row
    applied inside the network (``set_shift``)."""

    def __init__(self, net, direction):
        self.net = net
        self.w, self.b = direction
        self.seen = {}
        net.pointer.register_forward_pre_hook(lambda mod, args: self.seen.update(args=args))
        self.shift = None
        base = net.cards.card_id_rows

        def card_id_rows(cards, train_unknown=True):
            rows = base(train_unknown)
            if self.shift is None:
                return rows
            cid, delta = self.shift
            return rows.index_add(0, torch.tensor([cid]), delta.unsqueeze(0))

        net.cards.card_id_rows = types.MethodType(card_id_rows, net.cards)

    def set_shift(self, cid=None, delta=None):
        self.shift = None if cid is None else (cid, delta)

    def __call__(self, chunk):
        out = self.net(*chunk.inputs, aux=False)
        x, _g, act_tok, act_mask, rel, rel_mask = self.seen["args"]
        link, _ = M.link_tokens(act_tok, act_mask, rel, rel_mask, x.shape[1], self.net.pointer.row_rel,
                                self.net.pointer.ctx_rel)
        score = M.linked_states(x, link) @ self.w + self.b
        score = torch.where(link >= 0, score, torch.full_like(score, -float("inf")))
        return torch.log_softmax(out["logits"].float(), -1), out["value"].float(), score


def cast_scores(probe, source, idx, cid):
    """{split: scores} of card `cid`'s linked cast rows in decisions `idx` (no gradient)."""
    out = {0: [], 1: []}
    with torch.no_grad():
        for ch in source.chunks(idx):
            _lp, _v, s = probe(ch)
            m = ch.cast_rows(cid) & torch.isfinite(s)
            bi, _ = torch.nonzero(m, as_tuple=True)
            for sp in (0, 1):
                out[sp].append(s[m][torch.from_numpy(ch.split)[bi] == sp].numpy())
    return {sp: np.concatenate(v) if v else np.zeros(0, np.float32) for sp, v in out.items()}


def stats(s):
    if len(s) == 0:
        return {"rows": 0, "flagged": None, "flagged_n": 0, "mean": None, "p05": None, "p95": None, "max": None}
    return {"rows": int(len(s)), "flagged": float((s > 0).mean()), "flagged_n": int((s > 0).sum()),
            "mean": float(s.mean()), "p05": float(np.percentile(s, 5)), "p95": float(np.percentile(s, 95)),
            "max": float(s.max())}


def placement_stats(sc):
    return {"fit": stats(sc[0]), "test": stats(sc[1])}


def misses(place):
    """The card is flagged on at least ``flagged_max`` of its held-out or fit cast rows."""
    return any(place[k]["flagged"] is not None and place[k]["flagged"] >= LIMITS["flagged_max"] for k in ("fit", "test"))


def kl_rows(lp_before, lp_after, mask):
    """[B]: KL(before || after) over each decision's menu."""
    p = lp_before.exp()
    return torch.where(mask, p * (lp_before - lp_after), torch.zeros_like(p)).sum(-1)


# ── the fit ──────────────────────────────────────────────────────────────────────────────────

def before_outputs(probe, chunks):
    """Per chunk the unshifted network's (log policy, value)."""
    probe.set_shift()
    with torch.no_grad():
        return [probe(ch)[:2] for ch in chunks]


def fit_card(net, probe, source, cd, name, steps, ev_source, ev_cast):
    """Fits, scales and measures one card's shift; a result dict (``accepted``, ``delta`` the shift kept).
    `ev_cast`: an added card's decisions in the evaluation set's ``cast`` subset (on `ev_source`), whose held-out
    rows must meet the flagged limit too; None for a listed card."""
    cid = CARD_ID[name]
    t0 = time.time()
    split = source.split
    cast_fit = [ch for ch in source.chunks(cd["cast"][split[cd["cast"]] == 0]) if bool(ch.cast_rows(cid).any())]
    side_fit = list(source.chunks(cd["side"][split[cd["side"]] == 0]))
    cast_test = list(source.chunks(cd["cast"][split[cd["cast"]] == 1]))
    side_test = list(source.chunks(cd["side"][split[cd["side"]] == 1]))
    before = {"cast_fit": before_outputs(probe, cast_fit), "side_fit": before_outputs(probe, side_fit)}
    n_cast_rows = sum(int(ch.cast_rows(cid).sum()) for ch in cast_fit)
    used = {"fit_cast_decisions": sum(len(ch.index) for ch in cast_fit), "fit_cast_rows": n_cast_rows,
            "fit_side_decisions": sum(len(ch.index) for ch in side_fit),
            "test_cast_decisions": sum(len(ch.index) for ch in cast_test),
            "test_side_decisions": sum(len(ch.index) for ch in side_test)}
    print("fit data: %s  %.0fs" % (used, time.time() - t0), flush=True)

    delta = torch.zeros(net.cfg.d, requires_grad=True)
    opt = torch.optim.Adam([delta], lr=LR)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda k: 0.5 * (1 + np.cos(np.pi * k / steps)))
    rng = np.random.RandomState(FIT_SEED)
    history = []
    for step in range(steps):
        ci = rng.choice(len(cast_fit), min(CAST_CHUNKS, len(cast_fit)), replace=False)
        si = rng.choice(len(side_fit), min(SIDE_CHUNKS, len(side_fit)), replace=False)
        probe.set_shift(cid, delta)
        opt.zero_grad()
        hinge, kl, dv, n_rows, n_dec = 0.0, 0.0, 0.0, 0, 0
        for group, picks in (("cast_fit", ci), ("side_fit", si)):
            chunks = cast_fit if group == "cast_fit" else side_fit
            for k in picks:
                ch = chunks[k]
                lp, v, s = probe(ch)
                lp0, v0 = before[group][k]
                kl = kl + kl_rows(lp0, lp, ch.mask).sum()
                dv = dv + ((v - v0) ** 2).sum()
                n_dec += len(ch.index)
                if group == "cast_fit":
                    m = ch.cast_rows(cid) & torch.isfinite(s)
                    hinge = hinge + (torch.clamp(s[m] - MARGIN, min=0) ** 2).sum()
                    n_rows += int(m.sum())
        hinge, kl, dv = hinge / max(n_rows, 1), kl / n_dec, dv / n_dec
        loss = hinge + KL_WEIGHT * kl + VALUE_WEIGHT * dv + NORM_WEIGHT * (delta * delta).sum()
        loss.backward()
        opt.step()
        sched.step()
        history.append({"step": step, "loss": float(loss), "hinge": float(hinge), "kl": float(kl), "dv2": float(dv),
                        "norm": float(delta.norm())})
        if step % 10 == 0 or step == steps - 1:
            print("  step %3d  loss %.4f  hinge %.4f  kl %.5f  dv2 %.6f  |delta| %.3f  %.0fs" % (
                step, float(loss), float(hinge), float(kl), float(dv), float(delta.norm()), time.time() - t0), flush=True)
    fitted = delta.detach().clone()

    print("scale search on the fit cast rows:", flush=True)
    scan = []
    scale = None
    for t in SCALES:
        probe.set_shift(cid, t * fitted)
        st = stats(cast_chunk_scores(probe, cast_fit, cid))
        scan.append({"scale": t, "norm": float((t * fitted).norm()), **st})
        print("  t %.3f  |delta| %.3f  fit rows %d flagged %d  mean %+.3f  p95 %+.3f  max %+.3f" % (
            t, float((t * fitted).norm()), st["rows"], st["flagged_n"], st["mean"], st["p95"], st["max"]), flush=True)
        if scale is None and st["flagged_n"] == 0 and st["p95"] <= P95_TARGET:
            scale = t
    chosen_by_rule = scale is not None
    if scale is None:
        scale = 1.0
    delta_kept = scale * fitted
    probe.set_shift(cid, delta_kept)
    meas = measure(probe, cid, {"cast_fit": cast_fit, "side_fit": side_fit, "cast_test": cast_test,
                                "side_test": side_test})
    if ev_cast is not None:
        meas["placement_evalset"] = placement_stats(cast_scores(probe, ev_source, ev_cast, cid))
        print("  placement after on the evaluation set's rows alone: %s" % fmt_place(meas["placement_evalset"]),
              flush=True)
    probe.set_shift()
    id_norm = float(net.cards.card_id.weight[cid].norm())
    row_norm = float(net.cards.card_rows()[cid].norm())
    accept = {"flagged": all(p["test"]["flagged"] is not None and p["test"]["flagged"] < LIMITS["flagged_max"]
                             for p in (meas["placement"], meas.get("placement_evalset", meas["placement"]))),
              "policy_kl": meas["side_test"]["kl_mean"] < LIMITS["policy_kl_max"],
              "value": meas["side_test"]["dv_abs_mean"] < LIMITS["value_abs_max"]}
    ok = all(accept.values())
    res = {"shifted": True, "accepted": ok, "fitted_delta": fitted, "delta": delta_kept, "scale": scale,
           "scale_by_rule": chosen_by_rule, "scale_scan": scan,
           "delta_norm": float(delta_kept.norm()), "id_row_norm": id_norm, "input_row_norm": row_norm,
           "data": used, "measure": meas, "acceptance": accept, "history": history,
           "verdict": "accepted" if ok else "not fixable this way (misses: %s)" % ", ".join(
               k for k, v in accept.items() if not v)}
    print("kept t %.3f%s: |delta| %.3f (id row %.3f, %.0f%%; input row %.3f, %.0f%%)" % (
        scale, "" if chosen_by_rule else " (no scale met the rule)", res["delta_norm"], id_norm,
        100 * res["delta_norm"] / id_norm, row_norm, 100 * res["delta_norm"] / row_norm), flush=True)
    print_measure(meas)
    print("verdict: %s  %.0fs" % (res["verdict"], time.time() - t0), flush=True)
    return res


def cast_chunk_scores(probe, chunks, cid):
    out = []
    with torch.no_grad():
        for ch in chunks:
            _lp, _v, s = probe(ch)
            m = ch.cast_rows(cid) & torch.isfinite(s)
            out.append(s[m].numpy())
    return np.concatenate(out) if out else np.zeros(0, np.float32)


def side_effects(probe, cid, chunks):
    """The shift's effect on `chunks` against the unshifted network: per decision KL, |value change|, a
    changed argmax, and the group the decision falls in (the card's cast row offered, another row of the card
    in the menu, the card elsewhere only); the mean log-probability change of the card's cast rows."""
    shift = probe.shift
    kl, dv, flip, real, group, dlp = [], [], [], [], [], []
    with torch.no_grad():
        for ch in chunks:
            probe.set_shift()
            lp0, v0, _ = probe(ch)
            probe.shift = shift
            lp, v, _ = probe(ch)
            kl.append(kl_rows(lp0, lp, ch.mask).numpy())
            dv.append((v - v0).abs().numpy())
            f, r = argmax_changes(lp0, lp)
            flip.append(f)
            real.append(r)
            cast = ch.cast_rows(cid)
            other = ch.card_rows(cid) & ~cast
            group.append(np.where(cast.any(1).numpy(), 0, np.where(other.any(1).numpy(), 1, 2)))
            dlp.append((lp - lp0)[cast].numpy())
    kl, dv, flip, real, group = (np.concatenate(a) for a in (kl, dv, flip, real, group))
    dlp = np.concatenate(dlp) if dlp else np.zeros(0)
    names = ("cast row offered", "other row of the card", "elsewhere only")
    by_group = {names[g]: {"decisions": int((group == g).sum()),
                           "kl_mean": float(kl[group == g].mean()) if (group == g).any() else None,
                           "dv_abs_mean": float(dv[group == g].mean()) if (group == g).any() else None,
                           "argmax_changed": float(flip[group == g].mean()) if (group == g).any() else None,
                           "argmax_changed_real": float(real[group == g].mean()) if (group == g).any() else None}
                for g in range(3)}
    return {"decisions": int(len(kl)), "kl_mean": float(kl.mean()), "kl_p95": float(np.percentile(kl, 95)),
            "kl_max": float(kl.max()), "dv_abs_mean": float(dv.mean()), "dv_abs_p95": float(np.percentile(dv, 95)),
            "argmax_changed": float(flip.mean()), "argmax_changed_real": float(real.mean()), "by_group": by_group,
            "cast_row_dlogp_mean": float(dlp.mean()) if len(dlp) else None,
            "cast_row_dlogp_abs_p95": float(np.percentile(np.abs(dlp), 95)) if len(dlp) else None}


def argmax_changes(lp0, lp):
    """Per decision (numpy bool): the most probable row changed; and changed with the two rows' probabilities
    before differing by more than ``TIE``."""
    a0, a1 = lp0.argmax(-1), lp.argmax(-1)
    p0 = lp0.exp()
    gap = p0.gather(1, a0.unsqueeze(1)).squeeze(1) - p0.gather(1, a1.unsqueeze(1)).squeeze(1)
    flip = a0 != a1
    return flip.numpy(), (flip & (gap > TIE)).numpy()


def measure(probe, cid, chunks):
    return {"placement": {"fit": stats(cast_chunk_scores(probe, chunks["cast_fit"], cid)),
                          "test": stats(cast_chunk_scores(probe, chunks["cast_test"], cid))},
            "side_test": side_effects(probe, cid, chunks["side_test"]),
            "side_fit": side_effects(probe, cid, chunks["side_fit"]),
            "cast_test": side_effects(probe, cid, chunks["cast_test"])}


def print_measure(m):
    print("  placement after: %s" % fmt_place(m["placement"]), flush=True)
    for k in ("side_test", "side_fit", "cast_test"):
        s = m[k]
        print("  %-9s decisions %5d  KL mean %.5f p95 %.5f max %.4f  |dv| mean %.5f p95 %.5f  argmax changed %.2f%% "
              "(beyond ties %.2f%%)  cast-row dlogp mean %s" % (
                  k, s["decisions"], s["kl_mean"], s["kl_p95"], s["kl_max"], s["dv_abs_mean"], s["dv_abs_p95"],
                  100 * s["argmax_changed"], 100 * s["argmax_changed_real"],
                                          "n/a" if s["cast_row_dlogp_mean"] is None else "%+.4f" % s["cast_row_dlogp_mean"]),
              flush=True)
        for g, v in s["by_group"].items():
            if v["decisions"]:
                print("      %-24s %5d  KL %.5f  |dv| %.5f  argmax changed %.2f%% (beyond ties %.2f%%)" % (
                    g, v["decisions"], v["kl_mean"], v["dv_abs_mean"], 100 * v["argmax_changed"],
                    100 * v["argmax_changed_real"]), flush=True)


def fmt_place(p):
    def one(s):
        if s["rows"] == 0:
            return "0 rows"
        return "%d rows flagged %d (%.1f%%) mean %+.2f p5 %+.2f p95 %+.2f" % (
            s["rows"], s["flagged_n"], 100 * s["flagged"], s["mean"], s["p05"], s["p95"])
    return "fit: %s | held-out: %s" % (one(p["fit"]), one(p["test"]))


# ── the joint check ──────────────────────────────────────────────────────────────────────────

def joint_check(base, edited, direction):
    """The held-out ``cast`` subset's per-card placement on `edited` (and on `base` for comparison) against
    ``limits.class_direction``; policy KL and |value change| of `edited` against `base` on the held-out
    ``general`` subset."""
    t0 = time.time()
    pb, pe = Probe(base, direction), Probe(edited, direction)
    pb.set_shift()
    ev = evalset.load()
    src = Source(ev.pack, ev.table["split"])
    scores = {"base": collections.defaultdict(list), "edited": collections.defaultdict(list)}
    n_dec = 0
    with torch.no_grad():
        for ch in src.chunks(ev.indices("cast", "test"), size=128):
            for key, probe in (("base", pb), ("edited", pe)):
                _lp, _v, s = probe(ch)
                m = torch.from_numpy(ch.rows["cast"]) & torch.isfinite(s)
                bi, ri = torch.nonzero(m, as_tuple=True)
                cards = ch.rows["card"][bi.numpy(), ri.numpy()]
                vals = s[bi, ri].numpy()
                for c in np.unique(cards):
                    scores[key][int(c)].append(vals[cards == c])
            n_dec += len(ch.index)
    per_card = {}
    for c in sorted(scores["edited"]):
        e = np.concatenate(scores["edited"][c])
        b = np.concatenate(scores["base"][c])
        per_card[VOCAB[c]] = {"card_id": c, "member": bool(rules.CLASS[c]), "rows": int(len(e)),
                              "flagged": float((e > 0).mean()), "flagged_base": float((b > 0).mean()),
                              "mean": float(e.mean()), "mean_base": float(b.mean())}
    member_miss = [n for n, p in per_card.items() if p["member"] and p["flagged"] < CLASS_LIMITS["member_flagged_min"]]
    non_miss = [n for n, p in per_card.items() if not p["member"] and p["flagged"] > CLASS_LIMITS["non_member_flagged_max"]]
    changed = [n for n, p in per_card.items() if p["flagged"] != p["flagged_base"]]
    print("held-out cast subset: %d decisions, %d cards; members below %.0f%%: %s; non-members above %.0f%%: %s; "
          "cards whose flagged share changed: %s  %.0fs" % (
              n_dec, len(per_card), 100 * CLASS_LIMITS["member_flagged_min"], member_miss or "none",
              100 * CLASS_LIMITS["non_member_flagged_max"], non_miss or "none", changed or "none", time.time() - t0),
          flush=True)
    for n in member_miss + non_miss + [c for c in changed if c not in member_miss + non_miss]:
        p = per_card[n]
        print("   %-32s rows %4d flagged %5.1f%% (before %5.1f%%) mean %+.2f (before %+.2f)" % (
            n, p["rows"], 100 * p["flagged"], 100 * p["flagged_base"], p["mean"], p["mean_base"]), flush=True)

    kl, dv, flip, real = [], [], [], []
    with torch.no_grad():
        for ch in src.chunks(ev.indices("general", "test"), size=128):
            lp0, v0, _ = pb(ch)
            lp, v, _ = pe(ch)
            kl.append(kl_rows(lp0, lp, ch.mask).numpy())
            dv.append((v - v0).abs().numpy())
            f, r = argmax_changes(lp0, lp)
            flip.append(f)
            real.append(r)
    kl, dv, flip, real = (np.concatenate(a) for a in (kl, dv, flip, real))
    general = {"decisions": int(len(kl)), "kl_mean": float(kl.mean()), "kl_p95": float(np.percentile(kl, 95)),
               "kl_max": float(kl.max()), "dv_abs_mean": float(dv.mean()), "dv_abs_p95": float(np.percentile(dv, 95)),
               "argmax_changed": float(flip.mean()), "argmax_changed_real": float(real.mean()),
               "changed_decisions": int((kl > 0).sum())}
    print("held-out general subset: %d decisions, KL mean %.6f p95 %.6f max %.4f, |dv| mean %.6f p95 %.6f, argmax "
          "changed %.3f%% (beyond ties %.3f%%), decisions with any change %d  %.0fs" % (
              general["decisions"], general["kl_mean"], general["kl_p95"], general["kl_max"], general["dv_abs_mean"],
              general["dv_abs_p95"], 100 * general["argmax_changed"], 100 * general["argmax_changed_real"],
              general["changed_decisions"], time.time() - t0),
          flush=True)
    return {"cast_test": {"decisions": n_dec, "member_miss": member_miss, "non_member_miss": non_miss,
                          "changed": changed, "cards": per_card}, "general_test": general}


def verify_saved(edited, ev):
    """The saved checkpoint and its TorchScript export against `edited` on 256 held-out general decisions:
    the largest |logit| and |value| differences."""
    saved, _ = load_model(os.path.join(OUT, "attn-shift.pt"))
    ts = torch.jit.load(os.path.join(OUT, "attn-shift.ts.pt"), map_location="cpu")
    worst = {"pt_logits": 0.0, "pt_value": 0.0, "ts_logits": 0.0, "ts_value": 0.0}
    src = Source(ev.pack, ev.table["split"])
    with torch.no_grad():
        for ch in src.chunks(ev.indices("general", "test")[:256], size=64):
            a = edited(*ch.inputs, aux=False)
            b = saved(*ch.inputs, aux=False)
            tl, tv = ts(*ch.inputs)
            m = ch.mask
            worst["pt_logits"] = max(worst["pt_logits"], float((a["logits"] - b["logits"])[m].abs().max()))
            worst["pt_value"] = max(worst["pt_value"], float((a["value"] - b["value"]).abs().max()))
            worst["ts_logits"] = max(worst["ts_logits"], float((a["logits"] - tl)[m].abs().max()))
            worst["ts_value"] = max(worst["ts_value"], float((a["value"] - tv).abs().max()))
    print("reload check: %s" % ", ".join("%s %.2e" % kv for kv in worst.items()), flush=True)
    return worst


# ── reports ──────────────────────────────────────────────────────────────────────────────────

def write_reports(results, joint, reload_check, cards, sample):
    def clean(r):
        return {k: v for k, v in r.items() if k not in ("delta", "fitted_delta", "history")}

    rep = {"network": NET, "direction": t3.DIRECTION, "saved": os.path.join(OUT, "attn-shift.pt"),
           "limits": LIMITS, "fit": {"margin": MARGIN, "kl_weight": KL_WEIGHT, "value_weight": VALUE_WEIGHT,
                                     "norm_weight": NORM_WEIGHT, "lr": LR, "p95_target": P95_TARGET,
                                     "scales": SCALES},
           "sample": {"counts": sample["counts"], "files": len(sample["files"]),
                      "files_unreadable": sample["files_unreadable"],
                      "decisions": {n: {k: int(len(v)) for k, v in sample["cards"][n].items()} for n in ADDED}},
           "cards": {n: clean(r) for n, r in results.items()}, "joint": joint, "reload_check": reload_check}
    with open(os.path.join(OUT_T4, "report.json"), "w") as f:
        json.dump(rep, f, indent=1)

    def pct(s):
        return "—" if s["flagged"] is None else "%d / %d (%.1f%%)" % (s["flagged_n"], s["rows"], 100 * s["flagged"])

    lines = ["# hold2 task 4: embedding shift", "",
             "Network `%s`, class direction `%s`. A card is shifted when the direction flags >= %.0f%% of its fit or "
             "held-out cast rows (of its cast sample, or of an added card's rows in the evaluation set alone). Fit: squared "
             "hinge to score <= %.1f on fit cast rows, KL x %g, value change^2 x %g, |delta|^2 x %g; "
             "kept the smallest scale t with no fit row flagged and fit p95 <= %.1f. Acceptance on held-out data: flagged "
             "< %.0f%% (both views for an added card), mean KL < %g, mean |dvalue| < %g." % (
                 NET, t3.DIRECTION, 100 * LIMITS["flagged_max"], MARGIN, KL_WEIGHT, VALUE_WEIGHT, NORM_WEIGHT, P95_TARGET,
                 100 * LIMITS["flagged_max"], LIMITS["policy_kl_max"], LIMITS["value_abs_max"]), "",
             "## Starting placement (`attn.pt`)", "",
             "| card | fit flagged | fit mean / p95 | held-out flagged | held-out mean / p5 / p95 | verdict |",
             "|---|---|---|---|---|---|"]
    for n, r in results.items():
        p = r["start"]["placement"]
        lines.append("| %s | %s | %s | %s | %s | %s |" % (
            n, pct(p["fit"]), "—" if p["fit"]["mean"] is None else "%+.2f / %+.2f" % (p["fit"]["mean"], p["fit"]["p95"]),
            pct(p["test"]), "—" if p["test"]["mean"] is None else "%+.2f / %+.2f / %+.2f" % (
                p["test"]["mean"], p["test"]["p05"], p["test"]["p95"]), r["verdict"]))
    for n in ADDED:
        p = results[n]["start"].get("placement_evalset")
        if p:
            lines.append("")
            lines.append("%s on the evaluation set's cast rows alone: fit %s, held-out %s." % (n, pct(p["fit"]), pct(p["test"])))
    lines += ["", "## Shifts", ""]
    for n, r in results.items():
        if not r.get("shifted"):
            continue
        m = r["measure"]
        s = m["side_test"]
        lines += ["### %s — %s" % (n, r["verdict"]), "",
                  "- data: %s" % ", ".join("%s %d" % kv for kv in r["data"].items()),
                  "- |delta| %.3f (scale %.3f of the fitted %.3f%s); id row %.3f (%.0f%%), input row %.3f (%.0f%%)" % (
                      r["delta_norm"], r["scale"], float(r["fitted_delta"].norm()),
                      "" if r["scale_by_rule"] else ", no scale met the rule", r["id_row_norm"],
                      100 * r["delta_norm"] / r["id_row_norm"], r["input_row_norm"],
                      100 * r["delta_norm"] / r["input_row_norm"]),
                  "- placement after: fit %s, mean %+.2f, p95 %+.2f; held-out %s, mean %+.2f, p95 %+.2f" % (
                      pct(m["placement"]["fit"]), m["placement"]["fit"]["mean"], m["placement"]["fit"]["p95"],
                      pct(m["placement"]["test"]), m["placement"]["test"]["mean"], m["placement"]["test"]["p95"]),
                  "- placement after on the evaluation set's rows alone: %s" % (
                      "—" if "placement_evalset" not in m else "fit %s, held-out %s" % (
                          pct(m["placement_evalset"]["fit"]), pct(m["placement_evalset"]["test"]))),
                  "- held-out side-effect decisions %d: KL mean %.5f (p95 %.5f, max %.4f), |dvalue| mean %.5f (p95 %.5f), "
                  "argmax changed %.2f%% (beyond ties of %.2f: %.2f%%)" % (
                      s["decisions"], s["kl_mean"], s["kl_p95"], s["kl_max"], s["dv_abs_mean"], s["dv_abs_p95"],
                      100 * s["argmax_changed"], TIE, 100 * s["argmax_changed_real"]), ""]
        lines += ["| decisions | group | n | KL mean | KL p95 | abs dvalue mean | abs dvalue p95 | argmax changed | beyond ties |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for k in ("side_test", "side_fit", "cast_test"):
            s = m[k]
            lines.append("| %s | all | %d | %.5f | %.5f | %.5f | %.5f | %.2f%% | %.2f%% |" % (
                k, s["decisions"], s["kl_mean"], s["kl_p95"], s["dv_abs_mean"], s["dv_abs_p95"],
                100 * s["argmax_changed"], 100 * s["argmax_changed_real"]))
            for g, v in s["by_group"].items():
                if v["decisions"]:
                    lines.append("| %s | %s | %d | %.5f | | %.5f | | %.2f%% | %.2f%% |" % (
                        k, g, v["decisions"], v["kl_mean"], v["dv_abs_mean"], 100 * v["argmax_changed"],
                        100 * v["argmax_changed_real"]))
        lines.append("")
    j = joint["cast_test"]
    g = joint["general_test"]
    lines += ["## Joint check", "",
              "Held-out cast subset (%d decisions): members below %.0f%%: %s; non-members above %.0f%%: %s; cards whose "
              "flagged share changed: %s." % (j["decisions"], 100 * CLASS_LIMITS["member_flagged_min"],
                                              ", ".join(j["member_miss"]) or "none",
                                              100 * CLASS_LIMITS["non_member_flagged_max"],
                                              ", ".join(j["non_member_miss"]) or "none", ", ".join(j["changed"]) or "none"),
              "",
              "Held-out general subset (%d decisions) against `attn.pt`: KL mean %.6f (p95 %.6f), |dvalue| mean %.6f "
              "(p95 %.6f), argmax changed %.3f%% (beyond ties %.3f%%)." % (
                  g["decisions"], g["kl_mean"], g["kl_p95"], g["dv_abs_mean"], g["dv_abs_p95"], 100 * g["argmax_changed"],
                  100 * g["argmax_changed_real"]), "",
              "Reload check (saved vs in memory, max abs diff): %s." % ", ".join(
                  "%s %.1e" % kv for kv in reload_check.items())]
    with open(os.path.join(OUT_T4, "report.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("wrote %s/report.json, %s/report.md, %s" % (OUT_T4, OUT_T4, SHIFTS), flush=True)


if __name__ == "__main__":
    main()
