"""hold2, task 6b: Doorkeeper Thrull made a class card like Containment Priest, and the add-back pairs of the release
and of the ambush, draw, activated and enters_uncast exemptions refitted on broad data; the hold units are kept bit
for bit.

    learn/.venv/bin/python learn/weight_edits/t6b_units.py shift                 # Thrull's member shift -> attn-shift2
    learn/.venv/bin/python learn/weight_edits/t6b_units.py collect --only NAME   # head inputs of a game source
    learn/.venv/bin/python learn/weight_edits/t6b_units.py patch --only NAME     # Thrull's decisions again on attn-shift2
    learn/.venv/bin/python learn/weight_edits/t6b_units.py reads --tag T [--reads ...]
    learn/.venv/bin/python learn/weight_edits/t6b_units.py tune --tag T --layout single|split
    learn/.venv/bin/python learn/weight_edits/t6b_units.py build                 # the candidate T6B/cand
    learn/.venv/bin/python learn/weight_edits/t6b_units.py fwd --only test evalset t5games t5b
    learn/.venv/bin/python learn/weight_edits/t6b_units.py measure --only test evalset t5games t5b
    learn/.venv/bin/python learn/weight_edits/t6b_units.py export                # hold2-full, hold2-full-noshift
    learn/.venv/bin/python learn/weight_edits/t6b_units.py report

**The trunk (``shift``).** Doorkeeper Thrull is a class card and a flash creature (``hold2.json``). ``attn-shift2``
is ``attn-shift`` with Thrull's ``cards.card_id`` row replaced by ``attn``'s row plus a member shift: task 4's fit
(``t4_embedding_shift``: one vector added to the row, everything else frozen, Thrull's cast and side-effect
decisions of ``t4/sample.pt`` by its splits) with the hinges reversed: the class direction's score above
``M_MARGIN`` and the hold units' output below ``M_HOLD`` on its fit cast rows, the hold units' output on the rows the
rules leave alone in its side-effect decisions within ``M_HOLD_TOL``, policy KL and value change against the trunk
without the shift, the shift's norm. Kept at the smallest scale of ``M_SCALES`` that flags every fit cast row with
the hold output at most -2; accepted on the held-out split against ``limits.class_direction.member_flagged_min``
(class score and hold output) and ``limits.embedding_shift``'s KL and value limits. Also writes
``T6B/holdonly2`` (the hold units on ``attn-shift2``), the holding network of the Thrull fit games.

**Data.** Head inputs (``head_inputs``) with the decision features of ``t6_stage0.decision_features`` of seven
sources (``SOURCES``): the evaluation set, task 5's matches, task 5b's sculpted games, task 6's part B games, the
fit sets ``t6b_fit`` / ``t6b_fit2`` / ``t6b_thrull_fit`` of ``t6_sculpt.py``. The first six were collected on
``attn-shift``; ``attn-shift2`` differs only in Thrull's row, so only decisions with Thrull on a token differ:
``patch`` collects every file holding such a decision again on ``attn-shift2`` (the evaluation set: those decisions
alone), checks the file's other decisions bit for bit equal to the stored ones, and keeps those decisions' head
inputs; ``load_source`` writes them in. Every row's rule kind is recomputed from ``rules`` (``relabel``). Folds:
crc32 of the match or setup mod 5; the evaluation set's, task 5's and task 5b's held-out splits are test rows and
are never fitted on.

**Reads** (``reads``): band reads (``t5_units.fit_read``, positives in [1, 1.5], negatives below -1) of the whole
head input, cross-fitted over the five folds (each fold's rows get the read fitted without them), then fitted on
every fit row. Moment reads ``end_empty`` and ``declare_attackers`` (and per card group, ``@fc`` the flash
creatures, ``@sp`` the other class cards): every row an example, class cast rows weighted equally per card and turn
band (positives) and per card, finer moment and band (negatives). Condition reads ``draw``, ``activated``,
``enters_uncast``: the exemption's cards' cast rows weighted up, the hard negatives (an opponent's stack object that
does not qualify) per card and stack kind. Card reads ``class_cast``, ``cards_ambush``, ``cards_draw``,
``cards_activated``, ``cards_enters_uncast``, ``cards_sp``: the rule's cards' cast rows at priority decisions
against other class cards' cast rows, other cast rows, class non-cast rows and the rest. Groups above
``GROUP_CAP`` rows are subsampled.

**Pairs** (``tune``): each rule a pair of pointer-head units (``LAYOUTS``), pre-activations ``A r1 + C r2 + B`` and
that minus 4, outputs ``±h/4`` (``t5_units.ADD_HEIGHT``: +7 release, +3 an exemption), ``r1`` the card read, ``r2``
the moment or condition read. ``A = k a``, ``C = k (1 - a)``, ``B = -k θ`` from the grid (mix ``a``, slope ``k``,
threshold ``θ`` at quantiles of the positives' mixed read) on the out-of-fold reads of the fit rows, with the hold
units' output: the point with the best worst card (cards with at least ``MIN_CARD_ROWS`` rule rows), then the
per-card mean, then the share of rule rows meeting the aim (release net >= +2, an exemption net >= -1), among the
points within ``HARD_LIM`` (the rule's hard negatives lifted above -2) and ``LIM`` scaled by one factor common to
every pair (hold rows lifted above -2: all, the opponent's turn; rule-free rows moved by more than 0.25: all, at
hard moments); the factor is the largest of ``LAM_STEPS`` at which every pair together stays within ``JOINT_LIM``
(opponent's-turn hold rows lifted above -2 at most 3%) and ``JOINT_HARD``. ``single``: one pair per rule (units of
tasks 5 / 5b); ``split``: the release served by two pairs, the flash creatures' (spare units 141, 142) and the other
class cards', each on its group's end-step read, and the ambush pair on the flash creatures' declare-attackers read.
Units are installed on the reads fitted on every fit row.

**Candidate and test** (``build``, then ``t6_sculpt.py run --set t6b_test`` / ``t6b_thrull_test`` with holder
``t6b-cand``): ``T6B/cand`` is ``attn-shift2`` with the hold units and the pairs; checked: only those units and
Thrull's row differ from ``hold2-full`` before this task (copied to ``T6B/before/``). ``fwd`` runs real forwards
of ``TEST_NETS`` (the unedited network, ``attn-shift``, ``hold2-full`` before, ``attn-shift2``, the candidate) over
the fresh test setups (seeds 80001+ and Thrull's 82001+, nothing fitted on them; decisions with a class cast row)
and the held-out recorded sets. ``measure`` (``T6B/measure.json``): per template, variant and card the cast rate at
each rule's moment on each holder's own games and re-scored by every network on every recorded state, the logit
change of the setup card's cast row (each edited network against its own trunk, ``TRUNK``); on the recorded sets
``t5_units.evaluate``, KL against the unedited network on decisions with no class cast row, KL against the trunk on
decisions with no rule row, the value output, opponent's-turn hold rows lifted, Thrull's rows by rule.
``export`` writes ``hold2-full`` (on ``attn-shift2``, equal to the candidate) and ``hold2-full-noshift`` (on
``attn``) and checks them (only the pairs' units and Thrull's row differ from ``before/``, reload, value, a game in
``bin/release/robomage_nn``). ``report`` writes ``T6B/report.md`` and ``report.json`` with ``T6B/notes.md``."""
import argparse
import collections
import glob
import json
import os
import shutil
import subprocess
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
import t5_units as T5
import t5b_units as T5B
import t6_sculpt as T6S
import t6_stage0 as S0

BASE, NOSHIFT = T5.BASE, T5.NOSHIFT
T6B = os.path.join(OUT, "t6b")
BEFORE = os.path.join(T6B, "before")
FITS = os.path.join(T6B, "fits")
CAND = os.path.join(T6B, "cand")                     # the candidate during the task (``t6_sculpt`` holder t6b-cand)
GAMES_PARTB = os.path.join(OUT, "t6", "games")
PARTB_HOLDERS = ("unedited", "hold2-full")
GAMES_FIT = T6S.SETS["t6b_fit"]["games"]
GAMES_TEST = T6S.SETS["t6b_test"]["games"]
FIT_DIRS = {"fitgames": GAMES_FIT, "fitgames2": T6S.SETS["t6b_fit2"]["games"],
            "thrullfit": T6S.SETS["t6b_thrull_fit"]["games"]}
GAMES_THRULL_TEST = T6S.SETS["t6b_thrull_test"]["games"]
FEATS = ("game_turn", "hand_own", "opp_top_card", "opp_top_kind", "opp_creatures", "own_creatures", "on_play")
BANDS = ("early", "middle", "late")                  # game turns 1-3, 4-7, 8+
BAND_EDGES = (4, 8)


def band_of(turn):
    return np.digitize(np.asarray(turn), BAND_EDGES).astype(np.int8)


# ── the trunk: Doorkeeper Thrull's member shift ─────────────────────────────────────────────────

BASE2 = os.path.join(OUT, "attn-shift2.pt")           # the trunk of this task's networks
HOLDONLY2 = os.path.join(T6B, "holdonly2")             # BASE2 with the hold units (``t6_sculpt`` holder t6b-holdonly2)
THRULL = "Doorkeeper Thrull"
THRULL_ID = lab.CARD_ID[THRULL]
SHIFT2_FIT = os.path.join(T6B, "shift_thrull.pt")
M_MARGIN = 0.5                     # the class score the member shift pushes Thrull's cast rows above
M_HOLD = -2.5                      # the hold units' output it pushes them below
M_HOLD_TOL = 0.1                   # |hold output| allowed on the rule-free rows of its side-effect decisions
M_KL_WEIGHT, M_VALUE_WEIGHT, M_NORM_WEIGHT, M_LR, M_STEPS = 30.0, 30.0, 0.05, 0.02, 200
M_SCALES = (0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0)


def trunk0():
    """(network, meta): ``attn-shift`` with Thrull's ``cards.card_id`` row back at ``attn``'s (Hydroblast's shift
    kept); checked: every other parameter of ``attn-shift``'s is ``attn``'s but Hydroblast's row."""
    net, meta = load_model(BASE)
    attn, _ = load_model(NOSHIFT)
    hydro = lab.CARD_ID["Hydroblast"]
    a, b = dict(net.state_dict()), dict(attn.state_dict())
    for k in a:
        if k == "cards.card_id.weight":
            diff = sorted(set(torch.nonzero((a[k] != b[k]).any(1)).flatten().tolist()))
            if diff != sorted([hydro, THRULL_ID]):
                raise SystemExit("attn-shift's card_id rows differ from attn's at %s" % diff)
        elif not torch.equal(a[k], b[k]):
            raise SystemExit("attn-shift differs from attn at %s" % k)
    with torch.no_grad():
        net.cards.card_id.weight[THRULL_ID] = attn.cards.card_id.weight[THRULL_ID]
    return net, meta


class MemberProbe:
    """``t4_embedding_shift.Probe`` (log policy, value, class score per row, Thrull's shift applied inside) and the
    hold units' output per row from the same forward."""

    def __init__(self, net, direction, hold):
        import t4_embedding_shift as T4
        self.p = T4.Probe(net, direction)
        self.net = net
        self.W, self.b, self.v = hold

    def set_shift(self, delta=None):
        self.p.set_shift(None if delta is None else THRULL_ID, delta)

    def __call__(self, ch):
        lp, v, score = self.p(ch)
        x, g, act_tok, act_mask, rel, rel_mask = self.p.seen["args"]
        b, a = act_tok.shape
        row = x.gather(1, act_tok.unsqueeze(-1).expand(b, a, x.shape[2]))
        link, ctx_tok = M.link_tokens(act_tok, act_mask, rel, rel_mask, x.shape[1], self.net.pointer.row_rel,
                                      self.net.pointer.ctx_rel)
        src = M.linked_states(x, link)
        cx = M.linked_states(x, ctx_tok.unsqueeze(1))[:, 0]
        gg = g.unsqueeze(1).expand(b, a, g.shape[-1])
        cc = cx.unsqueeze(1).expand(b, a, cx.shape[-1])
        X = torch.cat([row, gg, row * gg, src, cc, src * cc], -1)
        hold = (Fn.gelu(X @ self.W.t() + self.b) * self.v).sum(-1)
        return lp, v, score, hold


def member_sample():
    """Thrull's cast and side-effect decisions of task 4's sample (``t4/sample.pt``, its splits) as a
    ``t4_embedding_shift.Source``."""
    import t4_embedding_shift as T4
    blob = torch.load(T4.SAMPLE, weights_only=False)
    s = blob["pack"]
    pack = evalset.Pack(s["arrays"], s["offsets"], s["dims"], s["widths"], s["menu_type"])
    return T4.Source(pack, blob["split"]), blob["cards"][THRULL]


def member_scores(probe, chunks):
    """(class scores, hold outputs) of Thrull's linked cast rows in `chunks` (no gradient)."""
    sc, ho = [], []
    with torch.no_grad():
        for ch in chunks:
            _lp, _v, s, h = probe(ch)
            m = ch.cast_rows(THRULL_ID) & torch.isfinite(s)
            sc.append(s[m].numpy())
            ho.append(h[m].numpy())
    return np.concatenate(sc), np.concatenate(ho)


def member_place(sc, ho):
    return {"rows": int(len(sc)), "flagged": T5.share(sc > 0), "score_mean": T5.share(sc),
            "score_p05": float(np.percentile(sc, 5)) if len(sc) else None,
            "hold_within_1_of_-3": T5.share(np.abs(ho + 3) <= 1), "hold_le_-2": T5.share(ho <= -2),
            "hold_mean": T5.share(ho)}


def other_hold(probe, chunks):
    """The hold units' |output| on the rows of `chunks` the rules leave alone: share above 0.25, max."""
    out = []
    with torch.no_grad():
        for ch in chunks:
            _lp, _v, _s, h = probe(ch)
            m = torch.from_numpy(ch.rows["kind"] == rules.NONE) & ch.mask
            out.append(h[m].abs().numpy())
    out = np.concatenate(out)
    return {"rows": int(len(out)), "above_0.25": T5.share(out > 0.25), "max": float(out.max())}


def stage_shift(args):
    """Thrull's ``cards.card_id`` row shifted to the member side of the class direction and of the hold units' read
    (``t4_embedding_shift``'s fit with the hinges reversed: class score above ``M_MARGIN`` and hold output below
    ``M_HOLD`` on its fit cast rows, the hold output on the rows the rules leave alone in its fit side-effect decisions within
    ``M_HOLD_TOL``, policy KL and value change against ``trunk0`` on them, the shift's norm); the smallest scale of
    ``M_SCALES`` flagging every fit cast row with the hold output at most -2 on each; accepted on the held-out split
    against ``limits.class_direction.member_flagged_min`` and ``limits.embedding_shift``'s KL and value limits.
    Writes ``BASE2`` (``trunk0`` with the shift), ``HOLDONLY2``, ``SHIFT2_FIT`` and ``T6B/shift_thrull.json``."""
    import t3_class_direction as t3
    import t4_embedding_shift as T4
    torch.set_num_threads(args.torch_threads)
    t0 = time.time()
    net, meta = trunk0()
    for p in net.parameters():
        p.requires_grad_(False)
    cd = torch.load(t3.DIRECTION, weights_only=False)
    h = torch.load(T5.HOLD_FIT, weights_only=False)
    probe = MemberProbe(net, (cd["w"].float(), float(cd["b"])), (h["W"].float(), h["b"].float(), h["v"].float()))
    src, cards = member_sample()
    ev = evalset.load()
    ev_src = T4.Source(ev.pack, ev.table["split"])
    ev_cast = T4.evalset_cast_decisions(ev, THRULL_ID)
    split = src.split
    cast_fit = [c for c in src.chunks(cards["cast"][split[cards["cast"]] == 0]) if bool(c.cast_rows(THRULL_ID).any())]
    cast_test = list(src.chunks(cards["cast"][split[cards["cast"]] == 1]))
    side_fit = list(src.chunks(cards["side"][split[cards["side"]] == 0]))
    side_test = list(src.chunks(cards["side"][split[cards["side"]] == 1]))
    ev_chunks = {sp: list(ev_src.chunks(ev_cast[ev.table["split"][ev_cast] == sp])) for sp in (0, 1)}
    print("Thrull: fit cast decisions %d, side %d; held-out cast %d, side %d; evalset cast fit %d held-out %d  %.0fs" % (
        sum(len(c.index) for c in cast_fit), sum(len(c.index) for c in side_fit), sum(len(c.index) for c in cast_test),
        sum(len(c.index) for c in side_test), *(sum(len(c.index) for c in ev_chunks[sp]) for sp in (0, 1)),
        time.time() - t0), flush=True)

    def place_all():
        return {"fit": member_place(*member_scores(probe, cast_fit)),
                "test": member_place(*member_scores(probe, cast_test)),
                "evalset_fit": member_place(*member_scores(probe, ev_chunks[0])),
                "evalset_test": member_place(*member_scores(probe, ev_chunks[1]))}

    probe.set_shift()
    start = place_all()
    start["other_hold_side_test"] = other_hold(probe, side_test)
    print("start: %s" % json.dumps(start), flush=True)
    before = {"cast": [probe(c)[:2] for c in cast_fit], "side": [probe(c)[:2] for c in side_fit]}
    before = {k: [(a.detach(), b.detach()) for a, b in v] for k, v in before.items()}
    delta = torch.zeros(net.cfg.d, requires_grad=True)
    opt = torch.optim.Adam([delta], lr=M_LR)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda k: 0.5 * (1 + np.cos(np.pi * k / M_STEPS)))
    rng = np.random.RandomState(T4.FIT_SEED)
    for step in range(M_STEPS):
        ci = rng.choice(len(cast_fit), min(T4.CAST_CHUNKS, len(cast_fit)), replace=False)
        si = rng.choice(len(side_fit), min(T4.SIDE_CHUNKS, len(side_fit)), replace=False)
        probe.set_shift(delta)
        opt.zero_grad()
        hinge, hh, ho, kl, dv, n_rows, n_other, n_dec = 0.0, 0.0, 0.0, 0.0, 0.0, 0, 0, 0
        for group, picks, chunks in (("cast", ci, cast_fit), ("side", si, side_fit)):
            for k in picks:
                ch = chunks[k]
                lp, v, s, hold = probe(ch)
                lp0, v0 = before[group][k]
                kl = kl + T4.kl_rows(lp0, lp, ch.mask).sum()
                dv = dv + ((v - v0) ** 2).sum()
                n_dec += len(ch.index)
                cr = ch.cast_rows(THRULL_ID)
                if group == "cast":
                    m = cr & torch.isfinite(s)
                    hinge = hinge + (torch.clamp(M_MARGIN - s[m], min=0) ** 2).sum()
                    hh = hh + (torch.clamp((hold[cr] - M_HOLD) / 3.0, min=0) ** 2).sum()
                    n_rows += int(m.sum())
                else:
                    o = torch.from_numpy(ch.rows["kind"] == rules.NONE) & ch.mask
                    ho = ho + (torch.clamp(hold[o].abs() - M_HOLD_TOL, min=0) ** 2).sum()
                    n_other += int(o.sum())
        hinge, hh, ho, kl, dv = hinge / max(n_rows, 1), hh / max(n_rows, 1), ho / max(n_other, 1), kl / n_dec, dv / n_dec
        loss = hinge + hh + 10.0 * ho + M_KL_WEIGHT * kl + M_VALUE_WEIGHT * dv + M_NORM_WEIGHT * (delta * delta).sum()
        loss.backward()
        opt.step()
        sched.step()
        if step % 20 == 0 or step == M_STEPS - 1:
            print("  step %3d loss %.4f class %.4f hold %.4f other %.6f kl %.6f dv2 %.6f |delta| %.3f  %.0fs" % (
                step, float(loss), float(hinge), float(hh), float(ho), float(kl), float(dv), float(delta.norm()),
                time.time() - t0), flush=True)
    fitted = delta.detach().clone()
    scale, scan = None, []
    for t in M_SCALES:
        probe.set_shift(t * fitted)
        sc, ho = member_scores(probe, cast_fit)
        scan.append({"scale": t, "norm": float((t * fitted).norm()), **member_place(sc, ho)})
        print("  t %.2f |delta| %.3f fit: %s" % (t, float((t * fitted).norm()), json.dumps(scan[-1])), flush=True)
        if scale is None and (sc > 0).all() and (ho <= -2).all():
            scale = t
    by_rule = scale is not None
    scale = scale if by_rule else 1.0
    kept = scale * fitted
    probe.set_shift(kept)
    after = place_all()
    after["other_hold_side_test"] = other_hold(probe, side_test)
    probe.p.shift = (THRULL_ID, kept)
    side = {"side_test": T4.side_effects(probe.p, THRULL_ID, side_test),
            "side_fit": T4.side_effects(probe.p, THRULL_ID, side_fit),
            "cast_test": T4.side_effects(probe.p, THRULL_ID, cast_test)}
    probe.set_shift()
    lim_c, lim_s = EDIT["limits"]["class_direction"], EDIT["limits"]["embedding_shift"]
    accept = {"flagged": all(after[k]["flagged"] >= lim_c["member_flagged_min"] for k in ("test", "evalset_test")
                             if after[k]["rows"]),
              "hold": all(after[k]["hold_le_-2"] >= lim_c["member_flagged_min"] for k in ("test", "evalset_test")
                          if after[k]["rows"]),
              "policy_kl": side["side_test"]["kl_mean"] < lim_s["policy_kl_max"],
              "value": side["side_test"]["dv_abs_mean"] < lim_s["value_abs_max"]}
    print("after (t %.2f%s, |delta| %.3f, id row %.3f): %s" % (scale, "" if by_rule else ", no scale met the rule",
                                                                float(kept.norm()),
                                                                float(net.cards.card_id.weight[THRULL_ID].norm()),
                                                                json.dumps(after)), flush=True)
    T4.print_measure({"placement": {"fit": T4.stats(np.zeros(0)), "test": T4.stats(np.zeros(0))}, **side})
    print("acceptance: %s" % accept, flush=True)
    res = {"start": start, "after": after, "side": side, "accept": accept, "scale": scale, "scale_by_rule": by_rule,
           "scan": scan, "delta_norm": float(kept.norm()), "id_row_norm": float(net.cards.card_id.weight[THRULL_ID].norm()),
           "fit": {"margin": M_MARGIN, "hold": M_HOLD, "hold_tol": M_HOLD_TOL, "kl_weight": M_KL_WEIGHT,
                   "value_weight": M_VALUE_WEIGHT, "norm_weight": M_NORM_WEIGHT, "lr": M_LR, "steps": M_STEPS}}
    torch.save({"delta": kept, "fitted_delta": fitted, "scale": scale, "card_id": THRULL_ID, "result": res}, SHIFT2_FIT)
    if not all(accept.values()):
        json.dump(res, open(os.path.join(T6B, "shift_thrull.json"), "w"), indent=1, default=float)
        raise SystemExit("the member shift misses its limits: %s" % accept)
    with torch.no_grad():
        net.cards.card_id.weight[THRULL_ID] += kept
    for p in net.parameters():
        p.requires_grad_(False)
    net2, meta2 = load_model(BASE)          # a fresh copy, so the probe's method patch is not saved
    with torch.no_grad():
        net2.cards.card_id.weight.copy_(net.cards.card_id.weight)
    note = {"task": "hold2 task 6b: Doorkeeper Thrull's member shift", "parent": BASE,
            "thrull_row": "attn's row plus the member shift (|delta| %.3f)" % float(kept.norm()),
            "hydroblast_row": "attn-shift's (task 4)"}
    print("saved", lab.save_edit(net2, meta2, "attn-shift2", note), flush=True)
    res["reload_max_diff"] = T5.check_reload(BASE2, net2, T5.eval_states())
    res["joint"] = T4.joint_check(load_model(BASE)[0], net2, (cd["w"].float(), float(cd["b"])))
    hn, hsd = load_model(BASE2)
    T5.install(hn, T5.HOLD_UNITS, h["W"], h["b"], h["v"])
    print("saved", lab.save_edit(hn, hsd, os.path.relpath(HOLDONLY2, OUT), {"base": BASE2, "units": {
        str(u): "hold (task 5's units)" for u in T5.HOLD_UNITS}}), flush=True)
    json.dump(res, open(os.path.join(T6B, "shift_thrull.json"), "w"), indent=1, default=float)
    print("SHIFT DONE %.0fs" % (time.time() - t0), flush=True)


# ── collection: head inputs on BASE, with the decision features ───────────────────────────────

def feature_items(items):
    """`items` (``head_inputs.Item``) with ``t6_stage0.decision_features`` (``FEATS``, as ``f_<name>``) and the turn
    token's step (``tstep``) added to each item's extras."""
    for it in items:
        x = {k: t.numpy() for k, t in zip(E.INPUTS, it.inputs)}
        f = S0.decision_features(x)
        extra = dict(it.extra)
        for k in FEATS:
            extra["f_" + k] = f[k]
        extra["tstep"] = np.asarray(it.ctx["step"])
        yield HI.Item(it.inputs, it.ctx, it.rows, extra)


def path_match(path):
    return os.path.basename(os.path.dirname(path))


def _collect_job(job):
    net_path, files, states, threads = job
    torch.set_num_threads(threads)
    if net_path is None:
        return _features_only(HI.trajectory_batches(files, path_match, log_every=0)) | {
            "matches": list(HI.trajectory_batches.matches)}
    net, _ = lab.load_model(net_path)
    st = HI.collect(net, feature_items(HI.trajectory_batches(files, path_match, log_every=0)), log_every=0,
                    states=states)
    st["matches"] = list(HI.trajectory_batches.matches)
    return st


def _features_only(items):
    out = collections.defaultdict(list)
    for it in feature_items(items):
        for k, v in it.extra.items():
            out[k].append(np.asarray(v))
        out["menu"].append(it.inputs[E.INPUTS.index("act_mask")].numpy().sum(1))
        out["moment"].append(np.asarray(it.ctx["moment"]))
    return {k: np.concatenate(v) for k, v in out.items()}


def collect_files(files, net_path=BASE, workers=10, threads=3, states=True, parts=120):
    """``head_inputs.collect_trajectories`` with ``feature_items``: the head inputs of every eligible decision of
    the episode `files` on `net_path` (``None``: the features alone), joined in file order."""
    import multiprocessing as mp
    cuts = np.linspace(0, len(files), min(parts, len(files)) + 1).astype(int)
    jobs = [(net_path, files[a:b], states, threads) for a, b in zip(cuts[:-1], cuts[1:]) if b > a]
    t0 = time.time()
    shards, matches, match_ix = [], [], {}
    with mp.get_context("spawn").Pool(workers) as pool:
        for i, st in enumerate(pool.imap(_collect_job, jobs)):
            remap = []
            for m in st.pop("matches"):
                if m not in match_ix:
                    match_ix[m] = len(matches)
                    matches.append(m)
                remap.append(match_ix[m])
            st["match"] = np.asarray(remap, np.int64)[st["match"]]
            st["file"] = st["file"] + int(cuts[i])
            shards.append(st)
            if (i + 1) % 10 == 0 or i + 1 == len(jobs):
                print("  part %d / %d  %.0fs" % (i + 1, len(jobs), time.time() - t0), flush=True)
    if net_path is None:
        out = {k: np.concatenate([s[k] for s in shards]) for k in shards[0]}
    else:
        out = HI.concat_all(shards)
    out["matches"] = matches
    out["files"] = list(files)
    return out


def _evalset_features(idx):
    es = evalset.load()
    return _features_only(HI.evalset_batches(es, np.asarray(idx, np.int64)))


def evalset_features(index, workers=10):
    """The decision features of the evaluation set's decisions `index` (in that order)."""
    import multiprocessing as mp
    cuts = np.linspace(0, len(index), workers * 6 + 1).astype(int)
    with mp.get_context("spawn").Pool(workers) as pool:
        parts = pool.map(_evalset_features, [index[a:b] for a, b in zip(cuts[:-1], cuts[1:]) if b > a])
    out = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    if not np.array_equal(out["index"], index):
        raise RuntimeError("the evaluation set's features are not in the collection's order")
    return out


SOURCES = ("evalset", "t5games", "t5b", "partB", "fitgames", "fitgames2", "thrullfit")


def source_files(name):
    if name == "partB":
        return sorted(f for h in PARTB_HOLDERS for f in glob.glob(os.path.join(GAMES_PARTB, h, "*", "*.rmtraj")))
    return sorted(glob.glob(os.path.join(FIT_DIRS[name], "*", "*", "*.rmtraj")))


def source_path(name):
    return os.path.join(T6B, "states_%s.pt" % name)


def stage_collect(args):
    """The head inputs of part B's games (holders ``PARTB_HOLDERS``) and the fit games on BASE, with features; the
    features alone of the collections tasks 5 / 5b made (aligned to them and checked)."""
    os.makedirs(T6B, exist_ok=True)
    for name in args.only:
        t0 = time.time()
        path = source_path(name)
        if name in ("partB",) + tuple(FIT_DIRS):
            files = source_files(name)
            net = BASE if name in BASE_SOURCES else BASE2
            print("%s: %d episode files on %s" % (name, len(files), net), flush=True)
            st = collect_files(files, net, args.workers, args.threads)
            st["key"] = T5.games_key(files)
            st["net"] = net
            torch.save(st, path)
        elif name == "evalset":
            st = T5.eval_states()
            f = evalset_features(st["index"], args.workers)
            torch.save({"key": st["key"], "features": {k: v for k, v in f.items() if k.startswith("f_") or
                                                       k == "tstep"}}, path)
        else:
            st = T5.game_states() if name == "t5games" else T5B.sculpt_states()
            f = collect_files(st["files"], None, args.workers, 1)
            if not all(np.array_equal(f[k], st[k]) for k in ("file", "chosen", "moment", "menu")):
                raise RuntimeError("%s: the features are not aligned with the collection" % name)
            torch.save({"key": st["key"], "features": {k: v for k, v in f.items() if k.startswith("f_") or
                                                       k == "tstep"}}, path)
        print("%s: wrote %s  %.0fs" % (name, path, time.time() - t0), flush=True)


# ── the patches: head inputs of decisions showing Doorkeeper Thrull, again on BASE2 ─────────────
# ``BASE2`` differs from ``BASE`` only in Thrull's ``cards.card_id`` row, so a decision's head inputs differ only
# where Thrull is on one of its tokens. The collections made on ``BASE`` (``BASE_SOURCES``) get those decisions'
# head inputs again on ``BASE2`` (``patch``); ``load_source`` applies them. The other decisions of a file collected
# again are checked equal to the stored ones.

BASE_SOURCES = ("evalset", "t5games", "t5b", "partB", "fitgames", "fitgames2")


def patch_path(name):
    return os.path.join(T6B, "patch2_%s.pt" % name)


def base_states(name):
    """The collection `name` as made on ``BASE`` (the head inputs and per-row / per-decision fields)."""
    if name == "evalset":
        return T5.eval_states()
    if name == "t5games":
        return T5.game_states()
    if name == "t5b":
        return T5B.sculpt_states()
    st = torch.load(source_path(name), weights_only=False)
    if st["key"] != T5.games_key(source_files(name)):
        raise SystemExit("%s is stale: run collect --only %s" % (source_path(name), name))
    return st


def thrull_steps(seat_feat, steps):
    """[len(steps)] bool: Thrull's card id is in one of the step's card slots."""
    c, off = seat_feat.card, seat_feat.card_off
    return np.array([bool((c[off[d]:off[d + 1]] == THRULL_ID).any()) for d in steps], bool)


def _scan_job(path):
    ep = E.read_episode(path)
    if THRULL_ID not in ep.seat_feat.card_ids():
        return None
    return thrull_steps(ep.seat_feat, HI.eligible_steps(ep))


def _patch_job(job):
    path, threads = job
    torch.set_num_threads(threads)
    if "net" not in _NETS:
        _NETS["net"] = lab.load_model(BASE2)[0]
    return HI.collect(_NETS["net"], HI.trajectory_batches([path], path_match, log_every=0), log_every=0)


def _patch_eval_job(job):
    idx, threads = job
    torch.set_num_threads(threads)
    if "net" not in _NETS:
        _NETS["net"] = lab.load_model(BASE2)[0]
    return HI.collect(_NETS["net"], HI.evalset_batches(evalset.load(), np.asarray(idx, np.int64)), log_every=0)


PATCH_DEC = ("g", "ctx")
PATCH_ROW = ("row", "src")


def stage_patch(args):
    """Per collection of ``args.only`` (of ``BASE_SOURCES``): the decisions with Thrull on a token, and their head
    inputs on ``BASE2`` (``patch_path``). Trajectory collections: every file with such a decision collected again
    whole; its decisions checked aligned with the stored ones (menu, chosen row, cards, categories) and the others
    checked equal to the stored head inputs. The evaluation set: the decisions alone."""
    import multiprocessing as mp
    for name in args.only:
        t0 = time.time()
        st = base_states(name)
        n_dec = len(st["menu"])
        if name == "evalset":
            es = evalset.load()
            f = es.pack.seat_feat
            hit = thrull_steps(f, st["index"])
            decs = np.nonzero(hit)[0]
            print("%s: %d of %d decisions show Thrull  %.0fs" % (name, len(decs), n_dec, time.time() - t0), flush=True)
            cuts = np.linspace(0, len(decs), min(len(decs), args.workers * 4) + 1).astype(int)
            with mp.get_context("spawn").Pool(args.workers) as pool:
                parts = pool.map(_patch_eval_job, [(st["index"][decs[a:b]], args.threads) for a, b in
                                                   zip(cuts[:-1], cuts[1:]) if b > a])
            new = HI.concat_all(parts)
            if not np.array_equal(new["index"], st["index"][decs]):
                raise SystemExit("%s: the decisions came back in another order" % name)
            new_dec_of = decs
        else:
            files = list(st["files"])
            with mp.get_context("spawn").Pool(args.workers) as pool:
                scans = pool.map(_scan_job, files, chunksize=4)
            hit_files = [i for i, s in enumerate(scans) if s is not None and s.any()]
            print("%s: %d of %d files show Thrull  %.0fs" % (name, len(hit_files), len(files), time.time() - t0),
                  flush=True)
            with mp.get_context("spawn").Pool(args.workers) as pool:
                parts = pool.map(_patch_job, [(files[i], args.threads) for i in hit_files])
            keep, decs, worst = [], [], 0.0
            for fi, part in zip(hit_files, parts):
                old = np.nonzero(st["file"] == fi)[0]
                if len(old) != len(part["menu"]) or not np.array_equal(st["menu"][old], part["menu"]) or \
                        not np.array_equal(st["chosen"][old], part["chosen"]):
                    raise SystemExit("%s: file %s does not align with its stored decisions" % (name, files[fi]))
                hit = scans[fi]
                if len(hit) != len(old):
                    raise SystemExit("%s: file %s: %d eligible steps, %d stored decisions" % (name, files[fi], len(hit),
                                                                                             len(old)))
                orow = np.concatenate([np.arange(st["row_off"][d], st["row_off"][d + 1]) for d in old])
                for k in ("card", "category"):
                    if not np.array_equal(st[k][orow], part[k]):
                        raise SystemExit("%s: file %s: rows' %s differ" % (name, files[fi], k))
                # The decisions without Thrull: the stored head inputs, bit for bit.
                same = ~hit
                rs = np.repeat(same, part["menu"])
                for k in PATCH_DEC:
                    worst = max(worst, float(np.abs(st[k][old[same]] - part[k][same]).max()) if same.any() else 0.0)
                for k in PATCH_ROW:
                    worst = max(worst, float(np.abs(st[k][orow[rs]] - part[k][rs]).max()) if rs.any() else 0.0)
                keep.append(HI.concat_all([T5.take_decisions(part, np.nonzero(hit)[0])]) if hit.any() else None)
                decs.append(old[hit])
            print("%s: the decisions without Thrull in those files: max |head input change| %.3g" % (name, worst),
                  flush=True)
            if worst != 0.0:
                raise SystemExit("%s: decisions without Thrull changed on BASE2" % name)
            kept = [k for k in keep if k is not None]
            if kept:
                new = HI.concat_all(kept)
            else:
                new = {"dec": np.zeros(0, np.int64), "card": np.zeros(0, st["card"].dtype),
                       **{k: st[k][:0] for k in PATCH_DEC + PATCH_ROW}}
            new_dec_of = np.concatenate(decs) if decs else np.zeros(0, np.int64)
        rows = np.concatenate([np.arange(st["row_off"][d], st["row_off"][d + 1]) for d in new_dec_of]) \
            if len(new_dec_of) else np.zeros(0, np.int64)
        if len(rows) != len(new["dec"]) or not np.array_equal(st["card"][rows], new["card"]):
            raise SystemExit("%s: the patched rows do not align" % name)
        out = {"key": st["key"], "net": BASE2, "dec": new_dec_of, "rows": rows, "card": new["card"],
               **{k: new[k] for k in PATCH_DEC + PATCH_ROW}}
        sd = {k: float(np.abs(st[k][new_dec_of] - new[k]).mean()) if len(rows) else 0.0 for k in PATCH_DEC}
        sd.update({k: float(np.abs(st[k][rows] - new[k]).mean()) if len(rows) else 0.0 for k in PATCH_ROW})
        torch.save(out, patch_path(name))
        print("%s: patched %d decisions, %d rows (mean |change| %s); wrote %s  %.0fs" % (
            name, len(new_dec_of), len(rows), sd, patch_path(name), time.time() - t0), flush=True)


def apply_patch(name, st):
    """The head inputs of ``patch_path(name)`` written into `st` (a collection on ``BASE``)."""
    p = torch.load(patch_path(name), weights_only=False)
    if p["key"] != st["key"] or p["net"] != BASE2:
        raise SystemExit("%s is stale: run patch --only %s" % (patch_path(name), name))
    if not np.array_equal(st["card"][p["rows"]], p["card"]):
        raise SystemExit("%s does not align" % patch_path(name))
    for k in PATCH_DEC:
        st[k][p["dec"]] = p[k]
    for k in PATCH_ROW:
        st[k][p["rows"]] = p[k]
    return len(p["dec"])


def relabel(st):
    """Per row ``kind`` and ``target`` from ``rules`` (the stored labels were made under the class lists of their
    time)."""
    d = st["dec"]
    st["target"], st["kind"] = rules.rule(st["card"], st["cast"].astype(bool), st["priority_decision"][d].astype(bool),
                                          st["moment"][d], st["draw"][d].astype(bool), st["activated"][d].astype(bool),
                                          st["enters_uncast"][d].astype(bool))


# ── the sources as one collection ─────────────────────────────────────────────────────────────

SRC_ID = {n: i for i, n in enumerate(SOURCES)}
STEP_END, STEP_DA = rules.STEP_END, rules.STEP_DECLARE_ATTACKERS
COMBAT_STEPS = [lab.ENUMS["step"].index(k) for k in ("BEGIN_COMBAT", "DECLARE_BLOCKERS", "FIRST_STRIKE_DAMAGE",
                                                      "COMBAT_DAMAGE", "END_OF_COMBAT")]
DROP = ("step", "logit", "value", "linked", "pos", "target", "chosen", "seat", "index", "in_cast", "in_shift",
        "in_general", "object", "listed", "mode", "template", "split")


def load_source(name):
    """One source with ``fold`` (crc32 of its match key mod 5), ``fit_use`` / ``test_use`` (per decision), the
    features (``f_*``, ``tstep``), ``source``, and per decision the setup's ``tmpl`` / ``variant`` / ``smode`` /
    ``holder`` (sculpted sources; "" otherwise)."""
    if name == "evalset":
        st = T5.eval_states()
        data = evalset.load().data
        keys = [evalset.match_key(E.episode_attrs(f)) for f in data["files"]]
        st["fold"] = np.array([T5.match_fold(keys[f]) for f in data["table"]["file"][st["index"]]], np.int8)
        st["fit_use"] = (st["split"] == 0) & (st["in_cast"] | st["in_general"])
        st["test_use"] = st["split"] == 1
        names = np.array([""] * len(st["menu"]))
    else:
        if name == "t5games":
            st = T5.game_states()
        elif name == "t5b":
            st = T5B.sculpt_states()
        else:
            st = torch.load(source_path(name), weights_only=False)
            if st["key"] != T5.games_key(source_files(name)):
                raise SystemExit("%s is stale: run collect --only %s" % (source_path(name), name))
        st["fold"] = np.array([T5.match_fold(m) for m in st["matches"]], np.int8)[st["match"]]
        held = st["split"] == 1
        if name in ("partB",) + tuple(FIT_DIRS):
            held = np.zeros(len(held), bool)
        st["fit_use"] = ~held
        st["test_use"] = held
        names = np.array([os.path.basename(os.path.dirname(f)) for f in st["files"]])[st["file"]]
    if name in ("evalset", "t5games", "t5b"):
        f = torch.load(source_path(name), weights_only=False)
        if f["key"] != st["key"]:
            raise SystemExit("%s is stale: run collect --only %s" % (source_path(name), name))
        st.update(f["features"])
    if name in BASE_SOURCES:
        st["patched"] = apply_patch(name, st)
    elif st.get("net") != BASE2:
        raise SystemExit("%s was not collected on %s" % (source_path(name), BASE2))
    relabel(st)
    n = len(st["menu"])
    st["source"] = np.full(n, SRC_ID[name], np.int8)
    if name in ("partB", "t5b") + tuple(FIT_DIRS):
        parts = [x.split("__") for x in names]
        st["tmpl"] = np.array([p[0] for p in parts])
        st["variant"] = np.array([p[1] if len(p) == 4 else "" for p in parts])
        st["smode"] = np.array([p[2] if len(p) == 4 else p[1] for p in parts])
        st["holder"] = np.array([f.split(os.sep)[-3] for f in st["files"]])[st["file"]] \
            if name in ("partB",) + tuple(FIT_DIRS) else np.array(["hold2-holdonly"] * n)
    else:
        for k in ("tmpl", "variant", "smode", "holder"):
            st[k] = np.array([""] * n)
    st["mkey"] = names if name != "evalset" else np.array([""] * n)
    for k in DROP:
        st.pop(k, None)
    return st


def load_all(names=SOURCES):
    t0 = time.time()
    parts = []
    for n in names:
        parts.append(load_source(n))
        print("   loaded %s: %d decisions, %d rows  %.0fs" % (n, len(parts[-1]["menu"]), len(parts[-1]["dec"]),
                                                             time.time() - t0), flush=True)
    st = HI.concat_all(parts)
    del parts
    derive(st)
    print("all sources: %d decisions, %d rows  %.0fs" % (len(st["menu"]), len(st["dec"]), time.time() - t0), flush=True)
    return st


def derive(st):
    """Per decision ``band`` and ``mgroup`` (``MGROUPS``); per row ``cls_cast`` (a class card's cast row at a
    priority decision: any rule kind), ``cidx`` (card index of the masks)."""
    st["band"] = band_of(st["f_game_turn"])
    st["mgroup"] = moment_group(st["moment"], st["tstep"])
    st["cls_cast"] = st["kind"] != rules.NONE
    st["cidx"] = rules.card_index(st["card"])


MGROUPS = ("own", "own_end", "own_da", "opp_empty", "opp_combat", "opp_stack", "opp_end_stack", "opp_da", "opp_end")


def moment_group(moment, tstep):
    """A finer moment: the opponent's end step with a stack, its combat steps with an empty stack, the holder's own
    end step and declare-attackers step are their own groups (the hard negatives of the moment reads)."""
    g = np.zeros(len(moment), np.int8)
    own = moment == rules.OWN_TURN
    g[own] = MGROUPS.index("own")
    g[own & (tstep == STEP_END)] = MGROUPS.index("own_end")
    g[own & (tstep == STEP_DA)] = MGROUPS.index("own_da")
    e = moment == rules.OPP_EMPTY_BEFORE_END
    g[e] = MGROUPS.index("opp_empty")
    g[e & np.isin(tstep, COMBAT_STEPS)] = MGROUPS.index("opp_combat")
    s = moment == rules.OPP_STACK
    g[s] = MGROUPS.index("opp_stack")
    g[s & (tstep == STEP_END)] = MGROUPS.index("opp_end_stack")
    g[moment == rules.OPP_DECLARE_ATTACKERS] = MGROUPS.index("opp_da")
    g[moment == rules.OPP_END_EMPTY] = MGROUPS.index("opp_end")
    return g


# ── the reads ────────────────────────────────────────────────────────────────────────────────

READ_UPPER = T5.READ_UPPER
REST_SAMPLE = 0.15
FOLDS = (0, 1, 2, 3, 4)
HOT_MGROUPS = ("own_end", "own_da", "opp_combat", "opp_end_stack", "opp_da", "opp_end")
COLS = {"x": np.arange(6 * HI.D_MODEL),                                   # the whole head input
        "dec": np.r_[HI.D_MODEL:2 * HI.D_MODEL, 4 * HI.D_MODEL:5 * HI.D_MODEL]}   # g and ctx: the decision's alone
RESP = {"release": rules.CLASS, "ambush": rules.FLASH_CREATURES, "draw": rules.EXEMPT_CARDS["draw"],
        "activated": rules.EXEMPT_CARDS["activated"], "enters_uncast": rules.EXEMPT_CARDS["enters_uncast"]}


def select_rows(st, seed=7):
    """The fit rows (decisions with ``fit_use``) and the test rows (``test_use``): every row of a class card,
    every cast row, every row of a decision at a hard moment (``HOT_MGROUPS``) or with an opponent's stack object,
    and ``REST_SAMPLE`` of the others."""
    dec = st["dec"]
    rng = np.random.RandomState(seed)
    keep = rules.CLASS[st["cidx"]] | st["cast"].astype(bool) | np.isin(st["mgroup"], [MGROUPS.index(g) for g in
                                                                                      HOT_MGROUPS])[dec] | \
        st["opp_stack"][dec].astype(bool) | (rng.rand(len(dec)) < REST_SAMPLE)
    return np.nonzero(keep & st["fit_use"][dec])[0], np.nonzero(keep & st["test_use"][dec])[0]


def weights(groups, n):
    """Row weights summing to 1 from ``{name: (mask, share, keys)}``: each group its share (renormalised over the
    non-empty groups), spread evenly over its cells (the distinct values of `keys`, or one cell when None) and
    within a cell over its rows."""
    w = np.zeros(n, np.float64)
    tot = sum(sh for m, sh, _ in groups.values() if m.any())
    for m, sh, keys in groups.values():
        idx = np.nonzero(m)[0]
        if not len(idx):
            continue
        if keys is None:
            w[idx] += sh / tot / len(idx)
        else:
            _, inv, cnt = np.unique(keys[idx], return_inverse=True, return_counts=True)
            w[idx] += sh / tot / len(cnt) / cnt[inv]
    return w


def key(*arrays):
    """One int64 key per row from small non-negative integer arrays."""
    k = np.zeros(len(arrays[0]), np.int64)
    for a in arrays:
        k = k * 100000 + np.asarray(a, np.int64)
    return k


def read_spec(name, st, rows):
    """(y, groups) of a read over `rows`. Moment reads (``end_empty``, ``declare_attackers``): every row is an
    example; class cast rows weighted per card and turn band among the positives and per card, finer moment
    (``MGROUPS``) and band among the negatives. Condition reads (``draw``, ``activated``): the responder's cast
    rows weighted up, the hard negatives (the opponent has a stack object that does not qualify) per card and
    stack kind. Card reads: the rule's cards' cast rows at priority decisions against other class cards' (per
    card), other cast rows, class non-cast rows and the rest."""
    dec = st["dec"][rows]
    cc = st["cls_cast"][rows]
    card = st["cidx"][rows]
    band = st["band"][dec]
    mg = st["mgroup"][dec]
    if name.split("@")[0] in ("end_empty", "declare_attackers"):
        base_name, _, group = name.partition("@")
        y = st["moment"][dec] == (rules.OPP_END_EMPTY if base_name == "end_empty" else rules.OPP_DECLARE_ATTACKERS)
        if group:
            # A read for one group of class cards (``GROUPS``): its cards' cast rows weighted, every other row as
            # "other".
            g = GROUPS[group][card] & cc
            return y, {"class_pos": (g & y, 0.35, key(card, band)), "class_neg": (g & ~y, 0.35, key(card, mg, band)),
                       "other_pos": (~g & y, 0.15, key(cc, band)), "other_neg": (~g & ~y, 0.15, key(cc, mg, band))}
        oc = ~cc & rules.CLASS[card]
        return y, {"class_pos": (cc & y, 0.30, key(card, band)), "class_neg": (cc & ~y, 0.30, key(card, mg, band)),
                   "other_pos": (~cc & y, 0.20, key(oc, band)), "other_neg": (~cc & ~y, 0.20, key(oc, mg, band))}
    if name in COND_READS:
        y = st[name][dec].astype(bool)
        resp = cc & RESP[name][card]
        ostack = st["opp_stack"][dec].astype(bool)
        kind = np.clip(st["f_opp_top_kind"][dec], -1, 9) + 1
        return y, {"resp_pos": (resp & y, 0.25, key(card, band)),
                   "resp_neg_stack": (resp & ~y & ostack, 0.25, key(card, kind)),
                   "resp_neg": (resp & ~y & ~ostack, 0.10, key(card, mg)),
                   "cls_pos": (cc & ~resp & y, 0.05, key(card)), "cls_neg_stack": (cc & ~resp & ~y & ostack, 0.05,
                                                                                 key(card)),
                   "other_pos": (~cc & y, 0.10, None), "other_neg_stack": (~cc & ~y & ostack, 0.12, key(kind)),
                   "other_neg": (~cc & ~y & ~ostack, 0.08, None)}
    y = cc & card_set(name)[card]
    cast = st["cast"][rows].astype(bool)
    cls = rules.CLASS[card]
    return y, {"pos": (y, 0.40, key(card, mg)), "class_other": (cc & ~y, 0.20, key(card)),
               "other_cast": (cast & ~cc, 0.15, None), "class_noncast": (cls & ~cast, 0.15, None),
               "rest": (~cls & ~cast, 0.10, None)}


MOMENT_READS = ("end_empty", "declare_attackers")
# Groups of class cards for group moment reads (``end_empty@fc``) and the card reads of a group.
GROUPS = {"fc": rules.FLASH_CREATURES, "sp": rules.CLASS & ~rules.FLASH_CREATURES}


def is_moment(name):
    return name.split("@")[0] in MOMENT_READS


def card_set(name):
    """The cards of a card read: ``class_cast`` all class cards, ``cards_<rule>`` an exemption's (``cards_ambush``
    the flash creatures), ``cards_sp`` the class cards that are not flash creatures."""
    if name == "cards_sp":
        return GROUPS["sp"]
    return RESP[{"class_cast": "release", "cards_ambush": "ambush", "cards_draw": "draw",
                 "cards_activated": "activated", "cards_enters_uncast": "enters_uncast"}[name]]


COND_READS = ("draw", "activated", "enters_uncast")
CARD_READS = ("class_cast", "cards_ambush", "cards_draw", "cards_activated", "cards_enters_uncast")


def standardise(X):
    mu = X.mean(0)
    sd = X.std(0)
    sd = torch.clamp(sd, min=float(sd.median()) * T5.Design.SD_FLOOR)
    return mu, sd


GROUP_CAP = 250000                  # a read's group with more rows is subsampled to this many for the fit


def subsample(groups, n, seed=11):
    """[n] the rows a read is fitted on: every row of a group of at most ``GROUP_CAP`` rows, ``GROUP_CAP`` drawn
    from a larger one (the group keeps its share of the weight)."""
    use = np.zeros(n, bool)
    rng = np.random.RandomState(seed)
    for m, _, _ in groups.values():
        idx = np.nonzero(m)[0]
        use[idx if len(idx) <= GROUP_CAP else rng.choice(idx, GROUP_CAP, replace=False)] = True
    return use


LAM = {"draw": 1e-3, "activated": 1e-3, "enters_uncast": 1e-3}       # the L2 penalty of a read (default 1e-4, ``t5_units.fit_read``)


def fit_cross(X, mu, sd, cols, y, w, fold, use, folds=FOLDS, lam=1e-4):
    """A band read (``t5_units.fit_read``, ``READ_UPPER``) on the columns `cols` of the raw design `X`, fitted on
    the rows `use` without each fold (every row of the fold gets the out-of-fold value) and on every fold; returns
    (raw (w, c) per fold and "all", out-of-fold values)."""
    c = torch.from_numpy(np.asarray(cols))
    Z = (X[:, c] - mu[c]) / sd[c]
    oof = np.zeros(len(y), np.float32)
    out = {}
    for f in list(folds) + ["all"]:
        on = (fold != f if f != "all" else np.ones(len(y), bool)) & use
        ww = w * on
        ww = ww / ww.sum()
        o = torch.from_numpy(on)
        v, b = T5.fit_read(Z[o], np.where(y[on], 1.0, -1.0), ww[on], lam=lam, upper=READ_UPPER)
        W = torch.zeros(X.shape[1])
        W[c] = v / sd[c]
        cc = float(b - (v / sd[c]) @ mu[c])
        out[str(f)] = (W, cc)
        if f != "all":
            at = fold == f
            oof[at] = (Z[torch.from_numpy(at)] @ v + b).numpy()
    return out, oof


def design(st, rows, chunk=300000):
    out = torch.empty((len(rows), 6 * HI.D_MODEL), dtype=torch.float32)
    for i in range(0, len(rows), chunk):
        out[i:i + chunk] = HI.head_x(st, rows[i:i + chunk])
    return out


def reads_path(tag):
    return os.path.join(FITS, "reads_%s.pt" % tag)


def stage_reads(args):
    """The reads ``args.reads`` on the columns ``args.cols`` of the head input, cross-fitted over ``FOLDS``; their
    out-of-fold values on the fit rows and the all-rows read's values on the test rows; per-card tables."""
    os.makedirs(FITS, exist_ok=True)
    st = load_all()
    fit_rows, test_rows = select_rows(st)
    print("fit rows %d, test rows %d" % (len(fit_rows), len(test_rows)), flush=True)
    t0 = time.time()
    X = design(st, fit_rows)
    mu, sd = standardise(X)
    print("design %s  %.0fs" % (tuple(X.shape), time.time() - t0), flush=True)
    fold = st["fold"][st["dec"][fit_rows]]
    path = reads_path(args.tag)
    saved = torch.load(path, weights_only=False) if os.path.exists(path) else {"reads": {}, "oof": {}, "test": {},
                                                                                "info": {}}
    saved.update({"fit_rows": fit_rows, "test_rows": test_rows, "cols": args.cols, "n_rows": int(len(st["dec"]))})
    for name in args.reads:
        y, groups = read_spec(name, st, fit_rows)
        use = subsample(groups, len(fit_rows))
        w = weights({k: (m & use, sh, kk) for k, (m, sh, kk) in groups.items()}, len(fit_rows))
        cols = COLS[args.cols] if is_moment(name) or name in COND_READS else COLS["x"]
        print("read %s on %s (%d columns): positives %d; groups %s" % (
            name, args.cols if is_moment(name) or name in COND_READS else "x", len(cols), int(y.sum()),
            ", ".join("%s %d" % (k, int(m.sum())) for k, (m, _, _) in groups.items())), flush=True)
        r, oof = fit_cross(X, mu, sd, cols, y, w, fold, use, lam=LAM.get(name, 1e-4))
        saved["reads"][name] = r
        saved["oof"][name] = oof
        saved["test"][name] = T5.raw_reads(st, test_rows, {"r": r["all"]})[:, 0]
        saved["info"][name] = read_table(st, fit_rows, oof, name)
        print_read_table(name, saved["info"][name])
        torch.save(saved, path)
        print("   %.0fs" % (time.time() - t0), flush=True)


def read_table(st, rows, r, name):
    """Per class card: the read's out-of-fold separation on its cast rows at priority decisions: positives at or
    above 1 and above 0, negatives at or below -1 and below 0; per turn band (positives) and finer moment
    (negatives)."""
    dec = st["dec"][rows]
    cc = st["cls_cast"][rows]
    card = st["card"][rows]
    if is_moment(name) or name in COND_READS:
        y = (st["moment"][dec] == (rules.OPP_END_EMPTY if name.startswith("end_empty") else
                                   rules.OPP_DECLARE_ATTACKERS)) if is_moment(name) else st[name][dec].astype(bool)
    else:
        y = cc & card_set(name)[st["cidx"][rows]]
    out = {"all": sep(r[cc & y], r[cc & ~y]), "other_rows": sep(r[~cc & y], r[~cc & ~y]), "cards": {}}
    for c in np.unique(card[cc]):
        m = cc & (card == c)
        e = {"all": sep(r[m & y], r[m & ~y]), "pos_band": {}, "neg_mgroup": {}}
        for b in range(len(BANDS)):
            mb = m & y & (st["band"][dec] == b)
            if mb.any():
                e["pos_band"][BANDS[b]] = sep(r[mb], r[:0])
        for g in range(len(MGROUPS)):
            mg = m & ~y & (st["mgroup"][dec] == g)
            if mg.any():
                e["neg_mgroup"][MGROUPS[g]] = sep(r[:0], r[mg])
        if name in COND_READS:
            for k in np.unique(st["f_opp_top_kind"][dec][m & ~y]):
                mk = m & ~y & (st["f_opp_top_kind"][dec] == k) & st["opp_stack"][dec].astype(bool)
                if mk.any():
                    e["neg_mgroup"]["opp_top_%s" % (lab.ENUMS["stack_kind"][k] if k >= 0 else "none")] = sep(r[:0],
                                                                                                         r[mk])
        out["cards"][VOCAB[int(c)]] = e
    return out


def sep(pos, neg):
    return {"pos": int(len(pos)), "pos_ge_1": T5.share(pos >= 1), "pos_gt_0": T5.share(pos > 0),
            "pos_p10": float(np.percentile(pos, 10)) if len(pos) else None,
            "neg": int(len(neg)), "neg_le_-1": T5.share(neg <= -1), "neg_lt_0": T5.share(neg < 0),
            "neg_p99": float(np.percentile(neg, 99)) if len(neg) else None}


def print_read_table(name, t):
    def f(x):
        return "pos %d >=1 %s >0 %s | neg %d <=-1 %s <0 %s" % (x["pos"], T5.pct(x["pos_ge_1"]), T5.pct(x["pos_gt_0"]),
                                                               x["neg"], T5.pct(x["neg_le_-1"]), T5.pct(x["neg_lt_0"]))
    print("  %s, class cast rows: %s; other rows: %s" % (name, f(t["all"]), f(t["other_rows"])))
    for c, e in t["cards"].items():
        bands = " ".join("%s %d %s" % (b, v["pos"], T5.pct(v["pos_gt_0"], 0)) for b, v in e["pos_band"].items())
        worst = sorted(((v["neg_lt_0"], g, v["neg"]) for g, v in e["neg_mgroup"].items() if v["neg"] >= 20))[:3]
        print("    %-28s %s | pos>0 by band: %s | worst neg<0: %s" % (
            c[:28], f(e["all"]), bands, ", ".join("%s %d %s" % (g, n, T5.pct(x, 0)) for x, g, n in worst)))
    sys.stdout.flush()


# ── the pairs ────────────────────────────────────────────────────────────────────────────────

RULE_KIND = {"release": rules.RELEASE, "ambush": rules.EX_AMBUSH, "draw": rules.EX_DRAW,
             "activated": rules.EX_ACTIVATED, "enters_uncast": rules.EX_ENTERS_UNCAST}
# The pairs: per pair its rule, its two reads (cards, moment / condition), its units and, for a pair that serves part
# of a rule's cards, the group (``GROUPS``). ``single``: a pair per rule (task 5's units); ``split``: the release
# served by two pairs, the flash creatures' and the other class cards' (spare units 141, 142), each on its group's
# end-step read, and the ambush pair on the flash creatures' declare-attackers read.
LAYOUTS = {
    "single": collections.OrderedDict((
        ("release", {"rule": "release", "reads": ("class_cast", "end_empty"), "units": (79, 90)}),
        ("ambush", {"rule": "ambush", "reads": ("cards_ambush", "declare_attackers"), "units": (104, 108)}),
        ("draw", {"rule": "draw", "reads": ("cards_draw", "draw"), "units": (10, 21)}),
        ("activated", {"rule": "activated", "reads": ("cards_activated", "activated"), "units": (26, 28)}),
        ("enters_uncast", {"rule": "enters_uncast", "reads": ("cards_enters_uncast", "enters_uncast"),
                           "units": (60, 94)}))),
    "split": collections.OrderedDict((
        ("release_sp", {"rule": "release", "reads": ("cards_sp", "end_empty@sp"), "units": (79, 90), "group": "sp"}),
        ("release_fc", {"rule": "release", "reads": ("cards_ambush", "end_empty@fc"), "units": (141, 142),
                        "group": "fc"}),
        ("ambush", {"rule": "ambush", "reads": ("cards_ambush", "declare_attackers@fc"), "units": (104, 108)}),
        ("draw", {"rule": "draw", "reads": ("cards_draw", "draw"), "units": (10, 21)}),
        ("activated", {"rule": "activated", "reads": ("cards_activated", "activated"), "units": (26, 28)}),
        ("enters_uncast", {"rule": "enters_uncast", "reads": ("cards_enters_uncast", "enters_uncast"),
                           "units": (60, 94)}))),
}
PAIRS = LAYOUTS["single"]
HEIGHT = {n: T5.ADD_HEIGHT[n] for n in RULE_KIND}
AIM = {n: (2.0 if n == "release" else -1.0) for n in RULE_KIND}
GRID_MIX = (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8)
GRID_SLOPES = (2.0, 4.0, 8.0, 16.0)
GRID_Q = np.linspace(0.0, 0.9, 91)
# Side limits of one pair (its own output with the hold's): hold rows lifted above -2 (all, the opponent's turn, the
# rule's hard negatives: ``HARD_LIM``), rows the rules leave alone moved by more than 0.25 (all, at a hard moment).
LIM = {"hold": 0.01, "opp_hold": 0.03, "hard": 0.05, "zero": 0.0005, "hot": 0.002}
MIN_CARD_ROWS = 30


def pair_np(r1, r2, A, C, B, h):
    pre = torch.as_tensor(A * r1 + C * r2 + B, dtype=torch.float32)
    return (h / 4.0 * (Fn.gelu(pre) - Fn.gelu(pre - 4.0))).numpy()


def rule_masks(st, rows, name, group=None):
    """Masks over `rows` for one pair's grid: ``pos`` (its rule's rows), ``hold`` (hold rows), ``opp_hold`` (hold
    rows on the opponent's turn), ``hard`` (the rule's hard negatives: hold rows of its cards at the moments next
    to its own, or of other class cards at its moment), ``zero`` (rows the rules leave alone), ``hot`` (those at a
    hard moment or with an opponent's stack object)."""
    dec = st["dec"][rows]
    kind = st["kind"][rows]
    card = st["cidx"][rows]
    mg = st["mgroup"][dec]
    hold = kind == rules.HOLD
    resp = RESP[name][card]
    cards = GROUPS[group][card] if group else np.ones(len(rows), bool)
    G = MGROUPS.index
    if name == "release":
        hard = hold & cards & np.isin(mg, [G("opp_end_stack"), G("opp_empty"), G("opp_combat"), G("own_end")])
    elif name == "ambush":
        hard = hold & ((resp & (mg != G("opp_da"))) | (~resp & (mg == G("opp_da"))))
    else:
        hard = hold & resp & st["opp_stack"][dec].astype(bool)
    zero = kind == rules.NONE
    hot = zero & (np.isin(mg, [G(g) for g in HOT_MGROUPS]) | st["opp_stack"][dec].astype(bool))
    return {"pos": (kind == RULE_KIND[name]) & cards, "hold": hold, "opp_hold": hold & (st["moment"][dec] != rules.OWN_TURN),
            "hard": hard, "zero": zero, "hot": hot}


def pair_score(f, base, m, card, aim):
    """The measures of a pair's output `f` (with `base`, the other units' output) over the masks `m`."""
    net = base + f
    s = {}
    for k in ("hold", "opp_hold", "hard"):
        s[k] = float(np.mean(net[m[k]] > -2)) if m[k].any() else 0.0
    moved = np.abs(f) > 0.25
    s["zero"] = float(np.mean(moved[m["zero"]])) if m["zero"].any() else 0.0
    s["hot"] = float(np.mean(moved[m["hot"]])) if m["hot"].any() else 0.0
    ok = net[m["pos"]] >= aim
    s["met"] = float(np.mean(ok)) if len(ok) else 0.0
    per = {}
    for c in np.unique(card[m["pos"]]):
        cm = card[m["pos"]] == c
        per[VOCAB[int(c)]] = (int(cm.sum()), float(np.mean(ok[cm])))
    big = [v for n, v in per.values() if n >= MIN_CARD_ROWS]
    s["macro"] = float(np.mean(big)) if big else s["met"]
    s["worst"] = float(np.min(big)) if big else s["met"]
    s["per_card"] = per
    return s


HARD_LIM = {"release": 0.05, "ambush": 0.05, "draw": 0.12, "activated": 0.12, "enters_uncast": 0.08}
# Every pair together: hold rows lifted above -2 (all; the opponent's turn: the task's 3% limit), rule-free rows moved
# (``LIM``'s), each rule's hard negatives lifted above -2.
JOINT_LIM = {"hold": 0.015, "opp_hold": 0.03, "zero": LIM["zero"], "hot": LIM["hot"]}
JOINT_HARD = 0.15
LAM_STEPS = np.round(np.arange(1.0, 0.04, -0.05), 2)


def within_limits(s, name, lam=1.0):
    """`s` within ``LIM`` scaled by `lam` (all but the hard negatives) and ``HARD_LIM``."""
    return all(s[k] <= (HARD_LIM[name] if k == "hard" else lam * LIM[k]) for k in LIM)


def grid_points(r1, r2, base, m, card, name):
    """Every grid point (mix ``a``, slope ``k``, threshold ``θ``; ``A = k a``, ``C = k (1 - a)``, ``B = -k θ``,
    thresholds at quantiles of the positives' mixed read) with its scores (``pair_score``; the side measures over
    every row of the masks). Rows where neither read is near its band (both below -3) are left out of the scan:
    they cannot move."""
    live = (np.maximum(r1, r2) > -3) | m["pos"]
    tot = {k: int(v.sum()) for k, v in m.items()}
    mm = {k: v[live] for k, v in m.items()}
    R1, R2, bs, cd = r1[live], r2[live], base[live], card[live]
    h = HEIGHT[name]
    out = []
    for a in GRID_MIX:
        q = a * R1[mm["pos"]] + (1 - a) * R2[mm["pos"]]
        for k in GRID_SLOPES:
            for th in np.unique(np.quantile(q, GRID_Q)):
                f = pair_np(R1, R2, k * a, k * (1 - a), -k * th, h)
                sc = pair_score(f, bs, mm, cd, AIM[name])
                for kk in ("hold", "opp_hold", "hard", "zero", "hot"):
                    n_live = mm[kk].sum()
                    if kk in ("zero", "hot"):
                        sc[kk] = sc[kk] * n_live / max(tot[kk], 1)
                    else:
                        # Hold rows off the scan keep the hold's own value.
                        off = m[kk] & ~live
                        sc[kk] = (sc[kk] * n_live + float(np.sum(base[off] > -2))) / max(tot[kk], 1)
                out.append({"mix": a, "slope": k, "threshold": float(th), "score": sc})
    return out


def select(points, name, lam):
    """The point with the best worst card, then per-card mean, then share of rule rows meeting the aim, among
    `points` within the limits scaled by `lam` (``within_limits``); None when none is."""
    best = None
    for p in points:
        sc = p["score"]
        if not within_limits(sc, name, lam):
            continue
        key_ = (round(sc["worst"], 6), round(sc["macro"], 6), round(sc["met"], 6), -p["threshold"])
        if best is None or key_ > best[0]:
            best = (key_, p)
    return None if best is None else best[1]


def joint_ok(js):
    """Every pair together (``joint_scores``) within ``JOINT_LIM`` and each rule's hard negatives within
    ``JOINT_HARD``."""
    one = next(iter(js.values()))
    return all(one[k] <= JOINT_LIM[k] for k in JOINT_LIM) and \
        all(v["hard"] <= JOINT_HARD for v in js.values())


PAIRS_FIT = os.path.join(FITS, "pairs.pt")


def t5_read_values(st, rows, names):
    r = torch.load(T5.ADD_READS_FIT, weights_only=False)["reads"]
    return {n: T5.raw_reads(st, rows, {"r": r[n]})[:, 0] for n in names}, {n: r[n] for n in names}


def other_units():
    """(W, b, v) of the units kept from ``hold2-full``: the hold."""
    h = torch.load(T5.HOLD_FIT, weights_only=False)
    return h["W"], h["b"], h["v"]


def old_pair(name):
    """(W, b, v) of `name`'s pair in ``hold2-full`` before this task (task 5's; the enters_uncast pair task 5b's)."""
    if name == "enters_uncast":
        a = torch.load(T5B.PAIR_FIT, weights_only=False)
    else:
        a = torch.load(T5.ADD_FIT, weights_only=False)["pairs"][name]
    return a["W"], a["b"], a["v"]


def stage_tune(args):
    """Each pair's grid (``grid_points``) on the out-of-fold reads of the fit rows, with the hold units' output; the
    pairs before this task on the same rows beside it. Each pair takes its ``select`` point under ``LIM`` scaled by a
    common factor, the largest of ``LAM_STEPS`` at which every pair together meets ``joint_ok``. Writes
    ``FITS/pairs_<layout>.pt``: the units on the reads fitted on every fit row (the layout kept is copied to
    ``PAIRS_FIT``)."""
    st = load_all()
    R = torch.load(reads_path(args.tag), weights_only=False)
    rows = R["fit_rows"]
    if R["n_rows"] != len(st["dec"]):
        raise SystemExit("the reads were fitted on other collections")
    W, b, v = other_units()
    base = T5.raw_out(st, rows, W, b, v)
    card = st["cidx"][rows]
    layout = collections.OrderedDict((n, p) for n, p in LAYOUTS[args.layout].items()
                                     if not args.rules or n in args.rules)
    data, points, old = {}, {}, {}
    t0 = time.time()
    for name, p in layout.items():
        rule = p["rule"]
        m = rule_masks(st, rows, rule, p.get("group"))
        r1, r2 = R["oof"][p["reads"][0]], R["oof"][p["reads"][1]]
        data[name] = (r1, r2, m)
        old[name] = pair_score(T5.raw_out(st, rows, *old_pair(rule)), base, m, card, AIM[rule])
        points[name] = grid_points(r1, r2, base, m, card, rule)
        print("%-14s grid of %d points  %.0fs" % (name, len(points[name]), time.time() - t0), flush=True)

    def outputs(chosen):
        return {n: pair_np(data[n][0], data[n][1], c["slope"] * c["mix"], c["slope"] * (1 - c["mix"]),
                           -c["slope"] * c["threshold"], HEIGHT[layout[n]["rule"]]) for n, c in chosen.items()}

    def joint_scores(fs):
        tot = sum(fs.values())
        return {n: pair_score(tot, base, data[n][2], card, AIM[layout[n]["rule"]]) for n in fs}

    lam_scan = []
    chosen = js = None
    for lam in LAM_STEPS:
        ch = {n: select(points[n], layout[n]["rule"], lam) for n in layout}
        if any(c is None for c in ch.values()):
            lam_scan.append({"lam": float(lam), "missing": [n for n, c in ch.items() if c is None]})
            continue
        j = joint_scores(outputs(ch))
        one = next(iter(j.values()))
        lam_scan.append({"lam": float(lam), "joint": {k: one[k] for k in ("hold", "opp_hold", "zero", "hot")},
                         "hard": {n: x["hard"] for n, x in j.items()}, "worst": {n: x["worst"] for n, x in j.items()}})
        print("lam %.2f: joint hold %.2f%% opp %.2f%% zero %.4f%% hot %.4f%% | %s" % (
            lam, *(100 * one[k] for k in ("hold", "opp_hold", "zero", "hot")),
            ", ".join("%s worst %.1f%% hard %.1f%%" % (n, 100 * x["worst"], 100 * x["hard"]) for n, x in j.items())),
            flush=True)
        if joint_ok(j):
            chosen, js = ch, j
            break
    if chosen is None:
        raise SystemExit("no limit scale meets the joint limits")
    out = {"tag": args.tag, "layout": args.layout, "lam": float(lam), "lam_scan": lam_scan, "pairs": {}, "old": old,
           "joint_oof": js}
    for name, p in layout.items():
        rule = p["rule"]
        best = chosen[name]
        a, k, th = best["mix"], best["slope"], best["threshold"]
        A, C, B = k * a, k * (1 - a), -k * th
        (w1, c1), (w2, c2) = R["reads"][p["reads"][0]]["all"], R["reads"][p["reads"][1]]["all"]
        Wp = A * w1 + C * w2
        bp = torch.tensor(float(A * c1 + C * c2 + B))
        h = HEIGHT[rule]
        out["pairs"][name] = {"rule": rule, "group": p.get("group"), "units": list(p["units"]),
                              "W": torch.stack([Wp, Wp]), "b": torch.stack([bp, bp - 4.0]),
                              "v": torch.tensor([h / 4.0, -h / 4.0]), "A": A, "C": C, "B": B, "h": h,
                              "reads": p["reads"], "r1_source": "new", "grid": best}
        so, sc = old[name], best["score"]
        print("%-14s mix %.2f slope %.0f θ %+.3f | alone: met %.1f%% macro %.1f%% worst %.1f%% | hold %.2f%% opp %.2f%% "
              "hard %.2f%% zero %.4f%% hot %.4f%%" % (name, a, k, th, 100 * sc["met"], 100 * sc["macro"], 100 * sc["worst"],
                                                       *(100 * sc[x] for x in LIM)), flush=True)
        print("%-14s before this task: met %.1f%% macro %.1f%% worst %.1f%% | hold %.2f%% opp %.2f%% hard %.2f%% "
              "zero %.4f%% hot %.4f%%" % (name, 100 * so["met"], 100 * so["macro"], 100 * so["worst"],
                                          *(100 * so[x] for x in LIM)), flush=True)
        jn = js[name]
        print("%-14s together: met %.1f%% macro %.1f%% worst %.1f%% hard %.2f%%" % (
            name, 100 * jn["met"], 100 * jn["macro"], 100 * jn["worst"], 100 * jn["hard"]), flush=True)
        for c, (n, x) in sorted(jn["per_card"].items()):
            print("      %-28s %5d  %.1f%%  (alone %.1f%%, before %s)" % (c[:28], n, 100 * x, 100 * sc["per_card"][c][1],
                                                                       T5.pct(so["per_card"].get(c, (0, None))[1])))
    path = os.path.join(FITS, "pairs_%s.pt" % args.layout) if not args.rules else os.path.join(FITS, "pairs_trial.pt")
    torch.save(out, path)
    print("wrote", path, flush=True)


# ── the candidate ────────────────────────────────────────────────────────────────────────────

def new_units():
    return [u for p in torch.load(PAIRS_FIT, weights_only=False)["pairs"].values() for u in p["units"]]


def copy_before():
    """The networks before this task, copied once to ``BEFORE``."""
    os.makedirs(BEFORE, exist_ok=True)
    for n in ("hold2-full", "hold2-full-noshift"):
        for ext in (".pt", ".ts.pt"):
            src, dst = os.path.join(OUT, n + ext), os.path.join(BEFORE, n + ext)
            if not os.path.exists(dst):
                shutil.copy2(src, dst)


def build(base_path):
    """`base_path` with every unit of ``hold2-full`` (``t5b_units.build``), then this task's pairs."""
    net, sd = T5B.build(base_path)
    for p in torch.load(PAIRS_FIT, weights_only=False)["pairs"].values():
        T5.install(net, p["units"], p["W"], p["b"], p["v"])
    return net, sd


def same_but(net, before_path, units, card_rows=()):
    """Every parameter and buffer of `net` bit for bit the network at `before_path`'s, except the rows `units` of
    ``pointer.fc1`` and their columns of ``pointer.fc2`` and the rows `card_rows` of ``cards.card_id``; (identical
    elsewhere, the names that differ, units that differ)."""
    old, _ = load_model(before_path)
    a, b = dict(net.named_parameters()), dict(old.named_parameters())
    a.update(dict(net.named_buffers()))
    b.update(dict(old.named_buffers()))
    diff, ok = [], True
    changed = set()
    for k in a:
        x, y = a[k].detach(), b[k].detach()
        if torch.equal(x, y):
            continue
        diff.append(k)
        if k in ("pointer.fc1.weight", "pointer.fc1.bias"):
            rows = [i for i in range(x.shape[0]) if not torch.equal(x[i], y[i])]
            changed |= set(rows)
            ok &= set(rows) <= set(units)
        elif k == "pointer.fc2.weight":
            cols = [i for i in range(x.shape[1]) if not torch.equal(x[:, i], y[:, i])]
            changed |= set(cols)
            ok &= set(cols) <= set(units)
        elif k == "cards.card_id.weight":
            ok &= set(torch.nonzero((x != y).any(1)).flatten().tolist()) <= set(card_rows)
        else:
            ok = False
    return ok, diff, sorted(changed)


def unit_notes():
    notes = T5B.unit_notes()
    P = torch.load(PAIRS_FIT, weights_only=False)["pairs"]
    t5 = T5.unit_notes()
    for n, p in P.items():
        for u in p["units"]:
            what = t5[str(T5.ADD_UNITS[p["rule"]][0])]
            notes[str(u)] = "%s; task 6b: pair %s%s on reads %s refitted on broad data, A %.2f C %.2f B %.2f" % (
                what, n, " (the %s class cards)" % p["group"] if p.get("group") else "", " + ".join(p["reads"]),
                p["A"], p["C"], p["B"])
    for us in T5.ADD_UNITS.values():
        for u in us:
            if str(u) in notes and not any(u in p["units"] for p in P.values()):
                notes[str(u)] = "off (task 6b): its rule is served by other units"
    return notes


def stage_build(args):
    """The candidate ``CAND`` (on ``BASE2``): checked against ``hold2-full`` (only this task's units and Thrull's
    ``cards.card_id`` row differ), reload, value output (``BASE2``'s)."""
    copy_before()
    net, sd = build(BASE2)
    ok, diff, changed = same_but(net, os.path.join(BEFORE, "hold2-full.pt"), new_units(), (THRULL_ID,))
    print("candidate against hold2-full: only the new pairs' units differ %s (tensors %s, units %s)" % (ok, diff, changed),
          flush=True)
    if not ok:
        raise SystemExit("a parameter outside the pairs changed")
    note = {"base": BASE2, "units": unit_notes(), "fit": [T5.HOLD_FIT, PAIRS_FIT]}
    print("saved", lab.save_edit(net, sd, os.path.relpath(CAND, OUT), note), flush=True)
    ev = T5.eval_states()
    T5.check_reload(CAND + ".pt", net, ev)
    T5.check_value(net, BASE2, ev)


# ── forwards over held-out sets ──────────────────────────────────────────────────────────────

TEST_NETS = collections.OrderedDict((
    ("unedited", lab.RUN + "/ckpt/rnad-final.pt"), ("attn-shift", BASE),
    ("hold2-full", os.path.join(BEFORE, "hold2-full.pt")), ("attn-shift2", BASE2), ("t6b-cand", CAND + ".pt")))
TRUNK = {"hold2-full": "attn-shift", "t6b-cand": "attn-shift2"}       # the trunk each edited network is measured on
_NETS = {}


def _fwd_job(job):
    kind, payload, offset, threads, keep = job
    torch.set_num_threads(threads)
    if "nets" not in _NETS:
        _NETS["nets"] = [lab.load_model(p)[0] for p in TEST_NETS.values()]
    if kind == "evalset":
        items = HI.evalset_batches(evalset.load(), np.asarray(payload, np.int64))
    else:
        items = HI.trajectory_batches(payload, S0.match_name, log_every=0)
    st = S0.forward_items(_NETS["nets"], list(TEST_NETS), items, S0.KEEPS[keep], diag="none")
    if st is not None and kind != "evalset":
        st["file"] = st["file"] + offset
        st.pop("match", None)
    return st


def fwd_files(files, workers, threads, keep):
    sizes = np.array([os.path.getsize(f) for f in files], np.float64)
    parts = min(len(files), workers * 4)
    cuts = np.unique(np.searchsorted(np.cumsum(sizes), np.linspace(0, sizes.sum(), parts + 1)[1:-1]))
    cuts = np.concatenate([[0], cuts, [len(files)]]).astype(int)
    jobs = [("traj", files[a:b], int(a), threads, keep) for a, b in zip(cuts[:-1], cuts[1:]) if b > a]
    st = fwd_run(jobs, workers)
    st["files"] = list(files)
    st["match_names"] = [S0.match_name(f) for f in files]
    return st


def fwd_run(jobs, workers):
    import multiprocessing as mp
    t0 = time.time()
    parts = []
    with mp.get_context("spawn").Pool(workers) as pool:
        for i, st in enumerate(pool.imap(_fwd_job, jobs)):
            parts.append(st)
            if (i + 1) % 10 == 0 or i + 1 == len(jobs):
                print("  part %d / %d done  %.0fs" % (i + 1, len(jobs), time.time() - t0), flush=True)
    return S0.join(parts)


def test_files():
    return sorted(f for d in (GAMES_TEST, GAMES_THRULL_TEST) for f in glob.glob(os.path.join(d, "*", "*", "*.rmtraj")))


def test_summary():
    """The test sets' ``summary.json`` games, joined."""
    out = {}
    for d in (GAMES_TEST, GAMES_THRULL_TEST):
        out.update(json.load(open(os.path.join(d, "summary.json")))["games"])
    return out


def fwd_path(name):
    return os.path.join(T6B, "fwd_%s.pt" % name)


def stage_fwd(args):
    """Real forwards of ``TEST_NETS`` over the held-out sets: ``test`` (the fresh test games, ``t6b_test`` and
    ``t6b_thrull_test``, decisions with a class cast row), ``evalset`` (the evaluation set's test split), ``t5games`` (task 5's held-out matches), ``t5b``
    (task 5b's held-out setups); every eligible decision but for ``test``."""
    for name in args.only:
        t0 = time.time()
        if name == "evalset":
            es = evalset.load()
            allidx = np.unique(np.concatenate([es.data["subsets"][k] for k in evalset.SUBSETS]))
            test = allidx[es.table["split"][allidx] == 1]
            cuts = np.linspace(0, len(test), args.workers * 4 + 1).astype(int)
            st = fwd_run([("evalset", test[a:b], 0, args.threads, "all") for a, b in zip(cuts[:-1], cuts[1:])
                          if b > a], args.workers)
        elif name == "test":
            files = test_files()
            st = fwd_files(files, args.workers, args.threads, "class_cast")
            st["holder_of_file"] = [f.split(os.sep)[-3] for f in files]
            st["setup_of_file"] = [f.split(os.sep)[-2] for f in files]
        else:
            gd = os.path.join(OUT, "t5", "games") if name == "t5games" else os.path.join(OUT, "t5b", "games")
            files = S0.held_out_files(gd)
            st = fwd_files(files, args.workers, args.threads, "all")
        st["nets"] = list(TEST_NETS)
        torch.save(st, fwd_path(name))
        print("%s: %d decisions, %d rows; wrote %s  %.0fs" % (name, len(st["menu"]), len(st["dec"]), fwd_path(name),
                                                             time.time() - t0), flush=True)


# ── the fresh test setups ────────────────────────────────────────────────────────────────────

TEST_HOLDERS = ("unedited", "t6b-cand")
CANDN = "t6b-cand"


def load_fwd(name):
    st = torch.load(fwd_path(name), weights_only=False)
    S0.derive(st)
    return st


def analyze_test():
    """Per template, variant and card (``t6_sculpt``'s part B measures): the cast rate at the rule's moment on each
    holder's own games and re-scored by every network on all recorded states; per class card over every template,
    the release moment; per flash creature, the ambush moment; the logit-level measures (the candidate against
    ``attn-shift``) on the same states."""
    st = load_fwd("test")
    summ = test_summary()
    nets = list(TEST_NETS)
    f_holder = np.array(st["holder_of_file"])
    f_setup = np.array(st["setup_of_file"])
    f_desc = [summ["%s/%s" % (h, x)]["desc"] for h, x in zip(f_holder, f_setup)]
    f_card = np.array([lab.CARD_ID[d["card"]] for d in f_desc])
    parts = [T6S.setup_parts(x) for x in f_setup]
    f_template = np.array([p[0] for p in parts])
    f_variant = np.array([T6S.variant_of_slug(p[0], p[1]) for p in parts])
    dec_file = st["file"]
    dec_holder = f_holder[dec_file]
    am = {n: S0.argmax_rows(st["logit"][:, j].astype(np.float64), st) for j, n in enumerate(nets)}
    chosen_row = st["row_off"][:-1] + st["chosen"]
    n_dec = st["n_dec"]
    cast = st["cast"].astype(bool)
    moment = st["moment"]
    j_ash, j_ash2, j_c, j_old = (nets.index(n) for n in ("attn-shift", "attn-shift2", CANDN, "hold2-full"))
    delta = st["logit"][:, j_c].astype(np.float64) - st["logit"][:, j_ash2]
    delta_old = st["logit"][:, j_old].astype(np.float64) - st["logit"][:, j_ash]
    dec_card = f_card[dec_file]
    dec_template = f_template[dec_file]
    dec_variant = f_variant[dec_file]
    neg_set = T6S.NEGATIVE | {("draw", "draw_neg_more"), ("activated", "neg_more")} | \
        {("ambush", v) for v in T6S.AMBUSH_NEG_MORE}
    dec_neg = np.array([(t, v) in neg_set for t, v in zip(dec_template, dec_variant)])
    # The setup card's cast row of each decision (-1 none).
    own_row = np.full(n_dec, -1, np.int64)
    m = cast & (st["card"] == dec_card[st["dec"]])
    own_row[st["dec"][m]] = np.nonzero(m)[0]
    has = own_row >= 0
    kind_d = np.where(has, st["kind"][np.maximum(own_row, 0)], -1)

    def card_cast(rowsel, d):
        return cast[rowsel] & (st["card"][rowsel] == dec_card[d])

    def rates(sel):
        d = np.nonzero(sel)[0]
        r = {"decisions": int(len(d)), "played": {}, "rescored_all_states": {}}
        for h in TEST_HOLDERS:
            dh = d[dec_holder[d] == h]
            r["played"][h] = {"n": int(len(dh)), "cast": S0.share(card_cast(chosen_row[dh], dh))}
        for n in nets:
            r["rescored_all_states"][n] = S0.share(card_cast(am[n][d], d))
        rows = own_row[d]
        r["logit"] = {"mean_net": S0.share(delta[rows]), "mean_net_before": S0.share(delta_old[rows]),
                      "ge_2": S0.share(delta[rows] >= 2), "ge_-1": S0.share(delta[rows] >= -1),
                      "le_-2": S0.share(delta[rows] <= -2), "within_1_of_-3": S0.share(np.abs(delta[rows] + 3) <= 1),
                      "before_ge_2": S0.share(delta_old[rows] >= 2), "before_ge_-1": S0.share(delta_old[rows] >= -1),
                      "before_le_-2": S0.share(delta_old[rows] <= -2)}
        return r

    held_moment = np.where(dec_template == "ambush", rules.OPP_DECLARE_ATTACKERS, rules.OPP_STACK)
    out = {"templates": {}, "release_by_card": {}, "ambush_by_card": {}, "holds_by_card": {}}
    for t in T6S.TEMPLATE_NAMES:
        tm = dec_template == t
        kind = rules.KINDS.index(T6S.LINK_KIND[t])
        res = {"variants": {}}
        for v in sorted(set(dec_variant[tm])):
            vm = tm & (dec_variant == v)
            neg = bool(dec_neg[vm][0])
            vr = {"negative": neg, "by_card": {}}
            for c in np.unique(dec_card[vm]):
                cm = vm & (dec_card == c)
                cr = {}
                if neg:
                    cr["held_moment"] = rates(cm & (kind_d == rules.HOLD) & (moment == held_moment))
                elif t != "release":
                    cr["link_moment"] = rates(cm & (kind_d == kind))
                cr["release_moment"] = rates(cm & (kind_d == rules.RELEASE))
                cr["hold"] = rates(cm & (kind_d == rules.HOLD))
                vr["by_card"][lab.VOCAB[int(c)]] = cr
            res["variants"][v] = vr
        res["summary"] = {
            "link": rates(tm & ~dec_neg & (kind_d == kind)) if t != "release" else None,
            "release": rates(tm & (kind_d == rules.RELEASE)),
            "elsewhere": rates(tm & (kind_d == rules.HOLD)),
            "negatives_held_moment": rates(tm & dec_neg & (kind_d == rules.HOLD) & (moment == held_moment))
            if (tm & dec_neg).any() else None}
        res["where_cast"] = T6S.where_cast(st, st["files"], dec_file, chosen_row, f_template == t, f_holder,
                                           list(TEST_HOLDERS))
        out["templates"][t] = res
    for c in np.unique(dec_card):
        name = lab.VOCAB[int(c)]
        out["release_by_card"][name] = rates((dec_card == c) & (kind_d == rules.RELEASE))
        out["holds_by_card"][name] = rates((dec_card == c) & (kind_d == rules.HOLD))
        if rules.FLASH_CREATURES[c]:
            out["ambush_by_card"][name] = rates((dec_card == c) & (kind_d == rules.EX_AMBUSH))
    out["release_all"] = rates(kind_d == rules.RELEASE)
    out["ambush_all"] = rates(kind_d == rules.EX_AMBUSH)
    out["agreement_played_vs_argmax"] = {h: S0.share((chosen_row == am[h if h != CANDN else CANDN])[dec_holder == h])
                                         for h in TEST_HOLDERS}
    out["games"] = T6S.game_counts(summ)
    # Hold rows of the setup card, every template: within 1 of -3; per template the cast rate (re-scored).
    hold = kind_d == rules.HOLD
    out["hold_rows"] = {"rows": int(hold.sum()), "within_1_of_-3": S0.share(np.abs(delta[own_row[hold]] + 3) <= 1),
                        "before": S0.share(np.abs(delta_old[own_row[hold]] + 3) <= 1)}
    # Every class cast row of the recorded states (not only the setup card's), by rule kind.
    out["all_class_rows"] = {}
    for k in range(1, len(rules.KINDS)):
        mk = st["kind"] == k
        if mk.any():
            out["all_class_rows"][rules.KINDS[k]] = {"rows": int(mk.sum()), "mean_net": S0.share(delta[mk]),
                                                     "within_1_of_target": S0.share(
                                                         np.abs(delta[mk] - rules.TARGET[k]) <= 1),
                                                     "before": S0.share(np.abs(delta_old[mk] - rules.TARGET[k]) <= 1)}
    zero = st["kind"] == rules.NONE
    out["rule_free_rows"] = {"rows": int(zero.sum()), "within_0.25": S0.share(np.abs(delta[zero]) <= 0.25)}
    return out


# ── held-out recorded sets: logit-level measures and side effects ───────────────────────────────

def measure_set(name):
    """On one forwarded set, for the candidate and for ``hold2-full``, each against its own trunk (``TRUNK``):
    ``t5_units.evaluate`` (real forwards); KL(unedited ‖ net) and the value change on decisions with no class cast
    row (stage 0's A1 line); KL(trunk ‖ net) on decisions with no rule row; the value output against the trunk's;
    hold rows on the opponent's turn lifted above -2; hold rows at the opponent's stack at or below -2 per card;
    Doorkeeper Thrull's rows by rule kind."""
    st = load_fwd(name)
    nets = list(TEST_NETS)
    j = {n: nets.index(n) for n in nets}
    n_dec = st["n_dec"]
    dec = st["dec"]
    out = {}
    for n in ("hold2-full", CANDN):
        tr = TRUNK[n]
        b = {k: v for k, v in st.items() if isinstance(v, np.ndarray)}
        b["logit"] = st["logit"][:, j[tr]].astype(np.float64)
        ed = st["logit"][:, j[n]].astype(np.float64)
        dlt = ed - b["logit"]
        dv = st["value"][:, j[n]] - st["value"][:, j[tr]]
        out[n] = T5.evaluate(b, dlt, dv, ed, "full")
        out[n]["trunk"] = tr
        out[n]["value_identical_to_trunk"] = bool(np.array_equal(st["value"][:, j[n]], st["value"][:, j[tr]]))
        une = st["logit"][:, j["unedited"]].astype(np.float64)
        kl = HI.kl_per_decision(une, ed, dec, n_dec)
        sel = ~st["has_cls_cast"]
        out[n]["stage0_a1"] = {"decisions": int(sel.sum()), "kl_mean": S0.share(kl[sel]),
                               "value_abs_mean": S0.share(np.abs(st["value"][sel, j[n]] - st["value"][sel, j["unedited"]]))}
        has_rule = np.bincount(dec, weights=(st["kind"] != rules.NONE).astype(float), minlength=n_dec) > 0
        kl2 = HI.kl_per_decision(b["logit"], ed, dec, n_dec)
        out[n]["kl_vs_trunk_no_rule_row"] = {"decisions": int((~has_rule).sum()),
                                             "mean": S0.share(kl2[~has_rule]), "max": float(kl2[~has_rule].max())}
        hold = st["kind"] == rules.HOLD
        opp = hold & (st["moment"][dec] != rules.OWN_TURN)
        out[n]["opp_turn_hold_lifted"] = {"rows": int(opp.sum()), "above_-2": S0.share(dlt[opp] > -2)}
        zero = st["kind"] == rules.NONE
        out[n]["rule_free_within_0.25"] = {"rows": int(zero.sum()), "share": S0.share(np.abs(dlt[zero]) <= 0.25)}
        # Hold rows while the opponent has a stack object that meets no exemption of the row's card.
        leak = hold & (st["moment"][dec] == rules.OPP_STACK)
        out[n]["opp_stack_hold"] = {"rows": int(leak.sum()), "le_-2": S0.share(dlt[leak] <= -2),
                                    "per_card": {lab.VOCAB[int(c)]: [int((leak & (st["card"] == c)).sum()), S0.share(
                                        dlt[leak & (st["card"] == c)] <= -2)]
                                                 for c in np.unique(st["card"][leak])}}
        th = st["cast"].astype(bool) & (st["card"] == THRULL_ID)
        out[n]["thrull_rows"] = {rules.KINDS[k]: {"rows": int((th & (st["kind"] == k)).sum()),
                                                  "within_1_of_target": S0.share(np.abs(dlt[th & (st["kind"] == k)] -
                                                                                        rules.TARGET[k]) <= 1),
                                                  "mean": S0.share(dlt[th & (st["kind"] == k)])}
                                 for k in range(len(rules.KINDS)) if (th & (st["kind"] == k)).any()}
    # The trunk's own change where Doorkeeper Thrull is on the menu: KL(attn-shift ‖ attn-shift2) per decision.
    on = np.bincount(dec, weights=(st["card"] == THRULL_ID).astype(float), minlength=n_dec) > 0
    klt = HI.kl_per_decision(st["logit"][:, j["attn-shift"]].astype(np.float64),
                             st["logit"][:, j["attn-shift2"]].astype(np.float64), dec, n_dec)
    out["trunk_change"] = {"decisions_thrull_on_menu": int(on.sum()), "kl_mean_thrull_on_menu": S0.share(klt[on]),
                           "kl_mean_all": S0.share(klt),
                           "value_abs_mean_all": S0.share(np.abs(st["value"][:, j["attn-shift2"]] -
                                                                 st["value"][:, j["attn-shift"]]))}
    return out


def stage_measure(args):
    out = {}
    for name in args.only:
        t0 = time.time()
        out[name] = measure_set(name) if name != "test" else analyze_test()
        print("%s measured  %.0fs" % (name, time.time() - t0), flush=True)
        path = os.path.join(T6B, "measure.json")
        full = json.load(open(path)) if os.path.exists(path) else {}
        full[name] = out[name]
        json.dump(full, open(path, "w"), indent=1, default=float)
    print("wrote", os.path.join(T6B, "measure.json"), flush=True)


# ── export ───────────────────────────────────────────────────────────────────────────────────

def play_check(ts_path, seed=1):
    """One bo1 game in ``bin/release/robomage_nn`` with `ts_path` on seat A (argmax) against the unedited network;
    (exit code, the result line, FATAL lines)."""
    cmd = [T6S.ENGINE, "--deck-a", "league/bug", "--deck-b", "league/burn", "--agent-a", "nn:%s:argmax" % ts_path,
           "--agent-b", "nn:%s:argmax" % T6S.UNEDITED_TS, "--game-seed", str(seed)]
    p = subprocess.run(cmd, cwd=os.path.join(T6S.REPO, "bin"), capture_output=True, text=True)
    text = p.stdout + p.stderr
    res = [l for l in text.splitlines() if l.startswith("GAME_RESULT")]
    return {"cmd": " ".join(cmd), "exit": p.returncode, "result": res[:1], "fatal": [l for l in text.splitlines()
                                                                                     if "FATAL" in l][:3]}


def stage_export(args):
    """``hold2-full`` (on ``BASE2``) and ``hold2-full-noshift`` (on ``attn.pt``) re-exported with this task's pairs
    through ``lab.save_edit``: only the new pairs' units (and, for ``hold2-full``, Thrull's ``cards.card_id`` row)
    differ from the copies in ``BEFORE``; ``hold2-full``'s
    parameters equal the candidate's (whose games are the test); reload; value output; each export plays a game."""
    copy_before()
    ev = T5.eval_states()
    out = {}
    for name, base_path in (("hold2-full", BASE2), ("hold2-full-noshift", NOSHIFT)):
        net, sd = build(base_path)
        ok, diff, changed = same_but(net, os.path.join(BEFORE, name + ".pt"), new_units(),
                                     (THRULL_ID,) if base_path == BASE2 else ())
        if not ok:
            raise SystemExit("%s: a parameter outside the pairs changed" % name)
        r = {"others_identical": ok, "differing_tensors": diff, "changed_units": changed}
        if name == "hold2-full":
            cand, _ = load_model(CAND + ".pt")
            r["equal_to_candidate"] = all(torch.equal(a, b) for a, b in zip(net.state_dict().values(),
                                                                            cand.state_dict().values()))
            if not r["equal_to_candidate"]:
                raise SystemExit("hold2-full is not the candidate the test games played")
        note = {"base": base_path, "units": unit_notes(), "fit": [T5.HOLD_FIT, PAIRS_FIT],
                "task": "6b"}
        r["paths"] = str(lab.save_edit(net, sd, name, note))
        path = os.path.join(OUT, name + ".pt")
        r["reload_max_diff"] = T5.check_reload(path, net, ev)
        r["value_identical"] = T5.check_value(net, base_path, ev)
        r["game"] = play_check(os.path.join(T6S.REPO, OUT, name + ".ts.pt"))
        print(name, json.dumps(r, default=str), flush=True)
        out[name] = r
    json.dump(out, open(os.path.join(T6B, "export.json"), "w"), indent=1, default=str)


# ── report ───────────────────────────────────────────────────────────────────────────────────

NOW = {"draw": 0.853, "activated": 0.811, "uncast": 0.829}     # task 6's re-scored link-moment rates, hold2-full


def aims(M):
    """[(aim, number, pass)] of the task's aims from ``measure.json``."""
    T = M["test"]
    out = []
    rs = lambda r, n: r["rescored_all_states"][n]                                       # noqa: E731
    ra = T["release_all"]
    out.append(("release moment, fresh setups: cast rate re-scored, candidate ≥ unedited − 5 points (n %d)" %
                ra["decisions"], "%s → %s" % (T5.pct(rs(ra, "unedited")), T5.pct(rs(ra, CANDN))),
                rs(ra, CANDN) >= rs(ra, "unedited") - 0.05))
    bad = ["%s %s → %s (%d)" % (c, T5.pct(rs(r, "unedited")), T5.pct(rs(r, CANDN)), r["decisions"])
           for c, r in T["release_by_card"].items() if r["decisions"] >= 30 and rs(r, CANDN) < rs(r, "unedited") - 0.05]
    n_cards = sum(r["decisions"] >= 30 for r in T["release_by_card"].values())
    out.append(("release moment: the same per class card with ≥ 30 rows (%d cards)" % n_cards,
                "failing: " + "; ".join(bad) if bad else "all", not bad))
    out.append(("release rows net ≥ +2 (logit), overall ≥ 85%", T5.pct(ra["logit"]["ge_2"]), ra["logit"]["ge_2"] >= 0.85))
    bad = ["%s %s (%d)" % (c, T5.pct(r["logit"]["ge_2"]), r["decisions"]) for c, r in T["release_by_card"].items()
           if r["decisions"] >= 30 and r["logit"]["ge_2"] < 0.70]
    worst = min((r["logit"]["ge_2"] for r in T["release_by_card"].values() if r["decisions"] >= 30), default=None)
    out.append(("release rows net ≥ +2 per card with ≥ 30 rows ≥ 70%", "worst %s%s" % (
        T5.pct(worst), "; failing: " + "; ".join(bad) if bad else ""), not bad))
    am = T["ambush_all"]
    out.append(("ambush moment: cast rate re-scored ≥ 0.85 × unedited (n %d)" % am["decisions"],
                "%s → %s" % (T5.pct(rs(am, "unedited")), T5.pct(rs(am, CANDN))),
                rs(am, CANDN) >= 0.85 * rs(am, "unedited")))
    bad = ["%s %s → %s (%d)" % (c, T5.pct(rs(r, "unedited")), T5.pct(rs(r, CANDN)), r["decisions"])
           for c, r in T["ambush_by_card"].items() if r["decisions"] >= 30 and rs(r, CANDN) < 0.7 * rs(r, "unedited")]
    out.append(("ambush moment: ≥ 0.7 × unedited per flash creature with ≥ 30 rows", "failing: " + "; ".join(bad)
                if bad else "all", not bad))
    out.append(("ambush rows caught (net ≥ −1) ≥ 75%", T5.pct(am["logit"]["ge_-1"]), am["logit"]["ge_-1"] >= 0.75))
    bad = ["%s %s (%d)" % (c, T5.pct(r["logit"]["ge_-1"]), r["decisions"]) for c, r in T["ambush_by_card"].items()
           if r["decisions"] >= 30 and r["logit"]["ge_-1"] < 0.60]
    worst = min((r["logit"]["ge_-1"] for r in T["ambush_by_card"].values() if r["decisions"] >= 30), default=None)
    out.append(("ambush rows caught per flash creature with ≥ 30 rows ≥ 60%", "worst %s%s" % (
        T5.pct(worst), "; failing: " + "; ".join(bad) if bad else ""), not bad))
    for t, now in NOW.items():
        lk = T["templates"][t]["summary"]["link"]
        out.append(("%s link moment: cast rate re-scored ≥ hold2-full's in task 6 (%s) (n %d)" % (
            t, T5.pct(now), lk["decisions"]), "%s (unedited %s, hold2-full on these states %s)" % (
            T5.pct(rs(lk, CANDN)), T5.pct(rs(lk, "unedited")), T5.pct(rs(lk, "hold2-full"))), rs(lk, CANDN) >= now))
        out.append(("%s link moment: rows caught (net ≥ −1) ≥ 75%%" % t, "%s (hold2-full %s)" % (
            T5.pct(lk["logit"]["ge_-1"]), T5.pct(lk["logit"]["before_ge_-1"])), lk["logit"]["ge_-1"] >= 0.75))
    for t in T6S.TEMPLATE_NAMES:
        ng = T["templates"][t]["summary"].get("negatives_held_moment")
        if not ng:
            continue
        out.append(("%s negatives at the held moment: responder's cast row ≤ −2 on ≥ 85%% (n %d)" % (t, ng["decisions"]),
                    "%s (hold2-full %s)" % (T5.pct(ng["logit"]["le_-2"]), T5.pct(ng["logit"]["before_le_-2"])),
                    ng["logit"]["le_-2"] >= 0.85))
        out.append(("%s negatives: cast rate re-scored ≤ 20%%" % t, "%s (unedited %s, hold2-full %s)" % (
            T5.pct(rs(ng, CANDN)), T5.pct(rs(ng, "unedited")), T5.pct(rs(ng, "hold2-full"))), rs(ng, CANDN) <= 0.20))
    for t in T6S.TEMPLATE_NAMES:
        el = T["templates"][t]["summary"]["elsewhere"]
        out.append(("%s hold moments: cast rate re-scored ≤ 15%% (n %d)" % (t, el["decisions"]),
                    "%s (unedited %s, hold2-full %s)" % (T5.pct(rs(el, CANDN)), T5.pct(rs(el, "unedited")),
                                                         T5.pct(rs(el, "hold2-full"))), rs(el, CANDN) <= 0.15))
    h = T["hold_rows"]
    out.append(("hold rows of the setup's card within ±1 of −3 ≥ 90%% (n %d)" % h["rows"],
                "%s (hold2-full %s)" % (T5.pct(h["within_1_of_-3"]), T5.pct(h["before"])), h["within_1_of_-3"] >= 0.90))
    for sname in ("evalset", "t5games", "t5b"):
        if sname not in M:
            continue
        c = M[sname][CANDN]
        z = c["zero"]["within_0.25"]
        out.append(("%s: rows the rules leave alone within 0.25 of attn-shift2 ≥ 99%%" % sname, T5.pct(z, 3), z >= 0.99))
        k = c["kl_vs_trunk_no_rule_row"]
        out.append(("%s: KL(attn-shift2 ‖ candidate) on decisions with no rule row ≤ 1e-3 (n %d)" % (sname, k["decisions"]),
                    T5.sci(k["mean"]), k["mean"] <= 1e-3))
        out.append(("%s: value output bit-identical to attn-shift2" % sname, str(c["value_identical_to_trunk"]),
                    c["value_identical_to_trunk"]))
        oh = c["opp_turn_hold_lifted"]
        out.append(("%s: hold rows on the opponent's turn lifted above −2 ≤ 3%% (n %d)" % (sname, oh["rows"]),
                    "%s (hold2-full %s)" % (T5.pct(oh["above_-2"], 2), T5.pct(
                        M[sname]["hold2-full"]["opp_turn_hold_lifted"]["above_-2"], 2)), oh["above_-2"] <= 0.03))
        if sname != "t5b":
            a = c["stage0_a1"]
            out.append(("%s: KL(unedited ‖ candidate) on decisions with no class cast row ≤ 0.01 (n %d)" % (
                sname, a["decisions"]), "%s (hold2-full %s)" % (T5.sci(a["kl_mean"]), T5.sci(
                    M[sname]["hold2-full"]["stage0_a1"]["kl_mean"])), a["kl_mean"] <= 0.01))
    return out


def stage_report(args):
    """``T6B/report.md`` (the aims table first) and ``T6B/report.json`` from ``measure.json``, the pairs, the reads'
    tables, ``export.json`` and the notes written by hand (``T6B/notes.md``)."""
    M = json.load(open(os.path.join(T6B, "measure.json")))
    P = torch.load(PAIRS_FIT, weights_only=False)
    R = torch.load(reads_path(P["tag"]), weights_only=False)
    X = json.load(open(os.path.join(T6B, "export.json"))) if os.path.exists(os.path.join(T6B, "export.json")) else {}
    A = aims(M)
    L = ["# hold2 task 6b: the add-back pairs repaired", "",
         "Fresh test setups: `t6_sculpt.py run --set t6b_test` (seeds 80001+; holders the unedited network and the "
         "candidate, argmax); every number of the fresh setups and of the held-out recorded sets comes from real forwards "
         "of the networks on the recorded states (`fwd`), except the reads' separation and the grid's numbers, which are "
         "recomputed from the head inputs collected on `attn-shift`.", "",
         "## Aims", "", "| aim | number | pass |", "|---|---|---|"]
    L += ["| %s | %s | %s |" % (a, n, "pass" if ok else "**FAIL**") for a, n, ok in A]
    L.append("")
    notes = os.path.join(T6B, "notes.md")
    if os.path.exists(notes):
        L += [open(notes).read().rstrip(), ""]
    L += ["## Units", "", "| rule | units | reads (r1 + r2) | A | C | B | height | mix | slope | threshold |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for n, p in P["pairs"].items():
        g = p["grid"]
        L.append("| %s | %s | %s (r1 %s) | %.3f | %.3f | %.3f | %+.0f | %.2f | %.0f | %+.3f |" % (
            n, p["units"], " + ".join(p["reads"]), p["r1_source"], p["A"], p["C"], p["B"], p["h"], g["mix"],
            g["slope"], g["threshold"]))
    L += ["", "Kept bit for bit: the hold units 49, 29; the enters_uncast pair 60, 94 (task 5b); every other parameter.", ""]
    L += ["### The grid on the fit rows' out-of-fold reads (each pair with the hold and the enters_uncast pair)", "",
          "| rule | | met | per-card mean | worst card | hold lifted > −2 | opp. turn | hard negatives | rule-free moved | at hard moments |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for n in P["pairs"]:
        for lab_, sc in (("new", P["pairs"][n]["grid"]["score"]), ("task 5's pair", P["old"][n]),
                         ("all new pairs together", P["joint_oof"][n])):
            L.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
                n, lab_, T5.pct(sc["met"]), T5.pct(sc["macro"]), T5.pct(sc["worst"]), T5.pct(sc["hold"], 2),
                T5.pct(sc["opp_hold"], 2), T5.pct(sc["hard"], 2), T5.pct(sc["zero"], 3), T5.pct(sc["hot"], 3)))
    L += ["", "Per card (out of fold, rows meeting the aim; task 5's pair in brackets):", ""]
    for n in P["pairs"]:
        pc = P["pairs"][n]["grid"]["score"]["per_card"]
        L.append("- %s: %s" % (n, "; ".join("%s %d %s (%s)" % (c, k, T5.pct(x), T5.pct(P["old"][n]["per_card"].get(
            c, (0, None))[1])) for c, (k, x) in sorted(pc.items()))))
    L += ["", "## The reads' out-of-fold separation per card (class cast rows at priority decisions)", ""]
    for name, t in R["info"].items():
        L += ["### %s" % name, "", "| card | positives | ≥ 1 | > 0 | p10 | negatives | ≤ −1 | < 0 | > 0 by turn band "
              "(early / middle / late) | weakest negative cells (< 0) |", "|---|---|---|---|---|---|---|---|---|---|"]
        a = t["all"]
        L.append("| all | %d | %s | %s | %s | %d | %s | %s | | |" % (a["pos"], T5.pct(a["pos_ge_1"]), T5.pct(a["pos_gt_0"]),
                                                                     T5.num(a["pos_p10"]), a["neg"], T5.pct(a["neg_le_-1"]),
                                                                     T5.pct(a["neg_lt_0"])))
        for c, e in t["cards"].items():
            x = e["all"]
            if not x["pos"] and not is_moment(name):
                continue
            bands = " / ".join("%s (%d)" % (T5.pct(e["pos_band"][b]["pos_gt_0"], 0), e["pos_band"][b]["pos"])
                               if b in e["pos_band"] else "–" for b in BANDS)
            worst = sorted(((v["neg_lt_0"], g, v["neg"]) for g, v in e["neg_mgroup"].items() if v["neg"] >= 20))[:3]
            L.append("| %s | %d | %s | %s | %s | %d | %s | %s | %s | %s |" % (
                c, x["pos"], T5.pct(x["pos_ge_1"]), T5.pct(x["pos_gt_0"]), T5.num(x["pos_p10"]), x["neg"],
                T5.pct(x["neg_le_-1"]), T5.pct(x["neg_lt_0"]), bands,
                ", ".join("%s %s (%d)" % (g, T5.pct(v, 0), n) for v, g, n in worst)))
        L.append("")
    T = M["test"]
    L += ["## Fresh test setups (seeds 80001+)", "", "Engine runs per holder:", "",
          "| holder | games | nonzero exits | script failures (FATAL: --play) | other failures | capped | results |",
          "|---|---|---|---|---|---|---|"]
    for h, g in T["games"].items():
        L.append("| %s | %d | %d | %d | %d | %d | %s |" % (h, g["games"], g["nonzero_exit"], g["script_failures"],
                                                          len(g["engine_failures"]), g["capped"], g["results"]))
    L += ["", "Played row = the playing network's own argmax: " + ", ".join(
        "%s %s" % (h, T5.pct(x, 2)) for h, x in T["agreement_played_vs_argmax"].items()) + ".", ""]

    hdr = ["| | n | played: unedited / candidate | re-scored attn-shift | re-scored unedited → candidate | "
           "re-scored hold2-full → candidate | net ≥ +2: hold2-full → candidate | net ≥ −1: hold2-full → candidate | "
           "net ≤ −2: hold2-full → candidate |", "|---|---|---|---|---|---|---|---|---|"]

    def rrow(label, x):
        r = x["rescored_all_states"]
        lg = x["logit"]
        return "| %s | %d | %s | %s | %s → **%s** | %s → %s | %s → %s | %s → %s | %s → %s |" % (
            label, x["decisions"], " / ".join("%s (%d)" % (T5.pct(x["played"][h]["cast"]), x["played"][h]["n"])
                                              for h in TEST_HOLDERS), T5.pct(r["attn-shift"]),
            T5.pct(r["unedited"]), T5.pct(r[CANDN]), T5.pct(r["hold2-full"]), T5.pct(r[CANDN]),
            T5.pct(lg["before_ge_2"]), T5.pct(lg["ge_2"]), T5.pct(lg["before_ge_-1"]), T5.pct(lg["ge_-1"]),
            T5.pct(lg["before_le_-2"]), T5.pct(lg["le_-2"]))
    L += ["### Summary per template (task 6's format)", ""] + hdr
    for t, r in T["templates"].items():
        for k in ("link", "release", "elsewhere", "negatives_held_moment"):
            if r["summary"].get(k) and r["summary"][k]["decisions"]:
                L.append(rrow("%s, %s" % (t, k), r["summary"][k]))
    L += ["", "### Release moment per class card (every template)", ""] + hdr
    L += [rrow(c, x) for c, x in sorted(T["release_by_card"].items()) if x["decisions"]]
    L.append(rrow("all", T["release_all"]))
    L += ["", "### Ambush moment per flash creature (every template)", ""] + hdr
    L += [rrow(c, x) for c, x in sorted(T["ambush_by_card"].items()) if x["decisions"]]
    L.append(rrow("all", T["ambush_all"]))
    L += ["", "### Hold moments per class card (every template)", ""] + hdr
    L += [rrow(c, x) for c, x in sorted(T["holds_by_card"].items()) if x["decisions"]]
    L += ["", "### Per template, variant and card", ""] + hdr
    for t, r in T["templates"].items():
        for v, vr in r["variants"].items():
            for c, cr in vr["by_card"].items():
                for mk in ("link_moment", "held_moment", "release_moment", "hold"):
                    if cr.get(mk) and cr[mk]["decisions"]:
                        L.append(rrow("%s / %s / %s / %s" % (t, v, c, mk), cr[mk]))
    L += ["", "Every class cast row of the recorded states (not only the setup's card), candidate against attn-shift2 "
          "(hold2-full against attn-shift): " +
          "; ".join("%s %d within 1 of target %s (hold2-full %s), mean %s" % (
              k, v["rows"], T5.pct(v["within_1_of_target"]), T5.pct(v["before"]), T5.num(v["mean_net"]))
              for k, v in T["all_class_rows"].items()) + ". Rows the rules leave alone (class cards' other rows on "
          "these decisions) within 0.25: %s of %d." % (T5.pct(T["rule_free_rows"]["within_0.25"], 2),
                                                       T["rule_free_rows"]["rows"]), ""]
    L += ["### Where each class card was first cast (games where it was offered)", ""]
    for t, r in T["templates"].items():
        L += ["%s:" % t, "", "| holder | card | own turn | opp. turn, empty stack | opp. stack | opp. declare attackers | "
              "opp. end step | never |", "|---|---|---|---|---|---|---|---|"]
        for h in TEST_HOLDERS:
            for c, d in sorted(r["where_cast"].get(h, {}).items()):
                L.append("| %s | %s | %s |" % (h, c, " | ".join(str(d[p]) for p in T6S.CAST_PLACES)))
        L.append("")
    L += ["## Held-out recorded sets (real forwards; each network against its own trunk: hold2-full against attn-shift, "
          "the candidate against attn-shift2)", "",
          "| set | network | hold within ±1 of −3 | release net ≥ +2 | draw caught | activated caught | enters_uncast "
          "caught | ambush caught | opp.-stack hold rows ≤ −2 | rule-free rows within 0.25 | KL no rule row (trunk) | "
          "KL no class cast row (unedited) | value identical |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for sname in ("evalset", "t5games", "t5b"):
        if sname not in M:
            continue
        for n in ("hold2-full", CANDN):
            c = M[sname][n]
            ex = c["exemptions"]
            L.append("| %s | %s | %s (%d) | %s (%d) | %s (%d) | %s (%d) | %s (%d) | %s (%d) | %s (%d) | %s | %s | %s | %s |" % (
                sname, n, T5.pct(c["hold"]["within_1_of_target"]), c["hold"]["rows"], T5.pct(c["release"]["net_ge_2"]),
                c["release"]["rows"], *[x for k in ("draw", "activated", "enters_uncast", "ambush") for x in
                                        (T5.pct(ex[k]["caught_net_ge_-1"]), ex[k]["rows"])],
                T5.pct(c["opp_stack_hold"]["le_-2"]), c["opp_stack_hold"]["rows"], T5.pct(c["zero"]["within_0.25"], 3),
                T5.sci(c["kl_vs_trunk_no_rule_row"]["mean"]), T5.sci(c["stage0_a1"]["kl_mean"]),
                c["value_identical_to_trunk"]))
    L += ["", "Opponent's-stack hold rows ≤ −2 per card (candidate; hold2-full in brackets):", ""]
    for sname in ("evalset", "t5games", "t5b"):
        if sname in M:
            pc, po = M[sname][CANDN]["opp_stack_hold"]["per_card"], M[sname]["hold2-full"]["opp_stack_hold"]["per_card"]
            L.append("- %s: %s" % (sname, "; ".join("%s %d %s (%s)" % (c, v[0], T5.pct(v[1]), T5.pct(po[c][1]))
                                                     for c, v in sorted(pc.items()) if v[0] >= 10)))
    L.append("")
    if X:
        L += ["## Exports", ""]
        for n, r in X.items():
            L.append("- `%s`: only units %s of `pointer.fc1` / `pointer.fc2` differ from `t6b/before/` (tensors %s); %s"
                     "reload max |difference| %.2g; value output bit for bit the base's %s; game in `robomage_nn`: exit %d, "
                     "%s %s" % (n, r["changed_units"], ", ".join(r["differing_tensors"]),
                                "parameters equal the candidate's: %s; " % r["equal_to_candidate"]
                                if "equal_to_candidate" in r else "", r["reload_max_diff"], r["value_identical"],
                                r["game"]["exit"], r["game"]["result"], r["game"]["fatal"]))
        L.append("")
    open(os.path.join(T6B, "report.md"), "w").write("\n".join(L) + "\n")
    json.dump({"aims": [{"aim": a, "number": n, "pass": bool(ok)} for a, n, ok in A], "measure": M,
               "pairs": {n: {k: v for k, v in p.items() if k not in ("W", "b", "v")} for n, p in P["pairs"].items()},
               "old_pairs_on_fit_rows": P["old"], "joint_oof": P["joint_oof"], "reads": R["info"], "export": X},
              open(os.path.join(T6B, "report.json"), "w"), indent=1, default=float)
    print("wrote %s and report.json" % os.path.join(T6B, "report.md"), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage")
    ap.add_argument("--only", nargs="*", default=list(SOURCES))
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--reads", nargs="*", default=list(MOMENT_READS + COND_READS + CARD_READS) + [
        "end_empty@fc", "end_empty@sp", "declare_attackers@fc", "cards_sp"])
    ap.add_argument("--cols", default="x", choices=sorted(COLS))
    ap.add_argument("--tag", default="x")
    ap.add_argument("--r1", default="new", choices=("new", "t5"))
    ap.add_argument("--rules", nargs="*", help="tune: these pairs alone (a trial, not written to PAIRS_FIT)")
    ap.add_argument("--layout", default="single", choices=sorted(LAYOUTS))
    ap.add_argument("--torch-threads", type=int, default=24)
    a = ap.parse_args()
    torch.set_num_threads(a.torch_threads)
    {"shift": stage_shift, "patch": stage_patch, "collect": stage_collect, "reads": stage_reads, "tune": stage_tune, "build": stage_build, "fwd": stage_fwd,
     "measure": stage_measure, "export": stage_export, "report": stage_report}[a.stage](a)
