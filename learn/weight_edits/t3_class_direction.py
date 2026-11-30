"""hold2, task 3: the class direction, one linear read ``score = w·src + b`` of a cast row's source-card state
(``src``, the pointer head's ``menu.source`` link) that marks the sixteen class cards, and its placement of
every card with a cast offer.

    learn/.venv/bin/python learn/weight_edits/t3_class_direction.py [--recollect] [--batch-size 128]

**Collection.** Every cast row of the evaluation set's ``cast`` subset, on ``NET`` (task 2's network): the
pointer head's inputs are taken by a forward pre-hook on ``net.pointer`` during the module's own forward, and
``src`` (and the row token's own state, for a comparison) are gathered from them as the head does
(``M.link_tokens``, ``M.linked_states``). Cached as ``t3/states.pt``, keyed by the network file and the set's
digest.

**The fit** (fit split only): the class cards positive, every other card with a cast row negative (the six
``embedding_shift`` cards included). A squared hinge loss ``max(0, 1 - y·s)²`` with an L2 penalty on the
standardised weights. Every card has the same weight whichever its side; within a card that has rows on both
players' turns, its rows on the opponent's turn share ``OPP_SHARE`` of its weight (the rules act mostly there,
and recorded games hold few such rows) and its own-turn rows the rest. The penalty
is chosen on the fit split alone (matches split again by file, a fifth for validation) by the fewest cards
missing a pass line, then the lowest validation loss. The fitted read is scaled so the member cards' mean of their median scores
is +1.

**The measurement** (test split, the held-out matches): per card offers, the share of rows flagged
(score > 0), the mean and the 5th / 95th percentiles; the pass lines of ``limits.class_direction``; the
crispness (member rows above 0.5, non-member rows below -0.5, d'); the class cards' flagged share on their
own turn and on the opponent's; the sorcery-speed cards' worst flagged share; for comparison the same
pass-line counts for a read of ``[row, src]``.

Writes ``class_direction.pt`` and ``t3/placement.json``, ``t3/placement.md``."""
import argparse
import json
import os
import sys
import time
import zlib

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lab import *                                     # noqa: F401,F403
import evalset
import rules

NET = os.path.join(OUT, "attn.pt")
OUT_T3 = os.path.join(OUT, "t3")
STATES = os.path.join(OUT_T3, "states.pt")
DIRECTION = os.path.join(OUT, "class_direction.pt")
LIMITS = EDIT["limits"]["class_direction"]
LAMBDAS = (1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2)
INNER_MOD = 5                        # the fit split's own validation fifth, by file
OPP_SHARE = 0.25                     # a card's weight on its rows on the opponent's turn
RARE = 30                            # cards with fewer cast offers in the set are marked
OPP_MOMENTS = (rules.OPP_EMPTY_BEFORE_END, rules.OPP_STACK, rules.OPP_DECLARE_ATTACKERS, rules.OPP_END_EMPTY)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--recollect", action="store_true", help="recompute the states even when cached")
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--threads", type=int, default=24)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    t0 = time.time()
    os.makedirs(OUT_T3, exist_ok=True)
    st = collect(args.batch_size, args.recollect)
    print("cast rows %d (fit %d, test %d), cards %d, rows without a source link %d  %.0fs" % (
        len(st["card"]), int((st["split"] == 0).sum()), int((st["split"] == 1).sum()),
        len(np.unique(st["card"])), st["unlinked"], time.time() - t0), flush=True)
    data = evalset.load().data
    offers = data["cast_offers"]
    labels = side_labels(st["card"])
    opp = np.isin(st["moment"], OPP_MOMENTS)
    fit_rows = st["split"] == 0
    inner_val = fit_rows & (inner_fold(st, data) == 0)
    inner_tr = fit_rows & ~inner_val

    print("\n== the src read ==", flush=True)
    lam, sel = choose_lambda(st["src"], st["card"], labels, opp, inner_tr, inner_val)
    w, b, info = fit_read(st["src"], labels, row_weights(st["card"], opp, fit_rows), fit_rows, lam)
    scale = member_scale(st["src"] @ w + b, st["card"], fit_rows)
    w, b = w * scale, b * scale
    score = st["src"] @ w + b
    place = placement(score, st, offers)
    summary = report(place, score, st, labels)
    summary.update({"lambda": lam, "lambda_selection": sel, "fit_loss": info["loss"], "scale": scale,
                    "w_norm": float(np.linalg.norm(w)), "b": float(b)})
    print("fit: squared hinge, %s, L2 %.0e on standardised weights, final weighted loss %.4f; scale %.4f; |w| %.4f, "
          "b %.4f" % (weighting_note(), lam, info["loss"], scale, summary["w_norm"], b), flush=True)

    print("\n== comparison: the [row, src] read ==", flush=True)
    xr = np.concatenate([st["row"], st["src"]], 1)
    lam_r, _ = choose_lambda(xr, st["card"], labels, opp, inner_tr, inner_val)
    wr, br, _ = fit_read(xr, labels, row_weights(st["card"], opp, fit_rows), fit_rows, lam_r)
    place_r = placement(xr @ wr + br, st, offers)
    comp = pass_lines(place_r)
    print("[row, src], L2 %.0e: members below %.0f%%: %d; non-members (not shift) above %.0f%%: %d" % (
        lam_r, 100 * LIMITS["member_flagged_min"], len(comp["member_miss"]), 100 * LIMITS["non_member_flagged_max"],
        len(comp["non_member_miss"])), flush=True)
    for name, p in comp["member_miss"] + comp["non_member_miss"]:
        print("   %-32s flagged %5.1f%% of %d" % (name, 100 * p["flagged"], p["test_rows"]))
    summary["row_src_comparison"] = {"lambda": lam_r, "member_miss": [n for n, _ in comp["member_miss"]],
                                     "non_member_miss": [n for n, _ in comp["non_member_miss"]],
                                     "shift": {n: place_r[n]["flagged"] for n in EDIT["embedding_shift"]}}

    save(w, b, scale, lam, info, labels, st, place, summary)
    print("T3 DONE %.0fs" % (time.time() - t0), flush=True)


# ── collection ───────────────────────────────────────────────────────────────────────────────

def collect(batch_size, recollect):
    """Per cast row of the ``cast`` subset (both splits): ``src`` and ``row`` [R, 192] float32, ``card``,
    ``split``, ``moment``, ``decision`` (index in the evaluation set); ``unlinked``, cast rows with no
    ``menu.source`` link (left out)."""
    key = {"net": NET, "net_size": os.path.getsize(NET), "net_mtime": os.path.getmtime(NET),
           "evalset": evalset.load().data["digest"]}
    if not recollect and os.path.exists(STATES):
        st = torch.load(STATES, weights_only=False)
        if st.get("key") == key:
            return st
    net, _ = load_model(NET)
    seen = {}
    hook = net.pointer.register_forward_pre_hook(lambda mod, args: seen.update(args=args))
    out = {k: [] for k in ("src", "row", "card", "split", "moment", "decision")}
    unlinked = 0
    n_dec = len(evalset.load().indices("cast"))
    t0 = time.time()
    done = 0
    for b in evalset.batches("cast", batch_size=batch_size):
        with torch.no_grad():
            net(*b.inputs, aux=False)
            x, _g, act_tok, act_mask, rel, rel_mask = seen["args"]
            bsz, a = act_tok.shape
            row_state = x.gather(1, act_tok.unsqueeze(-1).expand(bsz, a, x.shape[2]))
            link, _ctx = M.link_tokens(act_tok, act_mask, rel, rel_mask, x.shape[1], net.pointer.row_rel,
                                       net.pointer.ctx_rel)
            src = M.linked_states(x, link)
        cast = b.rows["cast"] & b.rows["mask"]
        keep = cast & (link >= 0)
        unlinked += int((cast & (link < 0)).sum())
        bi, ri = torch.nonzero(keep, as_tuple=True)
        out["src"].append(src[bi, ri].float().numpy())
        out["row"].append(row_state[bi, ri].float().numpy())
        out["card"].append(b.rows["card"][bi, ri].numpy().astype(np.int64))
        out["split"].append(b.split[bi].numpy().astype(np.int8))
        out["moment"].append(b.ctx["moment"][bi].numpy().astype(np.int8))
        out["decision"].append(b.index[bi].numpy().astype(np.int64))
        done += len(b)
        if (done // batch_size) % 100 == 0:
            print("  collected %d / %d decisions  %.0fs" % (done, n_dec, time.time() - t0), flush=True)
    hook.remove()
    st = {k: np.concatenate(v) for k, v in out.items()}
    st["unlinked"] = unlinked
    st["key"] = key
    torch.save(st, STATES)
    return st


def inner_fold(st, data):
    """Per row: its decision's file hashed mod ``INNER_MOD`` (the fit split's own validation fold is 0)."""
    files = data["table"]["file"][st["decision"]]
    h = np.array([zlib.crc32(data["files"][f].encode()) % INNER_MOD for f in range(len(data["files"]))])
    return h[files]


# ── the fit ──────────────────────────────────────────────────────────────────────────────────

def weighting_note():
    return "every card the same weight, its opponent's-turn rows %.2f of it" % OPP_SHARE


def side_labels(card):
    """Per row: +1 a class card, -1 any other."""
    return np.where(rules.CLASS[rules.card_index(card)], 1.0, -1.0).astype(np.float32)


def row_weights(card, opp, rows):
    """Per row (zero outside the mask `rows`): every card in `rows` the same total weight; a card with rows on
    both players' turns gives its opponent's-turn rows (`opp`) ``OPP_SHARE`` of it and its own-turn rows the
    rest; each row of a group the same."""
    w = np.zeros(len(card), np.float64)
    cards = np.unique(card[rows])
    for c in cards:
        on = rows & (card == c)
        o, n = on & opp, on & ~opp
        if o.any() and n.any():
            w[o] = OPP_SHARE / len(cards) / o.sum()
            w[n] = (1.0 - OPP_SHARE) / len(cards) / n.sum()
        else:
            w[on] = 1.0 / len(cards) / on.sum()
    return w


def fit_read(X, y, weights, rows, lam, iters=300):
    """(w, b, info): the squared hinge read fitted on the rows of `rows` with the row `weights`, in the raw
    coordinates of `X`."""
    Xr = torch.from_numpy(X[rows]).double()
    mu, sd = Xr.mean(0), Xr.std(0) + 1e-6
    Z = (Xr - mu) / sd
    yt = torch.from_numpy(y[rows]).double()
    wt = torch.from_numpy(weights[rows])
    v = torch.zeros(X.shape[1], dtype=torch.float64, requires_grad=True)
    c = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([v, c], lr=1.0, max_iter=iters, tolerance_grad=1e-10, tolerance_change=1e-12,
                            history_size=50, line_search_fn="strong_wolfe")

    def objective():
        opt.zero_grad()
        s = Z @ v + c
        loss = (wt * torch.clamp(1 - yt * s, min=0) ** 2).sum() + lam * (v * v).sum()
        loss.backward()
        return loss

    opt.step(objective)
    with torch.no_grad():
        s = Z @ v + c
        hinge = float((wt * torch.clamp(1 - yt * s, min=0) ** 2).sum())
        w = (v / sd).numpy()
        b = float(c - (v * mu / sd).sum())
    return w.astype(np.float32), np.float32(b), {"loss": hinge}


def choose_lambda(X, card, y, opp, tr, val):
    """The L2 strength of ``LAMBDAS`` fitted on `tr` with the fewest validation cards missing a pass line
    (shift cards aside), then the lowest validation loss; and each candidate's numbers."""
    sel = []
    w_tr, w_val = row_weights(card, opp, tr), row_weights(card, opp, val)
    for lam in LAMBDAS:
        w, b, _ = fit_read(X, y, w_tr, tr, lam)
        s = X @ w + b
        miss = 0
        for c in np.unique(card[val]):
            on = val & (card == c)
            f = float((s[on] > 0).mean())
            if rules.CLASS[c]:
                miss += f < LIMITS["member_flagged_min"]
            elif not rules.SHIFT[c]:
                miss += f > LIMITS["non_member_flagged_max"]
        loss = float((w_val[val] * np.clip(1 - y[val] * s[val], 0, None) ** 2).sum())
        sel.append({"lambda": lam, "val_misses": int(miss), "val_loss": loss})
        print("  L2 %.0e: validation cards missing a pass line %d, validation loss %.4f" % (lam, miss, loss),
              flush=True)
    best = min(sel, key=lambda r: (r["val_misses"], r["val_loss"]))
    return best["lambda"], sel


def member_scale(score, card, rows):
    """The factor that puts the member cards' mean of their median scores (on `rows`) at +1."""
    med = [np.median(score[rows & (card == c)]) for c in np.nonzero(rules.CLASS)[0] if (rows & (card == c)).any()]
    return float(1.0 / np.mean(med))


# ── measurement ──────────────────────────────────────────────────────────────────────────────

def card_stats(s):
    if len(s) == 0:
        return {"test_rows": 0, "flagged": None, "mean": None, "p05": None, "p95": None}
    return {"test_rows": int(len(s)), "flagged": float((s > 0).mean()), "mean": float(s.mean()),
            "p05": float(np.percentile(s, 5)), "p95": float(np.percentile(s, 95))}


def placement(score, st, offers):
    """Per card name: its held-out numbers, its fit-split flagged share, its side and marks."""
    out = {}
    test = st["split"] == 1
    for c in np.unique(st["card"]):
        on = st["card"] == c
        p = card_stats(score[on & test])
        fit = score[on & ~test]
        p.update({"card_id": int(c), "member": bool(rules.CLASS[c]), "shift": bool(rules.SHIFT[c]),
                  "instant_speed": bool(rules.INSTANT_SPEED[c]), "set_offers": int(offers.get(int(c), 0)),
                  "rows": int(on.sum()), "fit_rows": int(len(fit)),
                  "fit_flagged": float((fit > 0).mean()) if len(fit) else None})
        p["rare"] = p["set_offers"] < RARE
        out[VOCAB[int(c)]] = p
    return out


def pass_lines(place):
    """The cards missing a pass line on held-out rows (shift cards aside), and the shift cards' rows."""
    member_miss, non_member_miss = [], []
    for name, p in sorted(place.items(), key=lambda kv: -(kv[1]["flagged"] or 0)):
        if p["flagged"] is None:
            continue
        if p["member"] and p["flagged"] < LIMITS["member_flagged_min"]:
            member_miss.append((name, p))
        if not p["member"] and not p["shift"] and p["flagged"] > LIMITS["non_member_flagged_max"]:
            non_member_miss.append((name, p))
    return {"member_miss": member_miss, "non_member_miss": non_member_miss}


def dprime(a, b):
    return float((a.mean() - b.mean()) / np.sqrt(0.5 * (a.var() + b.var())))


def report(place, score, st, labels):
    """Prints the pass lines, the members, the flagged non-members, crispness, moments and the sorcery-speed
    check; returns them as a dict."""
    pl = pass_lines(place)
    no_test = [n for n, p in place.items() if p["flagged"] is None]
    print("pass lines (held-out rows): members flagged >= %.0f%%: %s (%d miss); non-members other than the shift "
          "cards flagged <= %.0f%%: %s (%d miss); cards with no held-out row: %d" % (
              100 * LIMITS["member_flagged_min"], "HOLDS" if not pl["member_miss"] else "FAILS", len(pl["member_miss"]),
              100 * LIMITS["non_member_flagged_max"], "HOLDS" if not pl["non_member_miss"] else "FAILS",
              len(pl["non_member_miss"]), len(no_test)), flush=True)
    for name, p in pl["member_miss"] + pl["non_member_miss"]:
        print("   MISS %-32s %s" % (name, fmt(p)))
    print("members:")
    for name in EDIT["class"]:
        print("   %-32s %s" % (name, fmt(place[name])))
    print("shift cards (task 4 moves them):")
    for name in EDIT["embedding_shift"]:
        print("   %-32s %s" % (name, fmt(place[name])))
    print("other non-members flagged above 5%:")
    above5 = [(n, p) for n, p in sorted(place.items(), key=lambda kv: -(kv[1]["flagged"] or 0))
              if not p["member"] and not p["shift"] and (p["flagged"] or 0) > 0.05]
    for name, p in above5:
        print("   %-32s %s" % (name, fmt(p)))

    test = st["split"] == 1
    shift_rows = rules.SHIFT[rules.card_index(st["card"])]
    mem = score[test & (labels > 0)]
    non = score[test & (labels < 0) & ~shift_rows]
    card_means_m = [p["mean"] for p in place.values() if p["member"] and p["mean"] is not None]
    card_means_n = [p["mean"] for p in place.values() if not p["member"] and not p["shift"] and p["mean"] is not None]
    crisp = {"member_rows": int(len(mem)), "non_member_rows": int(len(non)),
             "member_above_0.5": float((mem > 0.5).mean()), "non_member_below_-0.5": float((non < -0.5).mean()),
             "member_flagged": float((mem > 0).mean()), "non_member_flagged": float((non > 0).mean()),
             "dprime_rows": dprime(mem, non), "member_mean": float(mem.mean()), "member_sd": float(mem.std()),
             "non_member_mean": float(non.mean()), "non_member_sd": float(non.std()),
             "member_p01_p05_p50": [float(np.percentile(mem, q)) for q in (1, 5, 50)],
             "non_member_p50_p95_p99": [float(np.percentile(non, q)) for q in (50, 95, 99)],
             "dprime_card_means": dprime(np.array(card_means_m), np.array(card_means_n))}
    print("crispness (held-out rows, shift cards aside): member rows %d, > 0.5: %.1f%%, > 0: %.1f%% | non-member rows "
          "%d, < -0.5: %.1f%%, > 0: %.2f%% | d' %.2f (per-card means %.2f) | member mean %.2f sd %.2f, p1/p5/p50 "
          "%s | non-member mean %.2f sd %.2f, p50/p95/p99 %s" % (
              crisp["member_rows"], 100 * crisp["member_above_0.5"], 100 * crisp["member_flagged"],
              crisp["non_member_rows"], 100 * crisp["non_member_below_-0.5"], 100 * crisp["non_member_flagged"],
              crisp["dprime_rows"], crisp["dprime_card_means"], crisp["member_mean"], crisp["member_sd"],
              " / ".join("%.2f" % v for v in crisp["member_p01_p05_p50"]), crisp["non_member_mean"],
              crisp["non_member_sd"], " / ".join("%.2f" % v for v in crisp["non_member_p50_p95_p99"])), flush=True)

    moments = moment_table(score, st)
    print("class cards by moment (flagged share; rows):")
    for name in EDIT["class"] + ["(all members)"]:
        m = moments[name]
        print("   %-32s own turn test %s all %s | opponent's turn test %s all %s" % (
            name, share(m["own_test"]), share(m["own_all"]), share(m["opp_test"]), share(m["opp_all"])))
    by_moment = moments["(all members, by moment)"]
    print("   all members, all rows, by moment: " + "; ".join("%s %s" % (k, share(v)) for k, v in by_moment.items()))
    m = moments["(other non-members)"]
    print("   other non-members (shift cards aside): own turn test %s all %s | opponent's turn test %s all %s" % (
        share(m["own_test"]), share(m["own_all"]), share(m["opp_test"]), share(m["opp_all"])))

    sorc = sorted([(n, p) for n, p in place.items() if not p["instant_speed"] and p["flagged"] is not None],
                  key=lambda kv: -kv[1]["flagged"])
    sorc_over = [(n, p) for n, p in sorc if p["flagged"] > 0.10]
    print("sorcery-speed cards (neither Instant nor Flash) with held-out rows: %d; worst %s %s; above 10%%: %d" % (
        len(sorc), sorc[0][0], fmt(sorc[0][1]), len(sorc_over)), flush=True)
    for name, p in sorc[:5]:
        print("   %-32s %s" % (name, fmt(p)))
    return {"pass": {"members": not pl["member_miss"], "non_members": not pl["non_member_miss"]},
            "member_miss": [n for n, _ in pl["member_miss"]], "non_member_miss": [n for n, _ in pl["non_member_miss"]],
            "non_members_above_5pct": [n for n, _ in above5], "no_test_rows": no_test, "crispness": crisp,
            "moments": moments, "sorcery_speed_worst": [[n, p["flagged"]] for n, p in sorc[:5]],
            "sorcery_speed_over_10pct": [n for n, _ in sorc_over]}


def moment_table(score, st):
    """Per class card (and all members together, and the non-members other than the shift cards together):
    (flagged, rows) on its own turn and on the opponent's, on the held-out rows and on all rows; and all
    members' rows by moment."""
    test = st["split"] == 1
    opp = np.isin(st["moment"], OPP_MOMENTS)
    member_rows = rules.CLASS[rules.card_index(st["card"])]
    out = {}

    def cell(on):
        return {"rows": int(on.sum()), "flagged": float((score[on] > 0).mean()) if on.any() else None}

    for name in EDIT["class"] + ["(all members)"]:
        on = member_rows if name == "(all members)" else st["card"] == CARD_ID[name]
        out[name] = {"own_test": cell(on & ~opp & test), "own_all": cell(on & ~opp),
                     "opp_test": cell(on & opp & test), "opp_all": cell(on & opp)}
    out["(all members, by moment)"] = {m: cell(member_rows & (st["moment"] == i)) for i, m in enumerate(rules.MOMENTS)}
    other = ~member_rows & ~rules.SHIFT[rules.card_index(st["card"])]
    out["(other non-members)"] = {"own_test": cell(other & ~opp & test), "own_all": cell(other & ~opp),
                                  "opp_test": cell(other & opp & test), "opp_all": cell(other & opp)}
    return out


def share(c):
    return "  n/a (0)" if c["flagged"] is None else "%5.1f%% (%d)" % (100 * c["flagged"], c["rows"])


def fmt(p):
    if p["flagged"] is None:
        return "no held-out rows (set offers %d, fit flagged %s)" % (
            p["set_offers"], "n/a" if p["fit_flagged"] is None else "%.1f%%" % (100 * p["fit_flagged"]))
    return "held-out rows %5d  flagged %5.1f%%  mean %+.2f  p5 %+.2f  p95 %+.2f%s" % (
        p["test_rows"], 100 * p["flagged"], p["mean"], p["p05"], p["p95"], "  (rare: %d offers)" % p["set_offers"]
        if p["rare"] else "")


# ── outputs ──────────────────────────────────────────────────────────────────────────────────

def save(w, b, scale, lam, info, labels, st, place, summary):
    fit = st["split"] == 0
    pos = sorted(int(c) for c in np.unique(st["card"][fit & (labels > 0)]))
    neg = sorted(int(c) for c in np.unique(st["card"][fit & (labels < 0)]))
    torch.save({"w": torch.from_numpy(w), "b": torch.tensor(float(b)), "scale": scale, "network": NET,
                "reads": "src: the final encoder state of the cast row's menu.source token (PointerHead link)",
                "score": "w·src + b; > 0 flags the class; scaled so the member cards' mean median score is +1",
                "positives": pos, "negatives": neg, "positive_names": [VOCAB[c] for c in pos],
                "loss": "squared hinge max(0, 1 - y s)^2, %s, L2 %.0e on the standardised weights" % (
                    weighting_note(), lam), "lambda": lam, "fit_loss": info["loss"],
                "evalset": evalset.load().data["digest"]}, DIRECTION)
    with open(os.path.join(OUT_T3, "placement.json"), "w") as f:
        json.dump({"network": NET, "direction": DIRECTION, "summary": summary, "cards": place}, f, indent=1)
    write_markdown(place, summary)
    print("wrote %s, %s/placement.json, %s/placement.md" % (DIRECTION, OUT_T3, OUT_T3), flush=True)


def write_markdown(place, summary):
    def num(v, pct=False):
        if v is None:
            return "—"
        return "%.1f%%" % (100 * v) if pct else "%+.2f" % v

    def row(name, p):
        marks = ",".join(m for m, on in (("member", p["member"]), ("shift", p["shift"]), ("rare", p["rare"]),
                                         ("sorcery-speed", not p["instant_speed"])) if on)
        return "| %s | %s | %d | %d | %s | %s | %s | %s | %s |" % (
            name, marks, p["set_offers"], p["test_rows"], num(p["flagged"], True), num(p["mean"]), num(p["p05"]),
            num(p["p95"]), num(p["fit_flagged"], True))

    c = summary["crispness"]
    lines = ["# hold2 task 3: class direction placement", "",
             "Network `%s`; read `score = w·src + b` (squared hinge, %s; scale %.4f, |w| %.4f, b %.4f, L2 %.0e). Held-out split (matches "
             "hashing to 0 mod 5). `flagged`: share of the card's held-out cast rows with score > 0. `set offers`: "
             "decisions offering the card in the evaluation set's cast subset (rare: < %d)." % (
                 NET, weighting_note(), summary["scale"], summary["w_norm"], summary["b"], summary["lambda"], RARE), "",
             "Pass lines: members flagged >= %.0f%%: **%s**; non-members (not shift) flagged <= %.0f%%: **%s**." % (
                 100 * LIMITS["member_flagged_min"], "holds" if summary["pass"]["members"] else "fails",
                 100 * LIMITS["non_member_flagged_max"], "holds" if summary["pass"]["non_members"] else "fails"),
             "Crispness: member rows > 0.5 %.1f%%, non-member rows < -0.5 %.1f%%, d' %.2f." % (
                 100 * c["member_above_0.5"], 100 * c["non_member_below_-0.5"], c["dprime_rows"]), "",
             "| card | marks | set offers | held-out rows | flagged | mean | p5 | p95 | fit flagged |",
             "|---|---|---|---|---|---|---|---|---|"]
    order = sorted(place.items(), key=lambda kv: (not kv[1]["member"], not kv[1]["shift"], -(kv[1]["flagged"] or -1)))
    lines += [row(n, p) for n, p in order]
    with open(os.path.join(OUT_T3, "placement.md"), "w") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
