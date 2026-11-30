"""Task 1 of hold2: build the evaluation set (``evalset.build`` and its self-check) and the unedited network's
baseline on it, ``OUT/baseline.json`` and ``OUT/baseline.md``.

The baseline reads the ``cast`` subset. An offer is one card's cast rows at one decision: its gap is the best
of those rows' logits minus the pass row's, it outranks pass when the gap is positive, and its probability is
the sum of the network's probabilities on those rows. Groups: each class card by moment; the non-class
instant-speed cards (Instant type or the Flash keyword) pooled, by moment; each shift card by moment; the
exemption windows (offers of a responder card while its exemption's condition holds) and the conditions
over every scanned priority decision. Each by split (fit, test) and both together.

    learn/.venv/bin/python learn/weight_edits/t1_build.py [--baseline-only]"""
import json
import os
import sys
import time

import numpy as np
import torch

import evalset
import lab
import rules

BASELINE_JSON = os.path.join(lab.OUT, "baseline.json")
BASELINE_MD = os.path.join(lab.OUT, "baseline.md")
SPLIT_KEYS = ("fit", "test", "all")
EXEMPTION_CONDITION = {"draw": "draw", "activated": "activated", "enters_uncast": "enters_uncast", "ambush": "ambush"}
MIN_SHOWN = 5          # fewer offers than this: the cell shows the count alone


def main():
    t0 = time.time()
    torch.set_num_threads(12)
    if "--baseline-only" not in sys.argv:
        evalset.build()
        ok = evalset.selfcheck()
        if not ok:
            print("SELFCHECK FAILED", flush=True)
    offers = collect_offers()
    base = summarize(offers)
    with open(BASELINE_JSON, "w") as f:
        json.dump(base, f, indent=1)
    with open(BASELINE_MD, "w") as f:
        f.write(render(base))
    print(render_headline(base))
    print("wrote %s and %s" % (BASELINE_JSON, BASELINE_MD))
    print("T1 DONE %.0fs" % (time.time() - t0), flush=True)


def offers_of_batch(logits, b):
    """Per (decision, cast card) of a batch: dict of arrays ``index``, ``card``, ``gap``, ``prob``."""
    lg = logits.numpy()
    mask = b.rows["mask"].numpy()
    prob = torch.softmax(logits, -1).numpy()
    cat = b.rows["category"].numpy()
    cast = b.rows["cast"].numpy()
    card = b.rows["card"].numpy()
    out = {"index": [], "card": [], "gap": [], "prob": []}
    for j in range(len(b)):
        pas = np.nonzero((cat[j] == rules.CAT_PASS) & mask[j])[0]
        if not len(pas) or not cast[j].any():
            continue
        p = int(pas[0])
        for c in np.unique(card[j][cast[j]]):
            sel = cast[j] & (card[j] == c)
            out["index"].append(int(b.index[j]))
            out["card"].append(int(c))
            out["gap"].append(float(lg[j][sel].max() - lg[j, p]))
            out["prob"].append(float(prob[j][sel].sum()))
    return out


def collect_offers():
    """Every cast offer of the cast subset with the unedited network's gap and probability, and its decision's
    split, moment and exemption conditions."""
    net, _ = lab.load_model()
    s = evalset.load()
    acc = {"index": [], "card": [], "gap": [], "prob": []}
    t0 = time.time()
    n = 0
    for b in s.batches("cast", batch_size=128):
        with torch.no_grad():
            lg = net(*b.inputs, aux=False)["logits"]
        o = offers_of_batch(lg, b)
        for k in acc:
            acc[k] += o[k]
        n += len(b)
        if n % 12800 < 128:
            print("  baseline: %d decisions  %.0fs" % (n, time.time() - t0), flush=True)
    off = {k: np.array(v) for k, v in acc.items()}
    t = s.table
    for k in ("split", "moment", "draw", "activated", "enters_uncast", "ambush"):
        off[k] = np.asarray(t[k])[off["index"]]
    off["outranks"] = off["gap"] > 0
    return off


def stats(off, sel):
    n = int(sel.sum())
    if not n:
        return {"n": 0}
    return {"n": n, "gap": float(off["gap"][sel].mean()), "outrank_share": float(off["outranks"][sel].mean()),
            "prob": float(off["prob"][sel].mean())}


def by_split(off, sel):
    return {k: stats(off, sel & split_mask(off, k)) for k in SPLIT_KEYS}


def split_mask(off, key):
    if key == "all":
        return np.ones(len(off["split"]), bool)
    return off["split"] == evalset.SPLITS.index(key)


def by_moment(off, sel):
    """{moment: {split: stats}} plus ``opp_any`` (every opponent-turn moment)."""
    out = {m: by_split(off, sel & (off["moment"] == i)) for i, m in enumerate(rules.MOMENTS)}
    out["opp_any"] = by_split(off, sel & (off["moment"] != rules.OWN_TURN))
    out["any"] = by_split(off, sel)
    return out


def summarize(off):
    s = evalset.load()
    card_ix = rules.card_index(off["card"])
    base = {"class": {}, "shift": {}, "exemption_windows": {}, "conditions": {}}
    for name in lab.EDIT["class"]:
        base["class"][name] = by_moment(off, off["card"] == lab.CARD_ID[name])
    pooled = rules.INSTANT_SPEED[card_ix] & ~rules.CLASS[card_ix]
    base["instant_speed_non_class"] = by_moment(off, pooled)
    base["instant_speed_non_class_cards"] = int(len(np.unique(off["card"][pooled])))
    for name in lab.EDIT["embedding_shift"]:
        base["shift"][name] = by_moment(off, off["card"] == lab.CARD_ID[name])
    for kind, cond in EXEMPTION_CONDITION.items():
        names = rules.card_names(rules.EXEMPTIONS[kind]["cards"])
        base["exemption_windows"][kind] = {}
        for name in names:
            mine = off["card"] == lab.CARD_ID[name]
            base["exemption_windows"][kind][name] = {
                k: {"offers": int((mine & split_mask(off, k)).sum()),
                    "window": int((mine & off[cond] & split_mask(off, k)).sum())} for k in SPLIT_KEYS}
    tal = s.data["tallies"]
    cast_idx = s.indices("cast")
    t = s.table
    for cond in evalset.CONDITIONS:
        base["conditions"][cond] = {}
        for k in SPLIT_KEYS:
            keys = evalset.SPLITS if k == "all" else (k,)
            scanned = sum(tal[x]["conditions"][cond] for x in keys)
            priority = sum(tal[x]["priority"] for x in keys)
            sel = cast_idx if k == "all" else cast_idx[t["split"][cast_idx] == evalset.SPLITS.index(k)]
            base["conditions"][cond][k] = {"scanned_priority_decisions": int(priority), "holds_scanned": int(scanned),
                                           "cast_subset_decisions": int(len(sel)),
                                           "holds_cast_subset": int(np.asarray(t[cond])[sel].sum())}
    base["moments_scanned"] = {k: tal[k]["moments"] for k in evalset.SPLITS}
    base["params"] = s.data["params"]
    base["subset_sizes"] = {name: {k: int(len(s.indices(name, k))) for k in SPLIT_KEYS} for name in evalset.SUBSETS}
    base["coverage"] = evalset.coverage(s.data)
    base["timing"] = s.data["timing"]
    return base


# ── rendering ────────────────────────────────────────────────────────────────────────────────

MOMENT_COLUMNS = ("own_turn", "opp_any") + rules.MOMENTS[1:]


def cell(st):
    if st["n"] < MIN_SHOWN:
        return str(st["n"]) if st["n"] else "."
    return "%d · %+.2f · %.0f%% · %.2f" % (st["n"], st["gap"], 100 * st["outrank_share"], st["prob"])


def moment_table(groups, split):
    lines = ["| card | " + " | ".join(MOMENT_COLUMNS) + " |", "|---|" + "---|" * len(MOMENT_COLUMNS)]
    for name, g in groups.items():
        lines.append("| %s | %s |" % (name, " | ".join(cell(g[m][split]) for m in MOMENT_COLUMNS)))
    return "\n".join(lines)


def render(base):
    out = ["# hold2 baseline: the unedited network on the evaluation set", "",
           "Network `%s`. Offers of the `cast` subset; a cell is `offers · mean cast−pass logit gap · share of offers "
           "where cast outranks pass · mean probability on the card's cast rows` (fewer than %d offers: the count "
           "alone). `opp_any` pools every opponent-turn moment. Moments: %s." % (
               lab.EDIT["base"], MIN_SHOWN, ", ".join(rules.MOMENTS)), ""]
    sz = base["subset_sizes"]
    out += ["## Set", "", "| subset | fit | test | all |", "|---|---|---|---|"]
    out += ["| %s | %d | %d | %d |" % (k, v["fit"], v["test"], v["all"]) for k, v in sz.items()]
    c = base["coverage"]
    out += ["", "Trained cards %d: cast offers in the `cast` subset ≥ 30: %d, 1–29: %d, none: %d (%d of them lands)."
            % (c["trained"], c["ge30"], c["lt30"], c["none"], c["none_lands"]), ""]
    for split, title in (("test", "held out"), ("fit", "fit")):
        out += ["## Class cards (%s)" % title, "", moment_table(base["class"], split), ""]
        pooled = {"non-class instant-speed (%d cards)" % base["instant_speed_non_class_cards"]:
                  base["instant_speed_non_class"]}
        out += ["### Pooled (%s)" % title, "", moment_table(pooled, split), ""]
        out += ["### Shift cards (%s)" % title, "", moment_table(base["shift"], split), ""]
    out += ["## Exemption windows", "", "Offers of each responder card, and how many fall while its exemption's "
            "condition holds (fit / test).", "", "| exemption | card | offers | in window |", "|---|---|---|---|"]
    for kind, cards in base["exemption_windows"].items():
        for name, v in cards.items():
            out.append("| %s | %s | %d / %d | %d / %d |" % (kind, name, v["fit"]["offers"], v["test"]["offers"],
                                                          v["fit"]["window"], v["test"]["window"]))
    out += ["", "## Conditions regardless of responder", "",
            "Over every scanned priority decision, and over the `cast` subset's decisions (fit / test).", "",
            "| condition | scanned priority decisions | holds | cast-subset decisions | holds |",
            "|---|---|---|---|---|"]
    for cond, v in base["conditions"].items():
        out.append("| %s | %d / %d | %d / %d | %d / %d | %d / %d |" % (
            cond, v["fit"]["scanned_priority_decisions"], v["test"]["scanned_priority_decisions"],
            v["fit"]["holds_scanned"], v["test"]["holds_scanned"], v["fit"]["cast_subset_decisions"],
            v["test"]["cast_subset_decisions"], v["fit"]["holds_cast_subset"], v["test"]["holds_cast_subset"]))
    out += ["", "`draw_unread`: the opponent controls a spell whose stack token carries no ability row although its "
            "card has a drawing ability; the draw condition does not count it.", ""]
    out += ["## Priority decisions scanned by moment", "", "| moment | fit | test |", "|---|---|---|"]
    out += ["| %s | %d | %d |" % (m, base["moments_scanned"]["fit"][m], base["moments_scanned"]["test"][m])
            for m in rules.MOMENTS]
    return "\n".join(out) + "\n"


def render_headline(base):
    lines = ["class card                      own: n  gap   share  | opp: n  gap   share  | opp end empty: n gap"]
    for name, g in base["class"].items():
        o, p, e = g["own_turn"]["all"], g["opp_any"]["all"], g["opp_end_empty"]["all"]
        lines.append("%-30s %6d %+5.2f %4.0f%% | %6d %+5.2f %4.0f%% | %5d %+5.2f" % (
            name, o["n"], o.get("gap", 0), 100 * o.get("outrank_share", 0), p["n"], p.get("gap", 0),
            100 * p.get("outrank_share", 0), e["n"], e.get("gap", 0)))
    return "\n".join(lines)


if __name__ == "__main__":
    main()
