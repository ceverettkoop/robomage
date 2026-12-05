"""The weights associated with a selector: where an edit about those rows, cards or moments would go.

    st = collect.collect(net_path, selector, decisions=8000)
    rep = locate(net, st, selector)          # a dict; write(rep, outdir) writes locate.json and locate.md

What each part answers (every contrast is selected rows or tokens against their reference set,
``select.Selector``; ``collect`` over-samples the selected decisions, so no share of the sample is reported):

- ``sample``: decisions, rows and tokens behind the numbers; the hand forward's largest difference from the
  module's.
- ``reads``: how linearly the network's states hold the selection, scored out of fold by match
  (``reads.cross_fit``). A card set is read from a row's ``src`` state (the token its ``menu.source`` relation
  points to: the card), with every card weighted the same; a scenario from the summary ``g`` and from every
  row's own state; a card set in a scenario from ``[row, src, g]``. Per card the flagged share, for the members
  and the non-members flagged most.
- ``embedding``: the input rows the selection reads directly: each named card's ``cards.card_id`` row (its norm,
  its share of the card's whole input row, whether the network has seen the card), the card- and ability-table
  columns of a category (``cards.card_proj`` / ``ability_proj`` / ``part_proj`` weight columns), the categorical
  rows of a scenario (``encoder.embed.cat_emb``: the turn token's step, active and priority player, the stack
  token's controller and kind, the menu row's category).
- ``pointer``: the pointer head's hidden units (``pointer.fc1`` row ``u``, ``fc2`` weight ``u``) ranked by how
  differently they push the selected rows' logits than the reference rows' (each unit's part of the logit
  centred within its decision, the softmax's view), with their pre-activations and d'; and the idle units, off
  on every sampled row (pre-activation below ``OFF_BELOW``), where a new rule can be written without disturbing
  the rest.
- ``ffn``: per token group and layer the feed-forward units (``encoder.layers.<l>.ff1`` row, ``ff2`` column)
  whose pre-activation separates the selected tokens from the reference tokens most (d'), and the layer's idle
  units (off on every sampled real token).
- ``attention``: per token group, layer and head the attention mass the selected rows' menu tokens put on the
  group's keys, against the reference rows' and a uniform head's (lift), and where the group's selected tokens
  themselves look (by token type). The heads with a large lift are the ones carrying the selection into the
  rows; ``encoder.layers.<l>.qkv`` (their query and key blocks) and ``rel_bias`` are where such reading is
  changed (``install.attention_qk``)."""
import json
import os

import numpy as np
import torch
import torch.nn.functional as Fn

import lab
from wedit import collect, reads
from wedit import select as S

OFF_BELOW = -3.0
TOP = 12
MAX_CARDS_LISTED = 40


def gelu(x):
    return Fn.gelu(torch.from_numpy(np.asarray(x, np.float32))).numpy()


# ── embedding rows ───────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def embedding_rows(net, selector):
    out = {}
    cr = net.cards
    if selector.cardset is not None:
        ids = selector.cardset.ids()
        id_rows = cr.card_id_rows(False)
        full = cr.card_rows(False)
        seen = cr.card_seen.numpy()
        listed = []
        for c in ids[:MAX_CARDS_LISTED]:
            n_id, n_full = float(id_rows[c].norm()), float(full[c].norm())
            listed.append({"card": lab.VOCAB[int(c)], "card_id": int(c), "seen": bool(seen[c]),
                           "id_row_norm": n_id, "input_row_norm": n_full,
                           "id_share": n_id / n_full if n_full else None,
                           "tensor": "cards.card_id.weight[%d]" % c})
        out["cards"] = {"count": int(len(ids)), "seen": int(seen[ids].sum()), "listed": listed,
                        "median_id_row_norm": float(id_rows[ids].norm(dim=1).median()) if len(ids) else None}
        cols = []
        for table, col in selector.cardset.columns:
            if table == "card":
                w = cr.card_proj.weight[:, lab.CCOLS.index(col)]
                cols.append({"column": col, "tensor": "cards.card_proj.weight[:, %d]" % lab.CCOLS.index(col),
                             "norm": float(w.norm()), "cards_set": int(S.card_column(col).sum())})
            else:
                w = cr.ability_proj.weight[:, lab.ACOLS.index(col)]
                cols.append({"column": col, "tensor": "cards.ability_proj.weight[:, %d]" % lab.ACOLS.index(col),
                             "norm": float(w.norm()), "abilities_set": int(S.ability_column(col).sum())})
                if col in lab.PCOLS:
                    w = cr.part_proj.weight[:, lab.PCOLS.index(col)]
                    cols.append({"column": "part " + col, "tensor": "cards.part_proj.weight[:, %d]" % lab.PCOLS.index(col),
                                 "norm": float(w.norm())})
        out["columns"] = cols
        norms = cr.card_proj.weight.norm(dim=0)
        out["median_card_column_norm"] = float(norms[norms > 0].median())
    cats = []
    emb = net.encoder.embed.cat_emb.weight
    for type_name, slot, value, label in scenario_cells(selector):
        col, off = lab.catslot(type_name, slot)
        row = off + 1 + value
        cats.append({"cell": "%s.%s = %s" % (type_name, slot, label), "tensor": "encoder.embed.cat_emb.weight[%d]" % row,
                     "norm": float(emb[row].norm())})
    if cats:
        out["categorical"] = cats
        out["median_categorical_norm"] = float(emb[1:].norm(dim=1).median())
    return out


def scenario_cells(selector):
    """(token type, categorical slot, value, label) of the categorical cells the selector's predicates and menu
    filter read."""
    cells = []

    def walk(p):
        if isinstance(p, (S.Not,)):
            walk(p.p)
        elif isinstance(p, S.All):
            for q in p.preds:
                walk(q)
        elif isinstance(p, S.Step):
            cells.extend(("turn", "step", i, S.STEPS[i]) for i in p.idx)
        elif isinstance(p, S.Turn):
            cells.append(("turn", "active_rel", p.rel, "self" if p.rel == lab.SELF else "opponent"))
        elif isinstance(p, S.Holder):
            cells.append(("turn", "priority_rel", p.rel, "self" if p.rel == lab.SELF else "opponent"))
        elif isinstance(p, S.StackObject):
            cells.append(("stack", "controller_rel", p.rel, "self" if p.rel == lab.SELF else "opponent"))
            cells.extend(("stack", "kind", k, S.STACK_KINDS[k]) for k in (p.kinds or []))
    if selector.scenario is not None:
        walk(selector.scenario)
    for c in selector.menu or []:
        cells.append(("menu", "category", c, S.ROW_CATEGORIES[c]))
    return cells


# ── pointer-head units ───────────────────────────────────────────────────────────────────────

def unit_parts(st, net):
    """[R, d] each pointer unit's part of each row's logit, centred within the row's decision."""
    w2 = net.pointer.fc2.weight[0].detach().numpy()
    part = gelu(st["pre"]) * w2
    sums = np.zeros((len(st["menu"]), part.shape[1]), np.float64)
    np.add.at(sums, st["dec"], part)
    return part - (sums / np.maximum(st["menu"], 1)[:, None])[st["dec"]]


def idle_pointer_units(st, net=None, off_below=OFF_BELOW):
    """The pointer units whose pre-activation stays below `off_below` on every collected row, most quiet first:
    [(unit, max pre-activation)]."""
    mx = st["pre"].max(0)
    order = np.argsort(mx)
    return [(int(u), float(mx[u])) for u in order if mx[u] < off_below]


def dprime_of(a_mean, a_var, b_mean, b_var):
    return (a_mean - b_mean) / np.sqrt(0.5 * (a_var + b_var) + 1e-12)


def unit_contrast(part, pre, sel, ref, w2, mx, top):
    """The `top` units by |Δ| of their mean centred logit part, selected rows against reference rows."""
    ps, pr = part[sel].mean(0), part[ref].mean(0)
    d = dprime_of(pre[sel].mean(0), pre[sel].var(0), pre[ref].mean(0), pre[ref].var(0))
    delta = ps - pr
    return [{"unit": int(u), "delta_logit": float(delta[u]), "selected": float(ps[u]), "reference": float(pr[u]),
             "pre_selected": float(pre[sel, u].mean()), "pre_reference": float(pre[ref, u].mean()),
             "dprime": float(d[u]), "fc2": float(w2[u]), "status": "off" if mx[u] < OFF_BELOW else "live"}
            for u in np.argsort(-np.abs(delta))[:top]]


def pointer_units(st, net, selector, top=TOP, min_rows=30):
    """Units ranked selected rows against reference rows; when the selector takes whole decisions (a scenario
    with neither card set nor menu filter, where the centred parts of a decision's rows cancel), per row category
    instead, each category's rows at selected decisions against its rows at the others."""
    sel, ref = st["sel"], st["ref"]
    w2 = net.pointer.fc2.weight.detach()[0].numpy()
    out = {"selected_rows": int(sel.sum()), "reference_rows": int(ref.sum())}
    out["idle"] = [{"unit": u, "max_pre": m, "fc2": float(w2[u])} for u, m in idle_pointer_units(st)]
    out["units"], out["by_category"] = [], {}
    if not sel.any() or not ref.any():
        return out
    part = unit_parts(st, net)
    pre = st["pre"]
    mx = pre.max(0)
    if selector.cardset is None and selector.menu is None:
        cats, counts = np.unique(st["category"][sel], return_counts=True)
        for c in cats[np.argsort(-counts)]:
            s, r = sel & (st["category"] == c), ref & (st["category"] == c)
            if s.sum() >= min_rows and r.sum() >= min_rows:
                out["by_category"][S.ROW_CATEGORIES[c]] = {"selected_rows": int(s.sum()), "reference_rows": int(r.sum()),
                                                           "units": unit_contrast(part, pre, s, r, w2, mx, top)}
        return out
    out["units"] = unit_contrast(part, pre, sel, ref, w2, mx, top)
    return out


# ── feed-forward units ───────────────────────────────────────────────────────────────────────

def ffn_units(acc, top=TOP):
    out = {"idle": [], "groups": {}}
    for li in range(acc.L):
        idle = np.nonzero(acc.ffn_max[li] < OFF_BELOW)[0]
        out["idle"].append({"layer": li, "count": int(len(idle)), "units": [int(u) for u in idle]})
    for name, g in acc.g.items():
        fs, fr = g["ffn"]["sel"], g["ffn"]["ref"]
        layers = []
        for li in range(acc.L):
            ns, nr = fs["n"][li], fr["n"][li]
            if ns == 0 or nr == 0:
                continue
            ms, mr = fs["sum"][li] / ns, fr["sum"][li] / nr
            vs, vr = fs["sq"][li] / ns - ms ** 2, fr["sq"][li] / nr - mr ** 2
            d = dprime_of(ms, vs, mr, vr)
            gs, gr = fs["gelu"][li] / ns, fr["gelu"][li] / nr
            order = np.argsort(-np.abs(d))[:top]
            layers.append({"layer": li, "selected_tokens": int(ns), "reference_tokens": int(nr),
                           "units": [{"unit": int(u), "dprime": float(d[u]), "pre_selected": float(ms[u]),
                                      "pre_reference": float(mr[u]), "out_selected": float(gs[u]),
                                      "out_reference": float(gr[u]),
                                      "status": "off" if acc.ffn_max[li, u] < OFF_BELOW else "live"} for u in order],
                           "units_dprime_over_1": int((np.abs(d) > 1).sum())})
        out["groups"][name] = layers
    return out


# ── attention heads ──────────────────────────────────────────────────────────────────────────

def attention_heads(acc):
    types = {t["id"]: t["name"] for t in lab.spec["token_types"]}
    out = {}
    for name, g in acc.g.items():
        a = g["att"]
        ns, nr = a["sel"]["n"], a["ref"]["n"]
        heads = []
        for li in range(acc.L):
            for h in range(acc.H):
                sel = a["sel"]["mass"][li, h] / ns if ns else None
                ref = a["ref"]["mass"][li, h] / nr if nr else None
                uni = a["uniform"] / ns if ns else None
                looks = None
                if g["from_n"]:
                    v = g["att_from"][li, h] / g["from_n"]
                    looks = [[types.get(int(t), str(t)), float(v[t])] for t in np.argsort(-v)[:3]]
                heads.append({"layer": li, "head": h, "selected": sel, "reference": ref, "uniform": uni,
                              "lift": sel / uni if sel is not None and uni else None,
                              "selected_minus_reference": sel - ref if sel is not None and ref is not None else None,
                              "selected_tokens_look_at": looks})
        out[name] = {"queries_selected": int(ns), "queries_reference": int(nr), "heads": heads}
    return out


# ── reads ────────────────────────────────────────────────────────────────────────────────────

def selection_reads(st, selector, lam=1e-3, top=8):
    """The selection's linear reads, out of fold by match (see the module docstring)."""
    fold = st["fold"][st["dec"]]
    out = {}
    if selector.cardset is not None:
        rows = (st["sel"] | st["ref"]) & st["linked"]
        if selector.scenario is not None:
            rows &= st["dec_sel"][st["dec"]] | st["ref"]
        card = st["card"].astype(np.int64)
        y = np.where(st["sel"], 1.0, -1.0)
        member = selector.cardset.card
        X = st["src"] if selector.scenario is None else np.concatenate([st["row"], st["src"], st["g"][st["dec"]]], 1)
        on = "src" if selector.scenario is None else "[row, src, g]"
        rep = read_report(X, y, lambda m: reads.card_balanced(card, m), fold, rows, lam)
        if rep is not None:
            oof = rep.pop("oof")
            pc = reads.per_card(oof, card, rows & np.isfinite(oof), lab.VOCAB)
            mem = {n: p for n, p in pc.items() if member[lab.CARD_ID[n]]}
            non = sorted([(n, p) for n, p in pc.items() if not member[lab.CARD_ID[n]]], key=lambda kv: -kv[1]["flagged"])
            rep.update({"input": on, "members": mem, "non_members_flagged_most": dict(non[:top]),
                        "non_members": len(non), "non_members_over_10pct": sum(p["flagged"] > 0.10 for _, p in non)})
            out["cards"] = rep
    else:
        yd = np.where(st["dec_sel"], 1.0, -1.0)
        dfold = st["fold"]
        allr = np.ones(len(yd), bool)
        rep = read_report(st["g"], yd, lambda m: reads.balanced({"p": m & (yd > 0), "n": m & (yd <= 0)},
                                                                {"p": 0.5, "n": 0.5}), dfold, allr, lam)
        if rep is not None:
            rep.pop("oof")
            out["summary_g"] = dict(rep, input="g (per decision)")
        yr = yd[st["dec"]]
        rows = st["sel"] | st["ref"]
        rep = read_report(st["row"], yr, lambda m: reads.balanced({"p": m & (yr > 0), "n": m & (yr <= 0)},
                                                                  {"p": 0.5, "n": 0.5}), fold, rows, lam)
        if rep is not None:
            oof = rep.pop("oof")
            cat = st["category"]
            rep["by_category"] = {S.ROW_CATEGORIES[c]: reads.separation(oof, yr, rows & (cat == c) & np.isfinite(oof))
                                  for c in np.unique(cat[rows & (yr > 0)]) if (rows & (cat == c) & (yr > 0)).sum() >= 30}
            out["row_state"] = dict(rep, input="row (every menu row)")
    return out


def read_report(X, y, weight_fn, fold, rows, lam):
    if not rows.any() or len(np.unique(y[rows])) < 2:
        return None
    oof, final = reads.cross_fit(X, y, weight_fn, fold, lam, rows=rows)
    on = rows & np.isfinite(oof)
    return {"lambda": lam, "rows": int(on.sum()), "out_of_fold": reads.separation(oof, y, on),
            "w_norm": float(np.linalg.norm(final.w)), "oof": oof}


# ── the whole report ─────────────────────────────────────────────────────────────────────────

def locate(net, st, selector, net_path="", top=TOP):
    acc = st["acc"]
    rep = {"selector": selector.describe(), "network": net_path, "run": lab.RUN,
           "sample": {"decisions": int(len(st["menu"])), "selected_decisions": int(st["dec_sel"].sum()),
                      "rows": int(len(st["dec"])), "selected_rows": int(st["sel"].sum()),
                      "reference_rows": int(st["ref"].sum()), "matches": len(st["matches"]), "files": len(st["files"]),
                      "held_out_decisions": int((st["split"] == 1).sum()), "max_diff": float(st["max_diff"]),
                      "selected_by_category": {S.ROW_CATEGORIES[c]: int((st["sel"] & (st["category"] == c)).sum())
                                               for c in np.unique(st["category"][st["sel"]])}},
           "reads": selection_reads(st, selector),
           "embedding": embedding_rows(net, selector),
           "pointer": pointer_units(st, net, selector, top),
           "ffn": ffn_units(acc, top) if acc is not None else None,
           "attention": attention_heads(acc) if acc is not None else None}
    return rep


def write(rep, outdir):
    os.makedirs(outdir, exist_ok=True)
    with open(os.path.join(outdir, "locate.json"), "w") as f:
        json.dump(rep, f, indent=1)
    with open(os.path.join(outdir, "locate.md"), "w") as f:
        f.write(markdown(rep) + "\n")
    return os.path.join(outdir, "locate.md")


def _pct(x):
    return "—" if x is None else "%.1f%%" % (100 * x)


def _num(x, fmt="%+.3f"):
    return "—" if x is None else fmt % x


def _sep(s):
    return "positives %d (flagged %s), negatives %d (flagged %s), d' %s, AUC %s" % (
        s["pos"], _pct(s["pos_flagged"]), s["neg"], _pct(s["neg_flagged"]), _num(s["dprime"], "%.2f"),
        _num(s["auc"], "%.4f"))


def markdown(rep, top_heads=6):
    s = rep["sample"]
    L = ["# Locate: %s" % rep["selector"], "",
         "Network `%s` (run `%s`). Sample: %d decisions (%d selected) of %d matches, %d rows (%d selected, %d reference), "
         "%d decisions held out by match; hand forward against the module's: max |difference| %.1e. Selected rows "
         "by category: %s." % (rep["network"], rep["run"], s["decisions"], s["selected_decisions"], s["matches"], s["rows"],
                               s["selected_rows"], s["reference_rows"], s["held_out_decisions"], s["max_diff"],
                               ", ".join("%s %d" % kv for kv in s["selected_by_category"].items()) or "none"), ""]
    L += ["## Reads (out of fold by match)", ""]
    for k, r in rep["reads"].items():
        L.append("- **%s** on `%s` (L2 %.0e, %d rows): %s." % (k, r["input"], r["lambda"], r["rows"], _sep(r["out_of_fold"])))
        if "members" in r:
            L.append("  Members: " + "; ".join("%s %s of %d" % (n, _pct(p["flagged"]), p["rows"])
                                              for n, p in sorted(r["members"].items(), key=lambda kv: kv[1]["flagged"])) + ".")
            L.append("  Non-members flagged most (%d of %d over 10%%): " % (r["non_members_over_10pct"], r["non_members"]) +
                     "; ".join("%s %s of %d" % (n, _pct(p["flagged"]), p["rows"])
                               for n, p in r["non_members_flagged_most"].items()) + ".")
        if "by_category" in r:
            L.append("  By row category: " + "; ".join("%s %s / %s" % (c, _pct(v["pos_flagged"]), _pct(v["neg_flagged"]))
                                                      for c, v in r["by_category"].items()) + " (positives / negatives flagged).")
    e = rep["embedding"]
    L += ["", "## Embedding rows", ""]
    if "cards" in e:
        c = e["cards"]
        L.append("%d cards (%d seen by the network); median `card_id` row norm %s." % (
            c["count"], c["seen"], _num(c["median_id_row_norm"], "%.3f")))
        L += ["", "| card | id | seen | id row | input row | id share |", "|---|---|---|---|---|---|"]
        L += ["| %s | %d | %s | %.3f | %.3f | %s |" % (x["card"], x["card_id"], x["seen"], x["id_row_norm"],
                                                      x["input_row_norm"], _pct(x["id_share"])) for x in c["listed"]]
    if e.get("columns"):
        L += ["", "Table columns (median non-zero card-table column norm %.3f):" % e["median_card_column_norm"], ""]
        L += ["- `%s`: `%s`, norm %.3f" % (x["column"], x["tensor"], x["norm"]) for x in e["columns"]]
    if e.get("categorical"):
        L += ["", "Categorical rows (median %.3f):" % e["median_categorical_norm"], ""]
        L += ["- %s: `%s`, norm %.3f" % (x["cell"], x["tensor"], x["norm"]) for x in e["categorical"]]
    p = rep["pointer"]
    L += ["", "## Pointer-head units", "",
          "Selected rows %d, reference rows %d. Each unit's part of the logit, centred within its decision; Δ = "
          "selected minus reference." % (p["selected_rows"], p["reference_rows"])]
    tables = [("", p["units"])] if p["units"] else [
        ("%s rows (%d at selected decisions, %d at others):" % (c, v["selected_rows"], v["reference_rows"]), v["units"][:8])
        for c, v in list(p["by_category"].items())[:3]]
    for title, units in tables:
        L += ["", title, ""] if title else [""]
        L += ["| unit | Δ logit | selected | reference | pre sel | pre ref | d' | fc2 | status |",
              "|---|---|---|---|---|---|---|---|---|"]
        L += ["| %d | %+.3f | %+.3f | %+.3f | %+.2f | %+.2f | %+.2f | %+.3f | %s |" % (
            u["unit"], u["delta_logit"], u["selected"], u["reference"], u["pre_selected"], u["pre_reference"],
            u["dprime"], u["fc2"], u["status"]) for u in units]
    L += ["", "Idle units (off on every sampled row, max pre-activation): " +
          (", ".join("%d (%.1f)" % (u["unit"], u["max_pre"]) for u in p["idle"]) or "none") + "."]
    f = rep["ffn"]
    if f:
        L += ["", "## Feed-forward units", "",
              "Idle per layer: " + "; ".join("layer %d: %d" % (x["layer"], x["count"]) for x in f["idle"]) + "."]
        for name, layers in f["groups"].items():
            L += ["", "**%s** tokens (d' of the pre-activation, selected against reference; top 5 per layer):" % name, ""]
            for x in layers:
                L.append("- layer %d (%d / %d tokens, %d units with |d'| > 1): %s" % (
                    x["layer"], x["selected_tokens"], x["reference_tokens"], x["units_dprime_over_1"],
                    ", ".join("%d (%+.2f)" % (u["unit"], u["dprime"]) for u in x["units"][:5])))
    a = rep["attention"]
    if a:
        L += ["", "## Attention heads", ""]
        for name, g in a.items():
            hs = [h for h in g["heads"] if h["selected"] is not None]
            if not hs:
                looks = [h for h in g["heads"] if h["selected_tokens_look_at"]]
                if looks:
                    L += ["**%s** tokens look at (per head, the three token types taking most of their attention): " % name +
                          "; ".join("%d.%d %s" % (h["layer"], h["head"], ", ".join(
                              "%s %.2f" % (t, v) for t, v in h["selected_tokens_look_at"])) for h in looks), ""]
                continue
            hs.sort(key=lambda h: -(h["lift"] or 0) if name in ("rows", "objects") else -abs(h["selected_minus_reference"] or 0))
            L += ["**%s** keys: mass from %d selected-row queries (%d reference). Top heads by %s:" % (
                name, g["queries_selected"], g["queries_reference"],
                "lift over uniform" if name in ("rows", "objects") else "selected minus reference"), "",
                "| layer.head | selected | reference | uniform | lift | the selected tokens look at |", "|---|---|---|---|---|---|"]
            L += ["| %d.%d | %s | %s | %s | %s | %s |" % (
                h["layer"], h["head"], _num(h["selected"], "%.3f"), _num(h["reference"], "%.3f"), _num(h["uniform"], "%.3f"),
                _num(h["lift"], "%.1f"), ", ".join("%s %.2f" % (t, v) for t, v in (h["selected_tokens_look_at"] or [])))
                for h in hs[:top_heads]]
            L.append("")
    return "\n".join(L)
