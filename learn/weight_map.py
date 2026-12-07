#!/usr/bin/env python3
"""The weight map of a network snapshot: where every weight sits, what indexes it, which positions
are unused and what is known about the rest (docs/weight_map.md, the reference for editing weights
directly).

    cd learn
    .venv/bin/python weight_map.py --run ../runs/pointer-links-12h-2 \\
        --previous ../runs/pointer-links-12h/ckpt/rnad-final.pt

Reads one checkpoint (``--checkpoint``: ``m<k>``, ``final`` or a file; default the run's last, as
``ablate.py``) and a seeded sample of the run's recorded decisions (``--episodes`` files of the newest
``--window`` under ``<run>/episodes/selfplay``, every ``--stride``-th decision), runs the network over
them on the CPU and writes

- ``--out`` (default ``../docs/weight_map.md``): the document. Everything in it is rewritten except the
  block between ``<!-- notes:begin -->`` and ``<!-- notes:end -->``, which is kept by hand and carried
  over from the existing file;
- ``--json`` (default ``<run>/weight_map/<checkpoint>.json``): the same facts per position (every
  numeric column, categorical row, card id, relation bias and hidden unit), for scripts.

``--previous`` (a checkpoint file of the same shapes) adds each tensor's relative change since that
snapshot and the hidden units whose status changed, measured on the same sample.

Run it after every new snapshot (a run's final network) and commit the document: its diff is what
moved. It needs the learner's venv (torch) and no GPU.
"""

import argparse
import glob
import hashlib
import json
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as Fn  # noqa: E402

from ablate import resolve_checkpoint  # noqa: E402
from rmlearn import ablation as AB  # noqa: E402
from rmlearn import episodes as EP  # noqa: E402
from rmlearn import model as M  # noqa: E402
from rmlearn import spec as S  # noqa: E402

NOTES_BEGIN, NOTES_END = "<!-- notes:begin -->", "<!-- notes:end -->"
OFF_BELOW = -3.0      # a hidden unit is "off" when its pre-activation is below this on every sampled input
FAINT_SHARE = 0.01    # ... "faint" when it adds less than this share of its block's median unit
ZERO = 1e-6           # a weight vector of at most this norm is zero
PLAYER_REL = ["none", "self", "opponent"]


# ── the sample ───────────────────────────────────────────────────────────────────────────────

def sample_items(episodes_dir, n_eps, window, stride, seed, spec_hash):
    """[(Episode, step)]: every `stride`-th decision of `n_eps` episode files drawn (seeded) from the
    newest `window` of `episodes_dir`; the files' names."""
    files = glob.glob(os.path.join(episodes_dir, "*.rmtraj"))
    files.sort(key=lambda p: (os.path.getmtime(p), p))
    files = sorted(files[-window:] if window else files)
    random.Random(seed).shuffle(files)
    items, used = [], []
    for f in files:
        if len(used) >= n_eps:
            break
        ep = EP.read_episode(f)
        if ep.spec_hash != spec_hash:
            continue
        used.append(os.path.basename(f))
        items += [(ep, d) for d in range(0, ep.steps, stride)]
    return items, used


def batches(items, size):
    """The items in batches of similar token counts, as the contract's tensors."""
    order = sorted(range(len(items)), key=lambda i: items[i][0].seat_feat.tokens(items[i][1]))
    for i in range(0, len(order), size):
        chunk = [items[j] for j in order[i:i + size]]
        x = EP.expand(chunk)
        yield chunk, {k: torch.from_numpy(np.ascontiguousarray(x[k])) for k in EP.INPUTS}


# ── the layout's names ───────────────────────────────────────────────────────────────────────

class Layout:
    """What each position of the layout-indexed tensors means, from the spec."""

    def __init__(self, tables):
        self.spec = spec = tables.spec
        doc = spec.doc
        self.types = {t["id"]: t for t in doc["token_types"]}
        self.type_names = [self.types[i]["name"] if i in self.types else None for i in range(spec.n_types)]
        self.enums = doc.get("enums", {})
        # numeric columns of G
        self.num_label = [None] * spec.G           # (type, slot) of an assigned column
        self.num_block = [None] * spec.G           # the type whose capacity holds the column
        for t in doc["token_types"]:
            for c in range(t["num_at"], t["num_at"] + t["num_capacity"]):
                self.num_block[c] = t["name"]
            for s in t["numeric"]:
                self.num_label[t["num_at"] + s["at"]] = (t["name"], s["name"])
        # categorical rows
        self.cat_label = [None] * spec.categorical_size   # (type, slot, value) of an assigned row
        self.cat_slots = []
        for t in doc["token_types"]:
            for s in t["categorical"]:
                names = self.value_names(s)
                self.cat_slots.append((t["name"], s, names))
                self.cat_label[s["offset"]] = (t["name"], s["name"], "<absent>")
                for i, v in enumerate(names):
                    if s["offset"] + 1 + i < s["offset"] + s["size"]:
                        self.cat_label[s["offset"] + 1 + i] = (t["name"], s["name"], v)
        self.relations = {r["id"]: "%s.%s" % (r["table"], r["column"]) for r in doc["relation_types"]}
        self.card_cols = doc["card_tables"]["card"]["columns"]
        self.ability_cols = doc["card_tables"]["ability"]["columns"]
        self.part_cols = doc["card_tables"]["part"]["columns"]
        self.abilities_per_card = int(doc["card_tables"]["ability"].get("abilities_per_card", 16))
        self.key_base = int(doc["card_tables"]["ability"].get("key_base", 0))
        self.vocab = {int(i): n for i, n in tables.hashes.get("vocab", [])}
        self.card_slots = [[] for _ in range(max(spec.K, 1))]
        self.ability_slots = [[] for _ in range(max(spec.Q, 1))]
        for t in doc["token_types"]:
            for s in t.get("cards", []):
                self.card_slots[s["col"]].append("%s.%s" % (t["name"], s["name"]))
            for s in t.get("abilities", []):
                self.ability_slots[s["col"]].append("%s.%s" % (t["name"], s["name"]))

    def value_names(self, slot):
        src = slot["source"]
        if src.startswith("enum:"):
            return list(self.enums.get(src[5:], []))
        if src == "player-rel":
            return list(PLAYER_REL)
        return ["bucket %d" % i for i in range(slot["size"] - 1)]     # hashed

    def slot(self, type_name, slot_name):
        for t, s, _ in self.cat_slots:
            if t == type_name and s["name"] == slot_name:
                return s
        return None


def column_group(name):
    """A table column's group: its name up to the first '=', ':' or '#' ('#' alone: reserved)."""
    for i, ch in enumerate(name):
        if ch in "=:#":
            return name[:i] if i else "(reserved)"
    return name


def reserved_column(name):
    return "#" in name


# ── one pass over the sample ─────────────────────────────────────────────────────────────────

class Acc:
    """Per-unit running statistics of a hidden layer's pre-activations."""

    def __init__(self, width, groups=0):
        self.max = torch.full((width,), -1e30)
        self.pos = torch.zeros(width)
        self.abs = torch.zeros(width)
        self.signed = torch.zeros(width)
        self.n = 0
        self.by_group = torch.zeros(groups, width) if groups else None
        self.group_n = torch.zeros(groups) if groups else None

    def add(self, pre, group=None):
        if not len(pre):
            return
        a = Fn.gelu(pre)
        self.max = torch.maximum(self.max, pre.max(0).values)
        self.pos += (pre > 0).sum(0)
        self.abs += a.abs().sum(0)
        self.signed += a.sum(0)
        self.n += len(pre)
        if group is not None:
            self.by_group.index_add_(0, group, a)
            self.group_n.index_add_(0, group, torch.ones(len(group)))

    def summary(self, out_norm, contrib=None):
        """Per unit: mean |activation|, its contribution (× the output weight's norm, or `contrib`),
        the share of inputs it is positive on, its largest pre-activation, and its status."""
        mean_abs = self.abs / max(self.n, 1)
        contrib = mean_abs * out_norm if contrib is None else contrib
        med = float(contrib.median())
        status = []
        for j in range(len(contrib)):
            if float(self.max[j]) < OFF_BELOW:
                status.append("off")
            elif float(contrib[j]) < FAINT_SHARE * med:
                status.append("faint")
            else:
                status.append("live")
        return {"contrib": contrib, "mean_abs": mean_abs, "pos": self.pos / max(self.n, 1), "max": self.max,
                "status": status, "median": med}


@torch.no_grad()
def trace(net, items, layout, batch, attention=True, keep=True, progress=None):
    """Runs `net` over `items` (the encoder stepped through by hand, checked against the module's
    own forward) and returns the statistics the map is made of."""
    spec = layout.spec
    enc, d, H = net.encoder, net.cfg.d, net.cfg.heads
    n_types, n_rel, L = spec.n_types, spec.n_rel, len(enc.layers)
    cat_slot = layout.slot("menu", "category")
    n_cat = cat_slot["size"]
    off, cnt = spec.numeric_layout()
    num_off, num_cnt = torch.tensor(off), torch.tensor(cnt)
    out = {
        "ff": [Acc(layer.ff1.out_features, n_types) for layer in enc.layers],
        "pointer": Acc(d, n_cat), "value": Acc(d),
        "type_n": torch.zeros(n_types), "num_n": torch.zeros(spec.G + spec.F), "cat_n": torch.zeros(spec.categorical_size),
        "card_n": torch.zeros(max(spec.K, 1), net.cards.n_cards), "ability_n": torch.zeros(max(spec.Q, 1)),
        "rel_n": torch.zeros(n_rel), "decisions": 0, "rows": 0, "tokens": 0, "max_diff": 0.0,
        "att_ent": torch.zeros(L, H), "att_link": torch.zeros(L, H), "att_link_n": 0.0, "att_q": 0.0,
        "att_key": torch.zeros(L, H, n_types), "head_write": torch.zeros(L, H),
        "write": torch.zeros(L, 3), "blocks": torch.zeros(6 if net.pointer.links else 3),
        "p_effect": torch.zeros(d), "p_cat": torch.zeros(n_cat, d), "p_cat_n": torch.zeros(n_cat), "p_cov": torch.zeros(d, d),
        "direct_on": torch.zeros(M.DIRECT_UNITS), "direct_effect": torch.zeros(M.DIRECT_UNITS),
        "direct_feat": torch.zeros(len(M.DIRECT_FEATURES)),
        "feat": {k: [] for k in ("row", "src", "has_src", "g", "row_dec", "cat", "card", "step", "active", "stack",
                                 "turn", "value", "vpre")},
    }
    w2 = net.pointer.fc2.weight[0]
    done = 0
    for chunk, t in batches(items, batch):
        tt, tn, tc, tcard, tab, mask, rel, rmask, at, am = (t[k] for k in EP.INPUTS)
        b, n = tt.shape
        real = mask.reshape(-1)
        # what the inputs held
        out["type_n"] += torch.bincount(tt[mask], minlength=n_types)
        nz = (tn != 0) & mask.unsqueeze(-1) & (torch.arange(spec.F) < num_cnt[tt].unsqueeze(-1))
        out["num_n"] += torch.bincount((num_off[tt].unsqueeze(-1) + torch.arange(spec.F))[nz], minlength=spec.G + spec.F)
        out["cat_n"] += torch.bincount(tc[mask].reshape(-1), minlength=spec.categorical_size)
        for k in range(tcard.shape[2]):
            ids = tcard[:, :, k][mask]
            out["card_n"][k] += torch.bincount(ids[ids >= 0], minlength=net.cards.n_cards)
        for q in range(tab.shape[2]):
            out["ability_n"][q] += int(((tab[:, :, q] >= 0) & mask).sum())
        out["rel_n"] += torch.bincount(rel[:, :, 2][rmask], minlength=n_rel)
        # the encoder, a layer at a time
        h = enc.embed(tt, tn, tc) + net.cards.gather(tcard, tab, 0.0)
        h = h * mask.to(h.dtype).unsqueeze(-1)
        src_, dst_, rt = rel[:, :, 0], rel[:, :, 1], rel[:, :, 2]
        rel_idx = torch.cat([src_ * n + dst_, dst_ * n + src_], 1)
        rows = torch.cat([rt, rt + n_rel], 1)
        rm2 = rmask.repeat(1, 2)
        key_bias = enc.key_biases(tt, mask, h.dtype)                             # per layer
        linked = torch.zeros(b, n * n).scatter_add_(1, rel_idx, rm2.float()).view(b, n, n) > 0
        has_link = linked.any(-1) & mask
        n_real = mask.sum(1).clamp(min=2).float()
        one_hot = Fn.one_hot(tt, n_types).float() * mask.unsqueeze(-1)
        for li, layer in enumerate(enc.layers):
            dh = layer.dh
            qkv = layer.qkv(layer.ln1(h)).view(b, n, 3, H, dh).permute(2, 0, 3, 1, 4)
            q, k, v = qkv[0], qkv[1], qkv[2]
            att = torch.matmul(q, k.transpose(-1, -2)) * layer.scale + key_bias[li]
            rv = Fn.embedding(rows, layer.rel_bias.weight) * rm2.unsqueeze(-1).to(h.dtype)
            att.view(b, H, n * n).scatter_add_(2, rel_idx.unsqueeze(1).expand(b, H, -1), rv.permute(0, 2, 1))
            att = torch.softmax(att, -1)
            y = torch.matmul(att, v)                                             # [b, H, n, dh]
            if attention:
                qm = mask.float().unsqueeze(1)                                   # [b, 1, n]
                ent = -(att * torch.log(att.clamp(min=1e-12))).sum(-1) / torch.log(n_real).view(b, 1, 1)
                out["att_ent"][li] += (ent * qm).sum((0, 2))
                out["att_link"][li] += ((att * linked.unsqueeze(1)).sum(-1) * has_link.float().unsqueeze(1)).sum((0, 2))
                out["att_key"][li] += torch.einsum("bhn,bnt->ht", (att * qm.unsqueeze(-1)).sum(2), one_hot)
                for hd in range(H):
                    wr = torch.matmul(y[:, hd], layer.out.weight[:, hd * dh:(hd + 1) * dh].t()).norm(dim=-1)
                    out["head_write"][li, hd] += float((wr * mask).sum())
            a_out = layer.out(y.transpose(1, 2).reshape(b, n, d))
            h = h + a_out
            pre = layer.ff1(layer.ln2(h))
            f_out = layer.ff2(Fn.gelu(pre))
            out["write"][li] += torch.tensor([float((a_out.norm(dim=-1) * mask).sum()), float((f_out.norm(dim=-1) * mask).sum()),
                                              float((h.norm(dim=-1) * mask).sum())])
            h = h + f_out
            out["ff"][li].add(pre.reshape(b * n, -1)[real], tt.reshape(-1)[real])
        if attention:
            out["att_link_n"] += float(has_link.sum())
            out["att_q"] += float(mask.sum())
        x = enc.ln_f(h)
        g = net.summary(x, enc.summary_mask(tt, mask))
        a = at.shape[1]
        acts = x.gather(1, at.unsqueeze(-1).expand(b, a, d))
        ge = g.unsqueeze(1).expand(b, a, d)
        parts = [acts, ge, acts * ge]
        src = torch.zeros_like(acts)
        has_src = torch.zeros_like(am)
        if net.pointer.links:
            row, ctx = M.link_tokens(at, am, rel, rmask, n, net.pointer.row_rel, net.pointer.ctx_rel)
            src = M.linked_states(x, row)
            cx = M.linked_states(x, ctx.unsqueeze(1)).expand(b, a, d)
            parts += [src, cx, src * cx]
            has_src = row >= 0
        inp = torch.cat(parts, -1)
        ppre = net.pointer.fc1(inp)
        logits = (Fn.gelu(ppre) * w2).sum(-1) + net.pointer.fc2.bias + \
            net.pointer.direct_term(tt, tn, tc, mask, at, am, rel, rmask)
        if net.pointer.direct_on:
            # The direct block's units: the rows each is active on, its part of a row's logit against the mean
            # over the decision's rows, and the rows each raw input is nonzero at.
            dh = net.pointer.direct_hidden(tt, tn, tc, mask, at, am, rel, rmask)
            amf_ = am.float().unsqueeze(-1)
            out["direct_on"] += ((dh > 0).float() * amf_).sum((0, 1))
            dp = dh * net.pointer.direct_fc2.weight[0] * amf_
            dp = (dp - dp.sum(1, keepdim=True) / amf_.sum(1, keepdim=True).clamp(min=1.0)) * amf_
            out["direct_effect"] += (dp.abs() / amf_.sum(1, keepdim=True).clamp(min=1.0)).sum((0, 1))
            df = net.pointer.direct_inputs(tt, tn, tc, mask, at, am, rel, rmask)
            out["direct_feat"] += ((df != 0).float() * amf_).sum((0, 1))
        vpre = net.value.fc1(g)
        value = torch.tanh(net.value.fc2(Fn.gelu(vpre))).squeeze(-1)
        ref = net(*[t[k] for k in EP.INPUTS], aux=False)
        out["max_diff"] = max(out["max_diff"], float((logits - ref["logits"])[am].abs().max()),
                              float((value - ref["value"]).abs().max()))
        rows_real = am.reshape(-1)
        cat = (tc[torch.arange(b).unsqueeze(1), at, cat_slot["col"]] - cat_slot["offset"] - 1).clamp(0, n_cat - 1)
        out["pointer"].add(ppre.reshape(b * a, -1)[rows_real], cat.reshape(-1)[rows_real])
        # Each unit's part of a row's logit against the mean over the decision's rows: what the softmax keeps.
        amf = am.float().unsqueeze(-1)
        part = Fn.gelu(ppre) * w2 * amf
        part = (part - part.sum(1, keepdim=True) / amf.sum(1, keepdim=True).clamp(min=1.0)) * amf
        per_dec = 1.0 / amf.sum(1, keepdim=True).clamp(min=1.0)                  # a decision counts once, whatever its menu
        out["p_effect"] += (part.abs() * per_dec).sum((0, 1))
        scaled = (part * per_dec.sqrt()).reshape(b * a, -1)[rows_real]
        out["p_cov"] += scaled.t() @ scaled
        out["p_cat"].index_add_(0, cat.reshape(-1)[rows_real], part.reshape(b * a, -1)[rows_real])
        out["p_cat_n"].index_add_(0, cat.reshape(-1)[rows_real], torch.ones(int(rows_real.sum())))
        out["value"].add(vpre)
        for i in range(len(parts)):
            blk = torch.matmul(parts[i], net.pointer.fc1.weight[:, i * d:(i + 1) * d].t())
            out["blocks"][i] += float((blk.abs().mean(-1) * am).sum())
        if keep:
            f = out["feat"]
            turn = ((tt == spec.type_ids["turn"]) & mask)
            tpos = turn.float().argmax(1)
            bi = torch.arange(b)

            def cat_of(slot_name):
                s = layout.slot("turn", slot_name)
                return tc[bi, tpos, s["col"]] - s["offset"] - 1
            dec0 = out["decisions"]
            f["row"].append(acts[am]); f["src"].append(src[am]); f["has_src"].append(has_src[am])
            f["row_dec"].append((torch.arange(b).unsqueeze(1).expand(b, a) + dec0)[am])
            f["cat"].append(cat[am]); f["card"].append(tcard[bi.unsqueeze(1), at, 0][am])
            f["g"].append(g); f["step"].append(cat_of("step")); f["active"].append(cat_of("active_rel"))
            f["stack"].append(((tt == spec.type_ids["stack"]) & mask).sum(1)); f["turn"].append(turn.any(1))
            f["value"].append(value); f["vpre"].append(vpre)
        out["decisions"] += b
        out["rows"] += int(am.sum())
        out["tokens"] += int(mask.sum())
        done += b
        if progress:
            progress(done, len(items))
    if keep:
        out["feat"] = {k: torch.cat(v) for k, v in out["feat"].items()}
    return out


# ── linear probes ────────────────────────────────────────────────────────────────────────────

def probe(X, y, groups, cap=40000, epochs=300):
    """Held-out accuracy of a linear map X → y (integer classes), the split by `groups` (a decision
    is wholly in one side), against always answering the most common class; (accuracy, baseline, n)."""
    if len(y) > cap:
        pick = torch.randperm(len(y))[:cap]
        X, y, groups = X[pick], y[pick], groups[pick]
    test = (groups * 2654435761 % 5) == 0
    classes = int(y.max()) + 1
    if int(test.sum()) < 50 or int((~test).sum()) < 200 or classes < 2:
        return None
    mu, sd = X[~test].mean(0), X[~test].std(0) + 1e-6
    Xa, Xb = (X[~test] - mu) / sd, (X[test] - mu) / sd
    with torch.enable_grad():
        lin = torch.nn.Linear(X.shape[1], classes)
        opt = torch.optim.Adam(lin.parameters(), lr=0.02, weight_decay=1e-4)
        for _ in range(epochs):
            opt.zero_grad()
            Fn.cross_entropy(lin(Xa), y[~test]).backward()
            opt.step()
    acc = float((lin(Xb).argmax(1) == y[test]).float().mean())
    base = float(torch.bincount(y[test], minlength=classes).max()) / int(test.sum())
    return acc, base, int(test.sum())


def run_probes(feat, layout, net):
    """[(what, read from, accuracy, baseline, n)]"""
    out = []
    ok = feat["turn"] & (feat["step"] >= 0) & (feat["active"] >= 1)
    dec = torch.arange(len(ok))
    rd = feat["row_dec"]
    row_ok = ok[rd]
    card_tab = net.cards.card_table
    dec_targets = [("the step (13 classes)", feat["step"].clamp(min=0)), ("whose turn it is", (feat["active"] == 1).long()),
                   ("whether the stack is empty", (feat["stack"] > 0).long())]
    for what, y in dec_targets:
        r = probe(feat["g"][ok], y[ok], dec[ok])
        if r:
            out.append((what, "summary `g`") + r)
        r = probe(feat["row"][row_ok], y[rd][row_ok], rd[row_ok])
        if r:
            out.append((what, "a menu row's token") + r)
    r = probe(feat["row"], feat["cat"], rd)
    if r:
        out.append(("the row's action category", "a menu row's token") + r)
    has_card = feat["card"] >= 0
    for col in ("types:Instant", "types:Creature", "types:Land"):
        if col not in layout.card_cols:
            continue
        y = (card_tab[feat["card"].clamp(min=0), layout.card_cols.index(col)] > 0).long()
        for name, X, m in (("a menu row's token", feat["row"], has_card), ("the row's source object (`src`)", feat["src"],
                                                                           has_card & feat["has_src"])):
            r = probe(X[m], y[m], rd[m])
            if r:
                out.append(("the row's card is %s" % col.split(":")[1].lower(), name) + r)
    return out


# ── text helpers ─────────────────────────────────────────────────────────────────────────────

def ranges(idx):
    """'0–2, 5' for [0, 1, 2, 5]."""
    idx = sorted(int(i) for i in idx)
    parts, i = [], 0
    while i < len(idx):
        j = i
        while j + 1 < len(idx) and idx[j + 1] == idx[j] + 1:
            j += 1
        parts.append("%d" % idx[i] if i == j else "%d–%d" % (idx[i], idx[j]))
        i = j + 1
    return ", ".join(parts) if parts else "none"


def table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def num(n):
    return "{:,}".format(int(n))


def listed(names, limit):
    names = list(names)
    return ", ".join(names[:limit]) + (" … (+%d, in the JSON)" % (len(names) - limit) if len(names) > limit else "")


def file_sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as fp:
        for block in iter(lambda: fp.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


# ── the map ──────────────────────────────────────────────────────────────────────────────────

def build(args):
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    run = args.run.rstrip("/")
    ckpt = resolve_checkpoint(run, args.checkpoint)
    tables = S.load_tables(args.tables or os.path.join(run, "tables"))
    net = AB.load_network(ckpt, tables).eval()
    raw = torch.load(ckpt, map_location="cpu", weights_only=False)
    learner = raw.get("learner")
    extra = raw.get("extra") or {}
    steps = int(learner["learner_steps"]) if learner else int(extra.get("learner_steps", 0))
    version = int(learner["policy_version"]) if learner else int(extra.get("version", 0))
    layout = Layout(tables)
    spec = layout.spec
    sd = {k: v.detach() for k, v in net.state_dict().items()}
    d, H, Lc = net.cfg.d, net.cfg.heads, net.cfg.layers
    items, files = sample_items(args.episodes_dir or os.path.join(run, "episodes", "selfplay"), args.episodes, args.window,
                                args.stride, args.seed, spec.hash)
    if not items:
        raise SystemExit("weight_map: no recorded decisions of this spec under %s" % run)
    t0 = time.time()

    def progress(done, total):
        if not args.quiet and done % (args.batch * 20) < args.batch:
            print("  %d / %d decisions, %.0f s" % (done, total, time.time() - t0), file=sys.stderr, flush=True)
    st = trace(net, items, layout, args.batch, progress=progress)
    if st["max_diff"] > 1e-3:
        raise SystemExit("weight_map: the traced forward differs from the network's by %g" % st["max_diff"])
    prev = prev_st = prev_path = None
    if args.previous:
        prev_path = resolve_checkpoint(args.previous, None) if os.path.isdir(args.previous) else args.previous
        prev = AB.load_network(prev_path, tables).eval()
        prev_st = trace(prev, items, layout, args.batch, attention=False, keep=False)
    probes = run_probes(st["feat"], layout, net)

    J = {"run": run, "checkpoint": ckpt, "learner_steps": steps, "policy_version": version,
         "sample": {"episodes": len(files), "decisions": st["decisions"], "menu_rows": st["rows"], "tokens": st["tokens"],
                    "seed": args.seed, "stride": args.stride}}
    md = []
    name = "%s / %s" % (os.path.basename(run), os.path.basename(ckpt))
    md.append("# Weight map: %s" % name)
    md.append("")
    md.append("Where every weight of the network sits, what indexes it, which positions are unused and what is known about "
              "the rest: the reference for editing weights directly. Generated by `learn/weight_map.py` from one snapshot "
              "and a sample of its run's recorded decisions; everything outside §9 is rewritten on each run, §9 is kept by "
              "hand. Regenerate after every new snapshot (a run's final network) and commit the result, so the diff shows "
              "what moved:")
    md.append("")
    md.append("    cd learn && .venv/bin/python weight_map.py --run ../runs/<the new run> \\\n        --previous ../%s"
              % os.path.relpath(ckpt, os.path.join(HERE, "..")))
    md.append("")
    json_path = args.json or os.path.join(run, "weight_map", os.path.splitext(os.path.basename(ckpt))[0] + ".json")
    md.append("Per-position detail (every numeric column, categorical row, card id, relation bias and hidden unit) is in "
              "`%s`, in the run's directory." % os.path.relpath(json_path, os.path.join(HERE, "..")))
    md.append("")

    # 1 ─ snapshot
    hashes = net.hashes
    n_params = sum(p.numel() for p in net.parameters())
    md.append("## 1. Snapshot")
    md.append("")
    rows = [("run", "`%s`" % os.path.relpath(run, os.path.join(HERE, ".."))),
            ("checkpoint", "`%s` (sha256 `%s…`)" % (os.path.relpath(ckpt, os.path.join(HERE, "..")), file_sha(ckpt)[:16])),
            ("learner step / policy version", "%s / %s" % (num(steps), num(version))),
            ("network", "d %d, %d heads of %d, %d layers, feed-forward %d, pointer links %s; %s parameters"
             % (d, H, d // H, Lc, net.cfg.ff_mult * d, "on" if net.cfg.pointer_links else "off", num(n_params))),
            ("layout", "spec `%s`, layout `%s`, vocab `%s`, tables `%s`" % (hashes.get("spec_hash"), hashes.get("layout_hash"),
                                                                           hashes.get("vocab_hash"), hashes.get("tables_digest"))),
            ("sample", "%s decisions (%s menu rows, %s tokens) from %d recent self-play episodes, every %sdecision, seed %d"
             % (num(st["decisions"]), num(st["rows"]), num(st["tokens"]), len(files),
                "" if args.stride == 1 else "%d-th " % args.stride, args.seed))]
    if prev_path:
        rows.append(("compared with", "`%s`" % os.path.relpath(prev_path, os.path.join(HERE, ".."))))
    md.append(table(["", ""], rows))
    md.append("")

    # 2 ─ terms
    md.append("## 2. Terms")
    md.append("")
    md.append("- **reserved**: a position the layout gives no meaning (spare capacity of the layout registry). Its weights "
              "are zero and nothing reads them now; a later `make registry` may assign the position, so park nothing there.")
    md.append("- **unfed**: a position with a meaning that no sampled decision used (a slot that was always 0, an enum value "
              "that never occurred, a card not in `card_seen`). Its weights are read only on inputs training rarely or "
              "never produced.")
    md.append("- **off** (a hidden unit): its pre-activation is below %g on every sampled input, so it outputs about zero "
              "and receives about no gradient. **faint**: not off, but it adds under %g%% of what its block's median unit "
              "adds (mean |activation| × output weight; in the pointer head, the unit's effect of §6.2). **live**: the rest."
              % (OFF_BELOW, 100 * FAINT_SHARE))
    md.append("- A hidden unit *j* of a two-layer block is row *j* of the first weight, entry *j* of its bias and column *j* "
              "of the second weight.")
    md.append("")

    # numeric / categorical / card facts
    npj = sd["encoder.embed.num_proj.weight"]
    num_norm = npj.norm(dim=0)
    num_fed = st["num_n"][:spec.G]
    J["numeric_columns"] = [{"col": c, "type": layout.num_label[c][0], "slot": layout.num_label[c][1],
                             "norm": round(float(num_norm[c]), 4), "nonzero_inputs": int(num_fed[c])}
                            for c in range(spec.G) if layout.num_label[c]]
    ce = sd["encoder.embed.cat_emb.weight"]
    cat_norm = ce.norm(dim=1)
    J["categorical_rows"] = [{"row": r, "type": layout.cat_label[r][0], "slot": layout.cat_label[r][1],
                              "value": layout.cat_label[r][2], "norm": round(float(cat_norm[r]), 4), "seen": int(st["cat_n"][r])}
                             for r in range(spec.categorical_size) if layout.cat_label[r]]
    te = sd["encoder.embed.type_emb.weight"]
    seen = sd["cards.card_seen"][:-1]
    cid = sd["cards.card_id.weight"]
    card_seen_n = st["card_n"].sum(0)
    J["cards"] = [{"id": i, "name": layout.vocab.get(i), "seen": bool(seen[i]), "id_norm": round(float(cid[i].norm()), 4),
                   "sampled": int(card_seen_n[i])} for i in range(len(seen)) if i in layout.vocab]

    def table_columns(weight, cols, fed):
        """Per column group of a frozen table's projection: (group, columns, reserved, fed, zero, top)."""
        norm = weight.norm(dim=0)
        groups = {}
        for i, c in enumerate(cols):
            groups.setdefault("(reserved)" if reserved_column(c) else column_group(c), []).append(i)
        rows_ = []
        for gname, idx in groups.items():
            ix = torch.tensor(idx)
            f = fed[ix]
            top = sorted(idx, key=lambda i: -float(norm[i]))[:3]
            rows_.append((gname, len(idx), int(f.sum()), int((norm[ix] < ZERO).sum()),
                          float(norm[ix][f].mean()) if f.any() else 0.0,
                          ", ".join("%s %.2f" % (cols[i].split("=")[-1].split(":")[-1], float(norm[i])) for i in top
                                    if float(norm[i]) > ZERO)))
        return rows_
    ct = net.cards.card_table
    seen_rows = torch.nonzero(seen).squeeze(1)
    card_fed = (ct[seen_rows] != 0).any(0)
    apc = layout.abilities_per_card
    at_ = net.cards.ability_table
    ab_rows = torch.zeros(at_.shape[0], dtype=torch.bool)
    for c in seen_rows.tolist():
        ab_rows[c * apc:(c + 1) * apc] = True
    if layout.key_base:
        ab_rows[layout.key_base:] = True
    ability_fed = (at_[ab_rows] != 0).any(0)
    part_fed = (net.cards.part_table[ab_rows[net.cards.part_ability]] != 0).any(0)

    # relation biases
    rb = torch.stack([sd["encoder.layers.%d.rel_bias.weight" % li] for li in range(Lc)])       # [L, 2R, H]
    n_rel = spec.n_rel
    J["relation_bias"] = {layout.relations[r]: {"id": r, "sampled": int(st["rel_n"][r]),
                                                "forward": [[round(float(v), 3) for v in rb[li, r]] for li in range(Lc)],
                                                "reverse": [[round(float(v), 3) for v in rb[li, r + n_rel]] for li in range(Lc)]}
                          for r in sorted(layout.relations)}

    # hidden units
    ffs = [st["ff"][li].summary(sd["encoder.layers.%d.ff2.weight" % li].norm(dim=0)) for li in range(Lc)]
    pw2 = sd["pointer.fc2.weight"][0]
    ps = st["pointer"].summary(pw2.abs(), st["p_effect"] / max(st["decisions"], 1))
    vw2 = sd["value.fc2.weight"][0]
    vs = st["value"].summary(vw2.abs())
    cat_names = layout.value_names(layout.slot("menu", "category"))
    by_cat = st["p_cat"] / st["p_cat_n"].clamp(min=1).unsqueeze(1)     # [n_cat, d]: mean part of the logit, within-decision
    cat_seen = st["p_cat_n"]
    vfeat, vval = st["feat"]["vpre"], st["feat"]["value"]
    vact = Fn.gelu(vfeat)
    vcorr = ((vact - vact.mean(0)) * (vval - vval.mean()).unsqueeze(1)).mean(0) / (vact.std(0) * vval.std() + 1e-9)

    def top_categories(j, k=2, sign=1):
        vals = [(sign * float(by_cat[c, j]), c) for c in range(len(cat_names)) if cat_seen[c] >= 20]
        vals.sort(reverse=True)
        return [(cat_names[c], sign * v) for v, c in vals[:k] if v > 0.02]
    J["pointer_units"] = [{"unit": j, "status": ps["status"][j], "fc2": round(float(pw2[j]), 5),
                           "contribution": round(float(ps["contrib"][j]), 6), "positive_share": round(float(ps["pos"][j]), 4),
                           "max_pre": round(float(ps["max"][j]), 3),
                           "raises": [[n_, round(v, 3)] for n_, v in top_categories(j, 4)],
                           "lowers": [[n_, round(v, 3)] for n_, v in top_categories(j, 4, -1)]} for j in range(d)]
    J["value_units"] = [{"unit": j, "status": vs["status"][j], "fc2": round(float(vw2[j]), 5),
                         "contribution": round(float(vs["contrib"][j]), 6), "positive_share": round(float(vs["pos"][j]), 4),
                         "max_pre": round(float(vs["max"][j]), 3), "corr_with_value": round(float(vcorr[j]), 3)}
                        for j in range(d)]
    J["ff_units"] = []
    ff_special = []
    for li in range(Lc):
        acc = st["ff"][li]
        mass = acc.by_group.clamp(min=0)
        share = mass / mass.sum(0, keepdim=True).clamp(min=1e-9)
        base = st["type_n"] / st["type_n"].sum()
        top_share, top_type = share.max(0)
        units = []
        spec_count = {}
        for j in range(share.shape[1]):
            tname = layout.type_names[int(top_type[j])]
            special = float(top_share[j]) >= 0.7 and ffs[li]["status"][j] == "live"
            if special:
                spec_count[tname] = spec_count.get(tname, 0) + 1
            units.append({"unit": j, "status": ffs[li]["status"][j], "contribution": round(float(ffs[li]["contrib"][j]), 5),
                          "positive_share": round(float(ffs[li]["pos"][j]), 4), "max_pre": round(float(ffs[li]["max"][j]), 3),
                          "top_token_type": tname, "top_share": round(float(top_share[j]), 3)})
        J["ff_units"].append(units)
        ff_special.append((spec_count, base))

    def status_ix(summary, what):
        return [j for j, s in enumerate(summary["status"]) if s == what]

    def status_counts(summary):
        return tuple(len(status_ix(summary, w)) for w in ("live", "faint", "off"))

    # 3 ─ every tensor
    def delta(name):
        if prev is None:
            return ""
        p = prev.state_dict().get(name)
        w = sd[name]
        if p is None or p.shape != w.shape or not w.is_floating_point():
            return "n/a"
        base = float(p.norm())
        return "%.1f%%" % (100 * float((w - p).norm()) / base) if base > 0 else "n/a"
    n_assigned_num = sum(1 for x in layout.num_label if x)
    n_assigned_cat = sum(1 for x in layout.cat_label if x)
    assigned_types = sorted(layout.types)
    link_note = "column blocks `row`, `g`, `row·g`" + (", `src`, `ctx`, `src·ctx`" if net.pointer.links else "") + \
                " of %d each" % d
    roles = {
        "cards.card_proj.weight": ("d × card-table column", "%d of %s columns non-zero for a seen card; %d reserved"
                                   % (int(card_fed.sum()), num(len(layout.card_cols)), sum(reserved_column(c) for c in layout.card_cols))),
        "cards.card_proj.bias": ("d", "added to every card's row"),
        "cards.text_proj.weight": ("d × text-embedding dimension", "dense; every card has a text row"),
        "cards.text_proj.bias": ("d", ""),
        "cards.card_id.weight": ("card id × d (the last row: no card)", "%d of %s ids seen in training; every other row zero"
                                 % (int(seen.sum()), num(len(seen)))),
        "cards.unknown_id": ("d", "the id part of every unseen card"),
        "cards.card_seen": ("card id (bool, not trained)", "%d true" % int(seen.sum())),
        "cards.ability_proj.weight": ("d × ability-table column", "%d of %d columns non-zero for a seen card's abilities"
                                      % (int(ability_fed.sum()), len(layout.ability_cols))),
        "cards.ability_proj.bias": ("d", ""),
        "cards.part_proj.weight": ("d × part-table column", "%d of %d columns non-zero for a seen card's ability parts"
                                   % (int(part_fed.sum()), len(layout.part_cols))),
        "cards.part_proj.bias": ("d", ""),
        "cards.card_slot": ("card slot × d", "%d slots (§4.4)" % spec.K),
        "cards.ability_slot": ("ability slot × d", "%d slots (§4.4)" % spec.Q),
        "encoder.embed.num_proj.weight": ("d × numeric column of G", "%d of %s columns assigned, %d of those fed; the rest reserved, zero"
                                          % (n_assigned_num, num(spec.G), int(sum(1 for c in range(spec.G) if layout.num_label[c] and num_fed[c] > 0)))),
        "encoder.embed.type_emb.weight": ("token type id × d", "%d of %d ids assigned, %d sampled" % (len(assigned_types), spec.n_types,
                                                                                                    int((st["type_n"] > 0).sum()))),
        "encoder.embed.cat_emb.weight": ("categorical id × d (row 0: the pad)", "%s of %s rows assigned, %s sampled"
                                         % (num(n_assigned_cat), num(spec.categorical_size),
                                            num(sum(1 for r in range(spec.categorical_size) if layout.cat_label[r] and st["cat_n"][r] > 0)))),
        "encoder.ln_f.weight": ("d", "the final LayerNorm: every head reads its output"), "encoder.ln_f.bias": ("d", ""),
        "summary.score.weight": ("1 × d", "the attention pool's score of a token"), "summary.score.bias": ("1", ""),
        "summary.mix.weight": ("d × [mean, pool] of d each", ""), "summary.mix.bias": ("d", ""),
        "pointer.fc1.weight": ("hidden unit × " + link_note, "%d live, %d faint, %d off" % status_counts(ps)),
        "pointer.fc1.bias": ("hidden unit", ""),
        "pointer.fc2.weight": ("1 × hidden unit", "a row's logit"),
        "pointer.fc2.bias": ("1", "the same for every row of a decision: no effect on the policy"),
        "pointer.direct_fc1.weight": ("direct unit × raw input (§6.2.1)", "reads the featurized inputs, no learned weight "
                                      "before it"),
        "pointer.direct_fc1.bias": ("direct unit", ""),
        "pointer.direct_fc2.weight": ("1 × direct unit", "added to a row's logit"),
        "pointer.direct_fc2.bias": ("1", "the same for every row of a decision: no effect on the policy"),
        "value.fc1.weight": ("hidden unit × d (reads `g`)", "%d live, %d faint, %d off" % status_counts(vs)),
        "value.fc1.bias": ("hidden unit", ""), "value.fc2.weight": ("1 × hidden unit", "the value before tanh"),
        "value.fc2.bias": ("1", ""),
        "aux_hand.weight": ("d × d", "training only (never exported)"), "aux_hand.bias": ("d", "training only"),
        "aux_library.weight": ("[seat, depth, d] × d", "training only (never exported)"), "aux_library.bias": ("[seat, depth, d]", "training only"),
    }
    for li in range(Lc):
        p = "encoder.layers.%d." % li
        roles.update({
            p + "ln1.weight": ("d", "before attention"), p + "ln1.bias": ("d", ""), p + "ln2.weight": ("d", "before the feed-forward"),
            p + "ln2.bias": ("d", ""),
            p + "qkv.weight": ("[q, k, v] × head × %d, by d" % (d // H), "§5.1"), p + "qkv.bias": ("[q, k, v] × head × %d" % (d // H), ""),
            p + "out.weight": ("d × head × %d" % (d // H), "§5.2"), p + "out.bias": ("d", ""),
            p + "ff1.weight": ("hidden unit × d", "live/faint/off %d/%d/%d" % status_counts(ffs[li])), p + "ff1.bias": ("hidden unit", ""),
            p + "ff2.weight": ("d × hidden unit", ""), p + "ff2.bias": ("d", ""),
            p + "rel_bias.weight": ("[forward, reverse] × relation type, by head", "%d of %d relation types assigned, %d sampled (§4.5)"
                                    % (len(layout.relations), n_rel, int((st["rel_n"] > 0).sum()))),
        })
    md.append("## 3. Every tensor")
    md.append("")
    md.append("`d` is the token width (%d). Rows × columns in the order of the tensor's shape.%s" % (
        d, " The last column is the relative change ‖now − before‖ / ‖before‖ since the compared snapshot." if prev else ""))
    md.append("")
    rows = []
    J["tensors"] = []
    layered = {}
    for k, v in sd.items():
        role = roles.get(k, ("", ""))
        J["tensors"].append({"name": k, "shape": list(v.shape), "index": role[0], "use": role[1], "delta": delta(k)})
        if k.startswith("encoder.layers."):
            li, rest = k[len("encoder.layers."):].split(".", 1)
            if rest not in layered:
                layered[rest] = []
                rows.append(rest)
            layered[rest].append((int(li), k, v, role))
        else:
            rows.append(("`%s`" % k, "×".join(str(s) for s in v.shape), num(v.numel()), role[0], role[1]) + ((delta(k),) if prev else ()))
    for i, r in enumerate(rows):
        if not isinstance(r, str):
            continue
        group = layered[r]
        v, role = group[0][2], group[0][3]
        uses = [g_[3][1] for g_ in group]
        use = uses[0] if len(set(uses)) == 1 else "; ".join("layer %d: %s" % (g_[0], g_[3][1]) for g_ in group)
        rows[i] = ("`encoder.layers.{0–%d}.%s`" % (len(group) - 1, r), "×".join(str(s) for s in v.shape), "%s each" % num(v.numel()),
                   role[0], use) + ((" / ".join(delta(g_[1]) for g_ in group),) if prev else ())
    md.append(table(["tensor", "shape", "values", "indexed by", "in use"] + (["Δ"] if prev else []), rows))
    md.append("")

    # 4 ─ inputs
    md.append("## 4. Inputs: where a feature enters")
    md.append("")
    md.append("A token's vector is the sum of its numeric slots through `num_proj`, its type's row of `type_emb`, its "
              "categorical values' rows of `cat_emb`, and per card / ability slot the card's or ability's row plus the "
              "slot's vector. An edit here changes what every layer after it sees, the policy and the value alike. A "
              "`num_proj` column starts at norm about %.1f and a `cat_emb` or `type_emb` row at about %.1f (random), and an "
              "unfed one stays there: its norm says nothing. Positions appended to the layout later start at zero or at "
              "the value they inherit." % ((d / 8.0) ** 0.5, 0.5 * d ** 0.5))
    md.append("")
    md.append("### 4.1 Token types (`encoder.embed.type_emb` rows)")
    md.append("")
    md.append("Type ids not listed (%s) are reserved: zero rows." % ranges([i for i in range(spec.n_types) if i not in layout.types]))
    md.append("")
    tot = float(st["type_n"].sum())
    rows = [(i, layout.types[i]["name"], "%.2f" % float(te[i].norm()), "%.1f%%" % (100 * float(st["type_n"][i]) / tot)
             if st["type_n"][i] > 0 else "unfed") for i in assigned_types]
    md.append(table(["id", "type", "row norm", "share of sampled tokens"], rows))
    md.append("")
    md.append("### 4.2 Numeric slots (`encoder.embed.num_proj` columns)")
    md.append("")
    md.append("Slot `s` of a token of type `t` is column `num_at(t) + at(s)` of the %s (`G`). A type's block is its "
              "capacity; the columns past its assigned slots are reserved (zero). Values are transformed by the featurizer "
              "(mostly `signed_log1p`; flags 0/1), so a column's weight is per transformed unit." % num(spec.G))
    md.append("")
    rows = []
    for i in assigned_types:
        t = layout.types[i]
        if not t["numeric"]:
            continue
        cols = [(t["num_at"] + s["at"], s["name"]) for s in t["numeric"]]
        unfed = [n_ for c, n_ in cols if num_fed[c] == 0]
        rows.append((t["name"], "%d–%d" % (t["num_at"], t["num_at"] + t["num_capacity"] - 1), len(cols), len(cols) - len(unfed),
                     listed(unfed, 12) or "none"))
    md.append(table(["type", "columns", "assigned", "fed", "unfed slots"], rows))
    md.append("")
    zero_assigned = [("%s.%s" % layout.num_label[c]) for c in range(spec.G) if layout.num_label[c] and num_norm[c] < ZERO]
    if zero_assigned:
        md.append("Assigned but still zero (appended to the layout and never fed since): %s." % ", ".join(zero_assigned))
        md.append("")
    md.append("### 4.3 Categorical values (`encoder.embed.cat_emb` rows)")
    md.append("")
    md.append("A slot's value `v` (the `v`-th of its enum, from 0) is row `offset + 1 + v`; row `offset` is the slot's "
              "absent value, row 0 the pad. Rows past a slot's assigned values are reserved (zero). `player-rel` values "
              "are none, self, opponent; a `hashed` slot's rows are hash buckets of a string (a kind, a filter, an "
              "ability key).")
    md.append("")
    rows = []
    for tname, s, names in layout.cat_slots:
        lo, hi = s["offset"], s["offset"] + s["size"]
        n_vals = min(len(names), s["size"] - 1)
        seen_vals = [names[i] for i in range(n_vals) if st["cat_n"][lo + 1 + i] > 0]
        unseen = [names[i] for i in range(n_vals) if st["cat_n"][lo + 1 + i] == 0]
        rows.append(("%s.%s" % (tname, s["name"]), "%d–%d" % (lo, hi - 1), s["source"].replace("enum:", ""), n_vals, len(seen_vals),
                     "–" if s["source"] == "hashed" or n_vals > 80 else (listed(unseen, 8) or "none")))
    md.append(table(["slot", "rows", "values from", "assigned", "sampled", "values not sampled"], rows))
    md.append("")
    md.append("### 4.4 Cards and abilities (`cards.*`)")
    md.append("")
    md.append("A card's row is `card_proj(card table row) + text_proj(text row) + its id part`: the id part is row "
              "`card id` of `card_id` for a seen card and `unknown_id` for every other. A token adds, per card slot it "
              "fills, that row plus the slot's vector of `card_slot`; per ability slot, `ability_proj(ability row)` plus "
              "the mean of `part_proj` over the ability's parts, plus the slot's vector of `ability_slot`. Card `c`'s "
              "ability `i` is ability-table row `c × %d + i`%s. The exports fold all of this into one buffer "
              "(`folded_rows`): after an edit to `cards.*` the export must be rebuilt, as after any edit."
              % (apc, "; the key band (abilities named by key) starts at row %s" % num(layout.key_base) if layout.key_base else ""))
    md.append("")
    rows = [(k, ", ".join(layout.card_slots[k]) or "unused", "%.2f" % float(sd["cards.card_slot"][k].norm()),
             num(st["card_n"][k].sum())) for k in range(spec.K)]
    md.append(table(["card slot", "filled by", "vector norm", "sampled tokens"], rows))
    md.append("")
    rows = [(q, ", ".join(layout.ability_slots[q]) or "unused", "%.2f" % float(sd["cards.ability_slot"][q].norm()),
             num(st["ability_n"][q])) for q in range(spec.Q)]
    md.append(table(["ability slot", "filled by", "vector norm", "sampled tokens"], rows))
    md.append("")
    id_norm = cid[:-1].norm(dim=1)
    top = sorted(range(len(seen)), key=lambda i: -float(id_norm[i]))[:15]
    md.append("**Card ids.** %d of %s ids are seen (`card_seen`); their id rows have norm %.2f on average (the unknown-card "
              "vector: %.2f), against %.2f for the feature part of a seen card's row. The largest id rows, the cards whose "
              "behaviour departs most from what their features say: %s."
              % (int(seen.sum()), num(len(seen)), float(id_norm[seen].mean()), float(sd["cards.unknown_id"].norm()),
                 float(net.cards.card_feature_rows().detach()[:-1][seen].norm(dim=1).mean()),
                 ", ".join("%s %.1f" % (layout.vocab.get(i, "#%d" % i), float(id_norm[i])) for i in top)))
    md.append("")
    for title, key, cols, fed in (("Card table columns (`cards.card_proj`)", "cards.card_proj.weight", layout.card_cols, card_fed),
                                  ("Ability table columns (`cards.ability_proj`)", "cards.ability_proj.weight", layout.ability_cols, ability_fed),
                                  ("Part table columns (`cards.part_proj`)", "cards.part_proj.weight", layout.part_cols, part_fed)):
        md.append("**%s.** A column is fed when it is non-zero for a seen card. Groups by column name:" % title)
        md.append("")
        rows = [(("`%s`" % g_) if g_ != "(reserved)" else g_, n_, f_, z_, "%.2f" % m_ if f_ else "–", top_ or "–")
                for g_, n_, f_, z_, m_, top_ in table_columns(sd[key], cols, fed)]
        md.append(table(["group", "columns", "fed", "zero weight", "mean norm of fed", "largest"], rows))
        md.append("")
    md.append("### 4.5 Relations (`encoder.layers.*.rel_bias` rows)")
    md.append("")
    md.append("A relation `(src token, dst token, type r)` adds, in every layer and per head, row `r` to the attention score "
              "of `src` looking at `dst` (forward) and row `%d + r` to that of `dst` looking at `src` (reverse). `table.column` "
              "names the relation: the `table` token is `src`, what its `column` points to is `dst`. Each entry is one "
              "scalar with an exact meaning, the easiest weights here to edit by hand. Reserved types are zero. Below, per "
              "relation the largest-magnitude bias in each direction as `layer.head value`." % n_rel)
    md.append("")
    rows = []
    strong = []
    for r in sorted(layout.relations):
        def best(block):
            flat = block.abs().argmax()
            li_, hd_ = int(flat) // H, int(flat) % H
            return "%d.%d %+.2f" % (li_, hd_, float(block[li_, hd_]))
        fwd, rev = rb[:, r], rb[:, r + n_rel]
        rows.append((r, layout.relations[r], num(st["rel_n"][r]) if st["rel_n"][r] > 0 else "unfed", best(fwd), best(rev)))
        for dname, block in (("forward", fwd), ("reverse", rev)):
            for li_ in range(Lc):
                for hd_ in range(H):
                    if abs(float(block[li_, hd_])) >= 2.0:
                        strong.append((abs(float(block[li_, hd_])), "layer %d head %d, %s %s: %+.2f" % (li_, hd_, layout.relations[r], dname,
                                                                                                    float(block[li_, hd_]))))
    md.append(table(["id", "relation", "sampled", "forward", "reverse"], rows))
    md.append("")
    strong.sort(reverse=True)
    md.append("Biases of magnitude 2 or more (%d): %s." % (len(strong), "; ".join(s for _, s in strong[:40]) or "none"))
    md.append("")

    # 5 ─ trunk
    md.append("## 5. Trunk: %d transformer layers (`encoder.layers.0`–`%d`)" % (Lc, Lc - 1))
    md.append("")
    md.append("### 5.1 Layout within a layer")
    md.append("")
    dh = d // H
    md.append("- `qkv.weight` rows: %d–%d the queries, %d–%d the keys, %d–%d the values; within each, head `h` is rows "
              "`h × %d` to `h × %d + %d`. `out.weight` columns: head `h` is columns `h × %d` to `h × %d + %d`."
              % (0, d - 1, d, 2 * d - 1, 2 * d, 3 * d - 1, dh, dh, dh - 1, dh, dh, dh - 1))
    md.append("- `ff1.weight` row *j*, `ff1.bias[j]` and `ff2.weight` column *j* are feed-forward unit *j* (%d per layer)."
              % (net.cfg.ff_mult * d))
    md.append("- Pre-LayerNorm: `x += out(attention(ln1(x)))`, then `x += ff2(gelu(ff1(ln2(x))))`; `encoder.ln_f` after the "
              "last layer. No dimension of the %d-wide stream has a fixed meaning." % d)
    md.append("")
    wr = st["write"] / max(st["tokens"], 1)
    md.append(table(["layer", "attention write (mean norm)", "feed-forward write", "stream before the feed-forward"],
                    [(li, "%.2f" % float(wr[li, 0]), "%.2f" % float(wr[li, 1]), "%.2f" % float(wr[li, 2])) for li in range(Lc)]))
    md.append("")
    md.append("### 5.2 Attention heads")
    md.append("")
    md.append("Spread: the attention's entropy over the decision's tokens, 0 one token, 1 uniform. On links: of a token "
              "that has relations, the share of its attention on the tokens they name. Write share: the head's part of "
              "its layer's attention output. Keys: the token types that receive most of the head's attention.")
    md.append("")
    rows = []
    J["heads"] = []
    for li in range(Lc):
        hw = st["head_write"][li] / st["head_write"][li].sum().clamp(min=1e-9)
        for hd in range(H):
            keys = st["att_key"][li, hd]
            ksh = keys / keys.sum().clamp(min=1e-9)
            top = torch.topk(ksh, 3)
            keys_txt = ", ".join("%s %.0f%%" % (layout.type_names[int(i)], 100 * float(v)) for v, i in zip(top.values, top.indices))
            big = [(abs(float(rb[li, r, hd])), "%s %+.1f" % (layout.relations[r % n_rel] + (" (rev)" if r >= n_rel else ""),
                                                             float(rb[li, r, hd])))
                   for r in list(layout.relations) + [x + n_rel for x in layout.relations]]
            big.sort(reverse=True)
            ent = float(st["att_ent"][li, hd]) / max(st["att_q"], 1)
            link = float(st["att_link"][li, hd]) / max(st["att_link_n"], 1)
            rows.append(("%d.%d" % (li, hd), "%.2f" % ent, "%.0f%%" % (100 * link), "%.0f%%" % (100 * float(hw[hd])), keys_txt,
                         ", ".join(s for _, s in big[:3])))
            J["heads"].append({"layer": li, "head": hd, "spread": round(ent, 3), "on_links": round(link, 3),
                               "write_share": round(float(hw[hd]), 3)})
    md.append(table(["layer.head", "spread", "on links", "write share", "keys", "largest relation biases"], rows))
    md.append("")
    md.append("### 5.3 Feed-forward units")
    md.append("")
    rows = []
    for li in range(Lc):
        live, faint, off = status_counts(ffs[li])
        spec_count, _ = ff_special[li]
        tops = sorted(spec_count.items(), key=lambda kv: -kv[1])[:5]
        rows.append((li, live, faint, off, ranges(status_ix(ffs[li], "off")), ranges(status_ix(ffs[li], "faint")),
                     ", ".join("%s %d" % kv for kv in tops) or "none"))
    md.append(table(["layer", "live", "faint", "off", "off units", "faint units", "live units with ≥70% of their activation on one token type"], rows))
    md.append("")
    md.append("Per unit (status, contribution, the token type it fires on most) in the JSON's `ff_units`.")
    md.append("")

    # 6 ─ heads
    md.append("## 6. Heads")
    md.append("")
    md.append("### 6.1 Summary `g` (`summary.*`)")
    md.append("")
    mw = sd["summary.mix.weight"]
    md.append("`g = gelu(mix([mean of the tokens, attention pool of the tokens]))`, the pool's scores `summary.score`. "
              "`mix.weight` columns 0–%d read the mean (norm %.1f), %d–%d the pool (norm %.1f). The value head reads only "
              "`g`; the pointer head reads it beside each row." % (d - 1, float(mw[:, :d].norm()), d, 2 * d - 1, float(mw[:, d:].norm())))
    md.append("")
    md.append("### 6.2 Pointer head: the policy (`pointer.*`)")
    md.append("")
    blocks = ["row", "g", "row·g"] + (["src", "ctx", "src·ctx"] if net.pointer.links else [])
    md.append("A menu row's logit is `fc2 · gelu(fc1 · [%s] + b1) + b2`: `row` the final state of the row's own token, `g` "
              "the summary%s. The value never reads this head, so an edit here changes the policy alone. `fc2.bias` is added "
              "to every row of a decision and cancels in the softmax." % (
                  ", ".join(blocks), ", `src` that of the object the row acts with (its `menu.source` relation), `ctx` that of "
                  "the object the decision is for (`pending.source`), each zero when there is none" if net.pointer.links else ""))
    md.append("")
    W1 = sd["pointer.fc1.weight"]
    bl = st["blocks"] / max(st["rows"], 1)
    rows = [("`%s`" % blocks[i], "%d–%d" % (i * d, (i + 1) * d - 1), "%.2f" % float(W1[:, i * d:(i + 1) * d].norm()),
             "%.3f" % float(bl[i]), "%.0f%%" % (100 * float(bl[i] / bl.sum()))) for i in range(len(blocks))]
    md.append(table(["block", "`fc1` columns", "weight norm", "mean |contribution| to a unit's pre-activation", "share"], rows))
    md.append("")
    live, faint, off = status_counts(ps)
    md.append("**Hidden units** (%d): %d live, %d faint, %d off. `fc2` weights are small (median |w| %.4f) and individual "
              "ones drift through zero between checkpoints, so a near-zero output weight alone does not mark a unit as "
              "free; how many off units stay off from one snapshot to the next is in §8." % (d, live, faint, off, float(pw2.abs().median())))
    md.append("")
    md.append("- off: %s" % ranges(status_ix(ps, "off")))
    md.append("- faint: %s" % ranges(status_ix(ps, "faint")))
    md.append("")
    order = sorted(range(d), key=lambda j: -float(ps["contrib"][j]))
    cov = st["p_cov"]
    total_var = float(cov.sum())
    carried = []
    for k in (5, 10, 20, 40):
        rest = torch.tensor(order[k:])
        carried.append("%d: %.0f%%" % (k, 100 * float(cov[rest][:, rest].sum()) / max(total_var, 1e-12)))
    md.append("A unit's effect is its part of a row's logit against the mean over the decision's rows (what the softmax "
              "keeps), in logits, averaged over a decision's rows and then over decisions; faint is judged on it. The "
              "head's work is concentrated: all units but the k with the largest effect together make up (k = %s) of the "
              "variance of the rows' logits within decisions. A unit active on every row works in GELU's linear range, a plain linear "
              "read-out of its inputs; one active on few rows is a gate. The units with the largest mean |effect|, and "
              "the action categories whose rows they raise or lower most on average (categories with 20 or more sampled "
              "rows):" % "; ".join(carried))
    md.append("")
    rows = []
    for j in order[:args.top_units]:
        rows.append((j, "%+.4f" % float(pw2[j]), "%.0f%%" % (100 * float(ps["pos"][j])), "%.3f" % float(ps["contrib"][j]),
                     ", ".join("%s %+.2f" % (n_, v) for n_, v in top_categories(j)) or "–",
                     ", ".join("%s %+.2f" % (n_, v) for n_, v in top_categories(j, 2, -1)) or "–"))
    md.append(table(["unit", "`fc2`", "active on", "mean |effect|", "raises", "lowers"], rows))
    md.append("")
    md.append("All %d units in the JSON's `pointer_units`. The same by action category: a category's rows' mean logit "
              "against their decisions' means, and the units that carry most of it. This shows the choice between "
              "categories only: a category whose rows fill whole menus (a target, a sideboard card) is 0 by construction, "
              "and the units choosing among its rows do not appear." % d)
    md.append("")
    rows = []
    for c in sorted(range(len(cat_names)), key=lambda c: -float(cat_seen[c])):
        if cat_seen[c] < 20:
            continue
        col = by_cat[c]
        up = torch.topk(col, 3)
        down = torch.topk(-col, 3)
        rows.append((cat_names[c], num(cat_seen[c]), "%+.2f" % float(col.sum()),
                     ", ".join("%d %+.2f" % (int(i), float(v)) for v, i in zip(up.values, up.indices)),
                     ", ".join("%d %+.2f" % (int(i), -float(v)) for v, i in zip(down.values, down.indices))))
    md.append(table(["category", "sampled rows", "mean logit vs the decision", "units raising it most", "units lowering it most"], rows))
    J["pointer_by_category"] = {cat_names[c]: {"rows": int(cat_seen[c]), "units": [round(float(v), 4) for v in by_cat[c]]}
                                for c in range(len(cat_names)) if cat_seen[c] >= 20}
    md.append("")
    if net.pointer.direct_on:
        direct_section(md, J, sd, st)
    md.append("### 6.3 Value head (`value.*`)")
    md.append("")
    live, faint, off = status_counts(vs)
    md.append("`value = tanh(fc2 · gelu(fc1 · g + b1) + b2)`. Play at argmax or by sampling never reads the value; it matters "
              "to training and to the workbench's displays. Hidden units (%d): %d live, %d faint, %d off." % (d, live, faint, off))
    md.append("")
    md.append("- off: %s" % ranges(status_ix(vs, "off")))
    md.append("- faint: %s" % ranges(status_ix(vs, "faint")))
    md.append("")
    order = sorted(range(d), key=lambda j: -float(vs["contrib"][j]))
    rows = [(j, "%+.4f" % float(vw2[j]), "%.0f%%" % (100 * float(vs["pos"][j])), "%+.2f" % float(vcorr[j])) for j in order[:12]]
    md.append("The units that add most (correlation: of the unit's activation with the value over the sample):")
    md.append("")
    md.append(table(["unit", "`fc2`", "active on", "correlation with the value"], rows))
    md.append("")
    md.append("### 6.4 Auxiliary heads (`aux_hand`, `aux_library`)")
    md.append("")
    md.append("Training only: they predict the opponent's hand and the libraries' tops from `g` against the card rows, and "
              "are in the checkpoint but in no export. Editing them changes no play.")
    md.append("")

    # 7 ─ probes
    md.append("## 7. What is linearly readable where")
    md.append("")
    md.append("A linear map fitted on four fifths of the sampled decisions and scored on the rest, against always answering "
              "the most common class. High accuracy means a single hidden unit reading that vector can pick the fact up, "
              "which is what a hand-built unit in a head needs.")
    md.append("")
    md.append(table(["fact", "read from", "held-out accuracy", "most common class", "rows scored"],
                    [(w, src, "%.3f" % a, "%.3f" % b_, num(n_)) for w, src, a, b_, n_ in probes]))
    J["probes"] = [{"fact": w, "from": src, "accuracy": round(a, 4), "baseline": round(b_, 4), "n": n_} for w, src, a, b_, n_ in probes]
    md.append("")

    # 8 ─ changes
    md.append("## 8. Changes since the previous snapshot")
    md.append("")
    if prev is None:
        md.append("No snapshot was compared (`--previous`).")
    else:
        pps = prev_st["pointer"].summary(prev.state_dict()["pointer.fc2.weight"][0].abs(), prev_st["p_effect"] / max(prev_st["decisions"], 1))
        pvs = prev_st["value"].summary(prev.state_dict()["value.fc2.weight"][0].abs())
        pffs = [prev_st["ff"][li].summary(prev.state_dict()["encoder.layers.%d.ff2.weight" % li].norm(dim=0)) for li in range(Lc)]
        md.append("Against `%s` on the same sample. Per-tensor movement is the Δ column of §3. Hidden units by status:"
                  % os.path.relpath(prev_path, os.path.join(HERE, "..")))
        md.append("")
        rows = []
        for label, now, before in [("pointer", ps, pps), ("value", vs, pvs)] + [("feed-forward %d" % li, ffs[li], pffs[li]) for li in range(Lc)]:
            was_off = set(status_ix(before, "off"))
            is_off = set(status_ix(now, "off"))
            rows.append((label, len(was_off), len(is_off), len(was_off & is_off), ranges(was_off - is_off), ranges(is_off - was_off)))
        md.append(table(["block", "off before", "off now", "off in both", "came back", "went off"], rows))
        psd = prev.state_dict()
        new_cards = torch.nonzero(sd["cards.card_seen"] & ~psd["cards.card_seen"]).squeeze(1).tolist()
        md.append("")
        md.append("Cards first seen since then: %s." % (listed([layout.vocab.get(i, "#%d" % i) for i in new_cards], 40) or "none"))
        for label, key, dim, names in (("Numeric columns", "encoder.embed.num_proj.weight", 0, layout.num_label),
                                       ("Categorical rows", "encoder.embed.cat_emb.weight", 1, layout.cat_label)):
            was, now = psd[key].norm(dim=dim) < ZERO, sd[key].norm(dim=dim) < ZERO
            woke = torch.nonzero(was & ~now).squeeze(1).tolist()
            md.append("")
            md.append("%s zero then and not now: %s." % (label, listed([".".join(names[i]) if names[i] else "#%d" % i for i in woke], 20) or "none"))
    md.append("")
    return "\n".join(md), J, json_path


def direct_section(md, J, sd, st):
    """§6.2.1: the pointer head's direct block (``model.PointerHead.direct_fc1`` / ``direct_fc2``), a row per unit
    with its strongest inputs; the rule units (keep, ``model.install_keep``; hold, release and respond,
    ``model.install_rule``) read against their patterns (``model.direct_rule_pattern``)."""
    W1, b1 = sd["pointer.direct_fc1.weight"], sd["pointer.direct_fc1.bias"]
    w2 = sd["pointer.direct_fc2.weight"][0]
    names = M.DIRECT_FEATURES
    rows_n = max(st["rows"], 1)
    md.append("#### 6.2.1 The direct block (`pointer.direct_fc1`, `pointer.direct_fc2`)")
    md.append("")
    md.append("A row's logit also gains `direct_fc2 · relu(direct_fc1 · f + b1) + b2`, `f` the row's %d raw inputs "
              "(`model.DIRECT_FEATURES`: read from the featurized tensors by fixed index code, so no encoder change moves "
              "them). Raw inputs nonzero on the sampled rows: %s." % (len(names), ", ".join(
                  "`%s` %.0f%%" % (n_, 100 * float(st["direct_feat"][i]) / rows_n) for i, n_ in enumerate(names))))
    md.append("")
    md.append("The rule units, each read against the pattern its installer writes (`model.direct_rule_pattern`): keep "
              "(`model.install_keep`), and hold, release and respond (`model.install_rule`: exact conjunctions of 0/1 "
              "inputs, 1 where the condition holds and 0 elsewhere while the first-layer weights keep the pattern).")
    md.append("")
    conditions = {"keep": "relu(shortfall − %g·(1 − plan_own_turn) − %g·casts_reserved): the row's mana shortfall on "
                          "the seat's own turn, not at the reserved card's own rows" % (M.KEEP_GATE, M.KEEP_GATE),
                  "hold": "plan_own_turn ∧ casts_reserved ∧ stack_empty",
                  "release": "casts_reserved ∧ step:END_STEP ∧ ¬own_turn",
                  "respond": "casts_reserved ∧ stack_top_opp"}
    rule_rows, rules = [], {}
    for rule, k in M.DIRECT_RULE_UNITS.items():
        row, bias = M.direct_rule_pattern(rule)
        pattern = torch.zeros(len(names))
        for n_, v in row.items():
            pattern[names.index(n_)] = v
        dev = max(float((W1[k] - pattern).abs().max()), abs(float(b1[k]) - bias))
        on = float(st["direct_on"][k]) / rows_n
        # A unit whose output weight is 0 and whose first layer is not the pattern was never installed (fresh).
        state = "not installed" if float(w2[k]) == 0.0 and dev > 1e-3 else "installed"
        rule_rows.append((rule, k, conditions[rule], state, "%+.4f" % float(w2[k]), "%.4g" % dev, "%.2f%%" % (100 * on)))
        rules[rule] = {"unit": k, "state": state, "strength": round(float(w2[k]), 5), "pattern_deviation": round(dev, 6),
                       "active_on": round(on, 6)}
    md.append(table(["rule", "unit", "condition", "state", "strength (`direct_fc2`)", "first layer and bias: largest deviation "
                     "from the pattern", "active on (sampled rows)"], rule_rows))
    md.append("")
    named = {k: r for r, k in M.DIRECT_RULE_UNITS.items()}
    rows = []
    units = []
    for j in range(W1.shape[0]):
        top = sorted(range(len(names)), key=lambda i: -abs(float(W1[j, i])))[:4]
        on = float(st["direct_on"][j]) / rows_n
        eff = float(st["direct_effect"][j]) / max(st["decisions"], 1)
        rows.append((j, named.get(j, "—"), "%+.4f" % float(w2[j]), "%.0f%%" % (100 * on), "%.4f" % eff,
                     "%+.3f" % float(b1[j]), ", ".join("`%s` %+.3f" % (names[i], float(W1[j, i])) for i in top)))
        units.append({"unit": j, "rule": named.get(j), "fc2": round(float(w2[j]), 5), "bias": round(float(b1[j]), 5), "active_on": round(on, 4),
                      "effect": round(eff, 5), "fc1": {names[i]: round(float(W1[j, i]), 5) for i in range(len(names))}})
    md.append(table(["unit", "rule", "`direct_fc2`", "active on", "mean |effect|", "bias", "strongest inputs"], rows))
    md.append("")
    J["direct_units"] = units
    J["direct_rules"] = rules
    J["direct_keep"] = rules["keep"]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", required=True, help="a run directory: its tables/, episodes/selfplay/ and checkpoints")
    ap.add_argument("--checkpoint", help="m<k>, final, or a checkpoint file (default: the run's last)")
    ap.add_argument("--previous", help="an earlier snapshot of the same shapes (a checkpoint file or a run directory)")
    ap.add_argument("--tables", help="the tables directory (default <run>/tables)")
    ap.add_argument("--episodes-dir", help="the episodes directory (default <run>/episodes/selfplay)")
    ap.add_argument("--episodes", type=int, default=120, help="episode files sampled")
    ap.add_argument("--window", type=int, default=4000, help="the newest episode files they are drawn from (0: all)")
    ap.add_argument("--stride", type=int, default=1, help="every N-th decision of each")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--top-units", type=int, default=30, help="pointer units listed in the document")
    ap.add_argument("--out", default=os.path.join(HERE, "..", "docs", "weight_map.md"))
    ap.add_argument("--json", help="the per-position file (default <run>/weight_map/<checkpoint>.json)")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()
    text, data, json_path = build(args)
    notes = "\n_No notes yet._\n"
    if os.path.exists(args.out):
        old = open(args.out, encoding="utf-8").read()
        if NOTES_BEGIN in old and NOTES_END in old:
            notes = old.split(NOTES_BEGIN, 1)[1].split(NOTES_END, 1)[0]
    text += "\n## 9. Editing notes (kept by hand)\n\n%s%s%s\n" % (NOTES_BEGIN, notes, NOTES_END)
    os.makedirs(os.path.dirname(os.path.abspath(json_path)), exist_ok=True)
    with open(json_path, "w", encoding="utf-8") as fp:
        json.dump(data, fp, indent=1)
    with open(args.out + ".tmp", "w", encoding="utf-8") as fp:
        fp.write(text)
    os.replace(args.out + ".tmp", args.out)
    if not args.quiet:
        print("weight_map: %s (%d lines), %s" % (args.out, text.count("\n") + 1, json_path))


if __name__ == "__main__":
    main()
