"""Recorded decisions sampled for a selector, and the network's states on them.

    st = collect(net_path, selector, decisions=8000, seed=0, workers=16, threads=2)
    st["pre"]        # [R, d] the pointer head's fc1 pre-activations per menu row (R rows of D decisions)
    st["row"], st["src"], st["g"], st["ctx"]          # the head's inputs (``head_x`` joins them)
    st["sel"], st["ref"], st["dec_sel"]               # the selector's rows, reference rows, decisions
    st["ffn"], st["att"], st["att_from"]              # accumulators of the trunk (see ``Acc``)
    for inputs, b, decs in decision_batches(st, decs): ...   # the same decisions again, for a forward

**Sampling.** The run's newest self-play episodes (``lab.recent_files``, seeded order) are spread over the
workers; each reads its files in order, labels every eligible decision (outside sideboarding, a menu of two or
more) and keeps, per file, up to ``pos_cap`` decisions the selector selects and ``neg_cap`` others (seeded by
the file's name), until its share of `decisions` is reached. Positives are therefore over-represented; every
statistic below is computed within the selected or the reference set, never as a share of the sample. A
decision's ``fold`` is its match's key (``Episode.match_key``) hashed mod ``FOLDS``; fold 0 is the held-out
split (``split`` 1).

**The forward** is the module's written out (the encoder a layer at a time, as ``encoder_trace.forward`` and
``weight_map.trace`` do), checked against the module's own logits and value on each worker's first batch
(``max_diff``). Per menu row it keeps the head's inputs ``row`` and ``src`` (``M.link_tokens``,
``M.linked_states``), the head's pre-activations ``pre`` and the logit; per decision ``g``, ``ctx`` and the
value. Per layer it accumulates, for each of the selector's token groups (``select.Selector.token_groups``),
the feed-forward pre-activations at the selected and the reference tokens (sums, squares, GELU outputs,
counts) and their maximum over every real token; and per head the attention mass the selected rows' and the
reference rows' menu tokens put on the group's key tokens (only queries whose decision holds such a key),
the mass a uniform head would put there, and where the group's selected tokens look, by token type."""
import multiprocessing as mp
import os
import time
import zlib

import numpy as np
import torch
import torch.nn.functional as Fn

import encoder_trace as ET
import lab
from lab import E, M
from wedit import select as S

FOLDS = 5
BATCH = 32
GROUPS = ("rows", "objects", "turn", "stack")
ROW_KEYS = ("row", "src", "pre", "logit", "category", "card", "sel", "ref", "linked", "pos")
DEC_KEYS = ("g", "ctx", "value", "menu", "dec_sel", "step", "active", "priority", "stack", "priority_decision",
            "fold", "split", "match", "file", "ep_step", "seat", "chosen")


def match_fold(key):
    """A match's fold: crc32 of its key mod ``FOLDS``."""
    return zlib.crc32(key.encode()) % FOLDS


def eligible_steps(ep):
    """Every decision outside sideboarding with a menu of two or more rows."""
    return np.array([d for d in range(ep.steps) if not ep.sideboarding[d] and ep.menu_size(d) >= 2], np.int64)


def labelled(ep, steps, size=128):
    """(steps, Batch) per chunk of `steps` of the episode."""
    for i in range(0, len(steps), size):
        part = steps[i:i + size]
        yield part, S.label(E.expand([(ep, int(d)) for d in part]), ep.sideboarding[part])


def choose_steps(ep, selector, pos_cap, neg_cap):
    """(steps, selected) of one episode: up to `pos_cap` of its eligible decisions the selector selects and up
    to `neg_cap` of the others, drawn with a generator seeded by the file's name; in step order."""
    steps = eligible_steps(ep)
    if not len(steps):
        return steps, np.zeros(0, bool)
    hit = np.concatenate([selector.decisions(b) for _, b in labelled(ep, steps)])
    rng = np.random.RandomState(zlib.crc32(os.path.basename(ep.path).encode()))
    pos, neg = steps[hit], steps[~hit]
    keep = np.concatenate([rng.permutation(pos)[:pos_cap], rng.permutation(neg)[:neg_cap]])
    keep.sort()
    return keep, np.isin(keep, pos)


# ── accumulators ─────────────────────────────────────────────────────────────────────────────

class Acc:
    """Per group: ``ffn`` {"sel"/"ref": {"sum", "sq", "gelu": [L, F], "n": [L]}}; ``att`` {"sel"/"ref":
    {"mass": [L, H], "n": count}, "uniform": sum over selected queries of keys / real tokens}; ``att_from``
    [L, H, token types] summed attention from the group's selected tokens, ``from_n``. ``ffn_max`` [L, F] the
    largest pre-activation over every real token."""

    def __init__(self, L, F, H, T):
        self.L, self.F, self.H, self.T = L, F, H, T
        self.ffn_max = np.full((L, F), -np.inf)
        self.g = {}
        self.check = False

    def group(self, name):
        if name not in self.g:
            L, F, H, T = self.L, self.F, self.H, self.T
            self.g[name] = {
                "ffn": {s: {"sum": np.zeros((L, F)), "sq": np.zeros((L, F)), "gelu": np.zeros((L, F)),
                            "n": np.zeros(L)} for s in ("sel", "ref")},
                "att": {"sel": {"mass": np.zeros((L, H)), "n": 0.0}, "ref": {"mass": np.zeros((L, H)), "n": 0.0},
                        "uniform": 0.0},
                "att_from": np.zeros((L, H, T)), "from_n": 0.0}
        return self.g[name]

    def merge(self, o):
        self.ffn_max = np.maximum(self.ffn_max, o.ffn_max)
        for name, src in o.g.items():
            dst = self.group(name)
            for s in ("sel", "ref"):
                for k in ("sum", "sq", "gelu", "n"):
                    dst["ffn"][s][k] += src["ffn"][s][k]
                dst["att"][s]["mass"] += src["att"][s]["mass"]
                dst["att"][s]["n"] += src["att"][s]["n"]
            dst["att"]["uniform"] += src["att"]["uniform"]
            dst["att_from"] += src["att_from"]
            dst["from_n"] += src["from_n"]


# ── the forward ──────────────────────────────────────────────────────────────────────────────

def torch_inputs(x):
    return {k: torch.from_numpy(np.ascontiguousarray(x[k])) for k in E.INPUTS}


@torch.no_grad()
def trace(net, b, selector, acc, attention=True):
    """The network by hand over the labelled batch `b`: (per-row dict, per-decision dict, max |difference|
    from the module's forward); `acc` (an ``Acc``) takes the trunk's statistics."""
    t = torch_inputs(b.x)
    enc = net.encoder
    mask = t["tok_mask"]
    bsz, n = mask.shape
    groups = {k: tuple(torch.from_numpy(np.ascontiguousarray(m)) for m in v)
              for k, v in selector.token_groups(b).items()}
    sel_rows = selector.rows(b)
    ref_rows = selector.ref_rows(b)
    qsel = torch.from_numpy(b.row_tokens(sel_rows))
    qref = torch.from_numpy(b.row_tokens(ref_rows))
    onehot = Fn.one_hot(t["tok_type"].long(), acc.T).double() * mask.double().unsqueeze(-1)
    n_real = mask.sum(1).clamp(min=1).double()
    h = enc.embed(t["tok_type"], t["tok_num"], t["tok_cat"]) + net.cards.gather(t["tok_card"], t["tok_ability"], 0.0)
    h = h * mask.float().unsqueeze(-1)
    rel_idx, rows, rm2, key_bias = ET._relations(enc, t)
    for li, layer in enumerate(enc.layers):
        H = layer.heads
        u, q, k, v = ET.layer_qkv(layer, h)
        att = torch.matmul(q, k.transpose(-1, -2)) * layer.scale + key_bias[li]
        rv = Fn.embedding(rows, layer.rel_bias.weight) * rm2
        att.view(bsz, H, n * n).scatter_add_(2, rel_idx.unsqueeze(1).expand(bsz, H, -1), rv.permute(0, 2, 1))
        att = torch.softmax(att, -1)
        if attention:
            ad = att.double()
            for name, (gsel, _gref, keys) in groups.items():
                gr = acc.group(name)
                kd = keys.double()
                mass = torch.einsum("bhqk,bk->bhq", ad, kd)                      # [B, H, N]
                has = keys.any(1)
                for side, qm in (("sel", qsel), ("ref", qref)):
                    qq = (qm & has.unsqueeze(1)).double()
                    gr["att"][side]["mass"][li] += torch.einsum("bhq,bq->h", mass, qq).numpy()
                    if li == 0:
                        gr["att"][side]["n"] += float(qq.sum())
                        if side == "sel":
                            gr["att"]["uniform"] += float(((kd.sum(1) / n_real).unsqueeze(1) * qq).sum())
                sd = gsel.double()
                looked = torch.einsum("bhqk,bq->bhk", ad, sd)
                gr["att_from"][li] += torch.einsum("bhk,bkt->ht", looked, onehot).numpy()
                if li == 0:
                    gr["from_n"] += float(sd.sum())
        h = h + layer.out(torch.matmul(att, v).transpose(1, 2).reshape(bsz, n, -1))
        pre = layer.ff1(layer.ln2(h))
        flat = pre[mask]
        if len(flat):
            acc.ffn_max[li] = np.maximum(acc.ffn_max[li], flat.max(0).values.double().numpy())
        pd = pre.double()
        gl = Fn.gelu(pre).double()
        for name, (gsel, gref, _keys) in groups.items():
            gr = acc.group(name)
            for side, m in (("sel", gsel), ("ref", gref)):
                md = m.double().unsqueeze(-1)
                f = gr["ffn"][side]
                f["sum"][li] += (pd * md).sum((0, 1)).numpy()
                f["sq"][li] += (pd * pd * md).sum((0, 1)).numpy()
                f["gelu"][li] += (gl * md).sum((0, 1)).numpy()
                f["n"][li] += float(m.sum())
        h = h + layer.ff2(Fn.gelu(pre))
    x = enc.ln_f(h)
    g = net.summary(x, enc.summary_mask(t["tok_type"], mask))
    act_tok, act_mask = t["act_tok"], t["act_mask"]
    a = act_tok.shape[1]
    d = x.shape[2]
    row = x.gather(1, act_tok.unsqueeze(-1).expand(bsz, a, d))
    link, ctx_tok = M.link_tokens(act_tok, act_mask, t["rel"], t["rel_mask"], n, net.pointer.row_rel,
                                  net.pointer.ctx_rel)
    src = M.linked_states(x, link)
    cx = M.linked_states(x, ctx_tok.unsqueeze(1))[:, 0]
    ge = g.unsqueeze(1).expand(bsz, a, d)
    ce = cx.unsqueeze(1).expand(bsz, a, d)
    pre_p = net.pointer.fc1(torch.cat([row, ge, row * ge, src, ce, src * ce], -1))
    logits = (Fn.gelu(pre_p) * net.pointer.fc2.weight[0]).sum(-1) + net.pointer.fc2.bias + \
        net.pointer.direct_term(t["tok_type"], t["tok_num"], t["tok_cat"], mask, act_tok, act_mask, t["rel"],
                                t["rel_mask"])
    value = net.value(g)
    module = net(*[t[kk] for kk in E.INPUTS], aux=False) if acc.check else None
    diff = 0.0
    if module is not None:
        diff = max(float((logits - module["logits"])[act_mask].abs().max()),
                   float((value - module["value"]).abs().max()))
    m = act_mask.numpy()
    di, ri = np.nonzero(m)
    per_row = {"row": row[di, ri].numpy(), "src": src[di, ri].numpy(), "pre": pre_p[di, ri].numpy(),
               "logit": logits[di, ri].numpy(), "category": b.rows["category"][di, ri],
               "card": b.rows["card"][di, ri], "sel": sel_rows[di, ri], "ref": ref_rows[di, ri],
               "linked": link.numpy()[di, ri] >= 0, "pos": ri.astype(np.int16), "_dec": di}
    per_dec = {"g": g.numpy(), "ctx": cx.numpy(), "value": value.numpy(), "menu": m.sum(1),
               "dec_sel": selector.decisions(b), "step": b.ctx["step"], "active": b.ctx["active"],
               "priority": b.ctx["priority"], "stack": b.ctx["stack"],
               "priority_decision": b.ctx["priority_decision"]}
    return per_row, per_dec, diff


# ── workers ──────────────────────────────────────────────────────────────────────────────────

def _work(job):
    net_path, files, selector, budget, pos_cap, neg_cap, threads, attention, keep_states, batch = job
    torch.set_num_threads(threads)
    net, _ = lab.load_model(net_path)
    L = len(net.encoder.layers)
    acc = Acc(L, net.encoder.layers[0].ff1.out_features, net.cfg.heads, int(lab.tables.spec.n_types))
    acc.check = True
    rows, decs = {}, {}
    used, matches = [], []
    n_dec, max_diff = 0, 0.0
    for path in files:
        if n_dec >= budget:
            break
        ep = E.read_episode(path)
        if ep.spec_hash != lab.tables.spec.hash:
            continue
        steps, _ = choose_steps(ep, selector, pos_cap, neg_cap)
        if not len(steps):
            continue
        fi = len(used)
        used.append(path)
        key = ep.match_key()
        if key not in matches:
            matches.append(key)
        fold = match_fold(key)
        for part, b in labelled(ep, steps, batch):
            pr, pd, diff = trace(net, b, selector, acc, attention)
            acc.check = False
            max_diff = max(max_diff, diff)
            k = len(part)
            pd.update({"fold": np.full(k, fold), "split": np.full(k, int(fold == 0)),
                       "match": np.full(k, matches.index(key)), "file": np.full(k, fi), "ep_step": part,
                       "seat": ep.seat[part].astype(np.int64), "chosen": ep.chosen[part].astype(np.int64)})
            pr["dec"] = pr.pop("_dec") + n_dec
            if not keep_states:
                for kk in ("row", "src"):
                    pr.pop(kk)
                for kk in ("g", "ctx"):
                    pd.pop(kk)
            for kk, v in pr.items():
                rows.setdefault(kk, []).append(np.asarray(v))
            for kk, v in pd.items():
                decs.setdefault(kk, []).append(np.asarray(v))
            n_dec += k
    out = {kk: np.concatenate(v) for kk, v in list(rows.items()) + list(decs.items())}
    out.update({"files": used, "matches": matches, "acc": acc, "max_diff": max_diff})
    return out


def collect(net_path, selector, decisions=8000, seed=0, workers=16, threads=2, pos_cap=20, neg_cap=8,
            last=6000, attention=True, keep_states=True, batch=BATCH, log=print):
    """The states of about `decisions` sampled decisions on the network at `net_path` (see the module
    docstring), as one dict: per-row and per-decision arrays (``dec`` maps rows to decisions, ``row_off`` the
    first row of each), ``files`` (``file`` indexes it), ``matches``, ``acc`` (an ``Acc``), ``max_diff``."""
    files = lab.recent_files(last, seed=seed, last=last)
    shares = [files[i::workers] for i in range(workers)]
    budget = int(np.ceil(decisions / workers))
    jobs = [(net_path, sh, selector, budget, pos_cap, neg_cap, threads, attention, keep_states, batch)
            for sh in shares]
    t0 = time.time()
    parts = []
    with mp.get_context("spawn").Pool(workers) as pool:
        for i, part in enumerate(pool.imap_unordered(_work, jobs)):
            parts.append(part)
            log("  collected worker %d / %d: %d decisions  %.0fs" % (i + 1, workers, len(part.get("menu", [])),
                                                                       time.time() - t0))
    parts.sort(key=lambda p: p["files"][0] if p["files"] else "")
    return join(parts)


def join(parts):
    """Workers' collections as one: decisions in the parts' order, ``dec``, ``file`` and ``match`` renumbered."""
    parts = [p for p in parts if len(p.get("menu", []))]
    files, matches = [], []
    acc = None
    out = {}
    n_dec = 0
    for p in parts:
        fo = len(files)
        files += p["files"]
        mi = []
        for m in p["matches"]:
            if m not in matches:
                matches.append(m)
            mi.append(matches.index(m))
        for k, v in p.items():
            if not isinstance(v, np.ndarray):
                continue
            if k == "dec":
                v = v + n_dec
            elif k == "file":
                v = v + fo
            elif k == "match":
                v = np.asarray(mi, np.int64)[v]
            out.setdefault(k, []).append(v)
        n_dec += len(p["menu"])
        if acc is None:
            acc = p["acc"]
        else:
            acc.merge(p["acc"])
    st = {k: np.concatenate(v) for k, v in out.items()}
    st["row_off"] = np.concatenate([[0], np.cumsum(st["menu"])]).astype(np.int64)
    st.update({"files": files, "matches": matches, "acc": acc, "max_diff": max(p["max_diff"] for p in parts)})
    return st


# ── the head's input and the decisions again ─────────────────────────────────────────────────

def head_x(st, rows=None, dtype=torch.float32):
    """[R, 6d] the pointer head's input of rows `rows` (all when None): [row, g, row·g, src, ctx, src·ctx]."""
    rows = np.arange(len(st["dec"])) if rows is None else np.asarray(rows)
    r = torch.from_numpy(st["row"][rows]).to(dtype)
    s = torch.from_numpy(st["src"][rows]).to(dtype)
    d = st["dec"][rows]
    g = torch.from_numpy(st["g"][d]).to(dtype)
    c = torch.from_numpy(st["ctx"][d]).to(dtype)
    return torch.cat([r, g, r * g, s, c, s * c], 1)


def decision_batches(st, decs, size=64):
    """(torch inputs in ``E.INPUTS`` order, Batch, the collection's decision indices) over the decisions
    `decs` of a collection, re-expanded from their episode files (grouped by file, in `decs`' order within a
    file)."""
    decs = np.asarray(decs, np.int64)
    by_file = {}
    for d in decs:
        by_file.setdefault(int(st["file"][d]), []).append(int(d))
    for fi, ds in by_file.items():
        ep = E.read_episode(st["files"][fi])
        ds = np.asarray(ds)
        steps = st["ep_step"][ds]
        for i in range(0, len(ds), size):
            part = steps[i:i + size]
            x = E.expand([(ep, int(s)) for s in part])
            b = S.label(x, ep.sideboarding[part])
            yield [torch.from_numpy(np.ascontiguousarray(x[k])) for k in E.INPUTS], b, ds[i:i + size]
