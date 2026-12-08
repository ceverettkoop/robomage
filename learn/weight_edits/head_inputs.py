"""The pointer head's inputs on recorded decisions, collected once per trunk, and the head recomputed from them.

A head edit changes ``pointer.fc1`` / ``pointer.fc2`` alone, so the head's inputs (the final encoder state of
every menu row's token, ``row``; of its ``menu.source`` token, ``src``; the summary ``g`` and the
``pending.source`` state ``ctx`` of its decision) are the same for every such edit of one trunk. They are taken
by a forward pre-hook on ``net.pointer`` during the module's own forward.

    st = collect(net, evalset_batches())            # or trajectory_batches(files)
    X = head_x(st, rows)                            # [R, 1152]: [row, g, row·g, src, ctx, src·ctx]
    hid = unit_pre(X, W1, b1)                       # a unit set's pre-activations
    logits = head_logits(st, rows, fc1_w, fc1_b, fc2_w, fc2_b)

``collect`` returns per row (``R`` menu rows, padded rows dropped): ``row``, ``src`` [R, 192] float32,
``dec`` (its decision, an index of the per-decision arrays), ``logit`` (the network's), ``category``,
``card``, ``cast``, ``target``, ``kind``, ``linked`` (the row has a ``menu.source`` token); per decision
(``D``): ``g``, ``ctx`` [D, 192], ``value``, ``row_off`` (its first row), the context fields of
``rules.label_batch`` (``CTX``) and whatever the batch source adds (``split``, ``index``, ``match``,
``chosen`` ...)."""
import collections
import os
import sys
import time
import zlib

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch
import torch.nn.functional as Fn

import lab
import rules
from lab import E, M

CTX = ("step", "active", "stack", "priority_decision", "moment", "opp_stack", "draw", "activated",
       "enters_uncast", "ambush", "draw_unread")
ROWS = ("category", "card", "cast", "target", "kind")
D_MODEL = 192
CHUNK = 128
HELD_OUT_MOD = 5


# ── batch sources ────────────────────────────────────────────────────────────────────────────

Item = collections.namedtuple("Item", "inputs ctx rows extra")


def evalset_batches(es, indices, batch_size=CHUNK):
    """Items of the evaluation set's decisions `indices`: the stored labels, ``split``, ``index`` and the
    subsets each decision belongs to (``in_cast``, ``in_general``, ``in_shift``)."""
    member = {k: np.isin(indices, es.data["subsets"][k]) for k in ("cast", "general", "shift")}
    pos = {int(j): i for i, j in enumerate(indices)}
    for b in es.batches("cast", indices=indices, batch_size=batch_size):
        at = np.array([pos[int(j)] for j in b.index.numpy()])
        ctx = {k: b.ctx[k].numpy() for k in CTX}
        rows = {k: b.rows[k].numpy() for k in ROWS}
        extra = {"split": b.split.numpy(), "index": b.index.numpy(), "seat": b.seat.numpy()}
        for k, m in member.items():
            extra["in_" + k] = m[at]
        yield Item(b.inputs, ctx, rows, extra)


def match_split(key):
    """0 fit, 1 held out: a match key hashed mod ``HELD_OUT_MOD``."""
    return int(zlib.crc32(key.encode()) % HELD_OUT_MOD == 0)


def eligible_steps(ep):
    return np.array([d for d in range(ep.steps) if not ep.sideboarding[d] and ep.menu_size(d) >= 2], np.int64)


def trajectory_batches(files, match_of, batch_size=CHUNK, log_every=200):
    """Items of every eligible decision (outside sideboarding, menu of two or more) of the episode files
    `files`, labelled by ``rules.label_batch``; `match_of(path)` names the file's match, which gives ``split``
    (``match_split``) and ``match`` (an index into the returned list ``matches``). Extras: ``split``,
    ``match``, ``file`` (index into `files`), ``ep_step`` (the episode step; ``step`` is the turn step of
    ``CTX``), ``chosen`` (the row played)."""
    matches = []
    match_ix = {}
    t0 = time.time()
    for fi, path in enumerate(files):
        ep = E.read_episode(path)
        if ep.spec_hash != lab.tables.spec.hash:
            raise ValueError("%s: written with another spec" % path)
        key = match_of(path)
        if key not in match_ix:
            match_ix[key] = len(matches)
            matches.append(key)
        steps = eligible_steps(ep)
        for i in range(0, len(steps), batch_size):
            part = steps[i:i + batch_size]
            x = E.expand([(ep, int(d)) for d in part])
            ctx, rows = rules.label_batch(x, ep.sideboarding[part])
            n = len(part)
            extra = {"split": np.full(n, match_split(key), np.int64), "match": np.full(n, match_ix[key], np.int64),
                     "file": np.full(n, fi, np.int64), "ep_step": part, "chosen": ep.chosen[part].astype(np.int64),
                     "seat": ep.seat[part].astype(np.int64)}
            yield Item([torch.from_numpy(np.ascontiguousarray(x[k])) for k in E.INPUTS],
                       {k: ctx[k] for k in CTX}, {k: rows[k] for k in ROWS}, extra)
        if log_every and (fi + 1) % log_every == 0:
            print("  read %d / %d episode files  %.0fs" % (fi + 1, len(files), time.time() - t0), flush=True)
    trajectory_batches.matches = matches


# ── collection ───────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def collect(net, items, log_every=100, states=True):
    """The head's inputs and the network's logits and value over `items` (see the module docstring); with
    `states` false only the logits, values and labels."""
    seen = {}
    hook = net.pointer.register_forward_pre_hook(lambda mod, args: seen.update(args=args))
    per_row = collections.defaultdict(list)
    per_dec = collections.defaultdict(list)
    n_dec = 0
    t0 = time.time()
    try:
        for bi, it in enumerate(items):
            out = net(*it.inputs, aux=False)
            x, g, act_tok, act_mask, rel, rel_mask = seen["args"]
            b, a = act_tok.shape
            row_state = x.gather(1, act_tok.unsqueeze(-1).expand(b, a, x.shape[2]))
            link, ctx_tok = M.link_tokens(act_tok, act_mask, rel, rel_mask, x.shape[1], net.pointer.row_rel,
                                          net.pointer.ctx_rel)
            src = M.linked_states(x, link)
            cx = M.linked_states(x, ctx_tok.unsqueeze(1))[:, 0]
            m = act_mask.numpy()
            di, ri = np.nonzero(m)
            if states:
                per_row["row"].append(row_state[di, ri].float().numpy())
                per_row["src"].append(src[di, ri].float().numpy())
            per_row["dec"].append(di + n_dec)
            per_row["logit"].append(out["logits"][di, ri].float().numpy())
            per_row["linked"].append(link.numpy()[di, ri] >= 0)
            per_row["pos"].append(ri.astype(np.int16))
            for k in ROWS:
                per_row[k].append(np.asarray(it.rows[k])[di, ri])
            if states:
                per_dec["g"].append(g.float().numpy())
                per_dec["ctx"].append(cx.float().numpy())
            per_dec["value"].append(out["value"].float().numpy())
            per_dec["menu"].append(m.sum(1))
            for k in CTX:
                per_dec[k].append(np.asarray(it.ctx[k]))
            for k, v in it.extra.items():
                per_dec[k].append(np.asarray(v))
            n_dec += b
            if log_every and (bi + 1) % log_every == 0:
                print("  collected %d decisions  %.0fs" % (n_dec, time.time() - t0), flush=True)
    finally:
        hook.remove()
    st = {k: np.concatenate(v) for k, v in per_row.items()}
    st.update({k: np.concatenate(v) for k, v in per_dec.items()})
    st["row_off"] = np.concatenate([[0], np.cumsum(st["menu"])]).astype(np.int64)
    return st


def _collect_files(job):
    net_path, files, match_of, states, threads = job
    torch.set_num_threads(threads)
    net, _ = lab.load_model(net_path)
    st = collect(net, trajectory_batches(files, match_of, log_every=0), log_every=0, states=states)
    st["matches"] = list(trajectory_batches.matches)
    return st


def collect_trajectories(net_path, files, match_of, workers=8, threads=3, states=True, parts=96):
    """``collect`` over the episode files `files` with the network at `net_path`, in `workers` processes of
    `threads` threads; the files are cut into `parts` runs in order and the results joined in that order, so
    the result is the single-process one. ``match`` indexes the returned ``matches``; ``file`` indexes
    `files`."""
    import multiprocessing as mp
    cuts = np.linspace(0, len(files), min(parts, len(files)) + 1).astype(int)
    jobs = [(net_path, files[a:b], match_of, states, threads) for a, b in zip(cuts[:-1], cuts[1:]) if b > a]
    t0 = time.time()
    shards = []
    n_dec = 0
    matches, match_ix = [], {}
    with mp.get_context("spawn").Pool(workers) as pool:
        for i, st in enumerate(pool.imap(_collect_files, jobs)):
            remap = []
            for m in st.pop("matches"):
                if m not in match_ix:
                    match_ix[m] = len(matches)
                    matches.append(m)
                remap.append(match_ix[m])
            st["match"] = np.asarray(remap, np.int64)[st["match"]]
            st["file"] = st["file"] + int(cuts[i])
            shards.append(st)
            n_dec += len(st["menu"])
            print("  collected part %d / %d: %d decisions so far  %.0fs" % (i + 1, len(jobs), n_dec, time.time() - t0),
                  flush=True)
    out = concat_all(shards)
    out["matches"] = matches
    return out


def concat(a, b):
    """Two collections as one: `b`'s decisions after `a`'s (keys present in both)."""
    return concat_all([a, b])


def concat_all(parts):
    """Collections as one, each one's decisions after the previous ones' (the array keys present in all)."""
    keys = [k for k, v in parts[0].items() if k != "row_off" and isinstance(v, np.ndarray) and
            all(isinstance(p.get(k), np.ndarray) for p in parts)]
    offs = np.concatenate([[0], np.cumsum([len(p["menu"]) for p in parts])])
    out = {k: np.concatenate([p[k] + offs[i] if k == "dec" else p[k] for i, p in enumerate(parts)]) for k in keys}
    out["row_off"] = np.concatenate([[0], np.cumsum(out["menu"])]).astype(np.int64)
    return out


# ── the head from collected inputs ───────────────────────────────────────────────────────────

def head_x(st, rows=None, dtype=torch.float32):
    """[R, 1152] the head's input of the rows `rows` (all when None): [row, g, row·g, src, ctx, src·ctx]."""
    rows = np.arange(len(st["dec"])) if rows is None else np.asarray(rows)
    r = torch.from_numpy(st["row"][rows]).to(dtype)
    s = torch.from_numpy(st["src"][rows]).to(dtype)
    d = st["dec"][rows]
    g = torch.from_numpy(st["g"][d]).to(dtype)
    c = torch.from_numpy(st["ctx"][d]).to(dtype)
    return torch.cat([r, g, r * g, s, c, s * c], 1)


def unit_pre(X, W, b):
    """[R, H] pre-activations of units (rows of `W` [H, 1152], `b` [H])."""
    return X @ W.t().to(X.dtype) + b.to(X.dtype)


def unit_out(X, W, b, v):
    """[R] the units' summed output ``v · gelu(W x + b)``."""
    return (Fn.gelu(unit_pre(X, W, b)) * v.to(X.dtype)).sum(1)


def head_contribution(st, units, fc1_w, fc1_b, fc2_w, rows=None, chunk=200000):
    """[R] the part of each row's logit that the hidden `units` give, under the given head weights."""
    rows = np.arange(len(st["dec"])) if rows is None else np.asarray(rows)
    u = torch.as_tensor(units, dtype=torch.long)
    out = []
    for i in range(0, len(rows), chunk):
        X = head_x(st, rows[i:i + chunk])
        out.append(unit_out(X, fc1_w[u], fc1_b[u], fc2_w[u]).numpy())
    return np.concatenate(out) if out else np.zeros(0, np.float32)


def softmax_per_decision(logit, dec, n_dec):
    """[R] each row's probability within its decision."""
    lg = torch.as_tensor(logit, dtype=torch.float64)
    d = torch.as_tensor(dec, dtype=torch.long)
    mx = torch.full((n_dec,), -1e30, dtype=torch.float64).scatter_reduce(0, d, lg, "amax")
    e = torch.exp(lg - mx[d])
    z = torch.zeros(n_dec, dtype=torch.float64).index_add_(0, d, e)
    return (e / z[d]).numpy()


def kl_per_decision(p_logit, q_logit, dec, n_dec):
    """[D] KL(p || q) per decision, the rows' logits under two heads."""
    p = softmax_per_decision(p_logit, dec, n_dec)
    q = softmax_per_decision(q_logit, dec, n_dec)
    term = p * (np.log(np.clip(p, 1e-300, None)) - np.log(np.clip(q, 1e-300, None)))
    return np.bincount(dec, weights=term, minlength=n_dec)
