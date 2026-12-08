"""Writing a rule into weights: pointer-head unit pairs, an embedding shift of one card, a low-rank addition to one
attention layer's queries and keys. Each changes `net` in place; take a copy (``copy.deepcopy``) first.

**Pointer-head units** (``docs/weight_map.md`` §9, "where to edit" 1: the policy alone, the value bit for bit).
A unit ``u`` is its row of ``pointer.fc1.weight``, its entry of ``pointer.fc1.bias`` and its entry of
``pointer.fc2.weight``; it adds ``fc2[u] · gelu(fc1[u]·x + b[u])`` to a row's logit, ``x`` the head's input
(``collect.head_x``). Write rules into idle units (``locate.idle_pointer_units``).

    W, b, v = smoothed_step(read, height=-3.0, lo=-0.4, hi=0.6)       # about 0 below lo, `height` above hi
    W, b, v = and_pair(read1, read2, A, C, B, height)                  # the step of A·r1 + C·r2 + B
    W, b, v = band_and(read1, read2, lo=-1.0, hi=1.0, height=3.0)      # both reads in their band: `height`
    write_units(net, (49, 29), W, b, v)
    units_out(X, W, b, v)                                              # their summed output on rows X

A pair is two units on the same pre-activation ``z`` and ``z - 4`` with output weights ``±h/4``: their sum
``h/4 (gelu(z) - gelu(z - 4))`` is about 0 for ``z <= -2`` and ``h`` for ``z >= 6``, a smoothed step whose
pre-activation is a linear read of ``x`` (``reads.fit`` on ``collect.head_x``; ``and_pair`` mixes two reads, a
card read and a moment read, so the step needs both). ``fine_tune`` refits a pair's whole weights to targets.

**Embedding shift** (one card's ``cards.card_id`` row; how the card looks to every layer):

    probe = ShiftProbe(net)                     # the forward with a shift of one card's id row
    delta, hist = fit_shift(probe, cid, target, side, read, side="below", margin=-0.5)
    apply_shift(net, cid, scale * delta)

``target``: (inputs, rows [B, A] bool) batches whose rows' read ``w·src + b`` (the row's linked state, as the
class direction of task 3) should move past `margin`; ``side``: batches where the policy and value should not
move. The loss is the squared hinge past the margin plus ``kl_weight`` · KL(before ‖ after) and ``value_weight``
· (value change)² on both sets plus ``norm_weight`` |delta|²; Adam with a cosine-decayed rate. ``scale_search``
picks the smallest multiple of the fitted shift that meets a condition.

**Attention query / key addition** in layer `l` (``encoder.layers.<l>.qkv``; task 2's construction). Per head
a rank-one addition ΔW_q = α e aᵀ, ΔW_k = β e cᵀ (biases likewise) adds ``(α s_i (e·k_j) + β t_j (e·q_i) +
αβ s_i t_j) / √dh`` to the logit of query i at key j, with ``s = a·u + a₀`` a read that is 1 at the query tokens
and 0 elsewhere and ``t = c·u + c₀`` one that is 1 at the key tokens; ``e`` is the head-space direction the
existing keys and the non-query tokens' queries use least, so the cross terms stay small, and α, β are
calibrated so the mean centred bonus on the (query, key) cells is `bonus`::

    fit = qk_fit_batches(net, layer, batches, queries_fn, keys_fn)   # ln1 outputs and the token masks
    parts, info = attention_qk(net, layer, fit, bonus=3.0)            # every head unless `heads`
    apply_parts(net, layer, parts)"""
import copy

import numpy as np
import torch
import torch.nn.functional as Fn

import encoder_trace as ET
import lab
from lab import M
from wedit import reads

PAIR_DELTA = 4.0


# ── pointer-head units ───────────────────────────────────────────────────────────────────────

def _wb(read):
    if isinstance(read, reads.Read):
        return torch.from_numpy(read.w).float(), float(read.b)
    w, b = read
    return torch.as_tensor(w).float(), float(b)


def smoothed_step(read, height, lo, hi):
    """(W [2, n], b [2], v [2]): two units whose summed output is about 0 where the read is at most `lo` and
    `height` where it is at least `hi`: ``z = k (r - lo) - 2`` with ``k = 8 / (hi - lo)``."""
    w, c = _wb(read)
    k = 8.0 / (hi - lo)
    W = torch.stack([k * w, k * w])
    z0 = k * (c - lo) - 2.0
    b = torch.tensor([z0, z0 - PAIR_DELTA])
    v = torch.tensor([height / PAIR_DELTA, -height / PAIR_DELTA])
    return W, b, v


def and_pair(read1, read2, A, C, B, height):
    """(W, b, v): the pair on the pre-activation ``A r1 + C r2 + B`` (and that minus 4), outputs ``±height/4``."""
    w1, c1 = _wb(read1)
    w2, c2 = _wb(read2)
    Wp = A * w1 + C * w2
    bp = A * c1 + C * c2 + B
    return (torch.stack([Wp, Wp]), torch.tensor([bp, bp - PAIR_DELTA]),
            torch.tensor([height / PAIR_DELTA, -height / PAIR_DELTA]))


def band_and(read1, read2, lo, hi, height):
    """The constructed AND of two reads: full `height` when both reads are at least `hi`, about 0 when either is
    at most `lo` (``A = C = k``, ``B = -k·lo - 2``, ``k = 8 / (hi - lo)``)."""
    k = 8.0 / (hi - lo)
    return and_pair(read1, read2, k, k, -k * lo - 2.0, height)


def units_out(X, W, b, v, chunk=200000):
    """[R] the units' summed output ``v · gelu(W x + b)`` on the rows `X` [R, n] (numpy or torch)."""
    X = torch.as_tensor(X)
    out = []
    for i in range(0, X.shape[0], chunk):
        out.append((Fn.gelu(X[i:i + chunk].float() @ W.t().float() + b.float()) * v.float()).sum(1))
    return torch.cat(out).numpy() if out else np.zeros(0, np.float32)


def fine_tune(X, target, weight, tol, W0, b0, v0, steps=1500, lr=3e-3, lam=1e-4, tail=10.0, base=None, log=None):
    """Units ``v · gelu(W x + b)`` from (W0, b0, v0) fitted so the rows' summed output (plus `base`, a fixed part)
    meets `target`: weighted squared error plus `tail` times the squared excess of the error over `tol` (per
    row), plus ``lam |W - W0|²``; Adam with a cosine schedule. On whatever input `X` the units read (fit them on
    the standardised design and convert with ``reads.Design.to_raw``)."""
    X = torch.as_tensor(X).float()
    t = torch.as_tensor(np.asarray(target), dtype=torch.float32)
    w = torch.as_tensor(np.asarray(weight), dtype=torch.float32)
    tl = torch.as_tensor(np.asarray(tol), dtype=torch.float32)
    bs = torch.zeros_like(t) if base is None else torch.as_tensor(np.asarray(base), dtype=torch.float32)
    W = torch.nn.Parameter(W0.clone().float())
    b = torch.nn.Parameter(b0.clone().float())
    v = torch.nn.Parameter(v0.clone().float())
    opt = torch.optim.Adam([W, b, v], lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for it in range(steps):
        opt.zero_grad()
        f = (Fn.gelu(X @ W.t() + b) * v).sum(1) + bs
        err = f - t
        loss = (w * (err ** 2 + tail * torch.clamp(err.abs() - tl, min=0) ** 2)).sum() + lam * ((W - W0) ** 2).sum()
        loss.backward()
        opt.step()
        sched.step()
        if log and (it % 250 == 0 or it == steps - 1):
            log("  fine-tune step %4d loss %.5f" % (it, float(loss.detach())))
    return W.detach(), b.detach(), v.detach()


@torch.no_grad()
def write_units(net, units, W, b, v):
    """Units written into ``pointer.fc1`` (row, bias) and ``pointer.fc2`` (weight) of `net`, in place."""
    u = torch.as_tensor(list(units), dtype=torch.long)
    p = net.pointer
    p.fc1.weight[u] = W.to(p.fc1.weight.dtype)
    p.fc1.bias[u] = b.to(p.fc1.bias.dtype)
    p.fc2.weight[0, u] = v.to(p.fc2.weight.dtype)


# ── embedding shift ──────────────────────────────────────────────────────────────────────────

class ShiftProbe:
    """`net`'s forward with ``delta`` added to one card's ``card_id_rows`` row (``set_shift``), returning (log
    policy [B, A], value [B], linked states ``src`` [B, A, d], link [B, A])."""

    def __init__(self, net):
        self.net = net
        self.seen = {}
        self.hook = net.pointer.register_forward_pre_hook(lambda mod, args: self.seen.update(args=args))
        self.shift = None
        base = net.cards.card_id_rows
        probe = self

        def card_id_rows(cards, train_unknown=True):
            rows = base(train_unknown)
            if probe.shift is None:
                return rows
            cid, delta = probe.shift
            return rows.index_add(0, torch.tensor([cid]), delta.unsqueeze(0))

        import types
        net.cards.card_id_rows = types.MethodType(card_id_rows, net.cards)

    def set_shift(self, cid=None, delta=None):
        self.shift = None if cid is None else (cid, delta)

    def close(self):
        self.hook.remove()
        del self.net.cards.card_id_rows

    def __call__(self, inputs):
        out = self.net(*inputs, aux=False)
        x, _g, act_tok, act_mask, rel, rel_mask = self.seen["args"]
        link, _ = M.link_tokens(act_tok, act_mask, rel, rel_mask, x.shape[1], self.net.pointer.row_rel,
                                self.net.pointer.ctx_rel)
        return torch.log_softmax(out["logits"].float(), -1), out["value"].float(), M.linked_states(x, link), link


def kl_rows(lp_before, lp_after, mask):
    """[B] KL(before ‖ after) over each decision's menu."""
    p = lp_before.exp()
    return torch.where(mask, p * (lp_before - lp_after), torch.zeros_like(p)).sum(-1)


def read_scores(src, link, read):
    """[B, A] a read ``w·src + b`` of each row's linked state, -inf where the row has no link."""
    w = torch.from_numpy(read.w).to(src.dtype)
    s = src @ w + read.b
    return torch.where(link >= 0, s, torch.full_like(s, -float("inf")))


def fit_shift(probe, cid, target, side, read, side_to="below", margin=-0.5, steps=160, lr=0.02, kl_weight=30.0,
              value_weight=30.0, norm_weight=0.05, per_step=3, seed=3, log=None):
    """(delta [d], history): the shift of card `cid`'s id row fitted as described in the module docstring.
    `target` and `side` are lists of (inputs, rows) and of inputs; `side_to` "below" pushes the read under
    `margin`, "above" over it."""
    net = probe.net
    if not bool(net.cards.card_seen[cid]):
        raise ValueError("card %d is unseen: its id row is not read (the unknown-card vector is)" % cid)
    for p in net.parameters():
        p.requires_grad_(False)
    probe.set_shift()
    with torch.no_grad():
        before_t = [probe(inp)[:2] for inp, _ in target]
        before_s = [probe(inp)[:2] for inp in side]
    delta = torch.zeros(net.cfg.d, requires_grad=True)
    opt = torch.optim.Adam([delta], lr=lr)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda k: 0.5 * (1 + np.cos(np.pi * k / steps)))
    rng = np.random.RandomState(seed)
    sign = 1.0 if side_to == "below" else -1.0
    hist = []
    for step in range(steps):
        ti = rng.choice(len(target), min(per_step, len(target)), replace=False)
        si = rng.choice(len(side), min(per_step, len(side)), replace=False) if side else []
        probe.set_shift(cid, delta)
        opt.zero_grad()
        hinge, kl, dv, n_rows, n_dec = 0.0, 0.0, 0.0, 0, 0
        for k in ti:
            inp, rows = target[k]
            lp, v, src, link = probe(inp)
            lp0, v0 = before_t[k]
            mask = inp[lab.E.INPUTS.index("act_mask")]
            kl = kl + kl_rows(lp0, lp, mask).sum()
            dv = dv + ((v - v0) ** 2).sum()
            n_dec += len(v)
            s = read_scores(src, link, read)
            m = rows & torch.isfinite(s)
            hinge = hinge + (torch.clamp(sign * (s[m] - margin), min=0) ** 2).sum()
            n_rows += int(m.sum())
        for k in si:
            inp = side[k]
            lp, v, _, _ = probe(inp)
            lp0, v0 = before_s[k]
            kl = kl + kl_rows(lp0, lp, inp[lab.E.INPUTS.index("act_mask")]).sum()
            dv = dv + ((v - v0) ** 2).sum()
            n_dec += len(v)
        hinge, kl, dv = hinge / max(n_rows, 1), kl / max(n_dec, 1), dv / max(n_dec, 1)
        loss = hinge + kl_weight * kl + value_weight * dv + norm_weight * (delta * delta).sum()
        loss.backward()
        opt.step()
        sched.step()
        hist.append({k: float(torch.as_tensor(v).detach()) for k, v in (("loss", loss), ("hinge", hinge), ("kl", kl),
                                                                      ("dv2", dv), ("norm", delta.norm()))})
        hist[-1]["step"] = step
        if log and (step % 20 == 0 or step == steps - 1):
            log("  shift step %3d loss %.4f hinge %.4f kl %.5f dv2 %.6f |delta| %.3f" % (
                step, hist[-1]["loss"], hist[-1]["hinge"], hist[-1]["kl"], hist[-1]["dv2"], hist[-1]["norm"]))
    probe.set_shift()
    return delta.detach().clone(), hist


@torch.no_grad()
def target_scores(probe, cid, delta, target, read):
    """The read's scores on the target rows with the shift `delta` applied (None: unshifted)."""
    probe.set_shift(None if delta is None else cid, delta)
    out = []
    for inp, rows in target:
        _, _, src, link = probe(inp)
        s = read_scores(src, link, read)
        out.append(s[rows & torch.isfinite(s)].numpy())
    probe.set_shift()
    return np.concatenate(out) if out else np.zeros(0, np.float32)


def scale_search(probe, cid, delta, target, read, accept, scales=(0.125, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0)):
    """(the smallest scale of `scales` whose shift's target scores pass `accept(scores)`, else None; per scale
    the scores' summary)."""
    table = []
    for t in scales:
        s = target_scores(probe, cid, t * delta, target, read)
        table.append({"scale": t, "norm": float((t * delta).norm()), **reads.card_stats(s)})
        if accept(s):
            return t, table
    return None, table


@torch.no_grad()
def apply_shift(net, cid, delta):
    """`delta` added to card `cid`'s ``cards.card_id`` row (the card must be seen)."""
    if not bool(net.cards.card_seen[cid]):
        raise ValueError("card %d is unseen" % cid)
    net.cards.card_id.weight[cid] += delta.to(net.cards.card_id.weight.dtype)


# ── attention query / key addition ───────────────────────────────────────────────────────────

@torch.no_grad()
def qk_fit_batches(net, layer, batches, queries_fn, keys_fn, keep_share=1.0, seed=0):
    """Per batch of `batches` ((torch inputs, Batch) pairs) layer `layer`'s ``ln1`` output ``u`` [B, N, d] with
    the real-token mask and the masks ``query`` / ``key`` from `queries_fn(Batch)` / `keys_fn(Batch)` [B, N];
    `keep_share` of the decisions (and every one holding a key token) kept."""
    out = []
    rng = np.random.RandomState(seed)
    for inputs, b in batches:
        q, k = queries_fn(b), keys_fn(b)
        keep = np.nonzero((rng.rand(len(b)) < keep_share) | k.any(1))[0]
        if not len(keep):
            continue
        t = {name: v[torch.as_tensor(keep)] for name, v in zip(lab.E.INPUTS, inputs)}
        o = ET.forward(net, t, keep=("u",), layers=(layer,))
        out.append({"u": o["u"][layer], "mask": t["tok_mask"], "query": torch.from_numpy(q[keep]),
                    "key": torch.from_numpy(k[keep])})
    return out


def token_read(U, y, train, neg_share=0.8, ridge=1e-4):
    """A weighted ridge read [d + 1] (the constant last) of the indicator `y` from the token states `U`, scaled
    so its mean on the training positives is 1; and its spread on the other tokens (``crisp``)."""
    X = torch.cat([U, torch.ones(len(U), 1, dtype=U.dtype)], 1)
    p = y[train].double().mean()
    w = torch.where(y, (1 - neg_share) / p, neg_share / (1 - p))[train].sqrt()
    Xw = X[train] * w.unsqueeze(1)
    coef = torch.linalg.solve(Xw.T @ Xw + ridge * len(Xw) * torch.eye(X.shape[1], dtype=X.dtype),
                              Xw.T @ (y[train].double() * w))
    coef = coef / (X[train][y[train]] @ coef).mean()
    s = X[~train] @ coef
    pos, neg = s[y[~train]], s[~y[~train]]
    crisp = {"pos_mean": float(pos.mean()), "pos_min": float(pos.min()), "neg_abs_q99": float(neg.abs().quantile(0.99)),
             "neg_abs_max": float(neg.abs().max()), "n_pos": int(len(pos)), "n_neg": int(len(neg))}
    return coef, crisp


@torch.no_grad()
def head_moments(layer_mod, fit):
    """Per head (Ck, Cq, Kt) [H, dh, dh]: the keys' covariance within their decision, the second moment of the
    non-query tokens' queries, and the target keys' keys centred within their decision."""
    H, dh = layer_mod.heads, layer_mod.dh
    acc = {k: torch.zeros(H, dh, dh, dtype=torch.float64) for k in ("k", "q", "t")}
    cnt = {k: 0 for k in acc}
    for bt in fit:
        u, m = bt["u"], bt["mask"]
        b, n, _ = u.shape
        qkv = layer_mod.qkv(u).view(b, n, 3, H, dh).double()
        q, k = qkv[:, :, 0], qkv[:, :, 1]
        mf = m.double().unsqueeze(-1).unsqueeze(-1)
        kc = k - (k * mf).sum(1, keepdim=True) / mf.sum(1, keepdim=True)
        for name, rows in (("k", kc[m]), ("q", q[m & ~bt["query"]]), ("t", kc[bt["key"]])):
            acc[name] += torch.einsum("rhi,rhj->hij", rows, rows)
            cnt[name] += len(rows)
    return tuple(acc[k] / max(cnt[k], 1) for k in ("k", "q", "t"))


def quiet_direction(Ck, Cq, Kpen, avoid=None, key_pen=20.0):
    """(e, eᵀCk e, eᵀCq e): the unit direction minimising (eᵀCk e + key_pen eᵀKpen e)(eᵀCq e) among the smallest
    eigenvectors of Ck + key_pen Kpen + λ Cq (λ over a grid), orthogonal to the directions in `avoid`."""
    dh = Ck.shape[0]
    P = torch.eye(dh, dtype=Ck.dtype)
    for a in (avoid or []):
        P = P - torch.outer(a, a)
    C = Ck + key_pen * Kpen
    best = None
    for lam in (0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0):
        Mx = P @ (C + lam * Cq) @ P + 1e6 * (torch.eye(dh, dtype=Ck.dtype) - P)
        e = torch.linalg.eigh(Mx)[1][:, 0]
        score = float(e @ C @ e) * float(e @ Cq @ e)
        if best is None or score < best[0]:
            best = (score, e, float(e @ Ck @ e), float(e @ Cq @ e))
    return best[1:]


def qk_parts(qread, kread, e, alpha, beta, head, dh, d):
    """[(rows slice, ΔW [rows, d], Δb [rows])] of one head's query block and key block."""
    eq = e.double()
    q_rows = slice(head * dh, (head + 1) * dh)
    k_rows = slice(d + head * dh, d + (head + 1) * dh)
    return [(q_rows, alpha * torch.outer(eq, qread[:d]), alpha * eq * qread[d]),
            (k_rows, beta * torch.outer(eq, kread[:d]), beta * eq * kread[d])]


@torch.no_grad()
def apply_parts(net, layer, parts):
    lin = net.encoder.layers[layer].qkv
    for rows, dw, db in parts:
        lin.weight[rows] += dw.to(lin.weight.dtype)
        lin.bias[rows] += db.to(lin.bias.dtype)


@torch.no_grad()
def centred_bonus(net, layer, parts, fit):
    """Per head the mean change of the attention logit on the (query, key) cells of `fit`, each query's mean
    change over its real keys subtracted (what the softmax sees)."""
    lm = net.encoder.layers[layer]
    lin = lm.qkv
    w0, b0 = lin.weight.double(), lin.bias.double()
    w, bb = w0.clone(), b0.clone()
    for rows, dw, db in parts:
        w[rows] += dw
        bb[rows] += db
    H, dh = lm.heads, lm.dh
    tot = torch.zeros(H, dtype=torch.float64)
    cnt = 0
    for bt in fit:
        u = bt["u"].double()
        b, n, _ = u.shape

        def qk(W, B):
            qkv = Fn.linear(u, W, B).view(b, n, 3, H, dh).permute(2, 0, 3, 1, 4)
            return qkv[0], qkv[1]
        q0, k0 = qk(w0, b0)
        q1, k1 = qk(w, bb)
        dl = (q1 @ k1.transpose(-1, -2) - q0 @ k0.transpose(-1, -2)) * lm.scale
        km = bt["mask"].double().view(b, 1, 1, n)
        dl = dl - (dl * km).sum(-1, keepdim=True) / km.sum(-1, keepdim=True)
        cell = bt["query"].unsqueeze(2) & bt["key"].unsqueeze(1)
        tot += (dl * cell.unsqueeze(1)).sum((0, 2, 3))
        cnt += int(cell.sum())
    return tot / max(cnt, 1)


def attention_qk(net, layer, fit, bonus, heads=None, avoid=None, key_pen=20.0, rounds=3, log=None):
    """(parts, info): the rank-one query / key additions of layer `layer` (every head, or `heads`) that add about
    `bonus` to the centred attention logit of the fitting batches' (query token, key token) cells; `avoid`
    ({head: [directions]}) keeps this edit's direction orthogonal to earlier ones'. ``info``: the reads' spreads,
    each head's direction, α, β and realised bonus."""
    lm = net.encoder.layers[layer]
    d, dh = net.cfg.d, lm.dh
    heads = list(range(lm.heads)) if heads is None else list(heads)
    U = torch.cat([bt["u"][bt["mask"]] for bt in fit]).double()
    dec = torch.cat([torch.full((int(bt["mask"].sum()),), i) for i, bt in enumerate(fit)])
    train = dec % 4 != 0
    qy = torch.cat([bt["query"][bt["mask"]] for bt in fit])
    ky = torch.cat([bt["key"][bt["mask"]] for bt in fit])
    qread, qcrisp = token_read(U, qy, train)
    kread, kcrisp = token_read(U, ky, train)
    Ck, Cq, Kt = head_moments(lm, fit)
    dirs, alphas = {}, {}
    for h in heads:
        e, xk, yq = quiet_direction(Ck[h], Cq[h], Kt[h], (avoid or {}).get(h), key_pen)
        dirs[h] = e
        prod = bonus * dh ** 0.5
        a = (prod * (yq / xk) ** 0.5) ** 0.5
        alphas[h] = [a, prod / a]

    def build():
        out = []
        for h in heads:
            out += qk_parts(qread, kread, dirs[h], alphas[h][0], alphas[h][1], h, dh, d)
        return out
    for _ in range(rounds):
        got = centred_bonus(net, layer, build(), fit)
        for h in heads:
            f = (bonus / float(got[h])) ** 0.5
            alphas[h] = [alphas[h][0] * f, alphas[h][1] * f]
    parts = build()
    got = centred_bonus(net, layer, parts, fit)
    info = {"query_read": qcrisp, "key_read": kcrisp, "alpha_beta": {h: alphas[h] for h in heads},
            "bonus": {h: float(got[h]) for h in heads}, "directions": {h: dirs[h] for h in heads}}
    if log:
        log("attention layer %d: bonus per head %s (query read positives %.2f, key read positives %.2f)" % (
            layer, " ".join("%d %.3f" % (h, info["bonus"][h]) for h in heads), qcrisp["pos_mean"], kcrisp["pos_mean"]))
    return parts, info


def copy_net(net):
    return copy.deepcopy(net).eval()
