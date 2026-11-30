"""hold2, task 2: the turn sharpening and the stack dial as edits of layer 1's query and key weights, and
their measurement against the task's pass lines.

    learn/.venv/bin/python learn/weight_edits/t2_attention.py [--bonus-a 3] [--bonus-b 3] [--held 1000]
        [--general 400] [--variants name:A:B,...] [--save [--save-names attn-turn,attn-stack,attn]]

**The edit.** Layer 1's attention logit of query token i at key token j, head h, is q_i·k_j / √48 with
q = W_q u + b_q, k = W_k u + b_k and u the layer's ``ln1`` output. Per head and per edit a rank-one
addition ΔW_q = α e aᵀ (Δb_q = α e a₀) and ΔW_k = β e cᵀ (Δb_k = β e c₀) changes that logit by
(α s_i (e·k_j) + β t_j (e·q_i) + αβ s_i t_j) / √48, with s = a·u + a₀ a linear read that is 1 at menu-row
tokens and 0 elsewhere and t = c·u + c₀ one that is 1 at the target keys (A: the turn token; B: the
opponent's stack tokens) and 0 elsewhere. `e` (unit, in the head's 48-dim query / key space) is the
direction existing keys (centred within their decision) and non-menu queries use least, so the two
cross terms stay small; α and β balance them and set αβ / √48 to the bonus. A and B use orthogonal
directions in each head, so their changes to the logits add exactly. All four heads are edited.

**The reads** are weighted ridge fits on layer 1's ``ln1`` outputs of every real token of a fitting set
of decisions (files of their own, never measured on).

**The measurement** runs the module's own forward (``net(...)``, the encoder's output by a hook) of the
unedited and edited networks on decisions of held-out files (no match shared with the fitting files),
split for the linear reads into probe-train and probe-test by match. It reports: per head the realised
bonus on the target cells and the change elsewhere; the turn-and-step read-outs at the pass row; policy
KL and value change; cast-vs-pass flips; the stack reads at cast rows."""
import argparse
import json
import os
import sys
import time
import zlib

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lab import *                                     # noqa: F401,F403
import encoder_trace as T
import torch.nn.functional as Fn

torch.set_num_threads(12)
OUT_T2 = os.path.join(OUT, "t2")
PASS = ENUMS["action_category"].index("PASS_PRIORITY")
CAST = ENUMS["action_category"].index("CAST_SPELL")
SC_COL, SC_OFF = catslot("stack", "controller_rel")
SK_COL, SK_OFF = catslot("stack", "kind")
K_SPELL = ENUMS["stack_kind"].index("SPELL")
K_ACT = ENUMS["stack_kind"].index("ACTIVATED")
LAYER = 1
D_MODEL = 192
NC = N_CARDS
FIT_FILES = 150
NEG_SHARE = 0.8                     # the ridge fits' weight on non-target tokens (positives 0.2)
KEY_PEN = 20.0                      # the weight of the target keys' moments in choosing the directions


# ── card classes for the stack labels (as prior/links_scan2.py) ──────────────────────────────────

def stack_label_tables():
    """Per ability row: draws; per card id (+ the none index NC): has a non-mana activated ability (nonland),
    is a permanent card, is a Priest-list spell / activation source."""
    ab = tables.ability
    ab_draw = draw_abilities()
    act = (ab[:, ACOLS.index("ability_kind=ACTIVATED")] > 0) & ~(ab[:, ACOLS.index("category=AddMana")] > 0)
    land = card_type("Land")
    card_act = np.array([act[c * ABILITIES_PER_CARD:(c + 1) * ABILITIES_PER_CARD].any() and not land[c] for c in range(NC)])
    is_perm = np.zeros(NC + 1, bool)
    for tn in ("Artifact", "Creature", "Enchantment", "Planeswalker", "Battle"):
        if "types:" + tn in CCOLS:
            is_perm[:NC] |= card_type(tn)
    rule = EDIT["rules"]["exemptions"]["enters_uncast"]
    pr_spell = np.zeros(NC + 1, bool)
    pr_spell[[CARD_ID[n] for n in rule["spells"] if n in CARD_ID]] = True
    pr_act = np.zeros(NC + 1, bool)
    pr_act[[CARD_ID[n] for n in rule["activations"] if n in CARD_ID]] = True
    pr_trig = np.zeros(NC + 1, bool)
    pr_trig[[CARD_ID[n] for n in rule["triggers"] if n in CARD_ID]] = True
    return {"ab_draw": ab_draw, "card_act": np.append(card_act, False), "is_perm": is_perm,
            "pr_spell": pr_spell, "pr_act": pr_act, "pr_trig": pr_trig}


def stack_labels(x, lt):
    """Per decision of the padded batch `x`: (opponent stack token mask [B, N], has one, draw, activated,
    permanent spell, priest)."""
    tt, tc, mask = x["tok_type"], x["tok_cat"], x["tok_mask"]
    opp = (tt == T_STACK) & mask & (tc[:, :, SC_COL] - SC_OFF - 1 == OPPONENT)
    a0 = x["tok_ability"][:, :, 0]
    c0 = x["tok_card"][:, :, 0]
    draw = opp & (a0 >= 0) & lt["ab_draw"][np.clip(a0, 0, len(lt["ab_draw"]) - 1)]
    kind = tc[:, :, SK_COL] - SK_OFF - 1
    cix = np.where(c0 >= 0, c0, NC)
    priest = opp & ((lt["pr_spell"][cix] & (kind == K_SPELL)) | (lt["pr_act"][cix] & (kind == K_ACT)) |
                    (lt["pr_trig"][cix] & (kind != K_ACT)))
    perm = opp & (kind == K_SPELL) & lt["is_perm"][cix]
    act = perm & lt["card_act"][cix]
    return opp, opp.any(1), draw.any(1), act.any(1), perm.any(1), priest.any(1)


# ── files ───────────────────────────────────────────────────────────────────────────────────────

def file_sets(n_held):
    """(fitting files, held-out files): disjoint, no held-out match among the fitting files' matches."""
    files = recent_files(6000, seed=7)
    fit = files[:FIT_FILES]
    fit_matches = set(E.Episode.match_key(_attrs_only(f)) for f in fit)
    held = [f for f in files[FIT_FILES:] if E.Episode.match_key(_attrs_only(f)) not in fit_matches]
    return fit, held[:n_held]


class _attrs_only:
    def __init__(self, path):
        self.attrs = E.episode_attrs(path)


def is_test_match(key):
    return zlib.crc32(key.encode()) % 3 == 0


def episode_batches(files, sample=1.0, seed=0, size=64):
    """(file index, episode, steps) per batch of non-sideboarding decisions with at least two rows."""
    rng = np.random.RandomState(seed)
    for fi, f in enumerate(files):
        ep = E.read_episode(f)
        if ep.spec_hash != tables.spec.hash:
            continue
        steps = [d for d in range(ep.steps) if not ep.sideboarding[d] and ep.menu_size(d) >= 2]
        if sample < 1.0:
            steps = [d for d in steps if rng.rand() < sample]
        for i in range(0, len(steps), size):
            if steps[i:i + size]:
                yield fi, ep, steps[i:i + size]


def first_batch(files):
    """The first batch of `files` as torch inputs."""
    _, ep, steps = next(episode_batches(files))
    return T.inputs(E.expand([(ep, d) for d in steps]))


# ── the fitting set and the edit ────────────────────────────────────────────────────────────────

def target_masks(t):
    """(menu-row tokens, the turn token, the opponent's stack tokens) [B, N] of a torch batch."""
    m = t["tok_mask"]
    tt = t["tok_type"]
    opp = (tt == T_STACK) & m & (t["tok_cat"][:, :, SC_COL] - SC_OFF - 1 == OPPONENT)
    return (tt == T_MENU) & m, (tt == T_TURN) & m, opp


def collect_fit(net, files):
    """Layer 1's ln1 output per batch of the fitting files (15% of their decisions, and every decision with an
    opponent stack object), with the target masks."""
    batches = []
    rng = np.random.RandomState(0)
    for fi, ep, steps in episode_batches(files, size=96):
        x = E.expand([(ep, d) for d in steps])
        opp_np = (x["tok_type"] == T_STACK) & x["tok_mask"] & (x["tok_cat"][:, :, SC_COL] - SC_OFF - 1 == OPPONENT)
        keep = np.nonzero((rng.rand(len(steps)) < 0.15) | opp_np.any(1))[0]
        if not len(keep):
            continue
        t = T.inputs(x, keep)
        o = T.forward(net, t, keep=("u",), layers=(LAYER,))
        menu, turn, opp = target_masks(t)
        batches.append({"u": o["u"][LAYER], "mask": t["tok_mask"], "menu": menu, "turn": turn, "opp": opp})
    return batches


def fit_read(U, y, train):
    """A weighted ridge read [d + 1] (the last entry the constant) of the indicator `y` from `U`, scaled so
    its mean on the training positives is 1; and its spread on the held quarter."""
    X = torch.cat([U, torch.ones(len(U), 1, dtype=U.dtype)], 1)
    p = y[train].double().mean()
    w = torch.where(y, (1 - NEG_SHARE) / p, NEG_SHARE / (1 - p))[train].sqrt()
    Xw = X[train] * w.unsqueeze(1)
    coef = torch.linalg.solve(Xw.T @ Xw + 1e-4 * len(Xw) * torch.eye(X.shape[1], dtype=X.dtype), Xw.T @ (y[train].double() * w))
    coef = coef / (X[train][y[train]] @ coef).mean()
    s = X[~train] @ coef
    pos, neg = s[y[~train]], s[~y[~train]]
    crisp = {"pos_mean": float(pos.mean()), "pos_sd": float(pos.std()), "pos_min": float(pos.min()),
             "neg_mean": float(neg.mean()), "neg_sd": float(neg.std()), "neg_abs_q99": float(neg.abs().quantile(0.99)),
             "neg_abs_q999": float(neg.abs().quantile(0.999)), "neg_abs_max": float(neg.abs().max()),
             "n_pos": int(len(pos)), "n_neg": int(len(neg))}
    return coef, crisp


def head_moments(layer, batches):
    """Per head (Ck, Cq, Kt, Ko) [H, dh, dh]: the keys' covariance within their decision, the non-menu
    queries' second moment, and the second moments of the turn token's and the opponent's stack tokens' keys
    centred within their decision, over the fitting batches."""
    H, dh = layer.heads, layer.dh
    acc = {k: torch.zeros(H, dh, dh, dtype=torch.float64) for k in ("k", "q", "turn", "opp")}
    cnt = {k: 0 for k in acc}
    with torch.no_grad():
        for bt in batches:
            u, m = bt["u"], bt["mask"]
            b, n, _ = u.shape
            qkv = layer.qkv(u).view(b, n, 3, H, dh).double()
            q, k = qkv[:, :, 0], qkv[:, :, 1]                               # [b, n, H, dh]
            mf = m.double().unsqueeze(-1).unsqueeze(-1)
            kc = k - (k * mf).sum(1, keepdim=True) / mf.sum(1, keepdim=True)
            for name, rows in (("k", kc[m]), ("q", q[m & ~bt["menu"]]), ("turn", kc[bt["turn"]]), ("opp", kc[bt["opp"]])):
                acc[name] += torch.einsum("rhi,rhj->hij", rows, rows)
                cnt[name] += len(rows)
    return tuple(acc[k] / max(cnt[k], 1) for k in ("k", "q", "turn", "opp"))


def quiet_direction(Ck, Cq, Kpen, avoid=None):
    """The unit direction e minimising (eᵀCk e + KEY_PEN eᵀKpen e)(eᵀCq e) among the smallest eigenvectors of
    Ck + KEY_PEN Kpen + λ Cq (λ over a grid), orthogonal to the directions in `avoid`; (e, eᵀCk e, eᵀCq e,
    eᵀKpen e). `Kpen` holds the target keys' centred second moments: a query-side term there would shift the
    other edit's target cells."""
    dh = Ck.shape[0]
    P = torch.eye(dh, dtype=Ck.dtype)
    for a in (avoid or []):
        P = P - torch.outer(a, a)
    C = Ck + KEY_PEN * Kpen
    best = None
    for lam in (0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0):
        M = P @ (C + lam * Cq) @ P + 1e6 * (torch.eye(dh, dtype=Ck.dtype) - P)
        e = torch.linalg.eigh(M)[1][:, 0]
        score = float(e @ C @ e) * float(e @ Cq @ e)
        if best is None or score < best[0]:
            best = (score, e, float(e @ Ck @ e), float(e @ Cq @ e), float(e @ Kpen @ e))
    return best[1:]


def edit_parts(qread, kread, e, alpha, beta, head, dh=48, d=D_MODEL):
    """{(rows slice), ΔW [rows, d], Δb [rows]} for the q block and the k block of one head."""
    eq = e.double()
    q_rows = slice(head * dh, (head + 1) * dh)
    k_rows = slice(d + head * dh, d + (head + 1) * dh)
    return [(q_rows, alpha * torch.outer(eq, qread[:d]), alpha * eq * qread[d]),
            (k_rows, beta * torch.outer(eq, kread[:d]), beta * eq * kread[d])]


def apply_parts(net, parts):
    """Adds the parts to layer 1's qkv weight and bias of `net` (in place)."""
    lin = net.encoder.layers[LAYER].qkv
    with torch.no_grad():
        for rows, dw, db in parts:
            lin.weight[rows] += dw.to(lin.weight.dtype)
            lin.bias[rows] += db.to(lin.bias.dtype)


def qk_of(weight, bias, u, H=4, dh=48):
    """(q, k) [b, H, n, dh] of a layer's qkv weight and bias at ln1 output `u`."""
    b, n, _ = u.shape
    qkv = Fn.linear(u, weight, bias).view(b, n, 3, H, dh).permute(2, 0, 3, 1, 4)
    return qkv[0], qkv[1]


def delta_logits(base_w, base_b, w, b_, u, scale):
    """[b, H, n, n] change of the attention logits (before the key mask and relation biases) at `u`."""
    q0, k0 = qk_of(base_w, base_b, u)
    q1, k1 = qk_of(w, b_, u)
    return (torch.matmul(q1, k1.transpose(-1, -2)) - torch.matmul(q0, k0.transpose(-1, -2))) * scale


def centred(dl, keymask):
    """`dl` minus each query's mean change over its real keys (what the softmax sees)."""
    km = keymask.float().view(keymask.shape[0], 1, 1, -1)
    return dl - (dl * km).sum(-1, keepdim=True) / km.sum(-1, keepdim=True)


@torch.no_grad()
def target_bonus(net0, parts, batches, which):
    """Per head the mean centred logit change on the (menu query, target key) cells of the fitting batches."""
    lin = net0.encoder.layers[LAYER].qkv
    w, b_ = lin.weight.detach().clone().double(), lin.bias.detach().clone().double()
    for rows, dw, db in parts:
        w[rows] += dw
        b_[rows] += db
    tot = torch.zeros(4, dtype=torch.float64)
    cnt = 0
    for bt in batches:
        u = bt["u"].double()
        dl = centred(delta_logits(lin.weight.double(), lin.bias.double(), w, b_, u, net0.encoder.layers[LAYER].scale), bt["mask"])
        cell = bt["menu"].unsqueeze(2) & bt[which].unsqueeze(1)          # [b, n, n]
        tot += (dl * cell.unsqueeze(1)).sum((0, 2, 3))
        cnt += int(cell.sum())
    return tot / max(cnt, 1)


def build_edits(net, batches, log):
    """The reads, the per-head directions and scale factors on the fitting batches: a dict holding them."""
    U = torch.cat([bt["u"][bt["mask"]] for bt in batches]).double()
    dec = torch.cat([torch.full((int(bt["mask"].sum()),), i) for i, bt in enumerate(batches)])
    train = dec % 4 != 0
    reads, crisp = {}, {}
    for name in ("menu", "turn", "opp"):
        y = torch.cat([bt[name][bt["mask"]] for bt in batches])
        reads[name], crisp[name] = fit_read(U, y, train)
        log("read %-5s |a| %.3f  positives mean %.3f sd %.3f min %.3f | others mean %.4f sd %.4f |.| q99 %.3f q99.9 %.3f max %.3f  (held quarter %d+ / %d-)"
            % (name, float(reads[name][:-1].norm()), crisp[name]["pos_mean"], crisp[name]["pos_sd"], crisp[name]["pos_min"],
               crisp[name]["neg_mean"], crisp[name]["neg_sd"], crisp[name]["neg_abs_q99"], crisp[name]["neg_abs_q999"],
               crisp[name]["neg_abs_max"], crisp[name]["n_pos"], crisp[name]["n_neg"]))
    layer = net.encoder.layers[LAYER]
    Ck, Cq, Kt, Ko = head_moments(layer, batches)
    dirs = {}
    for h in range(layer.heads):
        eA, xa, ya, pa = quiet_direction(Ck[h], Cq[h], Kt[h] + Ko[h])
        eB, xb, yb, pb = quiet_direction(Ck[h], Cq[h], Kt[h] + Ko[h], avoid=[eA])
        dirs[h] = {"turn": (eA, xa, ya), "opp": (eB, xb, yb)}
        ev = torch.linalg.eigvalsh(Ck[h])
        log("head %d: keys' within-decision variance eigenvalues %.4f .. %.2f; e_A: sd(e·k) %.4f rms(e·q) %.4f rms(e·k at targets) %.4f;"
            " e_B: %.4f %.4f %.4f; e_A·e_B %.1e" % (h, float(ev[0]), float(ev[-1]), xa ** .5, ya ** .5, pa ** .5, xb ** .5, yb ** .5, pb ** .5, float(eA @ eB)))
    return {"reads": reads, "crisp": crisp, "dirs": dirs}


def parts_for(net, fit, batches, which, bonus, log):
    """The q / k parts of one edit (`which`: "turn" or "opp") at `bonus` logits, all heads, its α and β
    calibrated on the fitting batches so the mean centred bonus per head is `bonus`."""
    if bonus == 0:
        return [], {}
    layer = net.encoder.layers[LAYER]
    sqrt_dh = layer.dh ** 0.5
    alphas = {}
    for h in range(layer.heads):
        e, xk, yq = fit["dirs"][h][which]
        prod = bonus * sqrt_dh
        alpha = (prod * (yq / xk) ** 0.5) ** 0.5
        alphas[h] = [alpha, prod / alpha]
    for _ in range(3):
        parts = []
        for h in range(layer.heads):
            parts += edit_parts(fit["reads"]["menu"], fit["reads"][which], fit["dirs"][h][which][0], alphas[h][0], alphas[h][1], h)
        got = target_bonus(net, parts, batches, which)
        for h in range(layer.heads):
            f = (bonus / float(got[h].detach())) ** 0.5
            alphas[h] = [alphas[h][0] * f, alphas[h][1] * f]
    parts = []
    for h in range(layer.heads):
        parts += edit_parts(fit["reads"]["menu"], fit["reads"][which], fit["dirs"][h][which][0], alphas[h][0], alphas[h][1], h)
    got = target_bonus(net, parts, batches, which)
    log("edit %s at %.1f: per head alpha/beta %s; mean centred bonus on the fitting set %s"
        % (which, bonus, " ".join("%.2f/%.2f" % tuple(alphas[h]) for h in range(layer.heads)), " ".join("%.3f" % float(g) for g in got)))
    return parts, alphas


def edited(net0, parts):
    import copy
    net = copy.deepcopy(net0)
    apply_parts(net, parts)
    return net.eval()


def norm_report(net0, parts):
    """Per head and block: |ΔW| / |W| (Frobenius, weight and bias together) and the number of changed values."""
    lin = net0.encoder.layers[LAYER].qkv
    out = {}
    for rows, dw, db in parts:
        w = lin.weight[rows].detach().double()
        b_ = lin.bias[rows].detach().double()
        blk = "q" if rows.start < D_MODEL else "k"
        h = (rows.start % D_MODEL) // 48
        key = "%s%d" % (blk, h)
        prev = out.get(key, (torch.zeros_like(dw), torch.zeros_like(db)))
        out[key] = (prev[0] + dw, prev[1] + db)
    rep = {}
    for key, (dw, db) in out.items():
        blk, h = key[0], int(key[1])
        rows = slice((0 if blk == "q" else D_MODEL) + h * 48, (0 if blk == "q" else D_MODEL) + (h + 1) * 48)
        w = torch.cat([lin.weight[rows].detach().double(), lin.bias[rows].detach().double().unsqueeze(1)], 1)
        d = torch.cat([dw, db.unsqueeze(1)], 1)
        rep[key] = {"rel_norm": float(d.norm() / w.norm()), "abs_norm": float(d.norm()), "changed": int((d != 0).sum()),
                    "rank": int(torch.linalg.matrix_rank(d.float()))}
    return rep


# ── measurement ─────────────────────────────────────────────────────────────────────────────────

def kl_rows(lg0, lg1, m):
    a = torch.log_softmax(lg0.masked_fill(~m, -1e9).double(), -1)
    c = torch.log_softmax(lg1.masked_fill(~m, -1e9).double(), -1)
    return ((a.exp() * (a - c)) * m).sum(-1)


@torch.no_grad()
def measure(nets, held, lt, log, general_files, cell_batches=20):
    """One pass over the held-out files with every network: per-decision context, KL, value change; pass
    rows' final states; cast rows' gaps and (with an opponent stack object) row and source states; on the
    first `cell_batches` batches the realised logit changes and layer-1 attention shares. The first
    `general_files` files give every decision (the general sample); the rest only priority decisions."""
    names = list(nets)
    base = nets[names[0]]
    lin0 = base.encoder.layers[LAYER].qkv
    scale = base.encoder.layers[LAYER].scale
    D = {k: [] for k in ("general", "test", "step", "active", "stack", "priority", "has", "draw", "act", "perm", "priest", "fi")}
    KL = {v: [] for v in names}
    DV = {v: [] for v in names}
    AMX = {v: [] for v in names}
    PS = {v: [] for v in names}                        # pass-row final states (priority decisions)
    PD = []                                            # their decision indices
    CR = {"dec": [], "card": []}
    GAP = {v: [] for v in names}
    CS = {v: [] for v in names}                        # cast rows' [row, src] states where has
    CSD = []                                           # their indices into the cast rows
    CELLS = {v: {"target_turn": [], "target_opp": [], "menu_other": [], "other_target": [], "other_other": [],
                 "menu_other_c": [], "other_other_c": []} for v in names[1:]}
    ATT = {v: torch.zeros(2, 4) for v in names}        # menu rows' layer-1 attention on the turn token / opponent stack
    ATTn = torch.zeros(2)
    checks = []
    nd = 0
    t0 = time.time()
    gen = torch.Generator().manual_seed(5)
    cur_fi = -1
    for bi_, (fi, ep, steps) in enumerate(episode_batches(held, size=64)):
        if fi != cur_fi:
            cur_fi = fi
            test = is_test_match(ep.match_key())
        x = E.expand([(ep, d) for d in steps])
        ctx, rows = decode(x)
        general = fi < general_files
        if not general:
            pas = (rows["category"] == PASS) & rows["mask"]
            keep = np.nonzero(pas.any(1) & (ctx["step"] >= 0) & (ctx["active"] >= 1))[0]
            if not len(keep):
                continue
            x = E.expand([(ep, steps[j]) for j in keep])
            ctx, rows = decode(x)
        t = T.inputs(x)
        b, n = t["tok_type"].shape
        bidx = torch.arange(b)
        opp_np, has, draw, act, perm, priest = stack_labels(x, lt)
        pas = (rows["category"] == PASS) & rows["mask"]
        prio = pas.any(1) & (ctx["step"] >= 0) & (ctx["active"] >= 1)
        prow_i = torch.from_numpy(pas.argmax(1))
        prow = t["act_tok"][bidx, prow_i]
        cast = (rows["category"] == CAST) & rows["mask"] & (rows["card"] >= 0) & prio[:, None]
        link, _ = M.link_tokens(t["act_tok"], t["act_mask"], t["rel"], t["rel_mask"], n, base.pointer.row_rel, base.pointer.ctx_rel)
        sel = []
        for j in range(b):
            seen = set()
            for r in np.nonzero(cast[j])[0]:
                c = int(rows["card"][j, r])
                if c in seen or int(link[j, r]) < 0:
                    continue
                seen.add(c)
                sel.append((j, int(r)))
        outs = {v: T.module_forward(nets[v], t) for v in names}
        xs0, lg0, val0 = outs[names[0]]
        m = t["act_mask"]
        for v in names:
            xs, lg, val = outs[v]
            KL[v].append(kl_rows(lg0, lg, m).float())
            DV[v].append((val - val0).float())
            AMX[v].append(lg.masked_fill(~m, -1e9).argmax(-1) != lg0.masked_fill(~m, -1e9).argmax(-1))
            PS[v].append(xs[bidx, prow][torch.from_numpy(prio)])
            if sel:
                jj = torch.tensor([s[0] for s in sel])
                rr = torch.tensor([s[1] for s in sel])
                GAP[v].append(lg[jj, rr] - lg[jj, prow_i[jj]])
                hs = torch.from_numpy(has)[jj]
                if hs.any():
                    src = M.linked_states(xs, link)
                    CS[v].append(torch.cat([xs[jj, t["act_tok"][jj, rr]], src[jj, rr]], 1)[hs])
        if sel:
            jj = np.array([s[0] for s in sel])
            CR["dec"] += (jj + nd).tolist()
            CR["card"] += [int(rows["card"][j, r]) for j, r in sel]
            CSD += (np.nonzero(has[jj])[0] + len(CR["dec"]) - len(sel)).tolist()
        PD += (np.nonzero(prio)[0] + nd).tolist()
        for k, val in (("step", ctx["step"]), ("active", ctx["active"]), ("stack", ctx["stack"]), ("priority", prio),
                       ("has", has), ("draw", draw), ("act", act), ("perm", perm), ("priest", priest)):
            D[k] += val.tolist()
        D["test"] += [test] * b
        D["general"] += [general] * b
        D["fi"] += [fi] * b
        if bi_ < cell_batches:
            o = T.forward(base, t, keep=("u", "att"), layers=(LAYER,))
            u = o["u"][LAYER]
            menu, turn, opp = target_masks(t)
            km = t["tok_mask"]
            real = km.unsqueeze(2) & km.unsqueeze(1)
            for name, tgt, wi in (("turn", turn, 0), ("opp", opp, 1)):
                c = menu & tgt.any(1, keepdim=True)
                ATTn[wi] += float(c.sum())
            for v in names:
                net = nets[v]
                ov = o if v == names[0] else T.forward(net, t, keep=("att",), layers=(LAYER,))
                att = ov["att"][LAYER]                                      # [b, H, n, n]
                for name, tgt, wi in (("turn", turn, 0), ("opp", opp, 1)):
                    w_on = (att * tgt.view(b, 1, 1, n).float()).sum(-1)       # [b, H, n]
                    ATT[v][wi] += (w_on * (menu & tgt.any(1, keepdim=True)).unsqueeze(1).float()).sum((0, 2))
                if v == names[0]:
                    continue
                if bi_ < 3:
                    checks.append((v, T.check(net, t)))
                lin = net.encoder.layers[LAYER].qkv
                dl = delta_logits(lin0.weight, lin0.bias, lin.weight, lin.bias, u, scale)
                dlc = centred(dl, km)
                tgt_any = turn | opp
                cells = {"target_turn": menu.unsqueeze(2) & turn.unsqueeze(1),
                         "target_opp": menu.unsqueeze(2) & opp.unsqueeze(1),
                         "menu_other": menu.unsqueeze(2) & (km & ~tgt_any).unsqueeze(1),
                         "other_target": (km & ~menu).unsqueeze(2) & tgt_any.unsqueeze(1),
                         "other_other": (km & ~menu).unsqueeze(2) & (km & ~tgt_any).unsqueeze(1)}
                for cname, cm in cells.items():
                    cm4 = cm.unsqueeze(1).expand(b, 4, n, n)
                    hidx = torch.arange(4).view(1, 4, 1, 1).expand(b, 4, n, n)
                    keep_ = cm4 & real.unsqueeze(1)
                    if cname in ("menu_other", "other_other"):
                        keep_ = keep_ & (torch.rand(keep_.shape, generator=gen) < (0.05 if cname == "menu_other" else 0.004))
                    src_ = dlc if cname.startswith("target") else dl
                    CELLS[v][cname].append(torch.stack([src_[keep_], hidx[keep_].float()], 1))
                    if cname in ("menu_other", "other_other"):
                        CELLS[v][cname + "_c"].append(torch.stack([dlc[keep_], hidx[keep_].float()], 1))
        nd += b
        if bi_ % 100 == 0:
            log("  batch %d files %d decisions %d cast rows %d (%.0fs)" % (bi_, fi + 1, nd, len(CR["dec"]), time.time() - t0))
    res = {"D": {k: torch.tensor(v) for k, v in D.items()}, "KL": {v: torch.cat(a) for v, a in KL.items()},
           "DV": {v: torch.cat(a) for v, a in DV.items()}, "AMX": {v: torch.cat(a) for v, a in AMX.items()},
           "PS": {v: torch.cat(a) for v, a in PS.items()}, "PD": torch.tensor(PD),
           "CR": {k: torch.tensor(v) for k, v in CR.items()}, "GAP": {v: torch.cat(a) for v, a in GAP.items()},
           "CS": {v: torch.cat(a) for v, a in CS.items()}, "CSD": torch.tensor(CSD),
           "CELLS": {v: {c: torch.cat(a) if a else torch.zeros(0, 2) for c, a in d.items()} for v, d in CELLS.items()},
           "ATT": ATT, "ATTn": ATTn, "checks": checks}
    return res


# ── linear reads ─────────────────────────────────────────────────────────────────────────────────

def _fit_binary(X, y, tr, iters, lr, wd):
    torch.manual_seed(0)
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
    yf = y[tr].float()
    pw = (1 - yf.mean()) / yf.mean().clamp(min=1e-6)
    lin = torch.nn.Linear(X.shape[1], 1)
    opt = torch.optim.Adam(lin.parameters(), lr=lr, weight_decay=wd)
    Xt = (X[tr] - mu) / sd
    with torch.enable_grad():
        for _ in range(iters):
            opt.zero_grad()
            Fn.binary_cross_entropy_with_logits(lin(Xt)[:, 0], yf, pos_weight=pw).backward()
            opt.step()
    with torch.no_grad():
        return lambda Z: lin((Z - mu) / sd)[:, 0]


def phase_read(X, y, tr, te):
    """A linear read of `y` from `X` fitted on `tr`: at the threshold giving 90% recall on `tr`, test precision
    and recall; the test precision at 90% test recall; test AUC; counts."""
    f = _fit_binary(X, y, tr, 500, 0.01, 1e-4)
    s_tr, s_te = f(X[tr]), f(X[te])
    thr = torch.quantile(s_tr[y[tr]], 0.10)
    yt = y[te]
    fire = s_te >= thr
    tp = int((fire & yt).sum())
    thr_t = torch.quantile(s_te[yt], 0.10)
    fire_t = s_te >= thr_t
    rk = torch.empty_like(s_te)
    rk[s_te.argsort()] = torch.arange(1, len(s_te) + 1, dtype=s_te.dtype)
    npos, nneg = int(yt.sum()), int((~yt).sum())
    auc = (float(rk[yt].sum()) - npos * (npos + 1) / 2) / max(1, npos * nneg)
    return {"precision": tp / max(1, int(fire.sum())), "recall": tp / max(1, npos),
            "precision_at_test_recall90": float(yt[fire_t].float().mean()), "auc": auc,
            "test_pos": npos, "test_neg": nneg, "train_pos": int(y[tr].sum())}


def multi_read(X, y, tr, te):
    torch.manual_seed(0)
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
    lin = torch.nn.Linear(X.shape[1], int(y.max()) + 1)
    opt = torch.optim.Adam(lin.parameters(), lr=0.02, weight_decay=1e-4)
    with torch.enable_grad():
        for _ in range(400):
            opt.zero_grad()
            Fn.cross_entropy(lin((X[tr] - mu) / sd), y[tr]).backward()
            opt.step()
    with torch.no_grad():
        return float((lin((X[te] - mu) / sd).argmax(1) == y[te]).float().mean())


def stack_read(X, y, tr, te):
    """As prior/links_report2.py: fitted with balanced weight, threshold 0; (% caught, % wrongly flagged, n+, n-)."""
    f = _fit_binary(X, y, tr, 300, 0.02, 1e-3)
    s = f(X[te])
    yt = y[te]
    npos, nneg = int(yt.sum()), int((~yt).sum())
    pred = s > 0
    return (100.0 * int((pred & yt).sum()) / max(1, npos), 100.0 * int((pred & ~yt).sum()) / max(1, nneg), npos, nneg)


def report(res, names, log):
    D = res["D"]
    out = {}
    nd = len(D["test"])
    pd_ = res["PD"]
    step, act, stk, test = D["step"][pd_], D["active"][pd_], D["stack"][pd_], D["test"][pd_]
    end = (act == OPPONENT) & (step == STEP["END_STEP"]) & (stk == 0)
    atk = (act == OPPONENT) & (step == STEP["DECLARE_ATTACKERS"])
    both = act * 13 + step
    has = D["has"]
    gen = D["general"]
    log("\nheld-out decisions %d (probe-test matches %d decisions); priority decisions %d (test %d); opponent's end step, empty stack: %d (test %d); opponent's declare attackers: %d (test %d)"
        % (nd, int(D["test"].sum()), len(pd_), int(test.sum()), int(end.sum()), int((end & test).sum()), int(atk.sum()), int((atk & test).sum())))
    cr_dec = res["CR"]["dec"]
    hr = has[cr_dec]
    csd = res["CSD"]
    cs_dec = cr_dec[csd]
    for v in names:
        X = res["PS"][v]
        r = {"end": phase_read(X, end, ~test, test), "atk": phase_read(X, atk, ~test, test),
             "turn_step": multi_read(X, both, ~test, test)}
        kl, dv = res["KL"][v][gen], res["DV"][v][gen]
        r["kl"] = float(kl.mean())
        r["kl_has"] = float(kl[has[gen]].mean())
        r["kl_priority"] = float(kl[D["priority"][gen]].mean())
        r["kl_q99"] = float(kl.quantile(0.99))
        r["kl_max"] = float(kl.max())
        r["dv"] = float(dv.abs().mean())
        r["dv_q99"] = float(dv.abs().quantile(0.99))
        r["argmax_changed"] = float(res["AMX"][v][gen].float().mean())
        r["kl_has_all"] = float(res["KL"][v][has].mean())
        g0, g1 = res["GAP"][names[0]], res["GAP"][v]
        flip = (g0 > 0) != (g1 > 0)
        r["flip_all"] = float(flip.float().mean())
        r["flip_has"] = float(flip[hr].float().mean())
        r["gap_change_has"] = float((g1 - g0)[hr].abs().mean())
        Xc = res["CS"][v]
        te_c = D["test"][cs_dec]
        for lab in ("draw", "act", "priest"):
            r["read_" + lab] = stack_read(Xc, D[lab][cs_dec], ~te_c, te_c)
        pscope = D["perm"][cs_dec]
        r["read_act_perm"] = stack_read(Xc[pscope], D["act"][cs_dec][pscope], ~te_c[pscope], te_c[pscope])
        out[v] = r
    log("\nKL / value / argmax over the general sample (every decision of the first held-out files): %d decisions, %d with an opponent stack object;"
        " cast rows (priority decisions of every held-out file) %d, %d in windows with an opponent stack object"
        % (int(gen.sum()), int((has & gen).sum()), len(cr_dec), int(hr.sum())))
    hdr = "%-12s %9s %9s %9s %8s %8s %8s %8s %8s %8s %8s %8s %8s" % ("network", "KL", "KL has", "KL q99", "|dV|", "argmax", "flips", "flips h", "|dgap| h",
                                                                   "endP", "endR", "endP@.9", "endAUC")
    log(hdr)
    for v in names:
        r = out[v]
        log("%-12s %9.4f %9.4f %9.4f %8.4f %7.2f%% %7.2f%% %7.2f%% %8.3f %8.3f %8.3f %8.3f %8.3f"
            % (v, r["kl"], r["kl_has"], r["kl_q99"], r["dv"], 100 * r["argmax_changed"], 100 * r["flip_all"], 100 * r["flip_has"],
               r["gap_change_has"], r["end"]["precision"], r["end"]["recall"], r["end"]["precision_at_test_recall90"], r["end"]["auc"]))
    log("\n%-12s %10s %8s %8s %8s %8s   %-22s %-22s %-22s %-22s" % ("network", "turn+step", "atkP", "atkR", "atkP@.9", "atkAUC",
                                                                  "draw caught/flagged", "act caught/flagged", "act (perm scope)", "priest caught/flagged"))
    for v in names:
        r = out[v]
        log("%-12s %10.3f %8.3f %8.3f %8.3f %8.3f   %-22s %-22s %-22s %-22s"
            % (v, r["turn_step"], r["atk"]["precision"], r["atk"]["recall"], r["atk"]["precision_at_test_recall90"], r["atk"]["auc"],
               *["%3.0f%% / %3.0f%% (%d+/%d-)" % r["read_" + k] for k in ("draw", "act", "act_perm", "priest")]))
    log("\nphase read counts: end step test %d+ / %d- (train %d+); attackers test %d+ / %d-"
        % (out[names[0]]["end"]["test_pos"], out[names[0]]["end"]["test_neg"], out[names[0]]["end"]["train_pos"],
           out[names[0]]["atk"]["test_pos"], out[names[0]]["atk"]["test_neg"]))
    # realised bonus and leakage
    log("\nlayer-1 attention logits, realised change (first batches of the held-out files; target cells centred per query):")
    cellrep = {}
    for v in names[1:]:
        C = res["CELLS"][v]
        cellrep[v] = {}
        for h in range(4):
            def sel(c):
                a = C[c]
                return a[a[:, 1] == h, 0]
            tt_, to_ = sel("target_turn"), sel("target_opp")
            mo, ot, oo = sel("menu_other"), sel("other_target"), sel("other_other")
            moc, ooc = sel("menu_other_c"), sel("other_other_c")
            q = lambda a, p: float(a.abs().quantile(p)) if len(a) else float("nan")
            rec = {"turn_mean": float(tt_.mean()), "turn_sd": float(tt_.std()), "opp_mean": float(to_.mean()) if len(to_) else float("nan"),
                   "opp_sd": float(to_.std()) if len(to_) > 1 else float("nan"),
                   "menu_other_q99": q(mo, .99), "menu_other_centred_q99": q(moc, .99), "menu_other_centred_sd": float(moc.std()),
                   "other_target_q99": q(ot, .99), "other_target_mean": float(ot.mean()),
                   "other_other_q99": q(oo, .99), "other_other_centred_q99": q(ooc, .99)}
            cellrep[v][h] = rec
            log("  %-11s head %d: menu→turn %+.3f (sd %.3f)  menu→opp-stack %+.3f (sd %.3f) | |Δ| q99: menu→other %.3f (centred %.3f, sd %.3f), other→target %.3f (mean %+.3f), other→other %.3f (centred %.3f)"
                % (v, h, rec["turn_mean"], rec["turn_sd"], rec["opp_mean"], rec["opp_sd"], rec["menu_other_q99"], rec["menu_other_centred_q99"],
                   rec["menu_other_centred_sd"], rec["other_target_q99"], rec["other_target_mean"], rec["other_other_q99"], rec["other_other_centred_q99"]))
    log("\nmenu rows' layer-1 attention on the turn token / on the opponent's stack tokens (where there is one), per head:")
    for v in names:
        a = res["ATT"][v] / res["ATTn"].unsqueeze(1)
        log("  %-11s turn [%s]   opp stack [%s]" % (v, " ".join("%5.1f%%" % (100 * float(z)) for z in a[0]), " ".join("%5.1f%%" % (100 * float(z)) for z in a[1])))
    log("\nhand-traced forward vs the module's (max |diff| of final states, logits, value) on edited networks: %s" % res["checks"])
    return out, cellrep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bonus-a", type=float, default=3.0)
    ap.add_argument("--bonus-b", type=float, default=3.0)
    ap.add_argument("--held", type=int, default=1000)
    ap.add_argument("--general", type=int, default=400)
    ap.add_argument("--variants", default="")
    ap.add_argument("--save", action="store_true")
    ap.add_argument("--save-names", default="attn-turn,attn-stack,attn")
    ap.add_argument("--tag", default="run")
    args = ap.parse_args()
    os.makedirs(OUT_T2, exist_ok=True)
    logf = open(os.path.join(OUT_T2, "t2_%s.log" % args.tag), "w")

    def log(s):
        print(s, flush=True)
        logf.write(s + "\n")
        logf.flush()

    t0 = time.time()
    net0, sd = load_model()
    fit_files, held = file_sets(args.held)
    log("fitting files %d, held-out files %d" % (len(fit_files), len(held)))
    batches = collect_fit(net0, fit_files)
    log("fitting set: %d decisions, %d tokens (%.0fs)" % (sum(int(b["mask"].shape[0]) for b in batches), sum(int(b["mask"].sum()) for b in batches), time.time() - t0))
    chk = T.check(net0, first_batch(held))
    log("hand-traced forward vs the module's on the unedited network (max |diff| final states, logits, value): %s" % (chk,))
    fit = build_edits(net0, batches, log)
    specs = [("attn-turn", args.bonus_a, 0.0), ("attn-stack", 0.0, args.bonus_b), ("attn", args.bonus_a, args.bonus_b)]
    if args.variants:
        specs = [(s.split(":")[0], float(s.split(":")[1]), float(s.split(":")[2])) for s in args.variants.split(",")]
    cache = {}
    nets = {"unedited": net0}
    notes = {}
    for name, ba, bb in specs:
        if ("turn", ba) not in cache:
            cache[("turn", ba)] = parts_for(net0, fit, batches, "turn", ba, log)
        if ("opp", bb) not in cache:
            cache[("opp", bb)] = parts_for(net0, fit, batches, "opp", bb, log)
        parts = cache[("turn", ba)][0] + cache[("opp", bb)][0]
        nets[name] = edited(net0, parts)
        nr = norm_report(net0, parts)
        log("%s: %d values changed in layer %d qkv; |ΔW|/|W| per block %s" % (name, sum(r["changed"] for r in nr.values()), LAYER,
                                                                          " ".join("%s %.3f (rank %d)" % (k, r["rel_norm"], r["rank"]) for k, r in sorted(nr.items()))))
        notes[name] = {"task": "hold2 task 2: layer-1 attention edit (learn/weight_edits/t2_attention.py)",
                       "tensors": ["encoder.layers.1.qkv.weight", "encoder.layers.1.qkv.bias"],
                       "turn_bonus": ba, "stack_bonus": bb, "heads": [0, 1, 2, 3],
                       "alpha_beta_turn": {str(h): v for h, v in cache[("turn", ba)][1].items()},
                       "alpha_beta_stack": {str(h): v for h, v in cache[("opp", bb)][1].items()},
                       "norms": nr}
    torch.save({"reads": fit["reads"], "crisp": fit["crisp"],
                "dirs": {h: {k: v[0] for k, v in d.items()} for h, d in fit["dirs"].items()},
                "alphas": {"%s_%g" % k: v[1] for k, v in cache.items()}}, os.path.join(OUT_T2, "directions_%s.pt" % args.tag))
    lt = stack_label_tables()
    res = measure(nets, held, lt, log, args.general)
    names = list(nets)
    out, cellrep = report(res, names, log)
    json.dump({"pass_lines": out, "cells": cellrep, "crisp": fit["crisp"], "notes": notes, "args": vars(args)},
              open(os.path.join(OUT_T2, "report_%s.json" % args.tag), "w"), indent=1, default=str)
    if args.save:
        for name in [v for v in names if v in args.save_names.split(",")]:
            note = dict(notes[name])
            note["measured"] = {k: out[name][k] for k in ("kl", "kl_has", "dv", "flip_all", "flip_has")}
            note["measured"]["held_files"] = len(held)
            note["measured"]["end_precision"] = out[name]["end"]["precision"]
            note["measured"]["end_recall"] = out[name]["end"]["recall"]
            paths = save_edit(nets[name], sd, name, note)
            back, _ = load_model(os.path.join(OUT, name + ".pt"))
            t = first_batch(held)
            _, lg1, v1 = T.module_forward(nets[name], t)
            _, lg2, v2 = T.module_forward(back, t)
            ts = torch.jit.load(paths["ts"])
            with torch.no_grad():
                lg3, v3 = ts(*[t[k] for k in E.INPUTS])
            m = t["act_mask"]
            log("saved %s: %s; reloaded checkpoint max |Δlogit| %.2e |Δvalue| %.2e; TorchScript export max |Δlogit| %.2e |Δvalue| %.2e"
                % (name, paths, float((lg1 - lg2)[m].abs().max()), float((v1 - v2).abs().max()), float((lg1 - lg3)[m].abs().max()), float((v1 - v3).abs().max())))
    log("DONE %.0fs" % (time.time() - t0))


if __name__ == "__main__":
    main()
