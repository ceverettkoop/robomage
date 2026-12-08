"""reserve (the plan input's seed edit, docs/plan_input_plan.md §6): what the task scripts share — the paths, the
recorded sets of ``reserve_games.py``, the labels of a decision and its menu rows under the plan input, and the
network's forward with the pointer head's inputs.

    import reserve_common as R
    files = R.episode_files("near", split="fit")          # fold 1-4 of the matches; "held" is fold 0
    for items, x, lab_ in R.batches(files, R.keep_plan): ...   # expanded batches and their labels
    net = R.load_net(R.BASE)
    out = R.forward(net, R.to_torch(x))                     # x, g, row, src, ctx, link, logits, value, pre

Labels (``label``): per decision ``plan_step``, ``plan_tok`` (the reserved card's token, -1 none), ``seat``,
``chosen``, ``step`` (the step enum's index), ``own`` (the seat's own turn), ``stack`` (stack tokens),
``opp_stack`` (a stack object the opponent controls), ``sb`` (sideboarding), ``mana`` (a mana-ability-only
menu); per row (``[B, A]``) ``cat`` (action category index; -1 at a plan step's rows), ``card`` (the row's card
id), ``src`` (its ``menu.source`` token, -1 none), ``margin`` (``reserve_margin``, the featurizer's signed_log1p
value), ``reserved`` (the row acts with the reserved card), ``opt_card`` (a plan step's candidate card id, -1 for
the none row), ``mask``.

The base network is ``runs/plan-input/base-widened.pt``; ``lab`` is loaded on ``runs/plan-input`` (its tables) with
no edit file, so the wedit modules can be imported beside this one."""
import glob
import os
import sys
import zlib

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
os.chdir(REPO)
sys.path.insert(0, HERE)
import wedit  # noqa: E402

wedit.use_run("runs/plan-input", out="runs/plan-input/seed", edit="")
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as Fn  # noqa: E402

import lab  # noqa: E402
from lab import E, M  # noqa: E402

PLAN = "runs/plan-input"
OUT = PLAN + "/seed"
TABLES = PLAN + "/tables"
BASE = PLAN + "/base-widened.pt"
CONTROL = PLAN + "/control.pt"
SEEDED = PLAN + "/seeded.pt"
FOLDS = 5

SPEC = lab.tables.spec
POS = SPEC.plan_positions()
T_PLAN, T_OPT = SPEC.plan_types
REL_PLAN, REL_OPT = POS["relations"]
N_REL = int(SPEC.n_rel)
CATS = lab.ENUMS["action_category"]
CAT = {n: i for i, n in enumerate(CATS)}
STEP = lab.STEP
MARGIN_SLOT = lab.numslot("menu", "reserve_margin")
MARGIN_COL = POS["numeric"][-1]
OPT_KIND_COL, OPT_KIND_OFF = lab.catslot("plan_option", "kind")
PLAN_KIND_COL, PLAN_KIND_OFF = lab.catslot("plan", "kind")
CAT_COL, CAT_OFF = lab.catslot("menu", "category")
MANA_CATS = {CAT[c] for c in CATS if c.startswith("MANA_")}


def json_safe(o):
    """`o` with numpy scalars and arrays as Python values (for json.dump)."""
    if isinstance(o, dict):
        return {str(k): json_safe(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [json_safe(v) for v in o]
    if isinstance(o, np.ndarray):
        return json_safe(o.tolist())
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    return o


# ── the recorded sets ────────────────────────────────────────────────────────────────────────

def match_dirs(name, root=OUT):
    """The finished matches of set `name` under `root` (``<root>/games/<name>``; ``exit.txt`` 0)."""
    out = []
    for d in sorted(glob.glob(os.path.join(root, "games", name, "*"))):
        e = os.path.join(d, "exit.txt")
        if os.path.isdir(d) and os.path.exists(e) and open(e).read().strip() == "0":
            out.append(d)
    return out


def fold(match_dir):
    return zlib.crc32(os.path.basename(match_dir).encode()) % FOLDS


def episode_files(name, split="all", drop_capped=False, root=OUT):
    """The episodes of set `name` (under `root`, ``match_dirs``): ``fit`` (matches of folds 1-4), ``held`` (fold 0)
    or ``all``; with `drop_capped` not those of games ended by the per-game decision cap (``end_reason`` cap, as the
    learner drops them: a capped game is mostly a loop of near-identical decisions)."""
    out = []
    for d in match_dirs(name, root):
        f = fold(d)
        if split == "fit" and f == 0 or split == "held" and f != 0:
            continue
        out += sorted(glob.glob(os.path.join(d, "*.rmtraj")))
    if drop_capped:
        out = [f for f in out if E.read_episode(f).attrs.get("end_reason", "") != "cap"]
    return out


# ── labels ───────────────────────────────────────────────────────────────────────────────────

def label(x, eps_steps):
    """The labels of an expanded batch `x` of the steps `eps_steps` ([(Episode, step)]); see the module docstring."""
    b = len(eps_steps)
    tt, tc, tmask = x["tok_type"], x["tok_cat"], x["tok_mask"]
    at, am = x["act_tok"], x["act_mask"]
    bi = np.arange(b)
    ctx, rows = lab.decode(x)
    ps = np.array([ep.plan_step[d] for ep, d in eps_steps], bool)
    ptok = np.array([ep.plan_card[d] for ep, d in eps_steps], np.int64)
    sb = np.array([bool(ep.sideboarding[d]) for ep, d in eps_steps])
    stack = (tt == lab.T_STACK) & tmask
    ccol, coff = lab.catslot("stack", "controller_rel")
    opp_stack = (stack & (tc[:, :, ccol] - coff - 1 == lab.OPPONENT)).any(1)
    rel, rm = x["rel"], x["rel_mask"]
    n = tt.shape[1]
    # menu.source per row (the pointer head's own link)
    link, _ = M.link_tokens(torch.from_numpy(at), torch.from_numpy(am), torch.from_numpy(rel), torch.from_numpy(rm),
                            n, lab_row_rel(), lab_ctx_rel())
    link = link.numpy()
    cat = np.where(ps[:, None], -1, tc[bi[:, None], at, CAT_COL] - CAT_OFF - 1)
    margin = x["tok_num"][bi[:, None], at, MARGIN_SLOT]
    margin = np.where(tt[bi[:, None], at] == lab.T_MENU, margin, 0.0)
    reserved = (link >= 0) & (link == ptok[:, None]) & (ptok[:, None] >= 0) & am
    # a plan step's candidate cards: plan_option.card relations (option token -> card object token)
    opt_card = np.full(at.shape, -1, np.int64)
    for j in np.nonzero(ps)[0]:
        r = rel[j][rm[j]]
        r = r[r[:, 2] == REL_OPT]
        to = {int(s): int(dd) for s, dd, _ in r}
        for a in np.nonzero(am[j])[0]:
            t = int(at[j, a])
            if t in to:
                opt_card[j, a] = int(x["tok_card"][j, to[t], 0])
    rowcard = rows["card"]
    mana_only = (am & np.isin(cat, list(MANA_CATS))).sum(1) == am.sum(1)
    return {"plan_step": ps, "plan_tok": ptok, "seat": np.array([ep.seat[d] for ep, d in eps_steps]),
            "chosen": np.array([ep.chosen[d] for ep, d in eps_steps]), "step": ctx["step"], "own": ctx["active"] == lab.SELF,
            "stack": stack.sum(1), "opp_stack": opp_stack, "sb": sb, "mana": mana_only,
            "cat": cat, "card": rowcard, "src": link, "margin": margin, "reserved": reserved, "opt_card": opt_card,
            "mask": am}


_LINKS = []


def lab_row_rel():
    if not _LINKS:
        _LINKS.extend(M.link_relation_types(SPEC))
    return _LINKS[0]


def lab_ctx_rel():
    lab_row_rel()
    return _LINKS[1]


# ── batches ──────────────────────────────────────────────────────────────────────────────────

def eligible(ep):
    """Every step with a menu of two or more rows (sideboarding included)."""
    return [d for d in range(ep.steps) if ep.menu_size(d) >= 2]


def keep_all(ep, d):
    return True


def keep_plan(ep, d):
    """Plan steps and decisions with a plan in force."""
    return bool(ep.plan_step[d]) or ep.plan_card[d] >= 0


def keep_noplan(ep, d):
    return not ep.plan_step[d] and ep.plan_card[d] < 0


def steps_of(files, keep=keep_all, limit=None, seed=0):
    """[(path, step)] of the files' eligible steps that `keep` keeps; a seeded sample of `limit` of them."""
    out = []
    for f in files:
        ep = E.read_episode(f)
        out += [(f, d) for d in eligible(ep) if keep(ep, d)]
    if limit is not None and len(out) > limit:
        idx = np.sort(np.random.RandomState(seed).choice(len(out), limit, replace=False))
        out = [out[i] for i in idx]
    return out


def batches(steps, size=64):
    """(items [(Episode, step)], expanded x, labels) over `steps` ([(path, step)]), each file read once, in order."""
    cache = {}
    for i in range(0, len(steps), size):
        part = steps[i:i + size]
        items = []
        for f, d in part:
            if f not in cache:
                cache.clear()
                cache[f] = E.read_episode(f)
            items.append((cache[f], d))
        x = E.expand(items)
        yield items, x, label(x, items)


def _expand_chunk(part):
    items = []
    cache = {}
    for f, d in part:
        if f not in cache:
            cache[f] = E.read_episode(f)
        items.append((cache[f], d))
    x = E.expand(items)
    return part, x, label(x, items)


_POOL = []


def batches_par(steps, size=64, workers=8):
    """(steps of the batch, expanded x, labels) over `steps` as ``batches``, expanded by `workers` processes (one
    pool per process, started with ``spawn``: forking a process that holds a GPU context can deadlock), in order."""
    import concurrent.futures as cf
    import multiprocessing as mp
    parts = [steps[i:i + size] for i in range(0, len(steps), size)]
    if workers <= 1:
        for p in parts:
            yield _expand_chunk(p)
        return
    if not _POOL:
        _POOL.append(cf.ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")))
    yield from _POOL[0].map(_expand_chunk, parts, chunksize=1)


def to_torch(x, device="cpu"):
    return {k: torch.from_numpy(np.ascontiguousarray(x[k])).to(device) for k in E.INPUTS}


# ── networks ─────────────────────────────────────────────────────────────────────────────────

def load_net(path, device="cpu"):
    return M.load_checkpoint(path, lab.tables).to(device).eval()


def forward(net, t, grad=False):
    """The module's forward, with the pointer head's inputs: {x, g, row, src, ctx, link, ctx_tok, pre, hid, logits,
    value}. Uses the module's own encoder, summary and pointer pieces (``net.pointer.fc1`` on their concatenation)."""
    with torch.set_grad_enabled(grad):
        extra = net.cards.gather(t["tok_card"], t["tok_ability"], 0.0)
        enc = net.encoder
        x = enc(t["tok_type"], t["tok_num"], t["tok_cat"], t["tok_mask"], t["rel"], t["rel_mask"], extra)
        g = net.summary(x, enc.summary_mask(t["tok_type"], t["tok_mask"]))
        p = net.pointer
        at, am = t["act_tok"], t["act_mask"]
        b, a = at.shape
        d = x.shape[2]
        row = x.gather(1, at.unsqueeze(-1).expand(b, a, d))
        link, ctx_tok = M.link_tokens(at, am, t["rel"], t["rel_mask"], x.shape[1], p.row_rel, p.ctx_rel)
        src = M.linked_states(x, link)
        cx = M.linked_states(x, ctx_tok.unsqueeze(1))[:, 0]
        ge = g.unsqueeze(1).expand(b, a, d)
        ce = cx.unsqueeze(1).expand(b, a, d)
        pre = p.fc1(torch.cat([row, ge, row * ge, src, ce, src * ce], -1))
        hid = Fn.gelu(pre)
        direct = p.direct_term(t["tok_type"], t["tok_num"], t["tok_cat"], t["tok_mask"], at, am, t["rel"],
                               t["rel_mask"])
        logits = (hid * p.fc2.weight[0]).sum(-1) + p.fc2.bias + direct
        logits = torch.where(am, logits, torch.full_like(logits, -1e9))
        return {"x": x, "g": g, "row": row, "src": src, "ctx": cx, "link": link, "ctx_tok": ctx_tok, "pre": pre,
                "hid": hid, "logits": logits, "value": net.value(g)}


def keep_strength(net):
    """The keep rule's strength: the direct block's keep unit's output weight (``model.install_keep``)."""
    return float(net.pointer.direct_fc2.weight[0, M.KEEP_UNIT].detach())


def keep_gate(net, t):
    """[B, A]: per row the keep rule's gate from the direct block's raw inputs: the mana shortfall under the plan in
    force on the seat's own turn, 0 at the reserved card's own rows and without a plan."""
    f = net.pointer.direct_inputs(t["tok_type"], t["tok_num"], t["tok_cat"], t["tok_mask"], t["act_tok"],
                                  t["act_mask"], t["rel"], t["rel_mask"])
    col = {k: M.DIRECT_FEATURES.index(k) for k in ("shortfall", "plan_own_turn", "casts_reserved")}
    return f[:, :, col["shortfall"]] * f[:, :, col["plan_own_turn"]] * (1 - f[:, :, col["casts_reserved"]])


def head_x(out):
    """[B, A, 6d] the pointer head's input."""
    b, a, d = out["row"].shape
    ge = out["g"].unsqueeze(1).expand(b, a, d)
    ce = out["ctx"].unsqueeze(1).expand(b, a, d)
    return torch.cat([out["row"], ge, out["row"] * ge, out["src"], ce, out["src"] * ce], -1)


def log_policy(logits, mask):
    return M.masked_log_softmax(logits, mask)


def kl_rows(lp0, lp1, mask):
    """Per decision KL(p0 ‖ p1) over the real rows."""
    p0 = lp0.exp()
    return torch.where(mask, p0 * (lp0 - lp1), torch.zeros_like(lp0)).sum(-1)


ARGMAX_TIE = 1e-5     # src/actor/nn_agent.cpp: rows within this (absolute, and relative to the largest) tie


def engine_argmax(logits, mask):
    """[B] the row the engine's `nn:…:argmax` plays: the first row within ``ARGMAX_TIE`` of the largest logit."""
    lg = torch.where(mask, logits.double(), torch.full_like(logits.double(), -1e18))
    mx = lg.max(1, keepdim=True).values
    floor = mx - ARGMAX_TIE * (1.0 + mx.abs())
    ok = lg >= floor
    idx = torch.arange(lg.shape[1], device=lg.device).expand_as(lg)
    return torch.where(ok, idx, torch.full_like(idx, lg.shape[1])).min(1).values


def untied_flip(base_logits, mask, pick):
    """[B] the row `pick` is not among the base's argmax ties (its base logit below the engine's tie floor of the
    base's largest): a flip that is not only a different order of rows the base holds equal."""
    lg = torch.where(mask, base_logits.double(), torch.full_like(base_logits.double(), -1e18))
    mx = lg.max(1).values
    floor = mx - ARGMAX_TIE * (1.0 + mx.abs())
    return lg.gather(1, pick.unsqueeze(1))[:, 0] < floor
