"""reserve, part 1: the **opened** network (the control, docs/plan_input_plan.md §6). The widened network's plan
inputs are zero and the plan types' keys closed; opening sets them so the pointer head can read a plan, while the
network's play stays (nearly) the base's and gradient reaches every plan input.

    learn/.venv/bin/python learn/weight_edits/reserve_open.py prepare     # the step lists of the recorded sets
    learn/.venv/bin/python learn/weight_edits/reserve_open.py fit         # the opened inputs, fitted on the GPU
    learn/.venv/bin/python learn/weight_edits/reserve_open.py build       # control.pt / .ts.pt and the measurements

**What is opened** (``reserve.json`` ``open``; every other weight is the base's, so with no plan in force the
control is the base bit for bit):

- ``encoder.plan_key_bias``: every (type, layer, head) from closed (−30000) to ``key_bias`` (a weight of about
  e^key_bias on a plan token against an ordinary one): attended to by almost nothing, but no longer exactly
  nothing, so gradient reaches the plan tokens' keys and embeddings everywhere;
- the **marker**: in the last layer the reserved card's object token attends to the plan token (the relation
  bias of ``plan.card``'s reverse direction, layer 3, the ``marker_heads``), and the plan token's embedding (its
  type row and its ``own_turn`` column) is set so what it passes is a direction ``w`` of the card's final state,
  + on the seat's own turn and − on the opponent's: the pointer head reads it as ``w·src`` on the rows that act
  with the reserved card;
- the **margin**: the menu's ``reserve_margin`` column of the numeric projection, a direction that reaches a
  menu row's final state as ``r·row`` (about proportional to the margin);
- the **options**: the plan-option type's row and its ``kind`` rows (none, RESERVE) so a plan step's rows carry
  ``q·row`` (+ a candidate, − none), and the relation bias of ``plan_option.card`` (option → card, layer 3,
  ``option_heads``) so each candidate's row also carries its card.

The directions are fitted (Adam on the GPU) against the base's own outputs on plan-in-force decisions of the
recorded set ``near`` (fit folds): the policy's KL from the base's and the value change, KL from uniform at plan
steps, and hinges that put the reads ``w``, ``r``, ``q`` (unit vectors fitted with them) past their thresholds
where their signal is and inside a band elsewhere — including at the base's own states of decisions with no plan
(fixed: the base and the control compute them identically). Results: ``OUT/open/``."""
import argparse
import copy
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import reserve_common as R  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as Fn  # noqa: E402

CFG = json.load(open(os.path.join(R.HERE, "reserve.json")))
OPEN = CFG["open"]
DIR = os.path.join(R.OUT, "open")
DEV = "cuda" if torch.cuda.is_available() else "cpu"
KIND_NONE = R.OPT_KIND_OFF            # a plan_option token's kind slot: offset + 0 none, + 1 RESERVE
KIND_RESERVE = R.OPT_KIND_OFF + 1
OWN_COL = R.POS["numeric"][1]         # plan.own_turn (plan's numeric block: age, own_turn)
AGE_COL = R.POS["numeric"][0]
T_PLAN, T_OPT = R.T_PLAN, R.T_OPT
REV = R.N_REL                          # a relation's reverse row is its type + n_rel


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ── step lists ───────────────────────────────────────────────────────────────────────────────

def prepare(a):
    os.makedirs(DIR, exist_ok=True)
    out = {}
    for split in ("fit", "held"):
        files = R.episode_files(a.set, split)
        rng = np.random.RandomState(1 if split == "fit" else 2)
        eng, ps, noplan = [], [], []
        for f in files:
            ep = R.E.read_episode(f)
            for d in R.eligible(ep):
                (ps if ep.plan_step[d] else eng if ep.plan_card[d] >= 0 else noplan).append((f, d))
        cap = OPEN["data"][split]
        pick = lambda xs, n: [xs[i] for i in sorted(rng.choice(len(xs), min(n, len(xs)), replace=False))]  # noqa
        out[split] = {"plan": pick(eng, cap["plan"]), "steps": pick(ps, cap["steps"]),
                      "noplan": pick(noplan, cap["noplan"])}
        # every plan-in-force decision of the opponent's turn with the reserved card's cast row (release, respond)
        opp = []
        for items, x, L in R.batches_par(eng, 256):
            hit = (~L["own"])[:, None] & L["reserved"] & (L["cat"] == R.CAT["CAST_SPELL"])
            opp += [items[i] for i in np.nonzero(hit.any(1))[0]]
        out[split]["opp"] = pick(opp, cap.get("opp", len(opp)))
        log("%s: %d files, %d plan-in-force decisions, %d plan steps, %d without a plan; kept %s" % (
            split, len(files), len(eng), len(ps), len(noplan), {k: len(v) for k, v in out[split].items()}))
    json.dump(out, open(os.path.join(DIR, "steps.json"), "w"))


def load_steps():
    s = json.load(open(os.path.join(DIR, "steps.json")))
    return {sp: {k: [tuple(x) for x in v] for k, v in d.items()} for sp, d in s.items()}


# ── the opened positions ─────────────────────────────────────────────────────────────────────

def opened_masks(net):
    """{parameter name: bool mask} of the positions the opening may set (every other stays the base's)."""
    sd = dict(net.named_parameters())
    m = {k: torch.zeros_like(v, dtype=torch.bool) for k, v in sd.items()}
    m["encoder.plan_key_bias"][:] = True
    m["encoder.embed.type_emb.weight"][[T_PLAN, T_OPT]] = True
    m["encoder.embed.cat_emb.weight"][[KIND_NONE, KIND_RESERVE]] = True
    m["encoder.embed.num_proj.weight"][:, [OWN_COL, R.MARGIN_COL]] = True
    for h in OPEN["marker_heads"]:
        m["encoder.layers.3.rel_bias.weight"][R.REL_PLAN + REV, h] = True
    for h in OPEN["option_heads"]:
        m["encoder.layers.3.rel_bias.weight"][R.REL_OPT, h] = True
    return m


def init_open(net, seed=0):
    """The opened positions' starting values (in place): key biases at ``key_bias``, the marker and option
    relation biases at their start values, the embeddings random directions of their start norms."""
    g = torch.Generator().manual_seed(seed)
    o = OPEN
    with torch.no_grad():
        enc = net.encoder
        enc.plan_key_bias.fill_(o["key_bias"])
        te = enc.embed.type_emb.weight
        e = torch.randn(te.shape[1], generator=g)
        te[T_PLAN] = o["plan_norm"] * e / e.norm()
        enc.embed.num_proj.weight[:, OWN_COL] = -2.0 * te[T_PLAN]
        enc.embed.num_proj.weight[:, AGE_COL] = 0.0
        c = torch.randn(te.shape[1], generator=g)
        enc.embed.num_proj.weight[:, R.MARGIN_COL] = o["margin_norm"] * c / c.norm()
        e = torch.randn(te.shape[1], generator=g)
        te[T_OPT] = o["option_norm"] * e / e.norm()
        k = torch.randn(te.shape[1], generator=g)
        k = o["kind_norm"] * k / k.norm()
        enc.embed.cat_emb.weight[KIND_RESERVE] = k
        enc.embed.cat_emb.weight[KIND_NONE] = -k
        for h in o["marker_heads"]:
            enc.layers[3].rel_bias.weight[R.REL_PLAN + REV, h] = o["marker_rel"] - o["key_bias"]
        for h in o["option_heads"]:
            enc.layers[3].rel_bias.weight[R.REL_OPT, h] = o["option_rel"]


def copy_opened(dst, src):
    """The opened positions of `src` written into `dst` (in place)."""
    masks = opened_masks(dst)
    sp = dict(src.named_parameters())
    with torch.no_grad():
        for k, p in dst.named_parameters():
            m = masks[k]
            if m.any():
                p[m] = sp[k].detach().to(p.device)[m.to(p.device)]


# ── data on the device ───────────────────────────────────────────────────────────────────────

class Set:
    """Expanded batches of a step list kept in memory, with the base's outputs and the labels."""

    def __init__(self, steps, base, size, what, store=DEV):
        self.items = []
        t0 = time.time()
        for items, x, L in R.batches_par(steps, size):
            t = R.to_torch(x, DEV)
            o = R.forward(base, t)
            keep = {"lp": R.log_policy(o["logits"], t["act_mask"]), "value": o["value"]}
            top = R.engine_argmax(o["logits"], t["act_mask"])
            keep["top"] = top
            keep["gap"] = top_gap(o["logits"], t["act_mask"], top)
            if what == "noplan":
                lk = (o["link"] >= 0) & t["act_mask"]
                keep = {"src": o["src"][lk], "row": o["row"][t["act_mask"]]}
                t = None
            Lt = {k: torch.from_numpy(np.asarray(v)).to(DEV) for k, v in L.items()
                  if isinstance(v, np.ndarray)}
            if store != DEV:
                mv = lambda d: None if d is None else {k: v.to(store) for k, v in d.items()}  # noqa: E731
                t, Lt, keep = mv(t), mv(Lt), mv(keep)
            self.items.append((t, Lt, keep))
        log("  %s: %d batches %.0fs" % (what, len(self.items), time.time() - t0))

    def pick(self, rng):
        """A batch (on the device) at random."""
        t, L, k = self.items[rng.randint(len(self.items))]
        if t is not None and next(iter(t.values())).device.type != torch.device(DEV).type:
            mv = lambda d: {kk: v.to(DEV, non_blocking=True) for kk, v in d.items()}  # noqa: E731
            return mv(t), mv(L), mv(k)
        return t, L, k


def top_gap(logits, mask, top):
    """[B] the logit of row `top` less the largest other row's (+inf with one row)."""
    lt = logits.gather(1, top.unsqueeze(1))[:, 0]
    other = torch.where(mask, logits, torch.full_like(logits, -1e9)).scatter(1, top.unsqueeze(1), -1e9)
    return lt - other.max(1).values


def noplan_states(nset):
    src = torch.cat([k["src"] for _, _, k in nset.items])
    row = torch.cat([k["row"] for _, _, k in nset.items])
    return src, row


# ── the objective ────────────────────────────────────────────────────────────────────────────

def unit(v):
    return v / v.norm()


def hinge_terms(o, t, L, reads, th):
    """The readability hinges on one batch of plan-in-force decisions (squared, summed; and counts)."""
    w, r = unit(reads["w"]), unit(reads["r"])
    m = t["act_mask"]
    mu = (o["src"] * w).sum(-1)                       # [B, A]
    own = L["own"].unsqueeze(1)
    res = L["reserved"] & m
    lk = (o["link"] >= 0) & m & ~L["reserved"]
    terms = {}
    terms["w_own"] = Fn.relu(th["T"] - mu[res & own]) ** 2
    terms["w_opp"] = Fn.relu(th["T"] + mu[res & ~own]) ** 2
    terms["w_zero"] = Fn.relu(mu[lk].abs() - th["tau"]) ** 2
    mm = (o["row"] * r).sum(-1)
    s = L["margin"]
    neg = m & (s < -0.5)
    zero = m & (s == 0)
    pos = m & (s > 0.5)
    terms["r_neg"] = Fn.relu(th["Tm"] + mm[neg]) ** 2
    terms["r_zero"] = Fn.relu(mm[zero].abs() - th["tau_m"]) ** 2
    terms["r_pos"] = Fn.relu(-mm[pos] - th["tau_m"]) ** 2
    q = unit(reads["q"])
    terms["q_menu"] = Fn.relu(((o["row"] * q).sum(-1))[m].abs() - th["tau"]) ** 2
    return terms


def option_terms(o, t, L, reads, th):
    q = unit(reads["q"])
    m = t["act_mask"]
    mu = (o["row"] * q).sum(-1)
    cand = m & (L["opt_card"] >= 0)
    none = m & (L["opt_card"] < 0)
    r = unit(reads["r"])
    return {"q_cand": Fn.relu(th["Tq"] - mu[cand]) ** 2, "q_none": Fn.relu(th["Tq"] + mu[none]) ** 2,
            "r_opt": Fn.relu(((o["row"] * r).sum(-1))[m].abs() - th["tau_m"]) ** 2}


def noplan_terms(src0, row0, reads, th):
    w, r, q = unit(reads["w"]), unit(reads["r"]), unit(reads["q"])
    return {"w_noplan": Fn.relu((src0 @ w).abs() - th["tau"]) ** 2,
            "r_noplan": Fn.relu((row0 @ r).abs() - th["tau_m"]) ** 2,
            "q_noplan": Fn.relu((row0 @ q).abs() - th["tau"]) ** 2}


def kl_uniform(logits, mask):
    lp = R.log_policy(logits, mask)
    n = mask.sum(-1).float()
    return torch.where(mask, -lp - torch.log(n).unsqueeze(-1), torch.zeros_like(lp)).sum(-1) / n


def mean_or_zero(x):
    return x.mean() if x.numel() else torch.zeros((), device=DEV)


def fit(a):
    if OPEN.get("objective") == "probes":
        return fit_probes(a)
    st = load_steps()["fit"]
    base = R.load_net(R.BASE, DEV)
    log("loading the fit sets on %s" % DEV)
    P = Set(st["plan"], base, 32, "plan")
    S = Set(st["steps"], base, 32, "steps")
    N = Set(st["noplan"], base, 64, "noplan")
    src0, row0 = noplan_states(N)
    del N
    net = copy.deepcopy(base)
    init_open(net, OPEN["seed"])
    for p in net.parameters():
        p.requires_grad_(False)
    masks = opened_masks(net)
    params = [p for k, p in net.named_parameters() if masks[k].any()]
    names = [k for k, p in net.named_parameters() if masks[k].any()]
    fixed = {k for k in names if k == "encoder.plan_key_bias"} if not OPEN.get("fit_key_bias") else set()
    for k, p in net.named_parameters():
        if masks[k].any() and k not in fixed:
            p.requires_grad_(True)
    g = torch.Generator().manual_seed(OPEN["seed"])
    reads = {k: torch.nn.Parameter(torch.randn(192, generator=g).to(DEV)) for k in ("w", "r", "q")}
    opt = torch.optim.Adam([p for k, p in net.named_parameters() if p.requires_grad] + list(reads.values()),
                           lr=OPEN["lr"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, OPEN["iters"])
    th, lam = OPEN["thresholds"], OPEN["weights"]
    rng = np.random.RandomState(0)
    t0 = time.time()
    hist = []
    for it in range(OPEN["iters"]):
        tp, Lp, kp = P.items[rng.randint(len(P.items))]
        ts, Ls, _ = S.items[rng.randint(len(S.items))]
        o = R.forward(net, tp, grad=True)
        lp = R.log_policy(o["logits"], tp["act_mask"])
        kl = R.kl_rows(kp["lp"], lp, tp["act_mask"]).mean()
        dv = ((o["value"] - kp["value"]) ** 2).mean()
        os_ = R.forward(net, ts, grad=True)
        ku = kl_uniform(os_["logits"], ts["act_mask"]).mean()
        terms = hinge_terms(o, tp, Lp, reads, th)
        # the base's argmax kept: its lead over the next row at least min(the base's lead, flip_margin)
        gc = top_gap(o["logits"], tp["act_mask"], kp["top"])
        terms["flip"] = Fn.relu(torch.clamp(kp["gap"], max=th["flip_margin"]) - gc) ** 2
        terms.update(option_terms(os_, ts, Ls, reads, th))
        sel = torch.from_numpy(rng.choice(len(src0), min(4096, len(src0)), replace=False)).to(DEV)
        selr = torch.from_numpy(rng.choice(len(row0), min(4096, len(row0)), replace=False)).to(DEV)
        terms.update(noplan_terms(src0[sel], row0[selr], reads, th))
        hl = sum(lam.get(k, 1.0) * mean_or_zero(v) for k, v in terms.items())
        loss = lam["kl"] * kl + lam["value"] * dv + lam["uniform"] * ku + hl
        opt.zero_grad()
        loss.backward()
        for k, p in net.named_parameters():
            if p.grad is not None:
                p.grad[~masks[k]] = 0
        opt.step()
        sched.step()
        if it % 100 == 0 or it == OPEN["iters"] - 1:
            row = {"it": it, "kl": float(kl), "dv": float(dv), "ku": float(ku),
                   **{k: float(mean_or_zero(v)) for k, v in terms.items()}}
            hist.append(row)
            log(" ".join("%s %.4g" % kv for kv in row.items()) + "  %.0fs" % (time.time() - t0))
    out = {"reads": {k: unit(v).detach().cpu() for k, v in reads.items()}, "history": hist}
    ctl = R.load_net(R.BASE)
    copy_opened(ctl, net)
    out["state"] = {k: v for k, v in ctl.state_dict().items()}
    torch.save(out, os.path.join(DIR, "fitted.pt"))
    log("saved %s" % os.path.join(DIR, "fitted.pt"))


# ── the probe objective ──────────────────────────────────────────────────────────────────────

RULES = ("hold", "keep", "release", "respond", "choose", "class")
END = R.STEP["END_STEP"]
CAST = R.CAT["CAST_SPELL"]


def class_ids():
    from wedit import select as S
    return torch.tensor(sorted(S.card_id(n) for n in json.load(open(os.path.join(R.HERE, "hold2.json")))["class"]))


def rule_rows(L, m, cls_ids):
    """{rule: bool [B, A]} the rows each rule's unit is to fire on (labels of one batch on the device)."""
    own = L["own"].unsqueeze(1)
    ps = L["plan_step"].unsqueeze(1)
    inforce = ((L["plan_tok"] >= 0) & ~L["plan_step"] & ~L["sb"]).unsqueeze(1) & m
    res, cast = L["reserved"] & m, L["cat"] == CAST
    end = ((L["step"] == END) & (L["stack"] == 0)).unsqueeze(1)
    cand = ps & m & (L["opt_card"] >= 0)
    return {"hold": inforce & own & res & cast, "keep": inforce & own & ~res & (L["margin"] < 0),
            "release": inforce & ~own & res & cast & end,
            "respond": inforce & ~own & res & cast & L["opp_stack"].unsqueeze(1),
            "choose": cand, "class": cand & torch.isin(L["opt_card"], cls_ids)}


def probe_terms(o, L, m, probes, pc):
    """The probes' hinges on one batch (squared): pre-activation in [on, on_max] on the rule's rows, at most
    −off_plan on every other row."""
    hx = R.head_x(o)
    rows = rule_rows(L, m, pc["cls_ids"])
    out = {}
    for k, (a, b) in probes.items():
        pre = hx @ a + b
        pos = rows[k]
        out[k + "+"] = torch.cat([Fn.relu(pc["on"] - pre[pos]) ** 2, Fn.relu(pre[pos] - pc["on_max"]) ** 2])
        out[k + "-"] = Fn.relu(pre[m & ~pos] + pc["off_plan"]) ** 2
    return out


def free_terms(x0, probes, pc, n, rng):
    """The probes' hinges on rows without a plan (the base's head inputs, fixed): at most −off_free."""
    sel = torch.from_numpy(rng.choice(len(x0), min(n, len(x0)), replace=False)).to(x0.device)
    xs = x0[sel].float()
    return {k + "0": Fn.relu(xs @ a + b + pc["off_free"]) ** 2 for k, (a, b) in probes.items()}


def noplan_head_x(steps, base, size=64):
    xs = []
    with torch.no_grad():
        for items, x, L in R.batches_par(steps, size):
            t = R.to_torch(x, DEV)
            o = R.forward(base, t)
            xs.append(R.head_x(o)[t["act_mask"]].half())
    return torch.cat(xs)


def fit_probes(a):
    """The opened positions and one linear unit per rule fitted together: the policy kept near the base's
    (KL, value, the base's argmax), uniform at plan steps, and each rule's unit separating its rows from every
    other row (``probe`` in ``reserve.json``), those without a plan by the wider ``off_free``."""
    st = load_steps()["fit"]
    base = R.load_net(R.BASE, DEV)
    log("loading the fit sets on %s" % DEV)
    P = Set(st["plan"], base, 32, "plan", store="cpu")
    Q = Set(st["opp"], base, 32, "plan", store="cpu")
    S = Set(st["steps"], base, 32, "steps", store="cpu")
    x0 = noplan_head_x(st["noplan"], base)
    log("  rows without a plan: %d" % len(x0))
    net = copy.deepcopy(base)
    init_open(net, OPEN["seed"])
    for p in net.parameters():
        p.requires_grad_(False)
    masks = opened_masks(net)
    fixed = {"encoder.plan_key_bias"} if not OPEN.get("fit_key_bias") else set()
    for k, p in net.named_parameters():
        if masks[k].any() and k not in fixed:
            p.requires_grad_(True)
    pc = dict(OPEN["probe"])
    pc["cls_ids"] = class_ids().to(DEV)
    d = R.head_x({"row": torch.zeros(1, 1, 192), "g": torch.zeros(1, 192), "src": torch.zeros(1, 1, 192),
                  "ctx": torch.zeros(1, 192)}).shape[-1]
    probes = {k: (torch.zeros(d, device=DEV, requires_grad=True), torch.zeros((), device=DEV, requires_grad=True))
              for k in RULES}
    pp = [t for ab in probes.values() for t in ab]
    opt = torch.optim.Adam([{"params": [p for p in net.parameters() if p.requires_grad], "lr": OPEN["lr"]},
                            {"params": pp, "lr": pc["lr"]}])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, OPEN["iters"])
    th, lam = OPEN["thresholds"], OPEN["weights"]
    rng = np.random.RandomState(0)
    t0 = time.time()
    hist = []
    for it in range(OPEN["iters"]):
        terms = {}
        kls, dvs, flips, dlogs = [], [], [], []
        for SS in (P, Q):
            tp, Lp, kp = SS.pick(rng)
            m = tp["act_mask"]
            o = R.forward(net, tp, grad=True)
            lp = R.log_policy(o["logits"], m)
            kls.append(R.kl_rows(kp["lp"], lp, m))
            dvs.append((o["value"] - kp["value"]) ** 2)
            gc = top_gap(o["logits"], m, kp["top"])
            # (at the base's ties too: a lead of at least ``tie_margin``, so a tie the plan inputs break is broken
            # towards the base's choice)
            want = torch.clamp(kp["gap"], max=th["flip_margin"]).clamp(min=th.get("tie_margin", 0.0))
            flips.append(Fn.relu(want - gc) ** 2)
            # every row's logit change, centred within its decision (the base's own logits: lp + logsumexp)
            dl = (lp - kp["lp"]).masked_fill(~m, 0.0)
            dl = dl - (dl.sum(1, keepdim=True) / m.sum(1, keepdim=True))
            dlogs.append((dl ** 2)[m])
            for k, v in probe_terms(o, Lp, m, probes, pc).items():
                terms[k] = torch.cat([terms[k], v]) if k in terms else v
        ts, Ls, _ = S.pick(rng)
        os_ = R.forward(net, ts, grad=True)
        ku = kl_uniform(os_["logits"], ts["act_mask"]).mean()
        for k, v in probe_terms(os_, Ls, ts["act_mask"], probes, pc).items():
            terms[k] = torch.cat([terms[k], v])
        terms.update(free_terms(x0, probes, pc, pc["free_rows"], rng))
        kl, dv, fl = torch.cat(kls).mean(), torch.cat(dvs).mean(), torch.cat(flips).mean()
        hl = sum(pc["weight"] * pc.get("rule_weight", {}).get(k.rstrip("+-0"), 1.0) *
                 (pc["free_weight"] if k.endswith("0") else 1.0) * mean_or_zero(v) for k, v in terms.items())
        dlog = torch.cat(dlogs).mean()
        l2 = pc["l2"] * sum((ab[0] * ab[0]).sum() for ab in probes.values())
        loss = lam["kl"] * kl + lam["value"] * dv + lam["uniform"] * ku + lam["flip"] * fl + lam.get("dlog", 0.0) * dlog + \
            hl + l2
        opt.zero_grad()
        loss.backward()
        for k, p in net.named_parameters():
            if p.grad is not None:
                p.grad[~masks[k]] = 0
        opt.step()
        sched.step()
        if it % 100 == 0 or it == OPEN["iters"] - 1:
            row = {"it": it, "kl": float(kl), "dv": float(dv), "ku": float(ku), "flip": float(fl), "dlog": float(dlog),
                   **{k: float(mean_or_zero(v)) for k, v in terms.items()}}
            hist.append(row)
            log(" ".join("%s %.3g" % kv for kv in row.items()) + "  %.0fs" % (time.time() - t0))
    out = {"probes": {k: (ab[0].detach().cpu(), ab[1].detach().cpu()) for k, ab in probes.items()}, "history": hist,
           "reads": {}}
    ctl = R.load_net(R.BASE)
    copy_opened(ctl, net)
    out["state"] = {k: v for k, v in ctl.state_dict().items()}
    torch.save(out, os.path.join(DIR, "fitted.pt"))
    log("saved %s" % os.path.join(DIR, "fitted.pt"))


# ── measurement ──────────────────────────────────────────────────────────────────────────────

def control_from(fitted, parts=None):
    """The control network from a fit (``fitted.pt``); `parts` keeps only some of the opened inputs (the rest
    as in the base, the key biases always opened): any of "marker", "margin", "options"."""
    net = R.load_net(R.BASE, DEV)
    sd = net.state_dict()
    src = fitted["state"]
    keep = {"encoder.plan_key_bias"}
    with torch.no_grad():
        sd["encoder.plan_key_bias"].copy_(src["encoder.plan_key_bias"])
        want = set(parts) if parts is not None else {"marker", "margin", "options"}
        if "marker" in want:
            for r in (T_PLAN,):
                sd["encoder.embed.type_emb.weight"][r] = src["encoder.embed.type_emb.weight"][r]
            sd["encoder.embed.num_proj.weight"][:, OWN_COL] = src["encoder.embed.num_proj.weight"][:, OWN_COL]
            sd["encoder.layers.3.rel_bias.weight"][R.REL_PLAN + REV] = src["encoder.layers.3.rel_bias.weight"][R.REL_PLAN + REV]
        if "margin" in want:
            # scaled after the fit (``margin_scale``): no installed unit reads the margin (keep is not written), so
            # its column is kept small, readable and trainable, for the argmax flips it costs
            sd["encoder.embed.num_proj.weight"][:, R.MARGIN_COL] = OPEN.get("margin_scale", 1.0) * \
                src["encoder.embed.num_proj.weight"][:, R.MARGIN_COL]
        if "options" in want:
            sd["encoder.embed.type_emb.weight"][T_OPT] = src["encoder.embed.type_emb.weight"][T_OPT]
            for r in (KIND_NONE, KIND_RESERVE):
                sd["encoder.embed.cat_emb.weight"][r] = src["encoder.embed.cat_emb.weight"][r]
            sd["encoder.layers.3.rel_bias.weight"][R.REL_OPT] = src["encoder.layers.3.rel_bias.weight"][R.REL_OPT]
    del keep
    return net


def quantiles(x):
    x = np.asarray(x, np.float64)
    if not len(x):
        return None
    q = np.quantile(x, [0, 0.001, 0.01, 0.5, 0.99, 0.999, 1])
    return {"n": int(len(x)), "min": q[0], "q001": q[1], "q01": q[2], "median": q[3], "q99": q[4], "q999": q[5],
            "max": q[6]}


@torch.no_grad()
def measure_net(base, ctl, steps, probes=None, x0=None, size=64):
    """Distance of `ctl` from `base` on plan-in-force decisions and plan steps; with `probes`, each rule unit's
    pre-activations on its rows, the other rows and (`x0`, head inputs) rows without a plan."""
    acc = {k: [] for k in ("kl", "flip", "flip_untied", "dv", "ku", "gap")}
    pre = {k: {"pos": [], "neg": []} for k in (probes or {})}
    cls_ids = class_ids().to(DEV)
    for what in ("plan", "opp", "steps"):
        for items, x, L in R.batches_par(steps[what], size):
            t = R.to_torch(x, DEV)
            m = t["act_mask"]
            oc = R.forward(ctl, t)
            Lt = {k: torch.from_numpy(np.asarray(v)).to(DEV) for k, v in L.items() if isinstance(v, np.ndarray)}
            if what == "plan":
                ob = R.forward(base, t)
                lb, lc = R.log_policy(ob["logits"], m), R.log_policy(oc["logits"], m)
                acc["kl"].append(R.kl_rows(lb, lc, m).cpu().numpy())
                ac = R.engine_argmax(oc["logits"], m)
                acc["flip"].append((R.engine_argmax(ob["logits"], m) != ac).cpu().numpy())
                acc["flip_untied"].append(R.untied_flip(ob["logits"], m, ac).cpu().numpy())
                acc["dv"].append((oc["value"] - ob["value"]).abs().cpu().numpy())
            elif what == "steps":
                acc["ku"].append(kl_uniform(oc["logits"], m).cpu().numpy())
                lg = torch.where(m, oc["logits"], torch.full_like(oc["logits"], float("nan")))
                acc["gap"].append((torch.nan_to_num(lg, nan=-1e9).max(1).values -
                                   torch.nan_to_num(lg, nan=1e9).min(1).values).cpu().numpy())
            if probes:
                hx = R.head_x(oc)
                rows = rule_rows(Lt, m, cls_ids)
                for k, (a, b) in probes.items():
                    p = hx @ a.to(DEV) + b.to(DEV)
                    if what != "opp":
                        pre[k]["neg"].append(p[m & ~rows[k]].cpu().numpy())
                    pre[k]["pos"].append(p[rows[k]].cpu().numpy())
    a = {k: np.concatenate(v) if v else np.zeros(0) for k, v in acc.items()}
    out = {"decisions": int(len(a["kl"])), "kl_mean": float(a["kl"].mean()), "kl_q99": float(np.quantile(a["kl"], 0.99)),
           "kl_max": float(a["kl"].max()), "flips": float(a["flip"].mean()),
           "flips_untied": float(a["flip_untied"].mean()), "dv_mean": float(a["dv"].mean()),
           "dv_max": float(a["dv"].max()), "plan_steps": int(len(a["ku"])), "ku_mean": float(a["ku"].mean()),
           "gap_mean": float(a["gap"].mean()), "gap_max": float(a["gap"].max())}
    if probes:
        out["probes"] = {}
        for k, (pa, pb) in probes.items():
            pos, neg = np.concatenate(pre[k]["pos"]), np.concatenate(pre[k]["neg"])
            free = (x0.float() @ pa.to(x0.device) + pb.to(x0.device)).cpu().numpy() if x0 is not None else np.zeros(0)
            out["probes"][k] = {"pos": quantiles(pos), "pos_below_0": float((pos < 0).mean()) if len(pos) else None,
                                "neg": quantiles(neg), "neg_above_m4": float((neg > -4).mean()),
                                "free": quantiles(free), "free_above_m6": int((free > -6).sum())}
    return out


def measure(a):
    st = load_steps()[a.split]
    fitted = torch.load(os.path.join(DIR, "fitted.pt"), map_location="cpu", weights_only=False)
    base = R.load_net(R.BASE, DEV)
    probes = fitted.get("probes")
    x0 = noplan_head_x(st["noplan"], base) if probes else None
    res = {}
    for name, parts in (("opened", None), ("key bias only", []), ("key bias + marker", ["marker"]),
                        ("key bias + margin", ["margin"]), ("key bias + options", ["options"])):
        if a.quick and parts is not None:
            continue
        ctl = control_from(fitted, parts)
        res[name] = measure_net(base, ctl, st, probes if parts is None else None, x0)
        r = res[name]
        log("%-20s KL %.2e (q99 %.2e, max %.2e) flips %.4f (untied %.4f) |dv| %.4f (max %.3f); plan steps KL(u) %.4f gap %.3f (max %.3f)" % (
            name, r["kl_mean"], r["kl_q99"], r["kl_max"], r["flips"], r["flips_untied"], r["dv_mean"], r["dv_max"], r["ku_mean"],
            r["gap_mean"], r["gap_max"]))
    for k, v in (res["opened"].get("probes") or {}).items():
        log("   %-8s pos %s below0 %.4f | neg q99 %.2f max %.2f above-4 %.4f | free q999 %.2f max %.2f above-6 %d" % (
            k, [round(v["pos"][q], 2) for q in ("min", "q01", "median", "max")] if v["pos"] else None,
            v["pos_below_0"] or 0, v["neg"]["q99"], v["neg"]["max"], v["neg_above_m4"], v["free"]["q999"],
            v["free"]["max"], v["free_above_m6"]))
    json.dump(R.json_safe(res), open(os.path.join(DIR, "measure-%s.json" % a.split), "w"), indent=1)


def save_network(net, path, note):
    """`net` as a model checkpoint at `path` (``model.save_checkpoint``; loadable by ``run.start_from``) and its
    TorchScript export beside it (``<path without .pt>.ts.pt``)."""
    from rmlearn import export as X
    base = torch.load(R.BASE, map_location="cpu", weights_only=False)
    extra = dict(base.get("extra") or {})
    extra.update({"base": R.BASE, "edit": note})
    net = net.cpu().eval()
    R.M.save_checkpoint(net, path, R.json_safe(extra))
    back = R.load_net(path)
    for (k, v), (k2, v2) in zip(net.state_dict().items(), back.state_dict().items()):
        if k != k2 or not torch.equal(v, v2):
            raise SystemExit("%s: %s does not read back equal" % (path, k))
    X.export_policy(back, path[:-len(".pt")], version=int(extra.get("version", 0)), formats=("ts",))
    log("saved %s and %s.ts.pt" % (path, path[:-len(".pt")]))


def build(a):
    fitted = torch.load(os.path.join(DIR, a.fitted), map_location="cpu", weights_only=False)
    net = control_from(fitted)
    torch.save({"probes": fitted.get("probes"), "from": a.fitted}, os.path.join(DIR, "control-probes.pt"))
    note = {"name": "reserve/opened (the control)", "what": "plan inputs set and the plan types' keys opened",
            "open": OPEN, "fitted": a.fitted}
    save_network(net, R.CONTROL, note)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("prepare", "fit", "measure", "build"))
    ap.add_argument("--split", default="held")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--fitted", default="fitted.pt", help="build: the fit to build the control from (under OUT/open)")
    ap.add_argument("--set", default="near")
    a = ap.parse_args()
    {"prepare": prepare, "fit": fit, "measure": measure, "build": build}[a.stage](a)


if __name__ == "__main__":
    main()
