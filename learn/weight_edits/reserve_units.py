"""reserve, part 2: the five rules (docs/plan_input_plan.md §6) in pointer-head units of the control, giving the
**seeded** network. Rules, magnitudes and limits: ``reserve.json`` ``rules`` / ``units``.

    learn/.venv/bin/python learn/weight_edits/reserve_units.py collect     # the control's states on the sets
    learn/.venv/bin/python learn/weight_edits/reserve_units.py fit         # reads, units, seeded.pt / .ts.pt
    learn/.venv/bin/python learn/weight_edits/reserve_units.py release_refit --sets near,sampled,SET --src N --out M
    learn/.venv/bin/python learn/weight_edits/reserve_units.py keep --weight W --src N --out M   # the keep term

**Reads** (each a linear read of the pointer head's input, its scale set so its positive class sits near 1 and its
negative class near 0; fitted on the fit folds, scored on the held-out ones):

- ``own`` / ``opp``: the opened marker ``w·src`` (``reserve_open.py``) over its median at the reserved card's rows on
  the seat's own turn / the opponent's (the plan token's ``own_turn`` gives its sign, so the turn is exact);
- ``cast``: the row is a CAST_SPELL row (from the row's own state);
- ``end``: the opponent's end step with an empty stack, ``ostack``: the opponent controls a stack object, ``myturn``:
  the seat's own turn (from ``[row, g, row·g]``, fitted on the rows of decisions with no plan and with one);
- ``margin``: the opened ``r·row`` over its slope (≈ the row's ``reserve_margin`` value);
- ``cand``: the opened ``q·row`` (+1 a plan step's candidate row, −1 its none row, ≈ 0 any other row);
- ``class``: a candidate row's card is one of ``hold2.json``'s class (from the option row's state: its card reaches it
  through the opened ``plan_option.card`` relation bias).

**Units** (``units`` in ``reserve.json``: which pointer units each rule takes, all of them units that are exactly 0
— pre-activation below −12 — at every decision without a plan in the recorded sets, so replacing them leaves those
decisions bit for bit as they were): a unit adds ``v · gelu(z)``, ``z`` a sum of terms ``k (read − level)``; a rule's
gate holds ``z`` far below the exact-zero point of GELU (about −5.3 in fp32) unless every read of its rule is on, and
the marker or the option read alone keeps ``z`` there wherever there is no plan. A pair (``z`` and ``z − 4``, output
weights ``±h/4``) is a step that saturates at ``h``.

Writes ``OUT/units/``: ``states-<set>-<split>.pt`` (collect), ``reads.json``, ``units.json``, ``report.md``."""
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
from wedit import select as S  # noqa: E402

CFG = json.load(open(os.path.join(R.HERE, "reserve.json")))
DIR = os.path.join(R.OUT, "units")
DEV = "cuda" if torch.cuda.is_available() else "cpu"
END = R.STEP["END_STEP"]
CAST = R.CAT["CAST_SPELL"]
CLASS = set(S.card_id(n) for n in json.load(open(os.path.join(R.HERE, "hold2.json")))["class"])


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ── collect ──────────────────────────────────────────────────────────────────────────────────

def pick(steps, n, seed, must=None):
    """`n` of `steps` (seeded), every step in `must` kept."""
    rng = np.random.RandomState(seed)
    must = set(must or ())
    rest = [s for s in steps if s not in must]
    k = max(0, n - len(must))
    keep = list(must) + [rest[i] for i in rng.choice(len(rest), min(k, len(rest)), replace=False)]
    return sorted(keep)


def step_lists(name, split, caps):
    """{"plan", "steps", "noplan"}: the set's plan-in-force decisions (every one with the reserved card's cast row
    on the opponent's turn kept), plan steps and decisions without a plan, each capped."""
    eng, ps, noplan = [], [], []
    for f in R.episode_files(name, split):
        ep = R.E.read_episode(f)
        for d in R.eligible(ep):
            if ep.plan_step[d]:
                ps.append((f, d))
            elif ep.plan_card[d] >= 0:
                eng.append((f, d))
            else:
                noplan.append((f, d))
    return eng, ps, noplan


@torch.no_grad()
def collect_states(net, steps, size=64):
    """Per menu row: the pointer head's input ``x`` [R, 6d] (fp16), its pre-activations and logit, the row labels;
    per decision: its labels and value. ``r_dec`` is a row's decision index."""
    rows, decs = {}, {}
    nd = 0
    for items, x, L in R.batches_par(steps, size):
        t = R.to_torch(x, DEV)
        o = R.forward(net, t)
        m = t["act_mask"]
        mi = m.cpu().numpy()
        di, ai = np.nonzero(mi)
        add = lambda k, v: rows.setdefault(k, []).append(v)  # noqa: E731
        add("x", R.head_x(o)[m].half().cpu())
        add("logit", o["logits"][m].cpu())
        add("dec", torch.from_numpy(di + nd))
        add("pos", torch.from_numpy(ai))
        for k in ("cat", "card", "margin", "reserved", "opt_card"):
            add(k, torch.from_numpy(np.asarray(L[k])[mi]))
        add("linked", (o["link"] >= 0)[m].cpu())
        dec = lambda k, v: decs.setdefault(k, []).append(v)  # noqa: E731
        dec("value", o["value"].cpu())
        for k in ("plan_step", "plan_tok", "seat", "chosen", "step", "own", "stack", "opp_stack", "sb"):
            dec(k, torch.from_numpy(np.asarray(L[k])))
        nd += len(items)
    out = {("r_" + k): torch.cat(v) for k, v in rows.items()}
    out.update({("d_" + k): torch.cat(v) for k, v in decs.items()})
    return out


def collect(a):
    os.makedirs(DIR, exist_ok=True)
    net = R.load_net(R.CONTROL, DEV)
    caps = CFG["units"]["collect"]
    for name in a.sets.split(","):
        for split in ("fit", "held"):
            eng, ps, noplan = step_lists(name, split, caps)
            c = caps[name][split]
            sel = {"plan": pick(eng, c["plan"], 1), "steps": pick(ps, c["steps"], 2),
                   "noplan": pick(noplan, c["noplan"], 3)}
            # every decision of the opponent's turn with the reserved card's cast row (release, respond and the
            # other moments of that turn), less those already in "plan"
            taken = set(sel["plan"])
            opp = []
            for items, x, L in R.batches_par(eng, 256):
                hit = (~L["own"])[:, None] & L["reserved"] & (L["cat"] == CAST)
                opp += [items[i] for i in np.nonzero(hit.any(1))[0] if items[i] not in taken]
            sel["opp"] = pick(opp, c.get("opp", len(opp)), 4)
            log("%s %s: %d plan-in-force decisions, %d plan steps, %d without a plan; collecting %s" % (
                name, split, len(eng), len(ps), len(noplan), {k: len(v) for k, v in sel.items()}))
            for what, st in sel.items():
                if a.only and what not in a.only.split(","):
                    continue
                t0 = time.time()
                out = collect_states(net, st)
                out["steps"] = st
                torch.save(out, os.path.join(DIR, "states-%s-%s-%s.pt" % (name, split, what)))
                log("  %s: %d decisions, %d rows, %.0fs" % (what, len(st), len(out["r_x"]), time.time() - t0))


# ── fit ──────────────────────────────────────────────────────────────────────────────────────

RULES = ("hold", "keep", "release", "respond", "choose", "class")


def load_states(name, split, what):
    return torch.load(os.path.join(DIR, "states-%s-%s-%s.pt" % (name, split, what)), map_location="cpu",
                      weights_only=False)


def row_classes(st, plan_set):
    """{rule: bool [R]} the rows each rule's unit fires on, for one states file (all False on a set without a plan)."""
    d = st["r_dec"].long()
    dv = lambda k: st["d_" + k][d]  # noqa: E731
    cat, margin, res, opt = st["r_cat"], st["r_margin"], st["r_reserved"].bool(), st["r_opt_card"]
    own, step, stack, ostack, ps, sb = dv("own").bool(), dv("step"), dv("stack"), dv("opp_stack").bool(), \
        dv("plan_step").bool(), dv("sb").bool()
    cast = cat == CAST
    inforce = (dv("plan_tok") >= 0) & ~ps & ~sb
    out = {
        "hold": inforce & own & res & cast,
        "keep": inforce & own & ~res & (margin < 0),
        "release": inforce & ~own & res & cast & (step == END) & (stack == 0),
        "respond": inforce & ~own & res & cast & ostack,
        "choose": ps & (opt >= 0),
        "class": ps & (opt >= 0) & torch.tensor(np.isin(opt.numpy(), list(CLASS))),
        # not a rule: the reserved card's cast rows in the opponent's turn (release's and respond's hard negatives)
        "opp_res": inforce & ~own & res & cast,
    }
    if not plan_set:
        out = {k: torch.zeros_like(v) for k, v in out.items()}
    return out


def gather(sets, split):
    """Rows of the collected files: x [R, 6d] fp16, the classes, which rows are without a plan, logits, decisions."""
    xs, cls, noplan, logit, dec, src, is_step = [], {k: [] for k in RULES + ("opp_res",)}, [], [], [], [], []
    off = 0
    for name in sets:
        for what in ("plan", "steps", "noplan", "opp"):
            if not os.path.exists(os.path.join(DIR, "states-%s-%s-%s.pt" % (name, split, what))):
                continue
            st = load_states(name, split, what)
            xs.append(st["r_x"])
            c = row_classes(st, what != "noplan")
            for k in RULES + ("opp_res",):
                cls[k].append(c[k])
            noplan.append(torch.full((len(st["r_x"]),), what == "noplan"))
            logit.append(st["r_logit"])
            dec.append(st["r_dec"].long() + off)
            is_step.append(st["d_plan_step"].bool()[st["r_dec"].long()])
            src.append(torch.full((len(st["r_x"]),), len(src)))
            off += len(st["d_value"])
    return {"x": torch.cat(xs), "cls": {k: torch.cat(v) for k, v in cls.items()}, "noplan": torch.cat(noplan),
            "logit": torch.cat(logit), "dec": torch.cat(dec), "is_step": torch.cat(is_step)}


@torch.no_grad()
def mine(a):
    """Rows without a plan on which an installed unit comes nearest to firing: the control's head inputs of every
    row of up to ``mine.decisions`` decisions without a plan per set (fit split) whose pre-activation, under the
    units of ``probes.pt``, is above ``mine.above`` for any rule; ``states-mined.pt``. ``fit`` adds them as rows
    without a plan of their own term (``mined_weight``): the tail the sampled rows without a plan miss."""
    U = CFG["units"]["mine"]
    net = R.load_net(R.CONTROL, DEV)
    pr = torch.load(os.path.join(DIR, "probes.pt"), map_location="cpu", weights_only=False)["probes"]
    A = torch.stack([pr[k][0] for k in RULES]).to(DEV).float()
    B = torch.stack([torch.as_tensor(pr[k][1]) for k in RULES]).to(DEV).float()
    keep, n_rows, n_dec = [], 0, 0
    for name in a.sets.split(","):
        _, _, noplan = step_lists(name, "fit", None)
        sel = pick(noplan, U["decisions"], 6)
        for items, x, L in R.batches_par(sel, 128):
            t = R.to_torch(x, DEV)
            o = R.forward(net, t)
            hx = R.head_x(o)[t["act_mask"]]
            pre = hx.float() @ A.T + B
            hit = (pre > U["above"]).any(1)
            keep.append(hx[hit].half().cpu())
            n_rows += len(hx)
            n_dec += len(items)
        log("mine %s: %d decisions without a plan" % (name, len(sel)))
    xm = torch.cat(keep)
    log("mined %d of %d rows (%d decisions) above %.1f for some unit" % (len(xm), n_rows, n_dec, U["above"]))
    torch.save({"x": xm, "rows": n_rows, "decisions": n_dec}, os.path.join(DIR, "states-mined.pt"))


def fit_probe(x, pos, neg_plan, neg_free, cfg, init=None, log_every=1000, neg_hard=None, mined=None):
    """A linear unit ``a·x + b``: its pre-activation in [``on``, ``on_max``] on `pos` rows, at most ``-off_plan`` on
    `neg_plan` rows and at most ``-off_free`` on `neg_free` rows (rows without a plan, which must stay exactly 0;
    squared hinges, the free rows weighted by ``free_weight``), an L2 term on ``a``; from `init` (a, b) if given."""
    d = x.shape[1]
    a = (init[0].clone() if init is not None else torch.zeros(d)).to(DEV).requires_grad_(True)
    b = (init[1].clone() if init is not None else torch.zeros(())).to(DEV).requires_grad_(True)
    # ``blocks``: the head input's blocks (row, g, row·g, src, ctx, src·ctx, each d wide) the unit may read; the
    # others' weights are held at 0
    keep = torch.ones(d, device=DEV)
    if cfg.get("blocks") is not None:
        w = d // 6
        keep = torch.zeros(d, device=DEV)
        for i in cfg["blocks"]:
            keep[i * w:(i + 1) * w] = 1
        with torch.no_grad():
            a.mul_(keep)
    opt = torch.optim.Adam([a, b], lr=cfg["lr"])
    xp, xn, xf = x[pos].float(), x[neg_plan], x[neg_free]
    xh = x[neg_hard].float() if neg_hard is not None and bool(neg_hard.any()) else None
    rng = torch.Generator(device="cpu").manual_seed(0)
    for it in range(cfg["iters"]):
        i_n = torch.randint(len(xn), (min(len(xn), 65536),), generator=rng)
        i_f = torch.randint(len(xf), (min(len(xf), 65536),), generator=rng)
        pp = xp @ a + b
        pn = xn[i_n.to(xn.device)].float() @ a + b
        pf = xf[i_f.to(xf.device)].float() @ a + b
        # positives: pre in [on, on_max]; a positive short of `on` by more than ``give_up`` adds no more (its unit
        # is left off there rather than pulled onto rows without a plan)
        short = Fn.relu(cfg["on"] - pp).clamp(max=cfg["give_up"])
        loss = (short ** 2 + Fn.relu(pp - cfg["on_max"]) ** 2).mean() + (Fn.relu(pn + cfg["off_plan"]) ** 2).mean() + \
            cfg["free_weight"] * (Fn.relu(pf + cfg["off_free"]) ** 2).mean() + cfg["l2"] * (a * a).sum()
        if mined is not None:
            loss = loss + cfg.get("mined_weight", 1.0) * (Fn.relu(mined @ a + b + cfg.get("off_mined", cfg["off_free"])) ** 2).mean()
        if xh is not None:
            loss = loss + cfg.get("hard_weight", 1.0) * (Fn.relu(xh @ a + b + cfg.get("off_hard", cfg["off_plan"])) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        with torch.no_grad():
            a.mul_(keep)
        if log_every and it % log_every == 0:
            log("    it %d loss %.4f" % (it, float(loss)))
    return a.detach(), b.detach()


@torch.no_grad()
def pre_of(x, a, b, chunk=262144):
    a, b = a.to(DEV), b.to(DEV)
    return torch.cat([x[i:i + chunk].to(DEV).float() @ a + b for i in range(0, len(x), chunk)]).cpu()


def qs(v):
    v = v.numpy() if hasattr(v, "numpy") else np.asarray(v)
    return [round(float(t), 3) for t in np.quantile(v, [0, 0.01, 0.5, 0.99, 1])] if len(v) else None


def probe_report(pre, cls_k, noplan):
    pos, free, neg = pre[cls_k], pre[noplan], pre[~cls_k & ~noplan]
    return {"n_pos": int(cls_k.sum()), "pos": qs(pos), "pos_below_0": float((pos < 0).float().mean()) if len(pos) else None,
            "n_free": int(noplan.sum()), "free": qs(free), "free_max": float(free.max()) if len(free) else None,
            "free_above_m6": int((free > -6).sum()), "n_plan_neg": int(len(neg)), "plan_neg": qs(neg),
            "plan_neg_above_m4": float((neg > -4).float().mean())}


def fit(a):
    """Each rule's unit refitted on the control's collected states (from the opening's jointly fitted units)."""
    os.makedirs(DIR, exist_ok=True)
    U = CFG["units"]
    sets = a.sets.split(",")
    tr = gather(sets, "fit")
    he = gather(sets, "held")
    log("fit rows %d (%d without a plan), held rows %d (%d)" % (len(tr["x"]), int(tr["noplan"].sum()), len(he["x"]),
                                                              int(he["noplan"].sum())))
    joint = torch.load(os.path.join(R.OUT, "open", "control-probes.pt"), map_location="cpu", weights_only=False)["probes"]
    x = tr["x"].to(DEV)
    mp = os.path.join(DIR, "states-mined.pt")
    mined = torch.load(mp, map_location="cpu", weights_only=False)["x"].to(DEV).float() if os.path.exists(mp) else None
    if mined is not None:
        log("%d mined rows without a plan (%s)" % (len(mined), mp))
    probes, rep = {}, {}
    for k in (a.rules.split(",") if a.rules else RULES):
        pc = dict(U["probe"])
        pc.update(U.get("probe_" + k, {}))
        pos = tr["cls"][k].to(DEV)
        neg_plan = (~tr["cls"][k] & ~tr["noplan"]).to(DEV)
        free = tr["noplan"].to(DEV)
        log("%s: %d positive rows, %d plan negatives, %d rows without a plan" % (k, int(pos.sum()), int(neg_plan.sum()),
                                                                                int(free.sum())))
        rep[k] = {"joint held": probe_report(pre_of(he["x"], *joint[k]), he["cls"][k], he["noplan"])}
        hard = (tr["cls"]["opp_res"] & ~tr["cls"][k]).to(DEV) if k in ("release", "respond") else None
        ak, bk = fit_probe(x, pos, neg_plan, free, pc, init=joint[k], neg_hard=hard, mined=mined) \
            if pc["iters"] else joint[k]
        probes[k] = (ak.cpu(), bk.cpu())
        rep[k]["fit"] = probe_report(pre_of(tr["x"], ak, bk), tr["cls"][k], tr["noplan"])
        rep[k]["held"] = probe_report(pre_of(he["x"], ak, bk), he["cls"][k], he["noplan"])
        if k in ("release", "respond"):
            ph = pre_of(he["x"], ak, bk)
            hm = he["cls"]["opp_res"] & ~he["cls"][k]
            rep[k]["held"]["hard_neg_above_m4"] = float((ph[hm] > -4).float().mean())
            rep[k]["held"]["hard_neg_above_0"] = float((ph[hm] > 0).float().mean())
            rep[k]["held"]["n_hard_neg"] = int(hm.sum())
        for kk in ("joint held", "fit", "held"):
            log("  %-10s %s" % (kk, json.dumps(rep[k][kk])))
    path = os.path.join(DIR, "probes.pt")
    if a.rules and os.path.exists(path):          # a refit of some rules keeps the others' units
        old = torch.load(path, map_location="cpu", weights_only=False)
        old["probes"].update(probes)
        old["report"].update(rep)
        probes, rep = old["probes"], old["report"]
    torch.save({"probes": probes, "report": rep}, path)
    json.dump(R.json_safe(rep), open(os.path.join(DIR, "probes.json"), "w"), indent=1)


# ── the opponent's-turn rules as a small group of units ─────────────────────────────────────

def release_need(st):
    """[R] for each row, the logit lead the row lacks to be its decision's argmax (the largest other row less its
    own, at least 0)."""
    dec, lg = st["dec"], st["logit"]
    n = int(dec.max()) + 1
    top = torch.full((n,), -1e30).scatter_reduce(0, dec, lg, reduce="amax")
    cnt = torch.zeros(n).index_add_(0, dec, (lg >= top[dec]).float())
    # the largest other row: the top itself when another row ties it, else the second largest
    masked = torch.where(lg >= top[dec], torch.full_like(lg, -1e30), lg)
    second = torch.full((n,), -1e30).scatter_reduce(0, dec, masked, reduce="amax")
    other = torch.where(cnt[dec] > 1, top[dec], torch.where(lg >= top[dec], second[dec], top[dec]))
    return (other - lg).clamp(min=0)


def group_out(x, A, B, V):
    pre = x.float() @ A.T + B
    return (Fn.gelu(pre) * V).sum(-1), pre


def fit_opp(a):
    """Release and respond as ``opp_units`` units fitted together (a one-layer group: their summed outputs), from the
    single units of ``fit``: the release rows lifted past their decision's argmax (``release_margin``), the respond
    rows by ``respond``, every other reserved-card cast row of the opponent's turn and every other row with a plan
    left near 0, and each unit at most ``-off_free`` on every row without a plan."""
    U = CFG["units"]
    G = U["opp_group"]
    sets = a.sets.split(",")
    tr = gather(sets, "fit")
    he = gather(sets, "held")
    pr = torch.load(os.path.join(DIR, "probes.pt"), map_location="cpu", weights_only=False)["probes"]
    K = G["units"]
    d = tr["x"].shape[1]
    g = torch.Generator().manual_seed(0)
    A = torch.zeros(K, d)
    B = torch.full((K,), -10.0)
    V = torch.zeros(K)
    A[0], B[0], V[0] = pr["release"][0], pr["release"][1], 0.9
    A[1], B[1], V[1] = pr["respond"][0], pr["respond"][1], U["respond"] / U["probe"]["on"]
    for k in range(2, K):
        A[k] = 0.5 * (A[0] if k % 2 == 0 else A[1]) + 0.01 * torch.randn(d, generator=g)
        B[k] = -10.0
    A, B, V = (t.to(DEV).requires_grad_(True) for t in (A, B, V))
    opt = torch.optim.Adam([A, B, V], lr=G["lr"])
    x = tr["x"].to(DEV)
    c = {k: v.to(DEV) for k, v in tr["cls"].items()}
    free = tr["noplan"].to(DEV)
    need = release_need(tr).to(DEV)
    rel, resp = c["release"], c["respond"]
    hard = c["opp_res"] & ~rel & ~resp
    other = ~free & ~c["opp_res"]
    idx = {k: torch.nonzero(m).flatten() for k, m in (("rel", rel), ("resp", resp), ("hard", hard),
                                                       ("other", other), ("free", free))}
    rng = torch.Generator(device="cpu").manual_seed(1)

    def samp(k, n):
        i = idx[k]
        return i if len(i) <= n else i[torch.randint(len(i), (n,), generator=rng).to(DEV)]
    for it in range(G["iters"]):
        i_rel, i_resp, i_hard = idx["rel"], idx["resp"], idx["hard"]
        i_oth, i_free = samp("other", 32768), samp("free", 32768)
        o_rel, _ = group_out(x[i_rel], A, B, V)
        o_resp, _ = group_out(x[i_resp], A, B, V)
        o_hard, _ = group_out(x[i_hard], A, B, V)
        o_oth, _ = group_out(x[i_oth], A, B, V)
        _, p_free = group_out(x[i_free], A, B, V)
        nr = need[i_rel] + G["release_margin"]
        loss = G["w_release"] * (Fn.relu(nr - o_rel) ** 2 + Fn.relu(o_rel - nr - G["release_over"]) ** 2).mean() + \
            G["w_respond"] * ((o_resp - U["respond"]) ** 2).mean() + G["w_hard"] * (o_hard ** 2).mean() + \
            G["w_other"] * (o_oth ** 2).mean() + G["w_free"] * (Fn.relu(p_free + G["off_free"]) ** 2).mean() + \
            G["l2"] * (A * A).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if it % 500 == 0 or it == G["iters"] - 1:
            log("  it %d loss %.4f" % (it, float(loss)))
    A, B, V = A.detach().cpu(), B.detach().cpu(), V.detach().cpu()
    rep = {}
    for lab_, st in (("fit", tr), ("held", he)):
        outs, pres = [], []
        for i in range(0, len(st["x"]), 131072):
            o, p = group_out(st["x"][i:i + 131072].to(DEV), A.to(DEV), B.to(DEV), V.to(DEV))
            outs.append(o.cpu())
            pres.append(p.cpu())
        o, p = torch.cat(outs), torch.cat(pres)
        nd = release_need(st)
        cl = st["cls"]
        hm = cl["opp_res"] & ~cl["release"] & ~cl["respond"]
        om = ~st["noplan"] & ~cl["opp_res"]
        rep[lab_] = {"release_rows": int(cl["release"].sum()),
                     "release_argmax": float((o[cl["release"]] > nd[cl["release"]] + 1e-4).float().mean()),
                     "release_change": qs(o[cl["release"]]),
                     "respond_rows": int(cl["respond"].sum()), "respond_change": qs(o[cl["respond"]]),
                     "hard_rows": int(hm.sum()), "hard_above_0.5": float((o[hm].abs() > 0.5).float().mean()),
                     "hard_change": qs(o[hm]),
                     "other_rows": int(om.sum()), "other_above_0.5": float((o[om].abs() > 0.5).float().mean()),
                     "free_max_pre": [float(p[st["noplan"]][:, k].max()) for k in range(K)]}
        log("%s: %s" % (lab_, json.dumps(rep[lab_])))
    torch.save({"A": A, "B": B, "V": V, "report": rep}, os.path.join(DIR, "opp_units.pt"))
    json.dump(R.json_safe(rep), open(os.path.join(DIR, "opp_units.json"), "w"), indent=1)


# ── build ────────────────────────────────────────────────────────────────────────────────────

def gelu(z):
    return Fn.gelu(z)


def per_decision_top(logit, dec, n):
    """[n] each decision's largest logit and [n] its row index (into the rows)."""
    top = torch.full((n,), -1e30)
    top = top.scatter_reduce(0, dec, logit, reduce="amax")
    return top


def release_size(st, pre_rel, frac, v_max):
    """The release unit's output weight: the smallest (on a grid, at most `v_max`) with the reserved card's cast row
    the argmax (by ``ARGMAX_TIE`` and 0.05 more) in `frac` of the release decisions, from the control's logits;
    with the share it reaches."""
    pos = st["cls"]["release"]
    need = release_need(st)[pos] + 0.05
    g = gelu(pre_rel[pos])
    best = None
    for v in np.arange(0.05, v_max + 1e-9, 0.05):
        share = float((v * g > need).float().mean())
        best = (float(v), share)
        if share >= frac:
            break
    return best[0], best[1], need.numpy()


def step_groups(st):
    """The plan steps with a candidate: (row indices into `st` [n], decision ids [n] renumbered 0..D-1, D,
    candidate flags [n])."""
    rows = torch.nonzero(st["is_step"]).flatten()
    dec = st["dec"][rows]
    cand = st["cls"]["choose"][rows]
    has = torch.zeros(int(dec.max()) + 1, dtype=torch.bool).scatter_(0, dec[cand], True)
    keep = has[dec]
    rows, dec, cand = rows[keep], dec[keep], cand[keep]
    _, did = torch.unique(dec, return_inverse=True)
    return rows, did, int(did.max()) + 1, cand


def choose_rates(st, add, groups=None):
    """Plan steps with a candidate: the share reserving under sampled play (temperature 1) and at the engine's
    argmax (first row within ``ARGMAX_TIE`` of the largest; rows in menu order), with `add` [R] added to the
    rows' logits; and their count."""
    rows, did, D, cand = groups or step_groups(st)
    lg = (st["logit"] + add)[rows].double()
    mx = torch.full((D,), -1e300, dtype=torch.float64).scatter_reduce(0, did, lg, reduce="amax")
    e = torch.exp(lg - mx[did])
    z = torch.zeros(D, dtype=torch.float64).index_add_(0, did, e)
    pc = torch.zeros(D, dtype=torch.float64).index_add_(0, did, e * cand.double())
    near = lg >= (mx - R.ARGMAX_TIE * (1 + mx.abs()))[did]
    # rows are stored in menu order within a decision: the first near row is the smallest index
    idx = torch.arange(len(rows))
    first = torch.full((D,), len(rows), dtype=torch.int64).scatter_reduce(0, did[near], idx[near], reduce="amin")
    return float((pc / z).mean()), float(cand[first].float().mean()), D


def build(a):
    U = CFG["units"]
    pk = torch.load(os.path.join(DIR, "probes.pt"), map_location="cpu", weights_only=False)
    pr = pk["probes"]
    # a rule whose unit could not be fitted to fire on most of its rows (held out) with every row without a plan
    # far below GELU's exact zero is not installed
    dropped = sorted(k for k, r in pk["report"].items() if (r["held"]["pos_below_0"] or 0) > 0.5)
    if dropped:
        log("not installed (the unit fires on less than half its held-out rows): %s" % ", ".join(dropped))
    sets = a.sets.split(",")
    tr = gather(sets, "fit")
    he = gather(sets, "held")
    pre = {k: pre_of(tr["x"], *pr[k]) for k in RULES}
    preh = {k: pre_of(he["x"], *pr[k]) for k in RULES}
    out = {"units": {}, "magnitudes": {}}
    v = {"hold": U["hold"] / U["probe"]["on"], "keep": U["keep"] / U["probe"]["on"],
         "respond": U["respond"] / U["probe"]["on"]}
    v["release"], share, need = release_size(tr, pre["release"], U["release_frac"], U["release_v_max"])
    out["release"] = {"weight": v["release"], "argmax_share_fit": share}
    log("release: output weight %.3f, the cast row the argmax in %.3f of the fit release decisions (median need "
        "%.2f, q90 %.2f)" % (v["release"], share, np.median(need), np.quantile(need, .9)))
    # respond: ``respond`` / on. The release unit fires on many of respond's rows too (it does not tell an empty stack
    # from the opponent's object on it); a weight fitted to the sum was tried and dropped (its least squares were led
    # by the loops of games at the decision cap in the collected sets)
    rr = tr["cls"]["respond"]
    tot = (v["respond"] * gelu(pre["respond"][rr]) + v["release"] * gelu(pre["release"][rr])).double()
    out["respond"] = {"weight": v["respond"], "fit_total_mean": float(tot.mean()), "fit_total_median": float(tot.median())}
    # choose: a constant offset on candidate rows and a tilt on the class's, fitted to the sampled and argmax targets
    best = None
    gr = step_groups(tr)
    for L in np.arange(-1.0, 0.21, 0.05):
        for dl in np.arange(0.0, 1.51, 0.05):
            add = L / U["probe"]["on"] * gelu(pre["choose"]) + dl / U["probe"]["on"] * gelu(pre["class"])
            sm, am, n = choose_rates(tr, add, gr)
            # the smallest class tilt with the sampled share within ``choose_tol`` of its target and the argmax
            # share inside ``choose_argmax`` (a range); then the sampled share nearest the target
            lo, hi = U["choose_argmax"]
            ok = abs(sm - U["choose_sampled"]) <= U["choose_tol"] and lo <= am <= hi
            score = (0 if ok else 1, round(dl, 3) if ok else 0, abs(sm - U["choose_sampled"]) + (0 if ok else
                                                                                               abs(am - (lo + hi) / 2)))
            if best is None or score < best[0]:
                best = (score, L, dl, sm, am, n)
    _, L, dl, sm, am, n = best
    v["choose"], v["class"] = L / U["probe"]["on"], dl / U["probe"]["on"]
    log("choose: offset %.2f class tilt %.2f: sampled %.3f argmax %.3f (fit, %d plan steps with a candidate)" % (
        L, dl, sm, am, n))
    addh = v["choose"] * gelu(preh["choose"]) + v["class"] * gelu(preh["class"])
    smh, amh, nh = choose_rates(he, addh)
    log("choose held: sampled %.3f argmax %.3f (%d plan steps)" % (smh, amh, nh))
    out["choose"] = {"offset": L, "tilt": dl, "fit": {"sampled": sm, "argmax": am, "n": n},
                     "held": {"sampled": smh, "argmax": amh, "n": nh}}
    net = R.load_net(R.CONTROL)
    with torch.no_grad():
        fc1, fc2 = net.pointer.fc1, net.pointer.fc2
        slots = list(U["slots"])
        for k in RULES:
            if k in dropped:
                continue
            u = slots.pop(0)
            fc1.weight[u] = pr[k][0].float()
            fc1.bias[u] = pr[k][1].float()
            fc2.weight[0, u] = v[k]
            out["units"][k] = u
            out["magnitudes"][k] = v[k]
        out["spare"] = slots
        out["not_installed"] = dropped
    log("units %s, output weights %s" % (out["units"], {k: round(x, 4) for k, x in out["magnitudes"].items()}))
    json.dump(R.json_safe(out), open(os.path.join(DIR, "units.json"), "w"), indent=1)
    from reserve_open import save_network
    save_network(net, R.SEEDED, {"name": "reserve/seeded", "what": "the control and five rules in pointer units",
                                 "units": out, "rules": CFG["rules"]})


def keep(a):
    """The keep rule (``model.install_keep``: a row's logit gains the strength times its mana shortfall under the
    plan in force, own turn only, written into the pointer head's direct block's keep unit) at ``--weight`` on the
    network at ``--src`` (default the seeded network without it, ``seed/v2-nokeep/seeded.pt``), saved at ``--out``
    with its TorchScript export."""
    net = R.load_net(a.src)
    with torch.no_grad():
        R.M.install_keep(R.M.direct_block(net.pointer), float(a.weight))
    from reserve_open import save_network
    save_network(net, a.out, {"name": "reserve/seeded with keep", "keep_weight": float(a.weight), "from": a.src})


def release_refit(a):
    """The release unit refitted with the rows of `--sets` (the fit sets and a set played with the keep term, whose
    end steps the unit was fitted without), from the installed unit (``--src``'s, ``seed/v2-nokeep``'s probe): the
    same probe terms as ``fit`` (``probe_release``; the rows without a plan and the mined ones held far below 0, the
    reserved card's other cast rows in the opponent's turn as hard negatives), its output weight the smallest reaching
    the argmax at ``release_frac`` of the fit release rows of the last set of `--sets` (at most ``release_v_max``).
    The unit replaces the release unit of ``--src``, saved at ``--out``; ``release-refit.json`` the report."""
    U = CFG["units"]
    sets = a.sets.split(",")
    tr, he = gather(sets, "fit"), gather(sets, "held")
    last = gather(sets[-1:], "fit")
    lasth = gather(sets[-1:], "held")
    units = json.load(open(os.path.join(R.OUT, "v2-nokeep", "units", "units.json")))
    u = units["units"]["release"]
    net = R.load_net(a.src)
    init = (net.pointer.fc1.weight[u].detach().float().cpu(), net.pointer.fc1.bias[u].detach().float().cpu())
    mp = os.path.join(DIR, "states-mined.pt")
    mined = torch.load(mp, map_location="cpu", weights_only=False)["x"].to(DEV).float() if os.path.exists(mp) else None
    pc = dict(U["probe"])
    pc.update(U.get("probe_release", {}))
    pos = tr["cls"]["release"].to(DEV)
    neg_plan = (~tr["cls"]["release"] & ~tr["noplan"]).to(DEV)
    hard = (tr["cls"]["opp_res"] & ~tr["cls"]["release"]).to(DEV)
    log("release refit over %s: %d positive rows (%d of %s), %d plan negatives, %d hard, %d without a plan" % (
        sets, int(pos.sum()), int(last["cls"]["release"].sum()), sets[-1], int(neg_plan.sum()), int(hard.sum()),
        int(tr["noplan"].sum())))
    rep = {"sets": sets, "unit": u,
           "before": {"held": probe_report(pre_of(he["x"], *init), he["cls"]["release"], he["noplan"]),
                      "held_last": probe_report(pre_of(lasth["x"], *init), lasth["cls"]["release"], lasth["noplan"])}}
    ak, bk = fit_probe(tr["x"].to(DEV), pos, neg_plan, tr["noplan"].to(DEV), pc, init=init, neg_hard=hard, mined=mined)
    ak, bk = ak.cpu(), bk.cpu()
    rep["after"] = {"fit": probe_report(pre_of(tr["x"], ak, bk), tr["cls"]["release"], tr["noplan"]),
                    "held": probe_report(pre_of(he["x"], ak, bk), he["cls"]["release"], he["noplan"]),
                    "held_last": probe_report(pre_of(lasth["x"], ak, bk), lasth["cls"]["release"], lasth["noplan"])}
    if mined is not None:
        rep["after"]["mined_max"] = float(pre_of(mined.cpu(), ak, bk).max())
    ph = pre_of(he["x"], ak, bk)
    hm = he["cls"]["opp_res"] & ~he["cls"]["release"]
    rep["after"]["held_hard_neg_above_0"] = float((ph[hm] > 0).float().mean()) if bool(hm.any()) else None
    v, share, need = release_size(last, pre_of(last["x"], ak, bk), U["release_frac"], U["release_v_max"])
    vh = gelu(pre_of(lasth["x"], ak, bk)[lasth["cls"]["release"]])
    needh = release_need(lasth)[lasth["cls"]["release"]] + 0.05
    rep["weight"] = v
    rep["argmax_share_fit_last"] = share
    rep["argmax_share_held_last"] = float((v * vh > needh).float().mean()) if len(vh) else None
    rep["argmax_share_held_last_before"] = float((units["magnitudes"]["release"] * gelu(
        pre_of(lasth["x"], *init)[lasth["cls"]["release"]]) > needh).float().mean()) if len(vh) else None
    for k in ("before", "after"):
        for kk, r in rep[k].items():
            log("  %s %s %s" % (k, kk, json.dumps(r)))
    log("release: output weight %.3f; the cast row the argmax at %.3f of %s's fit release rows, %.3f held (%.3f "
        "before)" % (v, share, sets[-1], rep["argmax_share_held_last"] or 0, rep["argmax_share_held_last_before"] or 0))
    with torch.no_grad():
        net.pointer.fc1.weight[u] = ak.to(net.pointer.fc1.weight.dtype)
        net.pointer.fc1.bias[u] = bk.to(net.pointer.fc1.bias.dtype)
        net.pointer.fc2.weight[0, u] = v
    json.dump(R.json_safe(rep), open(os.path.join(DIR, "release-refit.json"), "w"), indent=1)
    torch.save({"release": (ak, bk), "weight": v, "sets": sets}, os.path.join(DIR, "release-refit.pt"))
    from reserve_open import save_network
    save_network(net, a.out, {"name": "reserve/seeded, release refitted", "from": a.src, "release": rep})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("collect", "fit", "opp", "mine", "build", "keep", "release_refit"))
    ap.add_argument("--weight", type=float, default=-1.0)
    ap.add_argument("--src", default=os.path.join(R.OUT, "v2-nokeep", "seeded.pt"))
    ap.add_argument("--out", default=R.SEEDED)
    ap.add_argument("--sets", default="near,sampled")
    ap.add_argument("--rules", default="")
    ap.add_argument("--only", default="", help="collect: only these of plan, steps, noplan, opp")
    a = ap.parse_args()
    {"collect": collect, "fit": fit, "opp": fit_opp, "mine": mine, "build": build, "keep": keep,
     "release_refit": release_refit}[a.stage](a)


if __name__ == "__main__":
    main()
