"""Linear reads of collected states: ``score = w·x + b`` fitted to mark a set of rows (a card set, a condition),
measured out of fold by match.

    D = Design(X, fit_mask)                                  # standardised once (torch)
    r = fit(D, y, weight, lam=1e-4)                          # Read: raw w, b; r.score(X)
    w = card_balanced(card, rows, within=opp, share=0.25)    # or balanced({group: mask}, {group: share})
    oof, final = cross_fit(X, y, weight_fn, fold, lam)       # every row scored by a read fitted without its fold
    lam, table = choose_lambda(X, y, weight_fn, tr, val, LAMBDAS, misses)
    per_card(score, card, rows), separation(score, y, rows)  # flagged shares, crispness, d', AUC

**The fit** minimises ``Σ weight · max(0, 1 - y s)²`` (y = ±1) plus ``lam |v|²`` on the standardised input
(L-BFGS); with `upper`, positives also pay ``max(0, s - upper)²`` (a band: positives in [1, upper], negatives
at -1 or below), which keeps a read's scale bounded where it feeds a unit. Row weights sum to 1: ``balanced``
gives each group its share, ``card_balanced`` gives every card the same weight (a rare card counts as much as a
common one), optionally splitting a card's weight between two kinds of its rows.

**Out of fold.** ``cross_fit`` scores each row with the read fitted on the other folds (``collect.FOLDS``
folds by match), so a reported flag rate is that of matches the read never saw; it also returns the read
fitted on every row, the one to install."""
import numpy as np
import torch

LAMBDAS = (1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2)


class Design:
    """The rows `X` [R, n] (numpy or torch) materialised once as torch in `dtype` and standardised with the fit
    rows' mean and deviation: deviations below `sd_floor` times their median raised to it, or (`sd_floor`
    None) the deviation plus 1e-6."""

    def __init__(self, X, fit_mask=None, sd_floor=0.05, dtype=torch.float64):
        self.X = torch.as_tensor(X).to(dtype)
        f = torch.ones(len(self.X), dtype=torch.bool) if fit_mask is None else torch.as_tensor(np.asarray(fit_mask, bool))
        self.mu = self.X[f].mean(0)
        sd = self.X[f].std(0)
        self.sd = sd + 1e-6 if sd_floor is None else torch.clamp(sd, min=float(sd.median()) * sd_floor)
        self.Z = (self.X - self.mu) / self.sd

    def to_raw(self, Wz, bz):
        """Units or reads on the standardised input as on the raw one."""
        W = Wz / self.sd
        return W, bz - W @ self.mu


class Read:
    """A linear read in raw coordinates: ``w`` [n], ``b``."""

    def __init__(self, w, b, info=None):
        self.w = np.asarray(w, np.float32)
        self.b = float(b)
        self.info = info or {}

    def score(self, X):
        return np.asarray(X, np.float32) @ self.w + self.b

    def scaled(self, k):
        return Read(self.w * k, self.b * k, dict(self.info, scale=self.info.get("scale", 1.0) * k))

    def to_dict(self):
        return {"w": torch.from_numpy(self.w), "b": self.b, "info": self.info}


def fit_z(Z, y, weight, lam=1e-4, iters=300, upper=None):
    """(v, c) on the standardised rows `Z` (see the module docstring)."""
    dt = Z.dtype
    yt = torch.as_tensor(np.asarray(y), dtype=dt)
    wt = torch.as_tensor(np.asarray(weight), dtype=dt)
    v = torch.zeros(Z.shape[1], dtype=dt, requires_grad=True)
    c = torch.zeros(1, dtype=dt, requires_grad=True)
    opt = torch.optim.LBFGS([v, c], lr=1.0, max_iter=iters, tolerance_grad=1e-10, tolerance_change=1e-12,
                            history_size=50, line_search_fn="strong_wolfe")

    def objective():
        opt.zero_grad()
        s = Z @ v + c
        err = torch.clamp(1 - yt * s, min=0) ** 2
        if upper is not None:
            err = err + (yt > 0) * torch.clamp(s - upper, min=0) ** 2
        loss = (wt * err).sum() + lam * (v * v).sum()
        loss.backward()
        return loss

    opt.step(objective)
    return v.detach(), c.detach()


def fit(D, y, weight, rows=None, lam=1e-4, upper=None, iters=300):
    """A ``Read`` fitted on the rows `rows` (a mask or indices over ``D``; all when None) of the design `D`;
    ``info["loss"]`` the weighted hinge loss without the penalty."""
    idx = np.arange(len(D.Z)) if rows is None else (np.nonzero(rows)[0] if np.asarray(rows).dtype == bool
                                                     else np.asarray(rows))
    Z = D.Z[torch.as_tensor(idx)]
    y = np.asarray(y)[idx]
    wt = np.asarray(weight)[idx]
    v, c = fit_z(Z, y, wt, lam, iters, upper)
    with torch.no_grad():
        s = (Z @ v + c).numpy()
    loss = float((wt * np.clip(1 - y * s, 0, None) ** 2).sum())
    W, b = D.to_raw(v.unsqueeze(0), c)
    return Read(W[0].numpy(), float(b[0]), {"lam": lam, "upper": upper, "loss": loss})


def fit_rows(X, y, weight, rows, lam=1e-4, upper=None, sd_floor=None, dtype=torch.float64):
    """A ``Read`` of `X` fitted on `rows` alone (standardised with those rows)."""
    idx = np.nonzero(rows)[0] if np.asarray(rows).dtype == bool else np.asarray(rows)
    D = Design(np.asarray(X)[idx], None, sd_floor, dtype)
    return fit(D, np.asarray(y)[idx], np.asarray(weight)[idx], None, lam, upper)


# ── row weights ──────────────────────────────────────────────────────────────────────────────

def balanced(groups, shares):
    """Row weights summing to 1: group `g` (a mask) gets ``shares[g]`` of the total, spread evenly; groups with
    no row drop out and the others' shares are renormalised."""
    w = np.zeros(len(next(iter(groups.values()))), np.float64)
    tot = sum(shares[g] for g in groups if groups[g].any())
    for g, m in groups.items():
        if m.any():
            w[m] += shares[g] / tot / m.sum()
    return w


def card_balanced(card, rows, within=None, share=None):
    """Row weights (zero outside the mask `rows`) summing to 1: every card in `rows` the same total; a card with
    rows both in and out of the mask `within` gives its `within` rows `share` of its weight and the others the
    rest; each row of such a group the same."""
    w = np.zeros(len(card), np.float64)
    cards = np.unique(card[rows])
    for c in cards:
        on = rows & (card == c)
        if within is not None:
            o, n = on & within, on & ~within
            if o.any() and n.any():
                w[o] = share / len(cards) / o.sum()
                w[n] = (1.0 - share) / len(cards) / n.sum()
                continue
        w[on] = 1.0 / len(cards) / on.sum()
    return w


# ── out of fold ──────────────────────────────────────────────────────────────────────────────

def cross_fit(X, y, weight_fn, fold, lam=1e-4, upper=None, sd_floor=None, rows=None, folds=None):
    """(oof [R] float32, NaN outside `rows`; the read fitted on every row of `rows`): each fold's rows scored by
    the read fitted on the other folds' rows. `weight_fn(mask)` gives the row weights of a fitting set (a mask
    over all rows)."""
    rows = np.ones(len(y), bool) if rows is None else np.asarray(rows, bool)
    fold = np.asarray(fold)
    oof = np.full(len(y), np.nan, np.float32)
    for f in (np.unique(fold[rows]) if folds is None else folds):
        tr = rows & (fold != f)
        te = rows & (fold == f)
        if not te.any() or len(np.unique(np.asarray(y)[tr])) < 2:
            continue
        r = fit_rows(X, y, weight_fn(tr), tr, lam, upper, sd_floor)
        oof[te] = r.score(np.asarray(X)[te])
    return oof, fit_rows(X, y, weight_fn(rows), rows, lam, upper, sd_floor)


def choose_lambda(X, y, weight_fn, tr, val, misses, lambdas=LAMBDAS, upper=None, sd_floor=None, log=None):
    """The L2 strength of `lambdas` whose read fitted on `tr` has the fewest `misses(scores, val)` (a count, e.g.
    of cards missing a pass line on the validation rows `val`), then the lowest weighted validation loss; and
    each candidate's numbers."""
    table = []
    w_val = weight_fn(val)
    for lam in lambdas:
        r = fit_rows(X, y, weight_fn(tr), tr, lam, upper, sd_floor)
        s = r.score(X)
        loss = float((w_val[val] * np.clip(1 - np.asarray(y)[val] * s[val], 0, None) ** 2).sum())
        table.append({"lambda": lam, "val_misses": int(misses(s, val)), "val_loss": loss})
        if log:
            log("  L2 %.0e: validation misses %d, validation loss %.4f" % (lam, table[-1]["val_misses"], loss))
    best = min(table, key=lambda t: (t["val_misses"], t["val_loss"]))
    return best["lambda"], table


def card_misses(card, members, member_min, other_max, skip=None):
    """A ``misses`` function for ``choose_lambda``: the cards on the validation rows whose flagged share (score
    > 0) is below `member_min` (members, a per-card-id mask) or above `other_max` (the others), cards in `skip`
    (a per-card-id mask) aside."""
    def misses(s, val):
        n = 0
        for c in np.unique(card[val]):
            if skip is not None and skip[c]:
                continue
            f = float((s[val & (card == c)] > 0).mean())
            n += (f < member_min) if members[c] else (f > other_max)
        return n
    return misses


# ── measurement ──────────────────────────────────────────────────────────────────────────────

def member_scale(score, card, rows, members):
    """The factor that puts the member cards' mean of their median scores (on `rows`) at +1."""
    med = [np.median(score[rows & (card == c)]) for c in np.nonzero(members)[0] if (rows & (card == c)).any()]
    return float(1.0 / np.mean(med))


def card_stats(s):
    if len(s) == 0:
        return {"rows": 0, "flagged": None, "mean": None, "p05": None, "p95": None}
    return {"rows": int(len(s)), "flagged": float((s > 0).mean()), "mean": float(s.mean()),
            "p05": float(np.percentile(s, 5)), "p95": float(np.percentile(s, 95))}


def per_card(score, card, rows, vocab=None):
    """{card (name with `vocab`, else id): ``card_stats``} of the rows `rows`."""
    out = {}
    for c in np.unique(card[rows]):
        out[vocab[int(c)] if vocab else int(c)] = card_stats(score[rows & (card == c)])
    return out


def dprime(a, b):
    return float((a.mean() - b.mean()) / np.sqrt(0.5 * (a.var() + b.var()))) if len(a) and len(b) else None


def auc(pos, neg):
    """The probability a positive scores above a negative (ties half)."""
    if not len(pos) or not len(neg):
        return None
    allv = np.concatenate([pos, neg])
    order = allv.argsort(kind="mergesort")
    ranks = np.empty(len(allv))
    ranks[order] = np.arange(1, len(allv) + 1)
    sv = allv[order]
    i = 0
    while i < len(sv):                       # average ranks over ties
        j = i
        while j + 1 < len(sv) and sv[j + 1] == sv[i]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = (i + j + 2) / 2.0
        i = j + 1
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2.0) / (len(pos) * len(neg)))


def separation(score, y, rows):
    """Positives and negatives (y > 0 / y <= 0) of `rows`: counts, flagged (> 0) shares, above 0.5 / below
    -0.5, means, d' and AUC."""
    pos, neg = score[rows & (y > 0)], score[rows & (y <= 0)]

    def share(x):
        return float(np.mean(x)) if len(x) else None
    return {"pos": int(len(pos)), "neg": int(len(neg)), "pos_flagged": share(pos > 0), "neg_flagged": share(neg > 0),
            "pos_above_0.5": share(pos > 0.5), "neg_below_-0.5": share(neg < -0.5),
            "pos_mean": float(pos.mean()) if len(pos) else None, "neg_mean": float(neg.mean()) if len(neg) else None,
            "dprime": dprime(pos, neg), "auc": auc(pos, neg)}
