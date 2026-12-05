"""The standard checks of an edited network against its base (``docs/weight_map.md`` §9, "how an edit is made and
checked", step 1), and saving it.

    cmp = compare(base, edited, collect.decision_batches(st, held_out), selector)
    summary(cmp)                     # policy KL, argmax and value change inside / outside the selection,
                                     # the rows outside it that moved, the selected rows' logit change
    diff = weight_diff(base, edited) # per tensor: changed entries, largest change, changed indices per axis
    unexpected(diff, {"pointer.fc1.weight": (0, units), "pointer.fc1.bias": (0, units),
                      "pointer.fc2.weight": (1, units)})          # [] when nothing else changed
    reload_check(path, edited, batches)                            # max |output difference| after reloading
    paths = save(edited, sd, name, note, base=base_path)           # lab.save_edit: <OUT>/<name>.pt, .ts.pt

``compare`` runs both networks' own forwards (``net(...)``), so it measures the realised edit, whatever the
installing code assumed."""
import numpy as np
import torch

import lab
from lab import E


def kl(lp0, lp1, mask):
    p = lp0.exp()
    return torch.where(mask, p * (lp0 - lp1), torch.zeros_like(p)).sum(-1)


@torch.no_grad()
def compare(base, edited, batches, selector=None):
    """Over `batches` ((inputs, Batch, ...) tuples, as ``collect.decision_batches`` yields): per row ``delta``
    (edited logit minus base), ``base_logit``, ``sel`` (the selector's rows), ``category``, ``card``; per
    decision ``kl`` (base ‖ edited), ``argmax_changed``, ``dvalue``, ``value_identical``, ``dec_sel``, ``dec``
    maps rows to decisions."""
    rows, decs = {}, {}
    n = 0
    for item in batches:
        inputs, b = item[0], item[1]
        o0, o1 = base(*inputs, aux=False), edited(*inputs, aux=False)
        mask = inputs[E.INPUTS.index("act_mask")]
        lp0 = torch.log_softmax(o0["logits"].float(), -1)
        lp1 = torch.log_softmax(o1["logits"].float(), -1)
        m = mask.numpy()
        di, ri = np.nonzero(m)
        sel = selector.rows(b) if selector is not None else np.zeros(m.shape, bool)
        dsel = selector.decisions(b) if selector is not None else np.zeros(len(m), bool)
        r = {"delta": (o1["logits"] - o0["logits"])[di, ri].numpy(), "base_logit": o0["logits"][di, ri].numpy(),
             "sel": sel[di, ri], "category": b.rows["category"][di, ri], "card": b.rows["card"][di, ri], "dec": di + n}
        a0 = torch.where(mask, o0["logits"], torch.full_like(o0["logits"], -1e30)).argmax(-1)
        a1 = torch.where(mask, o1["logits"], torch.full_like(o1["logits"], -1e30)).argmax(-1)
        d = {"kl": kl(lp0, lp1, mask).numpy(), "argmax_changed": (a0 != a1).numpy(),
             "dvalue": (o1["value"] - o0["value"]).numpy(),
             "value_identical": (o1["value"] == o0["value"]).numpy(), "dec_sel": dsel}
        for k, v in r.items():
            rows.setdefault(k, []).append(np.asarray(v))
        for k, v in d.items():
            decs.setdefault(k, []).append(np.asarray(v))
        n += len(m)
    out = {k: np.concatenate(v) for k, v in list(rows.items()) + list(decs.items())}
    return out


def summary(cmp, moved=0.25):
    """The comparison's numbers: decisions with and without a selected row (mean KL, argmax changes, mean
    |value change|, value bit-identical share); rows outside the selection moved by more than `moved` and their
    largest change; the selected rows' mean, min and max change."""
    def part(m):
        if not m.any():
            return None
        return {"decisions": int(m.sum()), "kl_mean": float(cmp["kl"][m].mean()), "kl_max": float(cmp["kl"][m].max()),
                "argmax_changed": float(cmp["argmax_changed"][m].mean()),
                "value_abs_mean": float(np.abs(cmp["dvalue"][m]).mean()),
                "value_identical": float(cmp["value_identical"][m].mean())}
    has_sel = np.zeros(len(cmp["kl"]), bool)
    has_sel[cmp["dec"][cmp["sel"]]] = True
    out = {"with_selected_rows": part(has_sel), "without_selected_rows": part(~has_sel)}
    rest = ~cmp["sel"]
    dr = cmp["delta"][rest]
    out["rows_outside"] = {"rows": int(rest.sum()), "moved_share": float((np.abs(dr) > moved).mean()) if len(dr) else None,
                           "moved_rows": int((np.abs(dr) > moved).sum()),
                           "max_abs": float(np.abs(dr).max()) if len(dr) else None, "threshold": moved}
    ds = cmp["delta"][cmp["sel"]]
    out["selected_rows"] = None if not len(ds) else {"rows": int(len(ds)), "mean": float(ds.mean()), "min": float(ds.min()),
                                                     "max": float(ds.max())}
    return out


def within(cmp, target, tol=1.0):
    """The share of selected rows whose logit change is within `tol` of `target`."""
    ds = cmp["delta"][cmp["sel"]]
    return float((np.abs(ds - target) <= tol).mean()) if len(ds) else None


def weight_diff(base, edited):
    """{tensor name: {"changed", "max_abs", "indices": {axis: [indices with a change]}}} of every changed tensor
    of the two networks' state dicts."""
    s0, s1 = base.state_dict(), edited.state_dict()
    out = {}
    for k, v0 in s0.items():
        v1 = s1[k]
        if v0.dtype == torch.bool or not torch.is_floating_point(v0):
            if not torch.equal(v0, v1):
                out[k] = {"changed": int((v0 != v1).sum()), "max_abs": None, "indices": {}}
            continue
        ch = v0 != v1
        if ch.any():
            nz = torch.nonzero(ch)
            out[k] = {"changed": int(ch.sum()), "max_abs": float((v1 - v0).abs().max()),
                      "indices": {ax: sorted(set(nz[:, ax].tolist())) for ax in range(nz.shape[1])}}
    return out


def unexpected(diff, allowed):
    """The changes outside `allowed` ({tensor: (axis, [indices]) or None for any change}), as messages."""
    bad = []
    for k, d in diff.items():
        if k not in allowed:
            bad.append("%s: %d entries changed" % (k, d["changed"]))
            continue
        if allowed[k] is None:
            continue
        ax, idx = allowed[k]
        extra = sorted(set(d["indices"].get(ax, [])) - set(idx))
        if extra:
            bad.append("%s: axis %d indices %s changed" % (k, ax, extra[:10]))
    return bad


@torch.no_grad()
def reload_check(path, net, batches):
    """Max |difference| of logits (real rows) and value between `net` and the network reloaded from `path`."""
    net2, _ = lab.load_model(path)
    worst = 0.0
    for item in batches:
        inputs = item[0]
        a, c = net(*inputs, aux=False), net2(*inputs, aux=False)
        m = inputs[E.INPUTS.index("act_mask")]
        worst = max(worst, float((a["logits"] - c["logits"])[m].abs().max()), float((a["value"] - c["value"]).abs().max()))
    return worst


def save(net, sd, name, note, base=None):
    """``lab.save_edit``: ``<OUT>/<name>.pt`` and its TorchScript export, `note` in the metadata."""
    return lab.save_edit(net, sd, name, note, base=base)
