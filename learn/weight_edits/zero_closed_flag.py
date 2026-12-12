"""Zeroes the numeric projection's column of the ``match.closed_decklist`` input in a model checkpoint, so the
closed-decklist flag starts with no effect on a network trained only with open decklists (``docs/weight_map.md`` §9,
"zero_closed_flag").

    learn/.venv/bin/python learn/weight_edits/zero_closed_flag.py IN.pt OUT.pt [--run runs/<run>] [--decisions 512]
        [--text-table FILE]

`IN.pt` is a model checkpoint (``model.save_checkpoint``: a ``runs/latest/model.pt``, a run's ``ckpt/bc-final.pt``
or ``final-model.pt``); a learner state (``ckpt/rnad-*.pt``) is refused, as ``run.start_from`` refuses it. The
column is found by name in the checkpoint's own layout registry (its manifest ``hashes["registry"]``: the type
``match``'s ``num_at`` plus the slot's ``at``) and must be the same in ``src/featurize/registry.json``. Every
``num_proj`` of the checkpoint (the network's, an omniscient critic's) has the column zeroed. `OUT.pt` is the
same checkpoint with those columns zero and ``extra["base"]`` / ``extra["edit"]`` recording the edit; it is
what ``run.start_from`` takes.

Checks, each failing with a non-zero exit: the slot is in the registry; the column is not already zero; the
output's tensors, reloaded, equal the input's bit for bit but for that column; with ``--run`` (its ``tables/``
and ``episodes/selfplay/``; ``--text-table``, the text table of the run's vocab when the committed one has moved
on, e.g. ``git show <engine_commit>:bin/resources/embeddings/oracle_text.rmtb``) the output loads over the run's tables as ``run.start_from`` loads it, and on
`--decisions` recorded decisions (every one with the flag 0, checked) both networks give the same logits and
value bit for bit. The input is never written."""
import argparse
import glob
import json
import math
import os
import random
import sys

sys.path.insert(0, "learn")
import numpy as np
import torch

from rmlearn import episodes as E
from rmlearn import model as M
from rmlearn import spec as S

HERE = os.path.dirname(os.path.abspath(__file__))
REGISTRY = os.path.normpath(os.path.join(HERE, "..", "..", "src", "featurize", "registry.json"))
TYPE, SLOT = "match", "closed_decklist"
NUM_PROJ = "encoder.embed.num_proj.weight"


def fail(msg):
    print("zero_closed_flag: " + msg, file=sys.stderr)
    sys.exit(1)


def slot_position(registry_text, what):
    """(the slot's G column, its token type id, its position in a token's numeric slots) in a registry."""
    doc = json.loads(registry_text)
    types = [t for t in doc["token_types"] if t["name"] == TYPE]
    slots = [s for s in doc["numeric"] if s["type"] == TYPE and s["name"] == SLOT]
    if len(types) != 1 or len(slots) != 1:
        fail("%s has no numeric slot %s.%s" % (what, TYPE, SLOT))
    t, s = types[0], slots[0]
    if s["at"] >= t["num_capacity"]:
        fail("%s: %s.%s at %d is past the type's capacity %d" % (what, TYPE, SLOT, s["at"], t["num_capacity"]))
    return t["num_at"] + s["at"], t["id"], s["at"]


def flag_column(blob, path):
    """The slot's position, from the checkpoint's registry, the same in the committed registry."""
    with open(REGISTRY) as fp:
        now = slot_position(fp.read(), REGISTRY)
    held = blob["hashes"].get("registry")
    if not held:
        fail("%s carries no layout registry (a checkpoint made before model manifests)" % path)
    pos = slot_position(held, path + "'s registry")
    if pos != now:
        fail("%s.%s is G column %d in %s's registry but %d in %s" % (TYPE, SLOT, pos[0], path, now[0], REGISTRY))
    return pos


def projections(sd):
    """The names of the checkpoint's numeric projections (the network's and an omniscient critic's)."""
    return sorted(k for k in sd if k == NUM_PROJ or k.endswith("." + NUM_PROJ))


def zeroed(sd, names, col):
    """A copy of `sd` with column `col` of each of `names` zero (those tensors new); per name the old norm."""
    out, norms = dict(sd), {}
    for k in names:
        w = sd[k]
        if col >= w.shape[1]:
            fail("%s is %s, no column %d" % (k, tuple(w.shape), col))
        norms[k] = float(w[:, col].norm())
        if not w[:, col].any():
            fail("%s column %d (%s.%s) is already zero" % (k, col, TYPE, SLOT))
        t = w.clone()
        t[:, col] = 0
        out[k] = t
    return out, norms


def changes_outside(sd0, sd1, names, col):
    """Messages for every difference between the two state dicts other than column `col` of `names` going to 0."""
    bad = []
    if sd0.keys() != sd1.keys():
        bad.append("keys differ: %s" % sorted(set(sd0) ^ set(sd1)))
    for k in sorted(set(sd0) & set(sd1)):
        a, b = sd0[k], sd1[k]
        if a.dtype != b.dtype or a.shape != b.shape:
            bad.append("%s: %s %s became %s %s" % (k, a.dtype, tuple(a.shape), b.dtype, tuple(b.shape)))
            continue
        if k not in names:
            if not torch.equal(a, b):
                bad.append("%s changed" % k)
            continue
        keep = torch.ones(a.shape[1], dtype=torch.bool)
        keep[col] = False
        if not torch.equal(a[:, keep], b[:, keep]):
            bad.append("%s: columns other than %d changed" % (k, col))
        if b[:, col].any():
            bad.append("%s column %d is not zero" % (k, col))
    return bad


def sample_steps(run, n, seed):
    """[(Episode, [steps])] of about `n` decisions from the run's recorded self-play episodes, seeded."""
    files = sorted(glob.glob(os.path.join(run, "episodes", "selfplay", "*.rmtraj")))
    if not files:
        fail("%s has no episodes/selfplay/*.rmtraj" % run)
    random.Random(seed).shuffle(files)
    out, total = [], 0
    for f in files:
        if total >= n:
            break
        ep = E.read_episode(f)
        steps = list(range(min(ep.steps, n - total)))
        out.append((ep, steps))
        total += len(steps)
    return out


@torch.no_grad()
def compare_outputs(base, edited, run, n, seed, type_id, slot):
    """(decisions, match tokens seen, failures): both networks' logits and value on recorded decisions, and the
    flag's value in every match token of them."""
    bad, decisions, flagged = [], 0, 0
    for ep, steps in sample_steps(run, n, seed):
        for i in range(0, len(steps), 32):
            x = E.expand([(ep, s) for s in steps[i:i + 32]])
            match = x["tok_mask"] & (x["tok_type"] == type_id)
            flagged += int(match.sum())
            if x["tok_num"][match][:, slot].any():
                bad.append("%s: a decision with %s.%s set" % (ep.name, TYPE, SLOT))
            inputs = [torch.from_numpy(np.ascontiguousarray(x[k])) for k in E.INPUTS]
            o0, o1 = base(*inputs, aux=False), edited(*inputs, aux=False)
            mask = inputs[E.INPUTS.index("act_mask")]
            if not torch.equal(o0["logits"][mask], o1["logits"][mask]) or not torch.equal(o0["value"], o1["value"]):
                bad.append("%s steps %d-%d: outputs differ" % (ep.name, steps[i], steps[min(i + 32, len(steps)) - 1]))
            decisions += len(mask)
    return decisions, flagged, bad


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("checkpoint", help="a model checkpoint (model.save_checkpoint)")
    ap.add_argument("out", help="the edited checkpoint (a new path)")
    ap.add_argument("--run", help="a run directory whose tables/ and episodes/selfplay/ check the outputs")
    ap.add_argument("--decisions", type=int, default=512, help="recorded decisions compared (with --run)")
    ap.add_argument("--text-table", help="the run's text table (default: the tables' own, else the committed one)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if os.path.exists(args.out) and os.path.samefile(args.out, args.checkpoint):
        fail("the output is the input; write the edit to a new path")
    blob = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if "learner" in blob:
        fail("%s is a learner state; give a model checkpoint (what run.start_from loads)" % args.checkpoint)
    if not {"config", "hashes", "state_dict"} <= blob.keys():
        fail("%s is not a model checkpoint (config, hashes, state_dict)" % args.checkpoint)
    col, type_id, slot = flag_column(blob, args.checkpoint)
    sd0 = blob["state_dict"]
    names = projections(sd0)
    if not names:
        fail("%s has no %s" % (args.checkpoint, NUM_PROJ))
    sd1, norms = zeroed(sd0, names, col)
    for k in names:
        print("%s[:, %d] (%s.%s): norm %.4f -> %.4f (fresh init about %.2f)"
              % (k, col, TYPE, SLOT, norms[k], float(sd1[k][:, col].norm()), math.sqrt(sd0[k].shape[0] / 8.0)))

    extra = dict(blob.get("extra") or {})
    extra["base"] = os.path.abspath(args.checkpoint)
    extra["edit"] = {"kind": "zero_closed_flag", "slot": "%s.%s" % (TYPE, SLOT), "column": col, "tensors": names,
                     "old_norms": norms}
    out = dict(blob, state_dict=sd1, extra=extra)
    tmp = args.out + ".tmp"
    torch.save(out, tmp)
    os.replace(tmp, args.out)
    print("wrote %s" % args.out)

    back = torch.load(args.out, map_location="cpu", weights_only=True)
    bad = changes_outside(sd0, back["state_dict"], names, col)
    if back["config"] != blob["config"] or back["hashes"] != blob["hashes"]:
        bad.append("config or hashes changed")
    if bad:
        fail("check failed:\n  " + "\n  ".join(bad))
    print("check: reloaded, %d tensors, only column %d of %s changed" % (len(sd0), col, ", ".join(names)))

    if not args.run:
        print("outputs not compared (no --run)")
        return
    torch.set_num_threads(8)
    tables = S.load_tables(os.path.join(args.run, "tables"), args.text_table)
    base = M.load_checkpoint(args.checkpoint, tables).eval()
    edited = M.load_checkpoint(args.out, tables).eval()
    decisions, tokens, bad = compare_outputs(base, edited, args.run, args.decisions, args.seed, type_id, slot)
    if not tokens:
        bad.append("no match token in the sampled decisions (the comparison does not reach the column)")
    if bad:
        fail("output check failed:\n  " + "\n  ".join(bad[:20]))
    print("check: %d recorded decisions of %s (%d match tokens, %s.%s 0 in all): logits and value bit-identical"
          % (decisions, args.run, tokens, TYPE, SLOT))


if __name__ == "__main__":
    main()
