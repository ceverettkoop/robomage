"""What the weight-edit scripts share: the snapshot they edit, its tables and labels, the recorded
decisions they read, and the decoding of a batch's context and menu rows.

Run every script from the repository root with the learner's venv:
``learn/.venv/bin/python learn/weight_edits/<script>.py``. Tracked: the scripts and ``hold2.json``.
Untracked (``runs/`` is git-ignored): datasets, fitted units, edited networks and logs, under ``OUT``.

The run, the output directory and the edit file are read from the environment when this module is first
imported (``wedit.use_run`` sets them): ``WEDIT_RUN`` (default ``runs/pointer-links-12h-2``), ``WEDIT_OUT``
(default ``runs/weight-edits/hold2``) and ``WEDIT_EDIT`` (default ``hold2.json`` beside this file; an empty
value loads no edit file and ``EDIT`` is ``{}``). Worker processes started with ``spawn`` inherit them."""
import glob
import json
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
RUN = os.environ.get("WEDIT_RUN", "runs/pointer-links-12h-2")
OUT = os.environ.get("WEDIT_OUT", "runs/weight-edits/hold2")
EDIT_FILE = os.environ.get("WEDIT_EDIT", os.path.join(HERE, "hold2.json"))
EDIT = json.load(open(EDIT_FILE)) if EDIT_FILE else {}

tables = S.load_tables(RUN + "/tables")
spec = json.load(open(RUN + "/tables/spec.json"))
manifest = json.load(open(RUN + "/tables/manifest.json"))
VOCAB = {int(i): n for i, n in manifest["vocab"]}
CARD_ID = {n: i for i, n in VOCAB.items()}
ENUMS = spec["enums"]
TYPES = {t["name"]: t for t in spec["token_types"]}
T_TURN, T_STACK, T_MENU, T_OBJ = (TYPES[n]["id"] for n in ("turn", "stack", "menu", "object"))
CCOLS = spec["card_tables"]["card"]["columns"]
ACOLS = spec["card_tables"]["ability"]["columns"]
PCOLS = spec["card_tables"]["part"]["columns"]
ABILITIES_PER_CARD = 16
N_CARDS = tables.card.shape[0]              # the last row is the none row

# The turn token's step slot decodes to an index of this enum.
STEP = {name: i for i, name in enumerate(ENUMS["step"])} if "step" in ENUMS else {}
# A player-rel slot decodes to 0 none, 1 self, 2 opponent.
SELF, OPPONENT = 1, 2


def catslot(type_name, slot):
    """(column, offset) of a categorical slot; its value is ``tok_cat[..., column] - offset - 1``."""
    for s in TYPES[type_name]["categorical"]:
        if s["name"] == slot:
            return s["col"], s["offset"]
    raise KeyError((type_name, slot))


def numslot(type_name, slot):
    """The position of a numeric slot in ``tok_num``."""
    for s in TYPES[type_name]["numeric"]:
        if s["name"] == slot:
            return s["at"]
    raise KeyError((type_name, slot))


def load_model(path=None):
    """(network in eval mode, the learner state it came from). `path`: a learner checkpoint of the run
    (default its final one) or a network saved by ``save_edit``."""
    src = path or RUN + "/ckpt/rnad-final.pt"
    blob = torch.load(src, map_location="cpu", weights_only=False)
    if "learner" not in blob:
        return M.load_checkpoint(src, tables).eval(), blob["extra"]
    sd = blob["learner"]
    net = M.RMNet(M.ModelConfig.from_dict(sd["model_config"]), tables)
    net.load_state_dict(M.checkpoint_state(sd["hashes"], sd["model"], tables, src))
    return net.eval(), sd


def recent_files(n, seed=0, last=6000):
    """`n` of the run's `last` newest self-play episodes, in a seeded order."""
    files = glob.glob(RUN + "/episodes/selfplay/*.rmtraj")
    files.sort(key=os.path.getmtime)
    files = files[-last:]
    random.Random(seed).shuffle(files)
    return files[:n]


def decode(x):
    """A padded batch's per-decision context and per-row labels (numpy).

    Context: ``step`` (index of the step enum), ``active`` and ``priority`` (player-rel), ``mandatory``,
    ``stack`` (the number of stack tokens). Rows: ``category`` and ``type`` (enum indices), ``card``
    (the row's card id, -1 none), ``mask``."""
    tt, tc, mask = x["tok_type"], x["tok_cat"], x["tok_mask"]
    bi = np.arange(tt.shape[0])
    turn_pos = np.argmax((tt == T_TURN) & mask, 1)

    def cat(type_name, slot, pos):
        col, off = catslot(type_name, slot)
        if pos.ndim == 2:
            return tc[bi[:, None], pos, col] - off - 1
        return tc[bi, pos, col] - off - 1

    ctx = {"step": cat("turn", "step", turn_pos), "active": cat("turn", "active_rel", turn_pos),
           "priority": cat("turn", "priority_rel", turn_pos), "mandatory": cat("turn", "mandatory", turn_pos),
           "stack": ((tt == T_STACK) & mask).sum(1)}
    at = x["act_tok"]
    rows = {"category": cat("menu", "category", at), "type": cat("menu", "type", at),
            "card": x["tok_card"][bi[:, None], at, 0], "mask": x["act_mask"]}
    return ctx, rows


def ability_has(column):
    """Per ability row: the named ability-table column is set."""
    return tables.ability[:, ACOLS.index(column)] > 0


def draw_abilities():
    """Per ability row: the ability, or one of its parts, draws cards."""
    out = ability_has("category=Draw").copy()
    for p in np.nonzero(tables.part[:, PCOLS.index("category=Draw")] > 0)[0]:
        a = int(tables.part_ability[p])
        if 0 <= a < len(out):
            out[a] = True
    return out


def card_any(per_ability):
    """Per card id: any of the card's abilities is set in `per_ability`."""
    k = ABILITIES_PER_CARD
    return np.array([bool(per_ability[c * k:(c + 1) * k].any()) for c in range(N_CARDS)])


def card_type(name):
    """Per card id: the card has the named card type."""
    return tables.card[:, CCOLS.index("types:" + name)] > 0


def save_edit(net, sd, name, note, base=None):
    """An edited network as ``OUT/<name>.pt`` and its TorchScript export ``OUT/<name>.ts.pt`` (playable
    as ``nn:<path>``); `note` (a dict: what was changed and how) is kept in the checkpoint's metadata,
    `base` (default the run's final checkpoint) as the network it was edited from."""
    from rmlearn import export as X
    os.makedirs(OUT, exist_ok=True)
    out = os.path.join(OUT, name)
    M.save_checkpoint(net, out + ".pt", {"version": int(sd["policy_version"]), "learner_steps": int(sd["learner_steps"]),
                                         "policy_version": int(sd["policy_version"]),
                                         "base": base or RUN + "/ckpt/rnad-final.pt", "edit": note})
    return X.export_policy(net, out, version=int(sd["policy_version"]), formats=("ts",))
