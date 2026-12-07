"""The deck designation manifest: which pool decks are held out of training.

Every playable deck is a file of the pool ``bin/resources/decks/league/`` (the directory keeps its old
name; a deck's path never changes when its designation does). The manifest
``bin/resources/decks/designation.json``, ``{"heldout": [stems]}``, names the held-out decks (never
trained on: the generalisation test); every other pool deck is in the training league. A rotation is
an edit of the manifest alone (``tools/onboard/onboard.py designate``).

    held = held_out(bin_dir)          # {"boros_aggro", ...}
    pool_decks(bin_dir)               # every pool stem, sorted
"""

import json
import os


def manifest_path(bin_dir):
    return os.path.join(bin_dir, "resources", "decks", "designation.json")


def held_out(bin_dir):
    """The manifest's held-out stems (a set): empty for an engine directory with no manifest (a test's
    fake one; the repository's is checked by the gate's vocab tier, ``onboard.py check``), ValueError
    for a malformed one."""
    path = manifest_path(bin_dir)
    if not os.path.exists(path):
        return set()
    try:
        with open(path, encoding="utf-8") as fp:
            held = json.load(fp)["heldout"]
    except (OSError, ValueError, KeyError, TypeError) as err:
        raise ValueError("the designation manifest %s: %s" % (path, err)) from None
    if not isinstance(held, list) or not all(isinstance(s, str) and s and "/" not in s for s in held):
        raise ValueError("the designation manifest %s: heldout is a list of deck stems" % path)
    return set(held)


def pool_decks(bin_dir):
    """Every deck stem of the pool ``resources/decks/league/``, sorted."""
    root = os.path.join(bin_dir, "resources", "decks", "league")
    return sorted(fn[:-3] for fn in os.listdir(root) if fn.endswith(".dk")) if os.path.isdir(root) else []
