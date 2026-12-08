"""The weight-edit toolset: what a direct edit of a network's weights needs, for any run, base network and
output directory (``docs/weight_map.md`` §9 "The toolset").

Modules, each importing ``lab`` (the run's tables, labels and recorded decisions):

- ``wedit.select``: which menu rows, decisions and tokens an edit is about — selectors by card, card category
  and scenario (step, whose turn, the stack, the menu), parsed from command-line specs;
- ``wedit.collect``: recorded decisions sampled (enriched for a selector, split by match) and the network's
  states on them — the pointer head's inputs and pre-activations per row, the feed-forward units and the
  attention heads at the selected tokens;
- ``wedit.reads``: linear reads (squared hinge, a band, card-balanced or group-balanced weights) fitted with
  out-of-fold scores by match, and their placement of every card;
- ``wedit.locate``: the weights associated with a selector (embedding rows, pointer-head units, feed-forward
  units, attention heads, idle units), as JSON and markdown;
- ``wedit.install``: smoothed-step unit pairs on idle pointer-head units, an embedding shift of one card's id
  row under side-effect penalties, a low-rank query / key addition in one attention layer;
- ``wedit.checks``: an edited network against its base (policy KL, argmax and value change, untouched rows),
  the weight difference restricted to the intended tensors and units, reload, saving and export.

``lab`` reads its run when first imported, so choose it before importing those modules::

    import wedit
    wedit.use_run("runs/pointer-links-12h-2", out="runs/weight-edits/my-edit")
    from wedit import select, collect, reads, locate, install, checks

The command-line entry point is ``learn/weight_edits/locate.py``."""
import os
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
if "learn" not in sys.path:
    sys.path.insert(0, "learn")


def use_run(run=None, out=None, edit=None):
    """Selects the run directory, the output directory and the edit file (a path, or "" for none) that ``lab``
    loads; arguments left None keep the environment's value or ``lab``'s default. Must precede the first import
    of ``lab``; raises when ``lab`` is already loaded with other values."""
    want = {"WEDIT_RUN": run, "WEDIT_OUT": out, "WEDIT_EDIT": edit}
    if "lab" in sys.modules:
        lab = sys.modules["lab"]
        have = {"WEDIT_RUN": lab.RUN, "WEDIT_OUT": lab.OUT, "WEDIT_EDIT": lab.EDIT_FILE}
        bad = [k for k, v in want.items() if v is not None and v != have[k]]
        if bad:
            raise RuntimeError("lab is already loaded with %s" % ", ".join("%s=%s" % (k, have[k]) for k in bad))
        return
    for k, v in want.items():
        if v is not None:
            os.environ[k] = v
