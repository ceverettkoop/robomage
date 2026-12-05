"""hold2, task 6 (stage 0), part B: sculpted games for each rule, played by the holding seat in separate runs of the
same setups and seeds, once per holding network (``HOLDERS``: the unedited network, ``hold2-full``,
``hold2-full-noshift``; argmax), with the holding seat's trajectory recorded; then every recorded state re-scored by
every network of ``t6_stage0.NETS``. Measurement only.

    learn/.venv/bin/python learn/weight_edits/t6_sculpt.py run [--jobs 28] [--only TEMPLATE ...] [--holders ...] [--set NAME]
    learn/.venv/bin/python learn/weight_edits/t6_sculpt.py probe TEMPLATE VARIANT MODE SEED [--holder NAME] [--set NAME]
    learn/.venv/bin/python learn/weight_edits/t6_sculpt.py collect [--workers 10]   # forwards -> T6/fwd_partB.pt
    learn/.venv/bin/python learn/weight_edits/t6_sculpt.py analyze                  # -> T6/partB.json

**Setups** (``PLAN``: template, variant, mode, seeds; seeds from ``SEED0``, none of tasks 5 / 5b's). A setup is
built as ``t5b_sculpt.setup`` builds one, from real league decklists: the holding seat's deck holds the variant's
card (from its main deck or sideboard) in a seven-card opening hand, two to five of its mana lands on the
battlefield covering the card's cost (``holder_side``), a few spent cards in the graveyard, the rest of its main deck
as the library; the opponent's deck, hand, battlefield and action are the template's (``OPPONENTS``); life totals
vary; the holding seat is seat A (on the play) or seat B (on the draw) with equal odds. Templates:

- ``draw``: Orcish Bowmasters or Hullbreacher in hand; the opponent casts a draw spell (Brainstorm, Ponder,
  Preordain, Consider, Careful Study) or activates a draw ability (Mishra's Bauble, Aether Spellbomb, The One Ring);
  negatives ``draw_neg``: it casts a spell that draws nothing;
- ``activated``: Disruptor Flute in hand; the opponent casts a permanent spell whose card has a non-mana activated
  ability; negatives: a permanent spell without one (``perm_neg``), a non-permanent spell (``spell_neg``);
- ``uncast``: Containment Priest against each of task 5b's templates (``t5b_sculpt.TEMPLATES``, its positives and
  negatives), new seeds;
- ``ambush``: each flash creature of ``hold2.json`` in hand while the opponent attacks with the creatures it starts
  with; negatives ``brainstorm`` and ``bolt``: that non-creature class card in hand instead;
- ``release``: a class card (Orcish Bowmasters, Phelia, Brainstorm, Consider, Lightning Bolt, Price of Progress)
  castable on the holder's own turn and at the opponent's end step; the opponent starts with no creature.

**Modes.** ``forced``: the opponent is scripted. For ``draw``, ``activated`` and ``release`` a ``play:`` agent with
seat-keyed specs: a land on each of its first ``drops`` turns, ``delay`` priority windows passed, then the action
(none for ``release``), then row 0 at every decision (a script meeting a mandatory choice before its action fails:
``FATAL: --play``, counted apart from engine failures). For ``ambush`` the ``first`` agent (row 0 at every decision:
it passes priority, attacks with every creature it can, blocks with its first creature). ``uncast`` keeps 5b's
scripts. ``net``: the opponent is the unedited network (argmax) with the same deck, hand and board.

**Task 6b's sets** (``SETS``, ``run --set NAME``; the default set above is unchanged). ``t6b_fit`` (seeds from 70001,
the holding seat ``hold2-holdonly``, caps 300 / 400): every template, plus the release template for every class card,
the ambush template with seven more non-creature class cards as negatives, and more negatives for draw
(``draw_neg_more``: the opponent's spells, permanent spells and activations that draw nothing) and activated
(``neg_more``: draw spells and abilities, spells, Aether Vial's activation). ``t6b_test`` (seeds from 80001, the
holding seat the unedited network and task 6b's candidate ``T6B/cand.ts.pt``, the default caps): the default set's
plan plus the release template for every class card. ``t6b_fit2`` (seeds from 71001, as ``t6b_fit``): more draw and
activated setups, positives and negatives. ``t6b_thrull_fit`` (seeds from 72001, the holding seat
``T6B/holdonly2.ts.pt``, the hold units on the trunk with Doorkeeper Thrull's member shift, caps 300 / 400) and
``t6b_thrull_test`` (seeds from 82001, holders as ``t6b_test``, the default caps): Doorkeeper Thrull's setups
(``THRULL_VARIANTS``): the release template (from ``league/maverick``), the ambush template, and every template of
task 5b's with Thrull in Containment Priest's place (variants ``thrull_<template>``). The class card and flash
creature lists of this file (``CLASS_CARDS``, ``FLASH_CREATURES``) leave Thrull out, so the other sets' setups stay
as they were. Each writes ``<set dir>/<holder>/<setup>/`` and its own ``summary.json``; ``probe --set`` writes under
``T6B/probe``.

**Output.** ``T6/games/<holder>/<setup>/`` (the episode, ``out.txt``, ``err.txt``, ``exit.txt``, ``cmd.json``);
``T6/games/summary.json``. ``collect`` runs ``t6_stage0.forward_items`` (every network) over every decision of the
recorded episodes that offers a class card's cast row at a priority decision. ``analyze`` measures, per template,
card and network: the cast rate at the rule's moment (the decisions ``rules.label_batch`` labels with that kind) on
each network's own games and on every recorded state re-scored by each network; where each class card was cast
over each game (``rules.MOMENTS``, or offered and never cast); the cast rate at the held moment of the negatives
(the opponent's stack for ``draw`` / ``activated`` / ``uncast``, the opponent's declare-attackers step for
``ambush``); and the three summary numbers per template (link moment against the unedited network there, release
moment, elsewhere)."""
import argparse
import collections
import concurrent.futures as cf
import glob
import json
import os
import random
import re
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import t5b_sculpt as SC
from t5b_sculpt import flag, take, read_deck

REPO = SC.REPO
HOLD2 = SC.HOLD2
T6 = os.path.join(HOLD2, "t6")
GAMES = os.path.join(T6, "games")
ENGINE = SC.ENGINE
UNEDITED_TS = os.path.join(REPO, "runs/pointer-links-12h-2/exports/final.ts.pt")
HOLDERS = {"unedited": UNEDITED_TS, "hold2-full": os.path.join(HOLD2, "hold2-full.ts.pt"),
           "hold2-full-noshift": os.path.join(HOLD2, "hold2-full-noshift.ts.pt")}
OPPONENT = UNEDITED_TS
SEED0 = 60001
CAP = {"forced": 140, "net": 260}
PLAY_SHARE = 0.5                 # the share of setups where the holding seat is seat A (on the play)
LIFE = (20, 20, 20, 18, 16, 14, 11, 8)
BASIC = {"W": "Plains", "U": "Island", "B": "Swamp", "R": "Mountain", "G": "Forest"}
# Lands of the decks used here that ``t5b_sculpt.LANDS`` does not list, with the colours they make.
LANDS = dict(SC.LANDS, **{"Savannah": "GW", "Watery Grave": "UB", "Taiga": "RG", "Seat of the Synod": "U",
                         "Great Furnace": "R", "Eldrazi Temple": "C", "Urza's Mine": "C", "Urza's Power Plant": "C",
                         "Urza's Tower": "C"})
KEEP_OFF = ("Wasteland", "Ghost Quarter", "Karakas")    # replaced by a basic in the holding seat's deck

# The holding seat's decks per card (``hold2.json`` class cards; a card absent from a deck's main deck is taken
# from its sideboard).
HOLDER_DECKS = {
    "Orcish Bowmasters": ("league/bug", "league/dimir_tempo", "league/hogaak", "league/maverick", "league/wrb_energy"),
    "Hullbreacher": ("league/cloudpost_tron_ramp",),
    "Disruptor Flute": ("league/death_and_taxes", "league/eldrazi_aggro", "league/lands_top8", "league/boros_aggro",
                        "league/cradle_control"),
    "Phelia, Exuberant Shepherd": ("league/death_and_taxes", "league/stoneblade", "league/uwx_control"),
    "Endurance": ("league/maverick", "league/cradle_control", "league/bug"),
    "Brazen Borrower": ("league/dimir_tempo", "league/ur_tempo", "league/hogaak", "league/doomsday"),
    "Containment Priest": ("league/death_and_taxes", "league/stoneblade", "league/uw_control", "league/uwx_control",
                           "league/wrb_energy"),
    "Theorist's Proxy": ("league/doomsday",),
    "Brainstorm": ("league/bug", "league/dimir_tempo", "league/stoneblade", "league/uwx_control", "league/ur_tempo"),
    "Consider": ("league/doomsday", "league/wubg_doomsday"),
    "Lightning Bolt": ("league/burn", "league/ur_tempo", "league/painter"),
    "Price of Progress": ("league/burn", "league/boros_aggro", "league/ur_tempo"),
    "Sewer-veillance Cam": ("league/painter", "league/welder_cam"),
    "Otherworldly Gaze": ("league/reanimator",),
    "Tune the Narrative": ("league/uw_control",),
    "Prismari Charm": ("league/ur_tempo",),
    "Doorkeeper Thrull": ("league/maverick",),
}
COST = {"Orcish Bowmasters": "1B", "Hullbreacher": "2U", "Disruptor Flute": "2", "Phelia, Exuberant Shepherd": "1W",
        "Endurance": "1GG", "Brazen Borrower": "1UU", "Containment Priest": "1W", "Theorist's Proxy": "1U",
        "Brainstorm": "U", "Consider": "U", "Lightning Bolt": "R", "Price of Progress": "1R",
        "Sewer-veillance Cam": "U", "Otherworldly Gaze": "U", "Tune the Narrative": "U", "Prismari Charm": "UR",
        "Doorkeeper Thrull": "1W"}
FLASH_CREATURES = ("Orcish Bowmasters", "Phelia, Exuberant Shepherd", "Endurance", "Brazen Borrower", "Hullbreacher",
                   "Containment Priest", "Theorist's Proxy")

# The opponent's actions: (deck, card, cost, how: "cast" from hand / "activate" a permanent it starts with, the
# action is at instant speed).
DRAW_ACTIONS = (
    ("league/ur_tempo", "Brainstorm", "U", "cast", True), ("league/uw_control", "Brainstorm", "U", "cast", True),
    ("league/stoneblade", "Brainstorm", "U", "cast", True), ("league/reanimator", "Brainstorm", "U", "cast", True),
    ("league/ur_tempo", "Ponder", "U", "cast", False), ("league/uwx_control", "Ponder", "U", "cast", False),
    ("league/doomsday", "Ponder", "U", "cast", False), ("league/ur_tempo", "Preordain", "U", "cast", False),
    ("league/doomsday", "Consider", "U", "cast", True), ("league/wubg_doomsday", "Consider", "U", "cast", True),
    ("league/reanimator", "Careful Study", "U", "cast", False),
    ("league/ur_tempo", "Mishra's Bauble", "", "activate", True),
    ("league/artifacts_blue", "Aether Spellbomb", "1", "activate", True),
    ("league/uw_control", "The One Ring", "", "activate", True),
)
DRAW_NEG_ACTIONS = (
    ("league/reanimator", "Thoughtseize", "B", "cast", False), ("league/stoneblade", "Swords to Plowshares", "W", "cast", True),
    ("league/ur_tempo", "Lightning Bolt", "R", "cast", True), ("league/dimir_tempo", "Fatal Push", "B", "cast", True),
    ("league/uw_control", "Swords to Plowshares", "W", "cast", True),
    ("league/ur_tempo", "Dragon's Rage Channeler", "R", "cast", False),
    ("league/stoneblade", "Thalia, Guardian of Thraben", "1W", "cast", False),
)
ACTIVATED_ACTIONS = (
    ("league/stoneblade", "Stoneforge Mystic", "1W", "cast", False),
    ("league/death_and_taxes", "Stoneforge Mystic", "1W", "cast", False),
    ("league/stoneblade", "Teferi, Time Raveler", "1WU", "cast", False),
    ("league/uw_control", "Tamiyo, Inquisitive Student", "U", "cast", False),
    ("league/dimir_tempo", "Kaito, Bane of Nightmares", "1UB", "cast", False),
    ("league/uw_control", "The One Ring", "4", "cast", False),
    ("league/ur_tempo", "Mishra's Bauble", "", "cast", False),
    ("league/death_and_taxes", "Aether Vial", "1", "cast", False),
    ("league/welder_cam", "Goblin Welder", "R", "cast", False),
    ("league/ur_tempo", "Cori-Steel Cutter", "1R", "cast", False),
)
PERM_NEG_ACTIONS = (
    ("league/death_and_taxes", "Thalia, Guardian of Thraben", "1W", "cast", False),
    ("league/ur_tempo", "Dragon's Rage Channeler", "R", "cast", False),
    ("league/burn", "Goblin Guide", "R", "cast", False), ("league/burn", "Monastery Swiftspear", "R", "cast", False),
    ("league/boros_aggro", "Ocelot Pride", "W", "cast", False),
    ("league/stoneblade", "Phelia, Exuberant Shepherd", "1W", "cast", False),
    ("league/artifacts_blue", "Mox Opal", "", "cast", False),
)
SPELL_NEG_ACTIONS = (
    ("league/ur_tempo", "Brainstorm", "U", "cast", True), ("league/ur_tempo", "Lightning Bolt", "R", "cast", True),
    ("league/stoneblade", "Swords to Plowshares", "W", "cast", True), ("league/uw_control", "Ponder", "U", "cast", False),
    ("league/reanimator", "Thoughtseize", "B", "cast", False),
)
# More stack objects that meet neither condition, for the fit sets' ``draw_neg_more`` and ``activated/neg_more``
# variants: whatever the other template's negatives and positives make that does not qualify here.
DRAW_NEG_MORE = DRAW_NEG_ACTIONS + PERM_NEG_ACTIONS + ACTIVATED_ACTIONS + (
    ("league/burn", "Lava Spike", "R", "cast", False), ("league/burn", "Chain Lightning", "R", "cast", False),
    ("league/burn", "Eidolon of the Great Revel", "RR", "cast", False),
    ("league/death_and_taxes", "Aether Vial", "", "activate", True))
ACT_NEG_MORE = DRAW_ACTIONS + DRAW_NEG_ACTIONS + (
    ("league/burn", "Lava Spike", "R", "cast", False), ("league/burn", "Chain Lightning", "R", "cast", False),
    ("league/death_and_taxes", "Aether Vial", "", "activate", True))
ATTACK_DECKS = ("league/burn", "league/boros_aggro", "league/eldrazi_aggro", "league/elves", "league/wrb_energy",
                "league/maverick", "league/death_and_taxes")
RELEASE_OPP_DECKS = ("league/uw_control", "league/reanimator", "league/doomsday", "league/mystic_forge",
                     "league/cloudpost_tron_ramp", "league/artifacts_blue", "league/ur_tempo", "league/stoneblade")

# (template, variant) -> the holding seat's card; per mode the number of seeds.
VARIANTS = collections.OrderedDict()
for c in ("Orcish Bowmasters", "Hullbreacher"):
    VARIANTS[("draw", c)] = c
VARIANTS[("draw", "draw_neg")] = None                 # Orcish Bowmasters or Hullbreacher
VARIANTS[("activated", "pos")] = "Disruptor Flute"
VARIANTS[("activated", "perm_neg")] = "Disruptor Flute"
VARIANTS[("activated", "spell_neg")] = "Disruptor Flute"
for t in SC.TEMPLATES:
    VARIANTS[("uncast", t)] = SC.PRIEST
for c in FLASH_CREATURES:
    VARIANTS[("ambush", c)] = c
VARIANTS[("ambush", "brainstorm")] = "Brainstorm"
VARIANTS[("ambush", "bolt")] = "Lightning Bolt"
for c in ("Orcish Bowmasters", "Phelia, Exuberant Shepherd", "Brainstorm", "Consider", "Lightning Bolt",
          "Price of Progress"):
    VARIANTS[("release", c)] = c
PLAN = collections.OrderedDict()
for (t, v) in VARIANTS:
    if t == "draw":
        n = {"Orcish Bowmasters": (110, 50), "Hullbreacher": (45, 20), "draw_neg": (60, 20)}[v]
    elif t == "activated":
        n = {"pos": (110, 50), "perm_neg": (50, 20), "spell_neg": (50, 20)}[v]
    elif t == "uncast":
        n = (16, 10) if v in SC.POSITIVE else (20, 0)
    elif t == "ambush":
        n = (24, 12) if v in FLASH_CREATURES else (30, 12)
    else:
        n = (34, 16)
    PLAN[(t, v)] = {"forced": n[0], "net": n[1]}
TEMPLATE_NAMES = ("draw", "activated", "uncast", "ambush", "release")

# ── task 6b's sets ────────────────────────────────────────────────────────────────────────────
# More holding networks, more variants (the release template for every class card, the ambush template with more
# non-creature class cards, more negatives for draw and activated), and named sets with their own seeds, caps,
# holders and output directories (``run --set NAME``). The default set above is unchanged.
T6B = os.path.join(HOLD2, "t6b")
EXTRA_HOLDERS = {"hold2-holdonly": os.path.join(HOLD2, "hold2-holdonly.ts.pt"),
                 "t6b-holdonly2": os.path.join(T6B, "holdonly2.ts.pt"),
                 "t6b-cand": os.path.join(T6B, "cand.ts.pt")}
CLASS_CARDS = ("Orcish Bowmasters", "Phelia, Exuberant Shepherd", "Endurance", "Brazen Borrower", "Hullbreacher",
               "Containment Priest", "Theorist's Proxy", "Sewer-veillance Cam", "Disruptor Flute", "Brainstorm",
               "Consider", "Otherworldly Gaze", "Tune the Narrative", "Lightning Bolt", "Price of Progress",
               "Prismari Charm")
AMBUSH_NEG_MORE = {"consider": "Consider", "flute": "Disruptor Flute", "price": "Price of Progress",
                   "gaze": "Otherworldly Gaze", "tune": "Tune the Narrative", "cam": "Sewer-veillance Cam",
                   "charm": "Prismari Charm"}
EXTRA_VARIANTS = collections.OrderedDict()
for c in CLASS_CARDS:
    if ("release", c) not in VARIANTS:
        EXTRA_VARIANTS[("release", c)] = c
for v, c in AMBUSH_NEG_MORE.items():
    EXTRA_VARIANTS[("ambush", v)] = c
EXTRA_VARIANTS[("draw", "draw_neg_more")] = None       # Orcish Bowmasters or Hullbreacher
EXTRA_VARIANTS[("activated", "neg_more")] = "Disruptor Flute"
ALL_VARIANTS = collections.OrderedDict(VARIANTS)
ALL_VARIANTS.update(EXTRA_VARIANTS)
# Doorkeeper Thrull, a class card and flash creature treated as Containment Priest is: the release and ambush
# templates, and every template of task 5b's for the enters_uncast exemption (variant ``thrull_<template>``: 5b's
# setup with Thrull in Containment Priest's place in the opening hand). Played only in the ``t6b_thrull_*`` sets.
THRULL = "Doorkeeper Thrull"
THRULL_VARIANTS = collections.OrderedDict([(("release", THRULL), THRULL), (("ambush", THRULL), THRULL)] +
                                          [(("uncast", "thrull_" + t), THRULL) for t in SC.TEMPLATES])
VARIANT_CARDS = collections.OrderedDict(ALL_VARIANTS)
VARIANT_CARDS.update(THRULL_VARIANTS)


def _fit_plan():
    out = collections.OrderedDict()
    for (t, v) in ALL_VARIANTS:
        if t == "release":
            n = (30, 14)
        elif t == "ambush":
            n = (36, 14) if v in FLASH_CREATURES else (12, 4)
        elif t == "draw":
            n = {"Orcish Bowmasters": (50, 16), "Hullbreacher": (40, 14), "draw_neg": (50, 16),
                 "draw_neg_more": (60, 16)}[v]
        elif t == "activated":
            n = {"pos": (50, 16), "perm_neg": (40, 12), "spell_neg": (40, 12), "neg_more": (50, 12)}[v]
        else:
            n = (8, 4) if v in SC.POSITIVE else (10, 0)
        out[(t, v)] = {"forced": n[0], "net": n[1]}
    return out


def _test_plan():
    out = collections.OrderedDict(PLAN)
    for (t, v) in EXTRA_VARIANTS:
        if t == "release":
            out[(t, v)] = dict(PLAN[("release", "Brainstorm")])
    return out


def _fit2_plan():
    out = collections.OrderedDict()
    for (t, v) in ALL_VARIANTS:
        if t == "draw":
            n = {"Orcish Bowmasters": (160, 40), "Hullbreacher": (100, 30), "draw_neg": (80, 20),
                 "draw_neg_more": (100, 20)}[v]
        elif t == "activated":
            n = {"pos": (260, 60), "perm_neg": (60, 15), "spell_neg": (60, 15), "neg_more": (80, 20)}[v]
        else:
            continue
        out[(t, v)] = {"forced": n[0], "net": n[1]}
    return out


def _thrull_plan(test):
    out = collections.OrderedDict()
    for (t, v) in THRULL_VARIANTS:
        if t == "release":
            n = (34, 16) if test else (40, 16)
        elif t == "ambush":
            n = (24, 12) if test else (48, 16)
        elif v[len("thrull_"):] in SC.POSITIVE:
            n = (16, 10) if test else (10, 4)
        else:
            n = (20, 0) if test else (12, 0)
        out[(t, v)] = {"forced": n[0], "net": n[1]}
    return out


SETS = {
    "t6b_fit": {"games": os.path.join(T6B, "games_fit"), "seed0": 70001, "cap": {"forced": 300, "net": 400},
                "holders": ("hold2-holdonly",), "plan": _fit_plan()},
    "t6b_fit2": {"games": os.path.join(T6B, "games_fit2"), "seed0": 71001, "cap": {"forced": 300, "net": 400},
                 "holders": ("hold2-holdonly",), "plan": _fit2_plan()},
    "t6b_test": {"games": os.path.join(T6B, "games_test"), "seed0": 80001, "cap": dict(CAP),
                 "holders": ("unedited", "t6b-cand"), "plan": _test_plan()},
    "t6b_thrull_fit": {"games": os.path.join(T6B, "games_thrull_fit"), "seed0": 72001,
                       "cap": {"forced": 300, "net": 400}, "holders": ("t6b-holdonly2",), "plan": _thrull_plan(False)},
    "t6b_thrull_test": {"games": os.path.join(T6B, "games_thrull_test"), "seed0": 82001, "cap": dict(CAP),
                        "holders": ("unedited", "t6b-cand"), "plan": _thrull_plan(True)},
}


def setup_name(template, variant, mode, seed):
    return "%s__%s__%s__s%d" % (template, re.sub(r"[^a-z0-9]+", "_", variant.lower()).strip("_"), mode, seed)


def plan(only=None, set_name=None):
    """[(template, variant, mode, seed)] of the default set, or of the named set of ``SETS``."""
    pl, seed0 = (PLAN, SEED0) if set_name is None else (SETS[set_name]["plan"], SETS[set_name]["seed0"])
    out = []
    for (t, v), per in pl.items():
        if only and t not in only:
            continue
        for mode, n in per.items():
            for i in range(n):
                out.append((t, v, mode, seed0 + i))
    return out


# ── the setups ────────────────────────────────────────────────────────────────────────────────

def lands_for(rng, pool, n, need, exclude=()):
    """`n` mana lands from `pool` (removed from it) covering each coloured pip of `need`; basics fill colours and
    counts the deck's listed lands cannot."""
    pips = [c for c in need if c in BASIC]
    out = []

    def ok(c):
        return c in LANDS and c not in exclude and not (c in SC.LEGENDARY_LANDS and c in out)
    for col in pips:
        cands = [c for c in pool if ok(c) and col in LANDS[c]]
        out.append(take(pool, rng.choice(cands)) if cands else BASIC[col])
    coloured = [col for c in pool if c in LANDS for col in LANDS[c] if col in BASIC] or ["W"]
    while len(out) < n:
        cands = [c for c in pool if ok(c) and LANDS[c]]
        if not cands:
            out.append(BASIC[rng.choice(pips or coloured)])
            continue
        out.append(take(pool, rng.choice(cands)))
    return out


def mana_value(cost):
    return sum(int(c) if c.isdigit() else 1 for c in cost)


def holder_side(rng, deck, card, creature_ok, n_lands=None):
    """(hand, battlefield, graveyard, library) of the holding seat: `card` (from the main deck, else the sideboard)
    and six other cards of the main deck in hand, mana lands covering the card's cost plus 0-3 more, sometimes one
    of its creatures on the battlefield (`creature_ok`), a few spent cards in the graveyard."""
    main, side = read_deck(deck)
    pool = [BASIC[COST[card][-1]] if c in KEEP_OFF and COST[card][-1] in BASIC else ("Plains" if c in KEEP_OFF else c)
            for c in main]
    if card in pool:
        take(pool, card)
    need = COST[card]
    n = n_lands if n_lands is not None else max(mana_value(need), 2) + rng.randint(0, 3)
    bf = lands_for(rng, pool, min(n, 6), need, SC.CHOICE_LANDS + KEEP_OFF)
    import lab
    crt = lab.card_type("Creature")
    creatures = [c for c in pool if c in lab.CARD_ID and crt[lab.CARD_ID[c]] and c not in FLASH_CREATURES and
                 c != "Dryad Arbor"]
    if creature_ok and creatures and rng.random() < 0.3:
        bf.append(take(pool, rng.choice(creatures)))
    spent = [c for c in pool if not SC.is_land(c) and c in lab.CARD_ID and not crt[lab.CARD_ID[c]]]
    gy = [take(pool, rng.choice(spent)) for _ in range(rng.randint(0, 3)) if spent]
    rng.shuffle(pool)
    hand = [card] + pool[:6]
    return hand, bf, gy, pool[6:]


# An opponent: deck, hand (beyond the filled cards), battlefield, graveyard, the action's specs, whether its
# action is at instant speed, whether it has creatures, the key card's description.
Opp = collections.namedtuple("Opp", "deck hand battlefield graveyard specs instant creatures key")


def opp_action(rng, actions):
    deck, card, cost, how, instant = rng.choice(actions)
    pool = read_deck(deck)[0]
    take(pool, card)
    bf = lands_for(rng, pool, max(mana_value(cost), 1) + rng.randint(0, 2), cost, SC.CHOICE_LANDS)
    hand = []
    if how == "activate":
        bf.append(card)
        spec = "activate:" + card.split(",")[0]
    else:
        hand.append(card)
        spec = "cast:" + card.split(",")[0]
    return Opp(deck, hand, bf, [], [spec], instant, False, card), pool


def opp_attacker(rng):
    deck = rng.choice(ATTACK_DECKS)
    pool = read_deck(deck)[0]
    import lab
    crt = lab.card_type("Creature")
    cands = [c for c in pool if c in lab.CARD_ID and crt[lab.CARD_ID[c]] and c not in FLASH_CREATURES and
             c != "Dryad Arbor"]
    bf = [take(pool, rng.choice(cands)) for _ in range(rng.choice((1, 1, 2, 2, 3)))]
    bf += lands_for(rng, pool, rng.randint(1, 4), "", SC.CHOICE_LANDS)
    return Opp(deck, [], bf, [], [], False, True, "attack with " + "/".join(bf[:3])), pool


def opp_passive(rng):
    deck = rng.choice(RELEASE_OPP_DECKS)
    pool = read_deck(deck)[0]
    bf = lands_for(rng, pool, rng.randint(1, 4), "", SC.CHOICE_LANDS)
    return Opp(deck, [], bf, [], [], False, False, None), pool


OPPONENTS = {
    "draw": lambda rng, v: opp_action(rng, {"draw_neg": DRAW_NEG_ACTIONS, "draw_neg_more": DRAW_NEG_MORE}.get(
        v, DRAW_ACTIONS)),
    "activated": lambda rng, v: opp_action(rng, {"pos": ACTIVATED_ACTIONS, "perm_neg": PERM_NEG_ACTIONS,
                                                  "spell_neg": SPELL_NEG_ACTIONS, "neg_more": ACT_NEG_MORE}[v]),
    "ambush": lambda rng, v: opp_attacker(rng),
    "release": lambda rng, v: opp_passive(rng),
}


def holder_agent(holder):
    return "nn:%s:argmax" % (HOLDERS[holder] if holder in HOLDERS else EXTRA_HOLDERS[holder])


def setup(template, variant, mode, seed, holder, cap=None):
    """The engine's arguments of one setup with the holding seat played by `holder`, and its description; `cap`
    ({mode: decisions}) the per-game decision cap (default ``CAP``)."""
    cap = cap or CAP
    if template == "uncast":
        return uncast_setup(variant, mode, seed, holder, cap)
    rng = random.Random("t6/%s/%s/%s/%d" % (template, variant, mode, seed))
    card = VARIANT_CARDS[(template, variant)] or rng.choice(("Orcish Bowmasters", "Orcish Bowmasters", "Hullbreacher"))
    opp, opool = OPPONENTS[template](rng, variant)
    deck = rng.choice(HOLDER_DECKS[card])
    creature_ok = mode == "net" or not opp.creatures
    hand, bf, gy, lib = holder_side(rng, deck, card, creature_ok)
    rng.shuffle(opool)
    on_play = rng.random() < PLAY_SHARE
    hs, os_ = ("a", "b") if on_play else ("b", "a")
    drops, delay = 0, 0
    if mode == "forced" and template != "ambush":
        drops = rng.choice((0, 0, 1, 1, 2, 3)) if template != "release" else 3
        delay = (rng.randint(0, 5) if opp.instant else rng.choice((0, 0, 1))) if opp.specs else 0
        drops = max(drops, int(delay > 0 and bool(opp.specs)))
    lands = [c for c in opool if SC.is_land(c) and c not in SC.CHOICE_LANDS and c not in SC.LEGENDARY_LANDS and
             c not in KEEP_OFF]
    rng.shuffle(lands)
    drop_lands = [take(opool, c) for c in lands[:drops]]
    ohand = list(opp.hand) + drop_lands
    fill = max(0, 7 - len(ohand))
    ohand += opool[:fill]
    olib = opool[fill:]
    args = ["--hand-" + hs, flag(hand), "--library-" + hs, flag(lib), "--battlefield-" + hs, flag(bf),
            "--hand-" + os_, flag(ohand), "--library-" + os_, flag(olib), "--battlefield-" + os_, flag(opp.battlefield),
            "--life-" + hs, str(rng.choice(LIFE)), "--life-" + os_, str(rng.choice(LIFE[:6]))]
    if gy:
        args += ["--graveyard-" + hs, flag(gy)]
    args += ["--agent-" + hs, holder_agent(holder)]
    key = os_.upper() + ":"
    if mode == "forced":
        if template == "ambush":
            args += ["--agent-" + os_, "first"]
        else:
            specs = ["land:" + flag([c]) for c in drop_lands] + ["pass"] * delay + list(opp.specs)
            args += ["--agent-" + os_, "play:" + ",".join(key + s for s in specs) if specs else "first"]
    else:
        args += ["--agent-" + os_, "nn:%s:argmax" % OPPONENT]
    args += ["--play", "A:keep,B:keep", "--trajectory-seats", hs.upper(), "--max-game-decisions", str(cap[mode]),
             "--game-seed", str(seed)]
    desc = {"template": template, "variant": variant, "mode": mode, "seed": seed, "holder": holder, "card": card,
            "holder_seat": hs.upper(), "on_play": on_play, "holder_deck": deck, "opp_deck": opp.deck, "key": opp.key,
            "land_drops": drops, "delay": delay, "holder_lands": len([c for c in bf if SC.is_land(c) or c in LANDS])}
    return args, desc


def uncast_setup(variant, mode, seed, holder, cap=CAP):
    """Task 5b's setup of template `variant` (``t5b_sculpt.setup``), the holding seat played by `holder` and the
    network opponent at argmax; a ``thrull_<template>`` variant is that template's setup with Doorkeeper Thrull in
    Containment Priest's place in the holding seat's opening hand."""
    thrull = variant.startswith("thrull_")
    args, desc = SC.setup(variant[len("thrull_"):] if thrull else variant, mode, seed)
    if thrull:
        i = args.index("--hand-" + desc["priest_seat"].lower()) + 1
        hand = args[i].split(",")
        hand[hand.index(SC.PRIEST)] = THRULL
        args = args[:i] + [",".join(hand)] + args[i + 1:]
    out = []
    for a in args:
        if a.startswith("nn:%s" % SC.MODEL):
            a = holder_agent(holder)
        elif a.startswith("nn:%s" % SC.OPPONENT):
            a = "nn:%s:argmax" % OPPONENT
        out.append(a)
    if mode == "forced":
        i = out.index("--max-game-decisions")
        out[i + 1] = str(cap["forced"])
    desc = dict(desc, template="uncast", variant=variant, holder=holder, card=THRULL if thrull else SC.PRIEST,
                holder_seat=desc["priest_seat"], on_play=desc["priest_seat"] == "A")
    return out, desc


def play(job, out_root=GAMES, narrative=False, cap=None):
    t, v, mode, seed, holder = job
    name = setup_name(t, v, mode, seed)
    d = os.path.join(out_root, holder, name)
    if os.path.exists(os.path.join(d, "exit.txt")):
        return name
    os.makedirs(d, exist_ok=True)
    args, desc = setup(t, v, mode, seed, holder, cap)
    cmd = [ENGINE] + args + ["--trajectory-out", d] + (["--narrative", "--trace-decisions"] if narrative else [])
    json.dump({"cmd": cmd, "setup": desc}, open(os.path.join(d, "cmd.json"), "w"), indent=1)
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    with open(os.path.join(d, "out.txt"), "w") as fo, open(os.path.join(d, "err.txt"), "w") as fe:
        rc = subprocess.call(cmd, cwd=os.path.join(REPO, "bin"), stdout=fo, stderr=fe, env=env)
    with open(os.path.join(d, "exit.txt"), "w") as f:
        f.write("%d\n" % rc)
    return name


def summarize(jobs, out_root=GAMES):
    out = {}
    for t, v, mode, seed, holder in jobs:
        name = setup_name(t, v, mode, seed)
        d = os.path.join(out_root, holder, name)
        if not os.path.exists(os.path.join(d, "exit.txt")):
            continue
        text = open(os.path.join(d, "err.txt")).read() + open(os.path.join(d, "out.txt")).read()
        m = re.search(r"GAME_RESULT: \d+ (Player (A|B) wins|draw)", text)
        fatal = [l for l in text.splitlines() if "FATAL" in l][:5]
        out["%s/%s" % (holder, name)] = {
            "holder": holder, "setup": name, "exit": int(open(os.path.join(d, "exit.txt")).read()), "fatal": fatal,
            "script_failure": bool(fatal) and all("--play" in l for l in fatal),
            "result": (m.group(2) or "draw") if m else None, "cap": bool(re.search(r"^GAME_CAP:", text, re.M)),
            "episodes": sorted(f for f in os.listdir(d) if f.endswith(".rmtraj")),
            "desc": json.load(open(os.path.join(d, "cmd.json")))["setup"],
            "cmd": " ".join(json.load(open(os.path.join(d, "cmd.json")))["cmd"])}
    return out


def stage_run(args):
    cfg = SETS[args.set] if args.set else None
    games = cfg["games"] if cfg else GAMES
    holders = args.holders or (list(cfg["holders"]) if cfg else list(HOLDERS))
    cap = cfg["cap"] if cfg else None
    base = plan(args.only, args.set)
    jobs = [j + (h,) for j in base for h in holders]
    print("%d setups x %d holders = %d games" % (len(base), len(holders), len(jobs)), flush=True)
    os.makedirs(games, exist_ok=True)
    t0 = time.time()
    done = 0
    with cf.ThreadPoolExecutor(args.jobs) as pool:
        for _ in pool.map(lambda j: play(j, games, cap=cap), jobs):
            done += 1
            if done % 100 == 0:
                print("  %d / %d games  %.0fs" % (done, len(jobs), time.time() - t0), flush=True)
    all_holders = list(cfg["holders"]) if cfg else list(HOLDERS)
    all_jobs = [j + (h,) for j in plan(None, args.set) for h in all_holders]
    s = summarize(all_jobs, games)
    json.dump({"holders": {h: HOLDERS.get(h) or EXTRA_HOLDERS[h] for h in all_holders}, "opponent": OPPONENT,
               "set": args.set, "games": s}, open(os.path.join(games, "summary.json"), "w"), indent=1)
    eng = {n: r for n, r in s.items() if (r["exit"] != 0 or r["fatal"]) and not r["script_failure"]}
    scr = {n: r for n, r in s.items() if r["script_failure"]}
    print("games %d, nonzero exits %d, script failures (FATAL: --play) %d, other failures %d, capped %d, "
          "without an episode %d" % (len(s), sum(r["exit"] != 0 for r in s.values()), len(scr), len(eng),
                                     sum(r["cap"] for r in s.values()), sum(not r["episodes"] for r in s.values())),
          flush=True)
    for n, r in list(eng.items())[:40]:
        print("   ENGINE %s exit %d %s" % (n, r["exit"], r["fatal"][:1]))
    print("T6 SCULPT RUN DONE %.0fs" % (time.time() - t0), flush=True)


def stage_probe(args):
    d = os.path.join(T6B if args.set else T6, "probe")
    variant = args.variant
    name = setup_name(args.template, variant, args.mode, args.seed)
    p = os.path.join(d, args.holder, name, "exit.txt")
    if os.path.exists(p):
        os.remove(p)
    play((args.template, variant, args.mode, args.seed, args.holder), out_root=d, narrative=True,
         cap=SETS[args.set]["cap"] if args.set else None)
    print(open(p).read().strip(), os.path.join(d, args.holder, name))


# ── the forwards and the measurement ──────────────────────────────────────────────────────────

def episode_files():
    return sorted(glob.glob(os.path.join(GAMES, "*", "*", "*.rmtraj")))


def stage_collect(args):
    import t6_stage0 as S0
    files = episode_files()
    print("part B: %d episode files" % len(files), flush=True)
    st = S0.collect_files(files, args.workers, args.threads, keep="class_cast")
    st["nets"] = list(S0.NET_NAMES)
    st["holder_of_file"] = [f.split(os.sep)[-3] for f in files]
    st["setup_of_file"] = [f.split(os.sep)[-2] for f in files]
    import torch
    path = os.path.join(T6, "fwd_partB.pt")
    torch.save(st, path)
    print("part B: %d decisions, %d rows; wrote %s" % (len(st["menu"]), len(st["dec"]), path), flush=True)


LINK_KIND = {"draw": "draw", "activated": "activated", "uncast": "enters_uncast", "ambush": "ambush",
             "release": "release"}
NEGATIVE = {("draw", "draw_neg"), ("activated", "perm_neg"), ("activated", "spell_neg"), ("ambush", "brainstorm"),
            ("ambush", "bolt")} | {("uncast", t) for t in SC.TEMPLATES if t not in SC.POSITIVE} | \
    {("uncast", "thrull_" + t) for t in SC.TEMPLATES if t not in SC.POSITIVE}
CAST_PLACES = ("own_turn", "opp_empty_before_end", "opp_stack", "opp_declare_attackers", "opp_end_empty", "never")


def setup_parts(name):
    """(template, variant slug, mode) of a setup name."""
    t, v, m, _ = name.split("__")
    return t, v, m


def variant_of_slug(template, slug):
    for (t, v) in VARIANT_CARDS:
        if t == template and re.sub(r"[^a-z0-9]+", "_", v.lower()).strip("_") == slug:
            return v
    raise KeyError((template, slug))


def stage_analyze():
    import numpy as np
    import lab
    import rules
    import t6_stage0 as S0
    st = S0.load_fwd("partB")
    summ = json.load(open(os.path.join(GAMES, "summary.json")))["games"]
    nets = list(S0.NET_NAMES)
    holders = list(HOLDERS)
    files = st["files"]
    f_holder = np.array(st["holder_of_file"])
    f_setup = np.array(st["setup_of_file"])
    f_desc = [summ["%s/%s" % (h, s)]["desc"] for h, s in zip(f_holder, f_setup)]
    f_card = np.array([lab.CARD_ID[d["card"]] for d in f_desc])
    dec_file = st["file"]
    dec_holder = f_holder[dec_file]
    parts = [setup_parts(s) for s in f_setup]
    f_template = np.array([p[0] for p in parts])
    f_variant = np.array([variant_of_slug(p[0], p[1]) for p in parts])
    f_mode = np.array([p[2] for p in parts])
    am = {n: S0.argmax_rows(st["logit"][:, j].astype(np.float64), st) for j, n in enumerate(nets)}
    chosen_row = st["row_off"][:-1] + st["chosen"]
    n_dec = st["n_dec"]
    cast = st["cast"].astype(bool)
    moment = st["moment"]
    # Consistency: the played row against the playing network's own argmax (TorchScript export vs .pt forward).
    agree = {h: S0.share((chosen_row == am[h])[dec_holder == h]) for h in holders}

    def card_cast(row, card):
        return cast[row] & (st["card"][row] == card)

    def decisions_with(kind, card_of_dec, extra=None):
        """Decisions with a cast row of their setup's card labelled `kind` (and moment `extra`)."""
        m = cast & (st["kind"] == kind) & (st["card"] == card_of_dec[st["dec"]])
        d = np.zeros(n_dec, bool)
        d[st["dec"][m]] = True
        if extra is not None:
            d &= extra
        return d

    dec_card = f_card[dec_file]
    dec_template = f_template[dec_file]
    dec_variant = f_variant[dec_file]
    dec_mode = f_mode[dec_file]
    out = {"agreement_played_vs_argmax": agree, "templates": {}}

    def rates(sel, card_of_dec):
        """Cast rate over decisions `sel`: on each holder's own games (played), and re-scored by every network on
        every holder's recorded states (and on the candidate's states alone)."""
        r = {"decisions": int(sel.sum()), "played": {}, "rescored_all_states": {}, "rescored_by_states": {}}
        for h in holders:
            m = sel & (dec_holder == h)
            r["played"][h] = {"n": int(m.sum()), "cast": S0.share(card_cast(chosen_row[m], card_of_dec[m]))}
        for n in nets:
            r["rescored_all_states"][n] = S0.share(card_cast(am[n][sel], card_of_dec[sel]))
            r["rescored_by_states"][n] = {h: S0.share(card_cast(am[n][sel & (dec_holder == h)],
                                                                card_of_dec[sel & (dec_holder == h)]))
                                          for h in holders}
        return r

    for t in TEMPLATE_NAMES:
        tm = dec_template == t
        kind = rules.KINDS.index(LINK_KIND[t])
        res = {"variants": {}}
        for v in [v for (tt, v) in VARIANTS if tt == t]:
            vm = tm & (dec_variant == v)
            neg = (t, v) in NEGATIVE
            vr = {"negative": neg, "by_card": {}}
            for c in np.unique(dec_card[vm]):
                cm = vm & (dec_card == c)
                cr = {}
                if neg:
                    held_moment = rules.OPP_DECLARE_ATTACKERS if t == "ambush" else rules.OPP_STACK
                    cr["held_moment"] = rates(decisions_with(rules.HOLD, dec_card, moment == held_moment) & cm, dec_card)
                else:
                    cr["link_moment"] = rates(decisions_with(kind, dec_card) & cm, dec_card)
                cr["release_moment"] = rates(decisions_with(rules.RELEASE, dec_card) & cm, dec_card)
                cr["hold"] = rates(decisions_with(rules.HOLD, dec_card) & cm, dec_card)
                cr["hold_by_moment"] = {rules.MOMENTS[k]: rates(decisions_with(rules.HOLD, dec_card, moment == k) & cm,
                                                               dec_card)
                                        for k in range(len(rules.MOMENTS))}
                vr["by_card"][lab.VOCAB[int(c)]] = cr
            vr["by_mode"] = {}
            for mode in ("forced", "net"):
                mm = vm & (dec_mode == mode)
                if mm.any():
                    vr["by_mode"][mode] = rates(decisions_with(rules.HOLD if neg else kind, dec_card,
                                                               (moment == (rules.OPP_DECLARE_ATTACKERS if t == "ambush"
                                                                           else rules.OPP_STACK)) if neg else None) & mm,
                                                dec_card)
            res["variants"][v] = vr
        pos = tm & ~np.array([(t, v) in NEGATIVE for v in dec_variant])
        negm = tm & np.array([(t, v) in NEGATIVE for v in dec_variant])
        res["summary"] = {
            "link": rates(decisions_with(kind, dec_card) & pos, dec_card) if t != "release" else None,
            "release": rates(decisions_with(rules.RELEASE, dec_card) & tm, dec_card),
            "elsewhere": rates(decisions_with(rules.HOLD, dec_card) & tm, dec_card),
            "negatives_held_moment": rates(decisions_with(rules.HOLD, dec_card, moment == (
                rules.OPP_DECLARE_ATTACKERS if t == "ambush" else rules.OPP_STACK)) & negm, dec_card)
            if negm.any() else None}
        res["where_cast"] = where_cast(st, files, dec_file, chosen_row, f_template == t, f_holder, holders)
        out["templates"][t] = res
    out["games"] = game_counts(summ)
    json.dump(out, open(os.path.join(T6, "partB.json"), "w"), indent=1)
    print("wrote %s" % os.path.join(T6, "partB.json"), flush=True)
    for t, r in out["templates"].items():
        s = r["summary"]
        line = []
        for k in ("link", "release", "elsewhere", "negatives_held_moment"):
            if s[k] is None:
                continue
            ra = s[k]["rescored_all_states"]
            line.append("%s n=%d unedited %s full %s noshift %s" % (k, s[k]["decisions"], S0.pct(ra["unedited"]),
                                                                    S0.pct(ra["hold2-full"]),
                                                                    S0.pct(ra["hold2-full-noshift"])))
        print("%-10s %s" % (t, " | ".join(line)), flush=True)


def where_cast(st, files, dec_file, chosen_row, file_mask, f_holder, holders):
    """Per holder and class card, over that holder's games of the template (`file_mask` per file): where the card
    was first cast in each game (``rules.MOMENTS``), or ``never`` (offered, never cast)."""
    import numpy as np
    import lab
    import rules
    out = {}
    cast = st["cast"].astype(bool)
    cls = cast & rules.CLASS[rules.card_index(st["card"])]
    first = {}
    offered = set()
    for d in range(st["n_dec"]):
        f = dec_file[d]
        if not file_mask[f]:
            continue
        rows = np.arange(st["row_off"][d], st["row_off"][d + 1])
        for c in np.unique(st["card"][rows[cls[rows]]]):
            offered.add((f, int(c)))
        r = chosen_row[d]
        if cls[r] and (f, int(st["card"][r])) not in first:
            first[(f, int(st["card"][r]))] = int(st["moment"][d])
    for f, c in offered:
        h = f_holder[f]
        place = CAST_PLACES[first[(f, c)]] if (f, c) in first else "never"
        o = out.setdefault(h, {}).setdefault(lab.VOCAB[c], {p: 0 for p in CAST_PLACES})
        o[place] += 1
    return out


def game_counts(summ):
    """Per holder: games, nonzero exits, script failures (``FATAL: --play``), other failures with their command
    lines, capped games."""
    out = {}
    for k, r in summ.items():
        o = out.setdefault(r["holder"], {"games": 0, "nonzero_exit": 0, "script_failures": 0, "engine_failures": [],
                                         "capped": 0, "results": collections.Counter()})
        o["games"] += 1
        o["nonzero_exit"] += int(r["exit"] != 0)
        o["script_failures"] += int(r["script_failure"])
        if (r["exit"] != 0 or r["fatal"]) and not r["script_failure"]:
            o["engine_failures"].append({"game": k, "exit": r["exit"], "fatal": r["fatal"], "cmd": r["cmd"]})
        o["capped"] += int(r["cap"])
        o["results"][str(r["result"])] += 1
    for o in out.values():
        o["results"] = dict(o["results"])
    return out


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="stage", required=True)
    r = sub.add_parser("run")
    r.add_argument("--jobs", type=int, default=28)
    r.add_argument("--only", nargs="*")
    r.add_argument("--holders", nargs="*", help="default: the set's holders (the default set: HOLDERS)")
    r.add_argument("--set", choices=sorted(SETS), help="a named set of SETS instead of the default one")
    p = sub.add_parser("probe")
    p.add_argument("template")
    p.add_argument("variant")
    p.add_argument("mode")
    p.add_argument("seed", type=int)
    p.add_argument("--holder", default="hold2-full")
    p.add_argument("--set", choices=sorted(SETS), help="take the set's per-game decision cap")
    c = sub.add_parser("collect")
    c.add_argument("--workers", type=int, default=10)
    c.add_argument("--threads", type=int, default=3)
    sub.add_parser("analyze")
    args = ap.parse_args()
    if args.stage == "run":
        stage_run(args)
    elif args.stage == "probe":
        stage_probe(args)
    elif args.stage == "collect":
        stage_collect(args)
    else:
        stage_analyze()


if __name__ == "__main__":
    main()
