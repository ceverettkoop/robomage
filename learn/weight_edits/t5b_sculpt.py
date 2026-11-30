"""hold2, task 5b: sculpted games that put Containment Priest in the holding seat's hand, castable, while the
opponent puts one of the enters_uncast exemption's stack objects on the stack, and games where the opponent's
stack object is not one of them (the negatives). The holding seat's trajectories are recorded.

    learn/.venv/bin/python learn/weight_edits/t5b_sculpt.py run [--jobs 28] [--only TEMPLATE] [--seeds N]
    learn/.venv/bin/python learn/weight_edits/t5b_sculpt.py probe TEMPLATE MODE SEED   # one game, narrative kept
    learn/.venv/bin/python learn/weight_edits/t5b_sculpt.py summary                     # the rows, labelled

**Setups.** A setup is a template (``TEMPLATES``: the stack object the opponent is to make, or a negative's), a
mode and a seed; its name ``<template>__<mode>__s<seed>`` is its match key (``head_inputs.match_split``: a fifth
held out). The seed draws, from real league decklists (``bin/resources/decks/``):

- the holding seat (``priest``): one of ``PRIEST_DECKS`` (Wasteland and Ghost Quarter replaced by Plains,
  ``HOLDER_KEEP_OFF``), Containment Priest from its sideboard in the opening hand with six other cards of its main
  deck, three to six of its mana lands on the battlefield (a white source among them; ``LANDS``), sometimes one of
  its creatures (never when the opponent has creatures, always for the removal negative) or another permanent, a
  few spent cards in the graveyard, the rest of its main deck shuffled as the library;
- the opponent: the template's deck, its key card in the opening hand or at depth 0-2 of its library, the
  template's battlefield and graveyard (reanimation targets, mana creatures, Sneak Attack, Aether Vial ...; no land
  that asks its controller anything, ``CHOICE_LANDS``), the rest of the seven-card hand and the library from its
  deck;
- life totals, and which seat holds the Priest (seat A, the player on the play, or with ``SWAP_SHARE`` seat B).

**Modes.** ``forced``: the opponent is a ``play:`` agent whose seat-keyed specs play a land on each turn it waits
through (the key card at depth d: d + 1 land drops, so it never discards to hand size), pass a few priority windows
(0-6 for an instant-speed action, 0-2 otherwise), then make the template's action at its first chance (an Aether
Vial template accepts 1-3 upkeep counter triggers first), then row 0. An opponent with creatures acts at its
first chance with the key card in hand (attacks and blocks are mandatory choices its waiting script cannot
make). A script that meets a mandatory choice before its action fails (``FATAL: --play``, no episode); those
setups are counted in the summary. ``net``: the opponent is the unedited network (``OPPONENT``) and plays the
sculpted game itself. The holding seat is ``MODEL`` (``hold2-holdonly``) in both. Both seats sample, except argmax
every ``ARGMAX_EVERY``th seed; both mulligan decisions are ``keep`` (the global ``--play``). Games are bo1,
capped at ``CAP[mode]`` decisions.

**Output.** ``GAMES/<setup>/``: the episode, ``out.txt``, ``err.txt``, ``exit.txt``, ``cmd.json`` (the command
line); ``GAMES/summary.json`` per setup: exit code, FATAL lines, result, episodes. ``summary`` labels every eligible
decision with ``rules.label_batch`` and names, per decision, the opponent's stack objects (``stack_objects``);
writes ``T5B/rows.json`` (rows by kind, template, stack object and split)."""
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

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
HOLD2 = os.path.join(REPO, "runs/weight-edits/hold2")
T5B = os.path.join(HOLD2, "t5b")
GAMES = os.path.join(T5B, "games")
MODEL = os.path.join(HOLD2, "hold2-holdonly.ts.pt")
OPPONENT = os.path.join(REPO, "runs/pointer-links-12h-2/exports/final.ts.pt")
ENGINE = "./release/robomage_nn"
DECKS = os.path.join(REPO, "bin/resources/decks")
ARGMAX_EVERY = 3
CAP = {"forced": 110, "net": 260}
SWAP_SHARE = 0.65
PRIEST = "Containment Priest"
PRIEST_DECKS = ("league/stoneblade", "league/uw_control", "league/uwx_control", "league/wrb_energy",
                "league/death_and_taxes")

# Mana lands of the decks used and the colours they make (a land not listed is never put on the battlefield).
LANDS = {
    "Plains": "W", "Island": "U", "Swamp": "B", "Mountain": "R", "Forest": "G", "Tundra": "WU", "Scrubland": "WB",
    "Plateau": "WR", "Volcanic Island": "UR", "Badlands": "BR", "Underground Sea": "UB", "Bayou": "BG",
    "Tropical Island": "GU", "Karakas": "W", "Meticulous Archive": "WU", "Elegant Parlor": "RW",
    "Shadowy Backstreet": "WB", "Eiganjo, Seat of the Empire": "W", "Flagstones of Trokair": "W",
    "Mystic Sanctuary": "U", "Undercity Sewers": "UB", "Raucous Theater": "BR", "Thundering Falls": "UR",
    "Ancient Tomb": "C", "City of Traitors": "C", "Gaea's Cradle": "", "Wasteland": "C", "Ghost Quarter": "C",
    "Boseiju, Who Endures": "G", "Otawara, Soaring City": "U",
}
# Lands kept off the battlefields and out of the land drops: a land that asks its controller something when it
# enters or leaves (surveil, Flagstones of Trokair) would be a mandatory choice a waiting script cannot make, and
# the holding seat's land destruction would leave the opponent unable to act.
CHOICE_LANDS = ("Undercity Sewers", "Raucous Theater", "Thundering Falls", "Meticulous Archive", "Elegant Parlor",
                "Shadowy Backstreet", "Flagstones of Trokair")
HOLDER_KEEP_OFF = ("Wasteland", "Ghost Quarter")      # replaced by Plains in the holding seat's deck
LEGENDARY_LANDS = ("Karakas", "Eiganjo, Seat of the Empire", "Gaea's Cradle", "Boseiju, Who Endures",
                   "Otawara, Soaring City")
FATTIES = ("Griselbrand", "Archon of Cruelty", "Atraxa, Grand Unifier")
VIAL_ACCEPT = "desc:Accept: use Aether Vial"
ELVES = ("Llanowar Elves", "Fyndhorn Elves", "Elvish Mystic", "Badgermole Cub", "Birds of Paradise",
         "Ignoble Hierarch", "Wirewood Symbiote", "Quirion Ranger")


# ── decklists ────────────────────────────────────────────────────────────────────────────────

def read_deck(stem):
    """(main, sideboard) of a ``.dk`` file, one entry per copy."""
    main, side, cur = [], [], None
    cur = main
    for line in open(os.path.join(DECKS, stem + ".dk")):
        line = line.strip()
        if not line:
            continue
        if line.upper().startswith("SIDEBOARD"):
            cur = side
            continue
        n, name = line.split(" ", 1)
        cur.extend([name.strip()] * int(n))
    return main, side


def flag(cards):
    """A card list as a setup flag's value (commas dropped from the names)."""
    return ",".join(c.replace(",", "") for c in cards)


def take(pool, card):
    """Removes one copy of `card` from `pool` (when present); returns the card."""
    if card in pool:
        pool.remove(card)
    return card


def is_land(card):
    return card in LANDS or any(w in card for w in ("Strand", "Delta", "Tarn", "Mesa", "Flats", "Catacombs",
                                                     "Rainforest", "Heath", "Foothills", "Vista", "Dryad Arbor",
                                                     "Talon Gates", "Bojuka Bog", "Underground Mortuary",
                                                     "Ba Sing Se", "Silent Clearing"))


def pick_lands(rng, pool, n, need, exclude=()):
    """`n` mana lands drawn from `pool` (removed from it) covering each colour of `need` (one land per pip), no
    legendary land twice; basics are added when the deck lacks a colour."""
    out = []
    basic = {"W": "Plains", "U": "Island", "B": "Swamp", "R": "Mountain", "G": "Forest"}

    def ok(c):
        return c in LANDS and c not in exclude and not (c in LEGENDARY_LANDS and c in out)
    for col in need:
        cands = [c for c in pool if ok(c) and col in LANDS[c]]
        out.append(take(pool, rng.choice(cands)) if cands else basic[col])
    while len(out) < n:
        cands = [c for c in pool if ok(c) and LANDS[c]]
        if not cands:
            break
        out.append(take(pool, rng.choice(cands)))
    return out


# ── templates ────────────────────────────────────────────────────────────────────────────────

# A template's opponent: its deck, the cards it must hold, the key card (drawn or held; None when the action needs
# none), battlefield, graveyard, the specs of its action, whether it has creatures (attacks and blocks are
# mandatory choices a waiting script cannot make), whether the action is at instant speed, and the Aether Vial
# counters to accept first.
Opp = collections.namedtuple("Opp", "deck hand key battlefield graveyard specs creatures instant counters")
Opp.__new__.__defaults__ = (False, False, 0)


def reanimation_gy(rng, pool, n_targets=None):
    gy = [rng.choice(FATTIES) for _ in range(n_targets or rng.choice((1, 1, 2)))]
    spent = [c for c in pool if c in ("Brainstorm", "Thoughtseize", "Faithless Looting", "Ponder", "Careful Study",
                                     "Unmask", "Lotus Petal", "Cabal Therapy", "Dark Ritual")]
    for _ in range(rng.randint(0, 3)):
        if spent:
            gy.append(take(pool, rng.choice(spent)))
    rng.shuffle(gy)
    return gy


def t_reanimate(card, need, n_lands, decks, instant=False):
    def make(rng):
        deck = rng.choice(decks)
        pool = read_deck(deck)[0]
        take(pool, card)
        bf = pick_lands(rng, pool, rng.randint(*n_lands), need, CHOICE_LANDS)
        return Opp(deck, [], card, bf, reanimation_gy(rng, pool), ["cast:" + card], instant=instant), pool
    return make


def t_show_and_tell(rng):
    deck = rng.choice(("heldout/show_and_tell", "league/reanimator"))
    main, side = read_deck(deck)
    pool = main
    take(pool, "Show and Tell")
    fat = [c for c in pool if c in ("Emrakul, the Aeons Torn", "Atraxa, Grand Unifier", "Griselbrand", "Omniscience",
                                    "Archon of Cruelty")]
    hand = [take(pool, rng.choice(fat))]
    bf = pick_lands(rng, pool, rng.randint(3, 4), "U", CHOICE_LANDS)
    if rng.random() < 0.3 and "Lotus Petal" in pool:
        bf.append(take(pool, "Lotus Petal"))
    return Opp(deck, hand, "Show and Tell", bf, [], ["cast:Show and Tell"]), pool


def t_sneak_attack(rng):
    deck = "heldout/show_and_tell"
    pool = read_deck(deck)[0]
    take(pool, "Sneak Attack")
    fat = [c for c in pool if c in ("Emrakul, the Aeons Torn", "Atraxa, Grand Unifier")]
    hand = [take(pool, rng.choice(fat)) for _ in range(rng.choice((1, 1, 2)))]
    bf = ["Sneak Attack"] + pick_lands(rng, pool, rng.randint(1, 4), "R", CHOICE_LANDS)
    return Opp(deck, hand, None, bf, [], ["activate:Sneak Attack"], instant=True), pool


def t_natural_order(rng):
    deck = rng.choice(("league/elves", "league/cradle_control"))
    pool = read_deck(deck)[0]
    take(pool, "Natural Order")
    elves = [c for c in pool if c in ELVES]
    bf = [take(pool, rng.choice(elves)) for _ in range(rng.choice((1, 2, 2, 3)))]
    bf += pick_lands(rng, pool, rng.randint(4, 5), "GG", CHOICE_LANDS)
    return Opp(deck, [], "Natural Order", bf, [], ["cast:Natural Order"], True), pool


def t_gsz(rng):
    deck = rng.choice(("league/elves", "league/cradle_control"))
    pool = read_deck(deck)[0]
    take(pool, "Green Sun's Zenith")
    elves = [c for c in pool if c in ELVES]
    bf = [take(pool, rng.choice(elves)) for _ in range(rng.choice((0, 1, 2)))]
    lands = pick_lands(rng, pool, rng.randint(2, 4), "G", CHOICE_LANDS)
    x = rng.randint(0, max(0, min(2, len(lands) + len(bf) - 2)))
    return Opp(deck, [], "Green Sun's Zenith", bf + lands, [], ["cast:Green Sun", "x:X = %d" % x], bool(bf)), pool


def t_aether_vial(rng):
    deck = "league/death_and_taxes"
    pool = read_deck(deck)[0]
    take(pool, "Aether Vial")
    bf = ["Aether Vial"] + pick_lands(rng, pool, rng.randint(1, 3), "W", CHOICE_LANDS)
    counters = rng.choice((1, 2, 2, 3))
    creatures = [c for c in pool if c in ("Thalia, Guardian of Thraben", "Stoneforge Mystic", "Phelia, Exuberant Shepherd",
                                          "White Orchid Phantom", "Recruiter of the Guard", "Skyclave Apparition",
                                          "Flickerwisp", "Clarion Conqueror", "Witch Enchanter")]
    hand = [take(pool, rng.choice(creatures)) for _ in range(rng.randint(1, 2))]
    return Opp(deck, hand, None, bf, [], ["activate:Aether Vial"], instant=True, counters=counters), pool


def t_neg_cantrip(rng):
    deck = rng.choice(("league/reanimator", "heldout/show_and_tell", "league/uw_control", "league/reanimator_top8"))
    pool = read_deck(deck)[0]
    cards = [c for c in ("Brainstorm", "Ponder", "Faithless Looting", "Careful Study") if c in pool]
    card = take(pool, rng.choice(cards))
    gy = reanimation_gy(rng, pool) if "reanimator" in deck and rng.random() < 0.6 else []
    bf = pick_lands(rng, pool, rng.randint(1, 3), "U" if card != "Faithless Looting" else "R", CHOICE_LANDS)
    return Opp(deck, [], card, bf, gy, ["cast:" + card], instant=card == "Brainstorm"), pool


def t_neg_creature(rng):
    deck = rng.choice(("league/elves", "league/death_and_taxes", "league/cradle_control"))
    pool = read_deck(deck)[0]
    cands = [c for c in pool if c in ELVES + ("Thalia, Guardian of Thraben", "Stoneforge Mystic",
                                                 "Recruiter of the Guard", "White Orchid Phantom",
                                                 "Wight of the Reliquary", "Springheart Nantuko")]
    card, n = rng.choice(cands), rng.randint(3, 4)
    need = "G" if deck != "league/death_and_taxes" else "W"
    take(pool, card)
    bf = pick_lands(rng, pool, n, need, CHOICE_LANDS)
    return Opp(deck, [], card, bf, [], ["cast:" + card.split(",")[0]]), pool


def t_neg_removal(rng):
    deck = rng.choice(("league/death_and_taxes", "league/wrb_energy", "league/burn", "league/reanimator_top8",
                       "league/stoneblade"))
    pool = read_deck(deck)[0]
    cards = [c for c in ("Swords to Plowshares", "Lightning Bolt", "Thoughtseize", "Fatal Push", "Chain Lightning",
                         "Unmask") if c in pool]
    card = take(pool, rng.choice(cards))
    need = {"Swords to Plowshares": "W", "Lightning Bolt": "R", "Chain Lightning": "R"}.get(card, "B")
    bf = pick_lands(rng, pool, rng.randint(1, 3), need, CHOICE_LANDS)
    return Opp(deck, [], card, bf, [], ["cast:" + card],
               instant=card in ("Swords to Plowshares", "Lightning Bolt", "Fatal Push")), pool


def t_neg_activation(rng):
    deck = rng.choice(("league/reanimator", "league/elves", "league/death_and_taxes", "league/stoneblade",
                       "league/cradle_control"))
    pool = read_deck(deck)[0]
    cands = [c for c in pool if any(w in c for w in ("Strand", "Delta", "Tarn", "Mesa", "Flats", "Catacombs",
                                                     "Rainforest", "Heath", "Foothills"))] + \
        [c for c in pool if c in ("Wasteland", "Ghost Quarter")]
    card = take(pool, rng.choice(cands))
    bf = [card] + pick_lands(rng, pool, rng.randint(1, 3), "", CHOICE_LANDS)
    return Opp(deck, [], None, bf, [], ["activate:" + card.split(",")[0]], instant=True), pool


TEMPLATES = {
    # The exemption's objects.
    "reanimate": t_reanimate("Reanimate", "B", (1, 3), ("league/reanimator", "league/reanimator_top8")),
    "animate_dead": t_reanimate("Animate Dead", "B", (2, 3), ("league/reanimator", "league/reanimator_top8")),
    "shallow_grave": t_reanimate("Shallow Grave", "B", (2, 3), ("league/reanimator_top8",), instant=True),
    "show_and_tell": t_show_and_tell,
    "natural_order": t_natural_order,
    "gsz": t_gsz,
    "sneak_attack": t_sneak_attack,
    "aether_vial": t_aether_vial,
    # Negatives: the opponent's stack object is not one of them.
    "neg_cantrip": t_neg_cantrip,
    "neg_creature": t_neg_creature,
    "neg_removal": t_neg_removal,
    "neg_activation": t_neg_activation,
}
POSITIVE = ("reanimate", "animate_dead", "shallow_grave", "show_and_tell", "natural_order", "gsz", "sneak_attack",
            "aether_vial")
# Seeds per template and mode.
PLAN = {"forced": {t: 160 if t in POSITIVE else 100 for t in TEMPLATES}, "net": {t: 160 for t in POSITIVE}}
PLAN["forced"].update({"show_and_tell": 240, "gsz": 240, "natural_order": 240})


PRIEST_CREATURES = ("Tamiyo, Inquisitive Student", "Phelia, Exuberant Shepherd", "Stoneforge Mystic",
                    "Thalia, Guardian of Thraben", "Quantum Riddler", "Ajani, Nacatl Pariah", "Guide of Souls",
                    "Ocelot Pride", "Murktide Regent", "White Orchid Phantom", "Recruiter of the Guard", "Amped Raptor",
                    "Voice of Victory", "Skyclave Apparition", "Orcish Bowmasters")
PRIEST_OTHER = ("Teferi, Time Raveler", "The One Ring", "Disruptor Flute", "Aether Vial", "Static Prison")


def priest_side(rng, creature):
    """(deck, hand, battlefield, graveyard, library) of the holding seat; `creature` "never", "maybe" or "always":
    whether one of its creatures starts on the battlefield."""
    deck = rng.choice(PRIEST_DECKS)
    pool = read_deck(deck)[0]
    pool = ["Plains" if c in HOLDER_KEEP_OFF else c for c in pool]
    bf = pick_lands(rng, pool, rng.randint(3, 6), "W", HOLDER_KEEP_OFF)
    creatures = [c for c in pool if c in PRIEST_CREATURES]
    if creature == "always" or (creature == "maybe" and rng.random() < 0.3):
        bf.append(take(pool, rng.choice(creatures)))
    others = [c for c in pool if c in PRIEST_OTHER]
    if others and rng.random() < 0.15:
        bf.append(take(pool, rng.choice(others)))
    gy = []
    spent = [c for c in pool if c in ("Brainstorm", "Ponder", "Swords to Plowshares", "Force of Will", "Thoughtseize",
                                     "Stifle", "Cabal Therapy", "Flooded Strand", "Polluted Delta", "Arid Mesa",
                                     "Marsh Flats", "Wasteland")]
    for _ in range(rng.randint(0, 3)):
        if spent:
            gy.append(take(pool, rng.choice(spent)))
    rng.shuffle(pool)
    hand = [PRIEST] + pool[:6]
    return deck, hand, bf, gy, pool[6:]


def setup(template, mode, seed):
    """The engine's arguments of one setup, and its description."""
    rng = random.Random("%s/%s/%d" % (template, mode, seed))
    opp, opool = TEMPLATES[template](rng)
    creature = "never" if opp.creatures else ("always" if template == "neg_removal" else "maybe")
    pdeck, phand, pbf, pgy, plib = priest_side(rng, creature)
    rng.shuffle(opool)
    key = opp.key
    swap = rng.random() < SWAP_SHARE
    # A forced opponent passes until its action. Its opening hand is seven cards, so it plays a land on each turn
    # it waits through (a discard to hand size, an attack or a block is a mandatory choice its waiting script
    # cannot make); an opponent with creatures acts at its first chance. `depth`: the key card's place in the
    # library (None: in the opening hand); `drops`: the lands it plays first; `delay`: the priority windows it
    # passes before acting.
    depth, drops, delay = None, 0, 0
    if mode == "forced" and not opp.creatures:
        if opp.counters:
            drops, delay = opp.counters - 1, rng.choice((0, 0, 1, 2))
        else:
            delay = rng.randint(0, 6) if opp.instant else rng.choice((0, 0, 1, 2))
            if key is not None:
                depth = rng.choice((None, None, None, 0, 1, 2))
                drops = depth + 1 if depth is not None else int(delay > 0)
            else:
                drops = max(rng.choice((0, 0, 1, 2)), int(delay > 0))
    elif mode == "net" and key is not None:
        depth = rng.choice((None, None, 0, 1, 2))
    ohand = list(opp.hand) + ([key] if key is not None and depth is None else [])
    lands = [c for c in opool if is_land(c) and c not in CHOICE_LANDS and c not in LEGENDARY_LANDS]
    rng.shuffle(lands)
    drop_lands = [take(opool, c) for c in lands[:drops]]
    ohand += drop_lands
    fill = max(0, 7 - len(ohand))
    ohand += opool[:fill]
    olib = opool[fill:]
    if depth is not None:
        olib.insert(depth, key)
    ps, os_ = ("b", "a") if swap else ("a", "b")
    life = (20, 20, 20, 18, 16, 14, 11, 8)
    args = ["--hand-" + ps, flag(phand), "--library-" + ps, flag(plib), "--battlefield-" + ps, flag(pbf),
            "--hand-" + os_, flag(ohand), "--library-" + os_, flag(olib), "--battlefield-" + os_, flag(opp.battlefield),
            "--life-" + ps, str(rng.choice(life)), "--life-" + os_, str(rng.choice(life[:6]))]
    if pgy:
        args += ["--graveyard-" + ps, flag(pgy)]
    if opp.graveyard:
        args += ["--graveyard-" + os_, flag(opp.graveyard)]
    argmax = seed % ARGMAX_EVERY == 0
    opt = ":argmax" if argmax else ""
    args += ["--agent-" + ps, "nn:%s%s" % (MODEL, opt)]
    seat_key = os_.upper() + ":"
    if mode == "forced":
        if opp.counters:
            specs = []
            for i in range(opp.counters):
                specs.append(VIAL_ACCEPT)
                if i < drops:
                    specs.append("land:" + flag([drop_lands[i]]))
        else:
            specs = ["land:" + flag([c]) for c in drop_lands]
        specs += ["pass"] * delay + list(opp.specs)
        args += ["--agent-" + os_, "play:" + ",".join(seat_key + x for x in specs)]
    else:
        args += ["--agent-" + os_, "nn:%s%s" % (OPPONENT, opt)]
    args += ["--play", "A:keep,B:keep", "--trajectory-seats", ps.upper(), "--max-game-decisions", str(CAP[mode]),
             "--game-seed", str(seed)]
    desc = {"template": template, "mode": mode, "seed": seed, "priest_seat": ps.upper(), "priest_deck": pdeck,
            "opp_deck": opp.deck, "key": key, "key_depth": depth, "land_drops": drops, "delay": delay,
            "vial_counters": opp.counters, "argmax": argmax}
    return args, desc


def setup_name(template, mode, seed):
    return "%s__%s__s%d" % (template, mode, seed)


def plan(only=None, seeds=None):
    out = []
    for mode, per in PLAN.items():
        for t, n in per.items():
            if only and t not in only:
                continue
            for s in range(1, (seeds or n) + 1):
                out.append((t, mode, s))
    return out


def play(job, out_root=GAMES, narrative=False):
    t, mode, seed = job
    name = setup_name(t, mode, seed)
    d = os.path.join(out_root, name)
    if os.path.exists(os.path.join(d, "exit.txt")):
        return name
    os.makedirs(d, exist_ok=True)
    args, desc = setup(t, mode, seed)
    cmd = [ENGINE] + args + ["--trajectory-out", d] + (["--narrative", "--trace-decisions"] if narrative else [])
    json.dump({"cmd": cmd, "setup": desc}, open(os.path.join(d, "cmd.json"), "w"), indent=1)
    with open(os.path.join(d, "out.txt"), "w") as fo, open(os.path.join(d, "err.txt"), "w") as fe:
        rc = subprocess.call(cmd, cwd=os.path.join(REPO, "bin"), stdout=fo, stderr=fe)
    with open(os.path.join(d, "exit.txt"), "w") as f:
        f.write("%d\n" % rc)
    return name


def summarize(jobs):
    out = {}
    for t, mode, seed in jobs:
        name = setup_name(t, mode, seed)
        d = os.path.join(GAMES, name)
        if not os.path.exists(os.path.join(d, "exit.txt")):
            continue
        text = open(os.path.join(d, "err.txt")).read() + open(os.path.join(d, "out.txt")).read()
        m = re.search(r"GAME_RESULT: \d+ (Player (A|B) wins|draw)", text)
        out[name] = {"template": t, "mode": mode, "seed": seed, "exit": int(open(os.path.join(d, "exit.txt")).read()),
                     "fatal": [l for l in text.splitlines() if "FATAL" in l][:5],
                     "result": m.group(2) or "draw" if m else None,
                     "cap": bool(re.search(r"^GAME_CAP:", text, re.M)),
                     "episodes": sorted(f for f in os.listdir(d) if f.endswith(".rmtraj")),
                     "setup": json.load(open(os.path.join(d, "cmd.json")))["setup"]}
    return out


def write_summary():
    """``GAMES/summary.json`` over every setup played; returns its ``setups``."""
    s = summarize(plan())
    json.dump({"model": MODEL, "opponent": OPPONENT, "setups": s}, open(os.path.join(GAMES, "summary.json"), "w"),
              indent=1)
    return s


def stage_run(args):
    jobs = plan(args.only, args.seeds)
    print("%d setups: %s" % (len(jobs), ", ".join("%s/%s %d" % (m, t, n) for m, per in PLAN.items()
                                                  for t, n in per.items() if not args.only or t in args.only)),
          flush=True)
    os.makedirs(GAMES, exist_ok=True)
    t0 = time.time()
    done = 0
    with cf.ThreadPoolExecutor(args.jobs) as pool:
        for _ in pool.map(play, jobs):
            done += 1
            if done % 100 == 0:
                print("  %d / %d setups  %.0fs" % (done, len(jobs), time.time() - t0), flush=True)
    s = write_summary()
    bad = {n: r for n, r in s.items() if r["exit"] != 0 or r["fatal"]}
    print("setups %d, nonzero exits %d, with FATAL %d, capped %d, without an episode %d" % (
        len(s), sum(r["exit"] != 0 for r in s.values()), sum(bool(r["fatal"]) for r in s.values()),
        sum(r["cap"] for r in s.values()), sum(not r["episodes"] for r in s.values())), flush=True)
    for n, r in list(bad.items())[:40]:
        print("   %s exit %d %s" % (n, r["exit"], r["fatal"][:1]))
    print("T5B RUN DONE %.0fs" % (time.time() - t0), flush=True)


# ── labelling ────────────────────────────────────────────────────────────────────────────────

def stack_objects(x):
    """Per decision of an expanded batch: the opponent's stack objects as ``kind:card`` names (top first)."""
    import lab
    import rules
    tt, tc, mask = x["tok_type"], x["tok_cat"], x["tok_mask"]
    col, off = lab.catslot("stack", "controller_rel")
    kcol, koff = lab.catslot("stack", "kind")
    out = []
    kinds = lab.ENUMS["stack_kind"]
    for b in range(tt.shape[0]):
        names = []
        for t in range(tt.shape[1]):
            if tt[b, t] == lab.T_STACK and mask[b, t] and tc[b, t, col] - off - 1 == lab.OPPONENT:
                c = int(x["tok_card"][b, t, 0])
                names.append("%s:%s" % (kinds[tc[b, t, kcol] - koff - 1].lower(), lab.VOCAB.get(c, "?") if c >= 0
                                        else "none"))
        out.append(names)
    del rules
    return out


def uncast_object(names):
    """The first of `names` that is one of the exemption's objects, else None."""
    import rules
    ex = rules.EXEMPTIONS["enters_uncast"]
    listed = {"spell": ex["spells"], "triggered": ex["triggers"], "activated": ex["activations"]}
    for n in names:
        k, c = n.split(":", 1)
        if c in listed.get(k, ()):
            return n
    return None


def label_files(files):
    """Per eligible decision of the episode files, in ``head_inputs.trajectory_batches`` order: (file index, step,
    opponent's stack object names, the listed object or None); per row of a Containment Priest cast row at a
    priority decision: its decision index and kind."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import numpy as np
    import head_inputs as HI
    import lab
    import rules
    decs, priest = [], []
    pid = lab.CARD_ID[PRIEST]
    for fi, path in enumerate(files):
        ep = lab.E.read_episode(path)
        steps = HI.eligible_steps(ep)
        for i in range(0, len(steps), HI.CHUNK):
            part = steps[i:i + HI.CHUNK]
            x = lab.E.expand([(ep, int(d)) for d in part])
            ctx, rows = rules.label_batch(x, ep.sideboarding[part])
            objs = stack_objects(x)
            for j, d in enumerate(part):
                di = len(decs)
                decs.append((fi, int(d), objs[j], uncast_object(objs[j])))
                on = rows["cast"][j] & (rows["card"][j] == pid) & ctx["priority_decision"][j]
                for r in np.nonzero(on)[0]:
                    priest.append((di, int(rows["kind"][j, r]), int(ctx["moment"][j]), bool(ctx["enters_uncast"][j])))
    return decs, priest


def stage_summary(args):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import head_inputs as HI
    import rules
    s = write_summary()
    files = sorted(glob.glob(os.path.join(GAMES, "*", "*.rmtraj")))
    decs, priest = label_files(files)
    tab = collections.defaultdict(lambda: collections.Counter())
    for di, kind, moment, cond in priest:
        fi = decs[di][0]
        name = os.path.basename(os.path.dirname(files[fi]))
        split = "test" if HI.match_split(name) else "fit"
        tmpl = s[name]["template"] + "/" + s[name]["mode"]
        obj = decs[di][3] or (decs[di][2][0] if decs[di][2] else "empty")
        k = rules.KINDS[kind]
        tab["kind"][(k, split)] += 1
        tab["template"][(tmpl, k, split)] += 1
        tab["object"][(obj, k, split)] += 1
        tab["moment"][(rules.MOMENTS[moment], k)] += 1
    out = {k: {"|".join(map(str, kk)): v for kk, v in sorted(c.items())} for k, c in tab.items()}
    out["setups"] = len(s)
    out["episodes"] = len(files)
    out["decisions"] = len(decs)
    json.dump(out, open(os.path.join(T5B, "rows.json"), "w"), indent=1)
    for k in ("kind", "template", "object", "moment"):
        print("== %s" % k)
        for kk, v in out[k].items():
            print("   %-60s %d" % (kk, v))
    print("setups %d, episodes %d, eligible decisions %d" % (len(s), len(files), len(decs)))


def stage_probe(args):
    d = os.path.join(T5B, "probe")
    name = setup_name(args.template, args.mode, args.seed)
    if os.path.exists(os.path.join(d, name, "exit.txt")):
        os.remove(os.path.join(d, name, "exit.txt"))
    play((args.template, args.mode, args.seed), out_root=d, narrative=True)
    print(open(os.path.join(d, name, "exit.txt")).read().strip(), name)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="stage", required=True)
    r = sub.add_parser("run")
    r.add_argument("--jobs", type=int, default=28)
    r.add_argument("--only", nargs="*")
    r.add_argument("--seeds", type=int)
    p = sub.add_parser("probe")
    p.add_argument("template")
    p.add_argument("mode")
    p.add_argument("seed", type=int)
    sub.add_parser("summary")
    args = ap.parse_args()
    {"run": stage_run, "probe": stage_probe, "summary": stage_summary}[args.stage](args)


if __name__ == "__main__":
    main()
