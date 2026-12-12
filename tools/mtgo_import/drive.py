#!/usr/bin/env python3
"""The lockstep driver (docs/roadmap.md §5, item 4): a recorded MTGO game played again in the
engine, every decision of both seats answered from the record, the engine's state checked
against the record's snapshots as it goes, and the game's decision log (RMLOG) written.

    python3 tools/mtgo_import/drive.py GAMEFILE [--setup SETUP.json | --match] [--opp-deck STEM]
        [--opp-threshold T] [--out GAME.rmlog] [--report REPORT.json] [--verbose] [--narrative FILE]
        [--binary PATH] [--stem STEM] [--no-replay]

The engine runs on the machine protocol (`--machine`) with both seats on its stream, under
`--closed-decklist`, `--no-shuffle`, the setup's decks and random script (`reconstruct.py`,
README.md "The engine's inputs") and `--decision-log`, with auto-mana on: mana is paid by the
engine's auto-payer and MTGO's payments are no decisions. The intents are `intents.py`'s; the
matching, passing and default rules, the comparison and the report are in README.md ("The
lockstep driver"). With `--out` it writes beside the decision log the provenance sidecar
`<stem>.provenance.json` (provenance.py). A game whose opponent needs a deck (no list at or
above the threshold, no `--opp-deck`) is not played and writes neither. Exit status: 0 when the
game converted (every intent matched, the recorded end reached, the result and the replay
agreeing, the opponent's hand at each of its decisions the setup's), 1 otherwise.
"""

import argparse
import collections
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
REPO = os.path.normpath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(REPO, "python"))

import cards as cardmod  # noqa: E402
import gamefile  # noqa: E402
import intents as intentmod  # noqa: E402
import provenance  # noqa: E402
import reconstruct  # noqa: E402
import statemsg  # noqa: E402

import rm_driver  # noqa: E402
from rm_agent import SeatFrames  # noqa: E402

BIN_DIR = os.path.join(REPO, "bin")
DEFAULT_BINARY = os.path.join(BIN_DIR, "debug", "robomage")
CONCEDE_GAME = -2
NONE16 = 0xFFFF
SEATS = {1: "A", 2: "B"}
STEP_ORDER = ["UNTAP", "UPKEEP", "DRAW", "FIRST_MAIN", "BEGIN_COMBAT", "DECLARE_ATTACKERS",
              "DECLARE_BLOCKERS", "FIRST_STRIKE_DAMAGE", "COMBAT_DAMAGE", "END_OF_COMBAT",
              "SECOND_MAIN", "END_STEP", "CLEANUP"]
# Pending tags of a decision taken in the middle of something: an action half announced (its
# targets or costs being chosen), an object resolving, triggers being put on the stack. MTGO's
# snapshots show such states only now and then, and partly, so they are not compared.
# How the row of a yes / no choice that declines begins.
NEGATIVE_WORDS = ("don't", "do not", "no", "decline", "skip", "not ")
MID_ACTION_TAGS = ("CAST", "ACTIVATION", "TRIGGER_PLACE", "RESOLUTION")
DECLARATION_CATS = {"SELECT_ATTACKER", "CONFIRM_ATTACKERS", "SELECT_BLOCKER", "CONFIRM_BLOCKERS"}
# The cast variants a plain cast ("casts X.") is not made with.
ALT_VARIANTS = {"FLASHBACK", "EVOKE", "ESCAPE", "WARP", "ALT_COST", "WITHOUT_MANA_COST", "IMPENDING",
                "OVERLOAD", "BESTOW", "PREPARED", "FACE_DOWN", "SUSPEND"}
# The variants (or description words) each recorded way of casting needs.
HOW_VARIANTS = {"free": ({"ALT_COST", "WITHOUT_MANA_COST"}, ("alternate cost", "without paying")),
                "warp": ({"WARP"}, ("warp",)),
                # Evoke with a cost other than mana (Endurance's) is offered as an alternate cost.
                "evoke": ({"EVOKE"}, ("evoke", "alternate cost")),
                "alt": ({"ALT_COST"}, ("alternate cost",)),
                "flashback": ({"FLASHBACK"}, ("flashback",))}


# The engine's frames decoded in full: the driver reads tables the agent view leaves out.
rm_driver.FRAME_TABLES = None


def key(name):
    """A card name compared across MTGO and the engine: folded, a token's " Token" suffix off."""
    if name is None:
        return "?"
    if name.endswith(intentmod.ABILITY):  # a stack ability (intents.snapshot_stack)
        return key(name[:-len(intentmod.ABILITY)]) + "+ability"
    k = cardmod.fold(name)
    return k[:-5] if k.endswith("token") and len(k) > 5 else k


def step_index(step):
    return STEP_ORDER.index(step) if step in STEP_ORDER else -1


# ── The engine's decision as the driver reads it ────────────────────────────────────────────

class Row:
    """One menu row: `index`, `cat` (action category), `type`, `card` (its card's name, None for
    none or hidden), `ctrl` ("A" / "B" / None: the source object's controller), `player` (a player
    row's seat), `desc`, `variants` (cast variant names), `ability` (the script line of an
    activated ability's definition)."""

    __slots__ = ("index", "cat", "type", "card", "ctrl", "player", "desc", "variants", "ability", "ordinal")

    def __init__(self, index, cat, desc="", card=None, ctrl=None, player=None, type_="CHOICE",
                 variants=(), ability="", ordinal=-1):
        self.index, self.cat, self.desc, self.card, self.ctrl = index, cat, desc, card, ctrl
        self.player, self.type, self.variants, self.ability = player, type_, set(variants), ability
        self.ordinal = ordinal


class View:
    """The deciding seat's STATE frame: its turn, step and players, the objects it can see by
    name, the stack, the pending decision and the menu (`Row`s)."""

    def __init__(self, frame, seat):
        en = seat.en
        cards = seat.cards
        t = frame.tables
        self.seat = frame.viewer
        self.decision = t["header"][0]["decision"]
        tr = t["turn"][0]
        self.turn = tr["turn"]
        self.step = en["step"][tr["step"]]
        self.active = SEATS.get(tr["active"])
        self.players = {SEATS[p["player"]]: p for p in t.get("player", [])}
        zones = en["zone"]
        creature = 1 << en["card_type"].index("Creature")
        self.objects = {}
        for o in t.get("object", []):
            cid = o["card"]
            if cid == NONE16:
                name = None
            elif o["copy_of"] != NONE16:
                name = cards.name(o["copy_of"])
            else:
                name = cards.name(cid, back=bool(o["transformed"]))
            self.objects[o["handle"]] = {
                "zone": zones[o["zone"]], "owner": SEATS.get(o["owner"]), "controller": SEATS.get(o["controller"]),
                "name": name, "tapped": bool(o["tapped"]), "creature": bool(o["types"] & creature),
                "power": o["power"], "toughness": o["toughness"], "token": bool(o["token"])}
        kinds = en["stack_kind"]
        creators = {d["seq"]: d["creator_card"] for d in t.get("delayed_trigger", [])}
        self.stack = []       # top first: (name, kind, controller)
        self.stack_alts = []  # top first: the names (keys) each stack object may be recorded under
        for r in sorted(t.get("stack", []), key=lambda r: r["pos"]):
            sc = r["source_card"]
            name = cards.name(sc) if sc != NONE16 else None
            names = {name}
            src = self.objects.get(r["source"]) if r["source"] else None
            if kinds[r["kind"]] != "SPELL" and src is not None and src["zone"] == "BATTLEFIELD" and src["name"]:
                name = src["name"]  # an ability of a permanent as it is now (a copy's copied card)
                names.add(name)
            if r["delayed"] and creators.get(r["delayed"], NONE16) != NONE16:
                # A delayed trigger: MTGO names it by the card that created it.
                names.add(cards.name(creators[r["delayed"]]))
            suffix = "" if kinds[r["kind"]] == "SPELL" else intentmod.ABILITY
            self.stack.append((name, kinds[r["kind"]], SEATS.get(r["controller"])))
            self.stack_alts.append({key((n or "?") + suffix) for n in names})
        pend = (t.get("pending") or [None])[0]
        self.pending_tag = en["pending_tag"][pend["tag"]] if pend else None
        self.pending_card = cards.name(pend["source_card"]) if pend and pend["source_card"] != NONE16 else None
        lines = seat.ability_lines
        cats, types, variants = en["action_category"], en["action_type"], en["cast_variant"]
        self.menu = []
        self.record_pt = None  # set by the driver: (MTGO id, line) -> the record's (power, toughness)
        self.handles = []  # menu row -> its source object's handle (0 for none)
        for i, r in enumerate(t.get("menu", [])):
            self.handles.append(r["source"])
            src = self.objects.get(r["source"]) if r["source"] else None
            if src is not None:
                card, ctrl = src["name"], src["controller"]
            else:
                card = cards.name(r["source_card"]) if r["source_card"] != NONE16 else None
                ctrl = None
            vs = [v for b, v in enumerate(variants) if r["variant"] >> b & 1]
            self.menu.append(Row(i, cats[r["category"]], r["description"], card, ctrl,
                                 SEATS.get(r["source_player"]), types[r["type"]], vs,
                                 lines.get((r["ab_card"], r["ab_index"]), ""), r["ordinal"]))
        self.cats = {r.cat for r in self.menu}

    @property
    def priority(self):
        return "PASS_PRIORITY" in self.cats

    def pass_row(self):
        for r in self.menu:
            if r.cat == "PASS_PRIORITY":
                return r.index
        return None

    def by_record_pt(self, rows, mtgo_id, line):
        """Of several rows naming objects of the same name, those whose power / toughness is the
        record's for the MTGO object `mtgo_id` at `line` (its latest state message): which of two
        same-named creatures the record means. The rows unchanged when that says nothing."""
        if len(rows) < 2 or mtgo_id is None or self.record_pt is None:
            return rows
        pt = self.record_pt(mtgo_id, line)
        if pt is None:
            return rows
        hit = []
        for r in rows:
            o = self.objects.get(self.handles[r.index])
            if o is not None and (o["power"], o["toughness"]) == pt:
                hit.append(r)
        return hit or rows

    def stack_names(self):
        return sorted(key(n) for n, _k, _c in self.stack)

    def stack_fits(self, names):
        """Whether the recorded stack (names, any order: a snapshot has no stack order) is this
        one: each recorded name one of an engine object's names, every object used once."""
        return self.stack_fits_keys([key(n) for n in names])

    def stack_fits_keys(self, keys):
        return stack_fits(self.stack_alts, keys)

    def where(self):
        return "turn %d %s (Player %s active)" % (self.turn + 1, self.step, self.active)

    def menu_text(self):
        return ["    %2d: [%s] %s" % (r.index, r.cat, r.desc) for r in self.menu]

    def wire(self, row):
        """The integer sent for a row: -1 for an attacker / blocker declaration's last row."""
        if row >= 0 and row == len(self.menu) - 1 and DECLARATION_CATS & self.cats:
            return -1
        return row


class DriverSeat(SeatFrames):
    """A seat's frames plus its CARDS frame's ability lines: (card, index) -> script line."""

    def feed(self, frame, schema):
        super().feed(frame, schema)
        if frame.kind == "CARDS":
            self.ability_lines = {(r["card"], r["index"]): r["line"] for r in frame.tables.get("card_ability", [])}


# ── Matching an intent against a menu ───────────────────────────────────────────────────────

_WORD = re.compile(r"[a-z]+")
_DESCRIPTION = re.compile(r"(?:SpellDescription|TriggerDescription)\$\s*([^|]*)")


def _words(text):
    return set(_WORD.findall((text or "").lower()))


def ability_score(text, line):
    """How well a recorded ability text fits an ability's script line: the words they share
    (the line's description first)."""
    m = _DESCRIPTION.search(line or "")
    target = _words(m.group(1) if m else line)
    return len(_words(text) & target)


def stack_fits(alts, names):
    if len(alts) != len(names):
        return False
    left = list(alts)
    # The objects with fewer names first, so an object with alternatives never takes a name an
    # object without them needs.
    for n in sorted(names, key=lambda n: sum(1 for a in alts if n in a)):
        fits = [a for a in left if n in a]
        if not fits:
            return False
        left.remove(min(fits, key=len))
    return True


def same(a, b):
    return a is not None and b is not None and key(a) == key(b)


def match_rows(intent, view):
    """The menu rows that carry out `intent` at this decision, best first (empty: none). Matching
    is by meaning: category, card, ability text, target, cast variant; never by row index."""
    menu = view.menu
    k = intent.kind

    def cat(*cs):
        return [r for r in menu if r.cat in cs]

    if k == "keep":
        return cat("KEEP_HAND")
    if k == "mulligan":
        return cat("MULLIGAN")
    if k == "bottom":
        return [r for r in cat("BOTTOM_DECK_CARD") if same(r.card, intent.card)]
    if k == "play_land":
        return [r for r in cat("PLAY_LAND") if same(r.card, intent.card)]
    if k == "cast":
        rows = [r for r in cat("CAST_SPELL") if same(r.card, intent.card)]
        zone = (intent.origin or "hand").upper()
        rows = [r for r in rows if view.objects.get(view.handles[r.index], {}).get("zone", zone) == zone]
        if intent.how in HOW_VARIANTS:
            vs, words = HOW_VARIANTS[intent.how]
            return [r for r in rows if r.variants & vs or any(w in r.desc.lower() for w in words)]
        return [r for r in rows if not r.variants & ALT_VARIANTS]
    if k == "activate":
        rows = [r for r in cat("ACTIVATE_ABILITY") if same(r.card, intent.card)]
        if len({r.ability for r in rows}) > 1 and intent.ability_text:
            best = max(ability_score(intent.ability_text, r.ability) for r in rows)
            rows = [r for r in rows if ability_score(intent.ability_text, r.ability) == best]
        return rows
    if k in ("target", "trigger_target"):
        if k == "trigger_target" and not same(view.pending_card, intent.card):
            return []
        rows = cat("SELECT_TARGET", "DIVIDE_DAMAGE")
        t = intent.target or {}
        if t.get("none"):
            return [r for r in rows if r.desc.lower() == "no target"]
        if "card" in t:
            return [r for r in rows if r.player is None and same(r.card, t["card"])]
        if "player" in t:
            return [r for r in rows if r.player == t["player"]]
        if t.get("text"):
            # A spell or ability on the stack, written as its source's name (Stifle's target).
            return [r for r in rows if r.player is None and key(r.desc) in (key(t["text"]), key(t["text"] + "'s ability"))]
        return []
    if k == "surveil":
        word = "on top" if intent.dest == "top" else "graveyard"
        rows = [r for r in menu if word in r.desc.lower() and r.cat in ("TOP_LIBRARY", "OTHER_CHOICE", "CHOOSE_CARD")]
        if intent.card is not None:
            rows = [r for r in rows if same(r.card, intent.card) or key(intent.card) in key(r.desc)]
        return rows
    if k == "search":
        rows = cat("SEARCH_LIBRARY")
        if intent.card is None:
            return [r for r in rows if "fail" in r.desc.lower()]
        return [r for r in rows if same(r.card, intent.card)]
    if k == "dig":
        rows = cat("DIG_CHOICE")
        if intent.card is None:
            return [r for r in rows if r.card is None]
        return [r for r in rows if same(r.card, intent.card)]
    if k == "discard":
        return [r for r in cat("DISCARD") if intent.card is None or same(r.card, intent.card)]
    if k == "optional":
        # "chooses to use / declines to use X's ability": a yes / no, or a may-shuffle (Ponder).
        if "SHUFFLE" in view.cats or "DONT_SHUFFLE" in view.cats:
            return cat("SHUFFLE" if intent.yes else "DONT_SHUFFLE")
        rows = cat("OPTIONAL_YESNO")
        negative = [r for r in rows if r.desc.lower().startswith(NEGATIVE_WORDS)]
        return negative if not intent.yes else [r for r in rows if r not in negative]
    if k == "pay_exile":
        return [r for r in cat("PAYING_COSTS") if same(r.card, intent.card)]
    if k == "delve":
        # How many cards (CHOOSE_X), then which (CHOOSE_CARD), each "(Delve)".
        n = len(intent.cards)
        rows = [r for r in cat("CHOOSE_X") if "delve" in r.desc.lower()
                and re.match(r"exile %d cards? from" % n, r.desc.lower())]
        left = list(intent.cards)
        for c in intent.pairs:  # the cards exiled so far
            left.remove(c)
        rows += [r for r in cat("CHOOSE_CARD", "PAYING_COSTS") if "delve" in r.desc.lower()
                 and any(key(r.desc) == key("Exile %s (Delve)" % c) for c in left)]
        return rows
    if k == "shuffle":
        return cat("SHUFFLE")
    if k == "x":
        return [r for r in cat("CHOOSE_X") if re.search(r"\bX = %d\b" % intent.target, r.desc)]
    if k == "number":
        return [r for r in cat("CHOOSE_X") if r.desc.strip() == str(intent.target)]
    if k == "return_cost":
        return [r for r in cat("RETURN_PERMANENT") if same(r.card, intent.card)]
    if k == "sacrifice":
        return [r for r in cat("SACRIFICE_PERMANENT") if same(r.card, intent.card)]
    if k == "enter_as":
        return [r for r in cat("CHOOSE_CARD") if r.desc.lower().startswith("enter as")
                and key(intent.card) in key(r.desc)]
    if k == "attack":
        if "ATTACK_TARGET" in view.cats:
            t = intent.pairs[intent.tdone][1] if intent.tdone < len(intent.pairs) else {}
            rows = cat("ATTACK_TARGET")
            if "card" in t:
                return [r for r in rows if r.player is None and same(r.card, t["card"])]
            return [r for r in rows if r.player is not None and r.player == t.get("player")]
        left = intent.cards[intent.done:]
        if left:
            return [r for r in cat("SELECT_ATTACKER") if same(r.card, left[0])]
        return cat("CONFIRM_ATTACKERS")
    if k == "block":
        if intent.done < len(intent.pairs):
            blocker, attacker = intent.pairs[intent.done]
            if "BLOCK_TARGET" in view.cats:
                rows = [r for r in cat("BLOCK_TARGET") if same(r.card, attacker)]
                mid = intent.ids[intent.done] if intent.done < len(intent.ids) else None
                return view.by_record_pt(rows, mid, intent.line)
            return [r for r in cat("SELECT_BLOCKER") if same(r.card, blocker)]
        return cat("CONFIRM_BLOCKERS")
    return []


def advance(intent, view, row):
    """Records that `row` was taken for `intent`; True when the intent is complete."""
    k = intent.kind
    if k == "attack":
        if row.cat == "SELECT_ATTACKER":
            intent.done += 1
            return False
        if row.cat == "ATTACK_TARGET":
            intent.tdone += 1
            return False
        return True
    if k == "delve":
        if row.cat != "CHOOSE_X":
            intent.pairs.append(next(c for c in intent.cards if key(row.desc) == key("Exile %s (Delve)" % c)))
        return len(intent.pairs) >= len(intent.cards)
    if k == "block":
        if row.cat == "SELECT_BLOCKER":
            # The blocker is picked; with several attackers it may block the engine asks which
            # next (BLOCK_TARGET), with one it declares the block at once (_settle_declarations).
            intent.tdone = 1
            return False
        if row.cat == "BLOCK_TARGET":
            intent.done += 1
            intent.tdone = 0
            return False
        return True
    return True


# ── The record's states ─────────────────────────────────────────────────────────────────────

class Recorded:
    """A snapshot as the comparison reads it: life, hand and library counts per seat, the
    public zones by name, the user's hand by name, and (soft) tapped state and power /
    toughness from its state message."""

    def __init__(self, header, snap, state, letter_of, user, spell_ids=()):
        self.counts = {}
        for p in snap["players"]:
            self.counts[letter_of(p["seat"])] = {"life": p["life"], "hand": p["hand"], "library": p["library"]}
        self.zones = {}
        self.user_hand = []
        ids = {}
        for cid, name, zone, owner, ctrl in intentmod.snapshot_cards(header, snap):
            if zone == "Battlefield":
                self.zones.setdefault(("battlefield", letter_of(ctrl)), []).append(key(name))
                ids[cid] = name
            elif zone in ("Graveyard", "Exile"):
                self.zones.setdefault((zone.lower(), letter_of(owner)), []).append(key(name))
            elif zone == "Stack":
                self.zones.setdefault(("stack", None), []).append(
                    key(name + ("" if cid in spell_ids else intentmod.ABILITY)))
            elif zone == "Hand" and letter_of(owner) == user:
                self.user_hand.append(key(name))
        for v in self.zones.values():
            v.sort()
        self.user_hand.sort()
        self.soft = None
        if state is not None:
            soft = {}
            for th in statemsg.things(state):
                tid = th.get(statemsg.KEY_THING_ID)
                if tid in ids:
                    soft.setdefault("tapped", []).append((key(ids[tid]), bool(th.get(statemsg.KEY_TAPPED))))
                    # A 0/0 is a noncreature's (a Clue's): a creature at 0/0 is gone.
                    if th.get(statemsg.KEY_POWER) or th.get(statemsg.KEY_TOUGHNESS):
                        soft.setdefault("pt", []).append((key(ids[tid]), th.get(statemsg.KEY_POWER) or 0,
                                                          th.get(statemsg.KEY_TOUGHNESS) or 0))
            for v in soft.values():
                v.sort()
            self.soft = soft


def engine_state(view, user):
    """The engine's state as `Recorded` reads a snapshot (the user's hand only when the user
    decides: the other seat's frame does not show it)."""
    counts = {s: {"life": p["life"], "hand": p["hand"], "library": p["library"]} for s, p in view.players.items()}
    zones = {}
    tapped, pt = [], []
    for o in view.objects.values():
        z = o["zone"]
        if z == "BATTLEFIELD":
            zones.setdefault(("battlefield", o["controller"]), []).append(key(o["name"]))
            tapped.append((key(o["name"]), o["tapped"]))
            if o["creature"]:
                pt.append((key(o["name"]), o["power"], o["toughness"]))
        elif z in ("GRAVEYARD", "EXILE"):
            zones.setdefault((z.lower(), o["owner"]), []).append(key(o["name"]))
    if view.stack:
        zones[("stack", None)] = [key(n) for n, _k, _c in view.stack]
    for v in zones.values():
        v.sort()
    hand = None
    if view.seat == user:
        hand = sorted(key(o["name"]) for o in view.objects.values() if o["zone"] == "HAND" and o["owner"] == user)
    return counts, zones, hand, {"tapped": sorted(tapped), "pt": sorted(pt)}


def hard_differences(rec, eng):
    counts, zones, hand, _soft = eng
    out = []
    for s in ("A", "B"):
        for f in ("life", "hand", "library"):
            a, b = rec.counts.get(s, {}).get(f), counts.get(s, {}).get(f)
            if a != b:
                out.append("Player %s %s: record %s, engine %s" % (s, f, a, b))
    for z in sorted(set(rec.zones) | set(zones), key=str):
        a, b = rec.zones.get(z, []), zones.get(z, [])
        if z[0] == "stack":
            continue  # compared when the snapshot is chosen (View.stack_fits)
        if a != b:
            out.append("%s%s: record %s, engine %s" % (z[0], "" if z[1] is None else " " + z[1], a, b))
    if hand is not None and hand != rec.user_hand:
        out.append("user's hand: record %s, engine %s" % (rec.user_hand, hand))
    return out


def soft_differences(rec, eng):
    soft = eng[3]
    out = []
    if rec.soft is None:
        return out
    for f in ("tapped", "pt"):
        a, b = rec.soft.get(f, []), soft.get(f, [])
        if f == "pt":
            names = {x[0] for x in a}
            b = [x for x in b if x[0] in names]
        if a != b:
            out.append("%s: record %s, engine %s" % (f, a, b))
    return out


# ── The driver ──────────────────────────────────────────────────────────────────────────────

class Stop(Exception):
    """The run stops: `reason` (one line), `detail` (lines)."""

    def __init__(self, reason, detail=()):
        super().__init__(reason)
        self.reason = reason
        self.detail = list(detail)


class Driver:
    def __init__(self, game_path, setup, binary=DEFAULT_BINARY, out=None, stem=None, verbose=False, log=print):
        self.game_path = game_path
        self.header, self.records = gamefile.read_game(game_path)
        self.setup = setup
        self.binary = binary
        self.out = out
        self.verbose = verbose
        self.log = log
        self.stem = stem or "mtgo_%s" % setup["game"]["game_id"]
        self.vocab = cardmod.Vocab()
        self.user = setup["user_seat"]
        self.letter_of = {setup["seats"][x]["mtgo_seat"]: x for x in ("A", "B")}.get
        self.intents, self.mom = intentmod.build_intents(self.header, self.records, setup, self.vocab)
        self.queue = list(self.intents)
        self.unsettled = set(setup["checks"].get("unsettled_snapshots", []))
        self.trigger_lines = self._trigger_lines()
        self.stats = {"decisions": 0, "intents": len(self.intents), "matched": 0, "passes": 0,
                      "defaults": [], "dropped": [], "reordered": [], "compared": 0, "uncompared": 0,
                      "soft": [], "turns_compared": set()}
        self.narrative = []
        self.result_lines = []
        self.last_matched = None
        self.near_miss = None
        self.stack_miss = None
        self.first_strike_turn = None
        self.concede_sent = False
        # Provenance: per decision the deciding seat and, for the opponent's, its hand by class.
        self.opp = "A" if self.user == "B" else "B"
        self.hand_timeline = provenance.HandTimeline(setup, self.mom)
        self.provenance = {}
        self.provenance_errors = []
        self.put_back_done = {}  # (snapshot, the put-back's cards) -> the keys already put back

    # The trigger lines without targets, per seat: the order hints of an ORDER_TRIGGERS decision.
    def _trigger_lines(self):
        out = []
        for i, r in enumerate(self.records):
            if r["kind"] == "text" and r["parsed"]["kind"] == "trigger":
                p = r["parsed"]
                card = p.get("card", {}).get("card", {}).get("name") if p.get("card") else None
                out.append({"rec": i, "line": r["line"], "seat": self.letter_of(p.get("actor")),
                            "card": card, "text": p.get("ability_text") or "", "used": False})
        return out

    def command(self):
        temp = "temp/%s" % self.stem
        cmd = [os.path.realpath(self.binary), "--machine", "--narrative", "--seed", "1",
               "--deck-a", temp + "_a", "--deck-b", temp + "_b", "--no-shuffle", "--closed-decklist",
               "--random-script", "resources/decks/temp/%s.random" % self.stem]
        # The engine's mark of an imported game: the seat whose hidden information was recorded
        # (recorded in the decision log's header).
        cmd += ["--imported", self.setup["user_seat"]]
        if self.out:
            cmd += ["--decision-log", os.path.abspath(self.out)]
        return cmd

    def run(self):
        reconstruct.write_engine_inputs(self.setup, self.stem)
        seats = {"A": DriverSeat("A"), "B": DriverSeat("B")}
        engine = rm_driver.Engine(self.command(), self._on_line)
        stop = None
        try:
            while True:
                try:
                    frame = engine.next_decision(seats)
                except RuntimeError as e:
                    raise Stop("the engine exited: %s" % e, engine.diagnostics[-5:])
                if frame is None:
                    break
                view = View(frame, seats[frame.viewer])
                self.stats["decisions"] += 1
                reply = self.decide(view)
                engine.reply(reply)
        except Stop as s:
            stop = s
        finally:
            engine.close()
        return stop

    def _on_line(self, line):
        text = line.decode("utf-8", errors="replace")
        self.narrative.append(text)
        if text.startswith("GAME_RESULT:") or text.startswith("MATCH_RESULT:"):
            self.result_lines.append(text)

    # ── one decision ──
    def _step(self, view, step):
        """A record step as the engine's: MTGO's one combat damage phase is the first-strike
        damage step in a turn whose combat had one (MTGO gave no priority in the regular one)."""
        if step == "COMBAT_DAMAGE" and self.first_strike_turn == view.turn:
            return "FIRST_STRIKE_DAMAGE"
        return step

    def decide(self, view):
        self._note_provenance(view)
        view.record_pt = self._record_pt
        if view.step == "FIRST_STRIKE_DAMAGE":
            self.first_strike_turn = view.turn
        self._settle_declarations(view)
        self._drop_finished(view)
        self.compare(view)
        if view.priority:
            row, why = self._priority(view)
        else:
            row, why = self._mandatory(view)
        if self.verbose:
            stack = " stack=%s" % [n for n, _k, _c in view.stack] if view.stack else ""
            self.log("d%-4d %s %-24s %s%s" % (view.decision, view.seat, view.step, why, stack))
        if row == CONCEDE_GAME:
            self.concede_sent = True
            return CONCEDE_GAME
        return view.wire(row)

    def _note_provenance(self, view):
        """The decision's provenance entry: its seat; for the opponent's, its hand by class
        (provenance.py), the engine's hand at the decision checking the timeline's."""
        entry = {"seat": view.seat}
        if view.seat == self.opp:
            hand = [o["name"] for o in view.objects.values() if o["zone"] == "HAND" and o["owner"] == view.seat]
            nxt = self._next_required()
            hi = nxt.rec if nxt is not None else len(self.records)
            counts, why = self.hand_timeline.at(hand, hi)
            if counts is None:
                entry["error"] = why
                self.provenance_errors.append("decision %d: %s" % (view.decision, why))
            else:
                entry["hand"] = counts
                if why:
                    entry["ambiguous"] = True
        self.provenance[view.decision] = entry

    def _died_in_combat(self, view):
        """The names (keys) of the cards that went to a graveyard in this turn's combat damage
        step per the record: its graveyards at the last snapshot of the declare blockers step
        against those at the last of the combat damage step (else the first after it)."""
        before = after = None
        later = None
        for n, (ri, snap) in enumerate(self.mom.snapshots, 1):
            if self.mom.turn[ri] != view.turn:
                continue
            step = self.mom.step[ri]
            if step == "DECLARE_BLOCKERS":
                before = n
            elif step == "COMBAT_DAMAGE":
                after = n
            elif step in ("END_OF_COMBAT", "SECOND_MAIN", "END_STEP") and later is None:
                later = n
        after = after or later
        if before is None or after is None:
            return set()

        def graveyards(n):
            ri, snap = self.mom.snapshots[n - 1]
            rec = Recorded(self.header, snap, None, self.letter_of, self.user)
            out = []
            for (zone, _seat), names in rec.zones.items():
                if zone == "graveyard":
                    out += names
            return out
        left = graveyards(before)
        died = set()
        for nm in graveyards(after):
            if nm in left:
                left.remove(nm)
            else:
                died.add(nm)
        return died

    def _record_pt(self, mtgo_id, line):
        """The (power, toughness) of MTGO object `mtgo_id` in the latest state message at or
        before `line`; None when no state gives it."""
        best = None
        for n, (_ri, snap) in enumerate(self.mom.snapshots, 1):
            if snap["line"] > line:
                break
            state = self.mom.states[n - 1]
            if state is None:
                continue
            for th in statemsg.things(state):
                if th.get(statemsg.KEY_THING_ID) == mtgo_id and th.get(statemsg.KEY_POWER) is not None:
                    best = (th.get(statemsg.KEY_POWER) or 0, th.get(statemsg.KEY_TOUGHNESS) or 0)
        return best

    def _settle_declarations(self, view):
        """An attack or block declaration whose every creature is declared is complete once the
        engine asks anything but its confirmation: the confirm was a one-row decision it took."""
        for x in self.queue:
            if x.kind == "block" and x.tdone and not (x.seat == view.seat and "BLOCK_TARGET" in view.cats):
                x.done += 1
                x.tdone = 0
        for x in list(self.queue):
            if x.kind == "attack" and x.done >= len(x.cards) and "CONFIRM_ATTACKERS" not in view.cats \
                    and not ("ATTACK_TARGET" in view.cats and x.seat == view.seat and x.tdone < len(x.pairs)):
                pass
            elif x.kind == "block" and x.done >= len(x.pairs) and not x.tdone and "CONFIRM_BLOCKERS" not in view.cats:
                pass
            else:
                continue
            if x.done:
                self.queue.remove(x)
                self.stats["matched"] += 1
                self.last_matched = x

    def _drop_finished(self, view):
        """At a priority decision, drops the optional intents the engine took as one-row decisions
        or never asks: the choices of an action already made (its targets), a trigger's target once
        that trigger is on the stack."""
        if not view.priority:
            return
        keep = []
        for x in self.queue:
            drop = False
            if x.optional and x.parent is not None and x.parent not in self.queue and x.kind != "enter_as":
                drop = True
            elif x.kind == "enter_as" and x.parent not in self.queue and not any(
                    same(n, x.parent.card) for n, _k, _c in view.stack):
                drop = True
            elif x.kind == "trigger_target" and self._reached(view, x) and any(
                    same(n, x.card) and k == "TRIGGERED" for n, k, _c in view.stack):
                drop = True
            elif x.kind == "trigger_target" and (view.turn, step_index(view.step)) > (x.turn, step_index(x.step)):
                drop = True
            if drop:
                if x.kind == "trigger_target" and (x.target or {}).get("none"):
                    continue  # a trigger that chose no target, where it had none to choose
                self.stats["dropped"].append({"intent": x.describe(), "line": x.line, "at": view.decision,
                                              "why": "not asked: a one-row decision the engine took itself, or none"})
            else:
                keep.append(x)
        self.queue = keep

    def _consume(self, x, view, row):
        complete = advance(x, view, row)
        if x.kind == "trigger_target":
            for t in self.trigger_lines:
                if t["rec"] == x.rec:
                    t["used"] = True
        if complete:
            self.queue.remove(x)
            self.stats["matched"] += 1
            self.last_matched = x
            self.near_miss = self.stack_miss = None
        return row.index, "%s -> %d %s (%s, line %s)" % (x.describe(), row.index, row.desc, x.kind, x.line)

    def _next_required(self):
        for x in self.queue:
            if not x.optional:
                return x
        return None

    def _priority(self, view):
        x = self._next_required()
        if x is None and self.last_matched is not None and view.turn == self.last_matched.turn:
            # The record's last action is done and its end (a combat's damage) follows in this
            # turn: a seat with something it could do passes.
            self.stats["passes"] += 1
            return view.pass_row(), "pass (the record's actions are done; its end follows in this turn)"
        if x is None:
            raise Stop("decision %d: the record has no intent left and the game goes on" % view.decision,
                       ["at %s, Player %s to act" % (view.where(), view.seat)] + view.menu_text())
        # A sub-choice (a target, a search…) is never answered at a priority decision: an action
        # waits for its choices to be made first.
        if x.kind not in intentmod.PRIORITY_KINDS and x.kind not in ("attack", "block"):
            if self._past(view, x):
                self._missed(view, x)
            self.stats["passes"] += 1
            return view.pass_row(), "pass (waiting for %s)" % x.describe()
        if x.kind == "concede":
            # A concession (CR 104.3a) may come at any time; the engine takes it at a decision
            # of the conceding seat, so it is made at that seat's first decision at or after
            # its moment.
            if x.seat != view.seat or not self._reached(view, x):
                self.stats["passes"] += 1
                return view.pass_row(), "pass (next: %s)" % x.describe()
            self.queue.remove(x)
            self.stats["matched"] += 1
            self.last_matched = x
            return CONCEDE_GAME, "%s -> concede (line %s)" % (x.describe(), x.line)
        if x.seat != view.seat:
            if self._past(view, x):
                self._missed(view, x)
            self.stats["passes"] += 1
            return view.pass_row(), "pass (next: %s)" % x.describe()
        if not self._at_moment(view, x):
            if self._past(view, x):
                self._missed(view, x)
            self.stats["passes"] += 1
            return view.pass_row(), "pass (%s at %s)" % (x.describe(), x.moment())
        rows = match_rows(x, view)
        if rows:
            return self._consume(x, view, rows[0])
        self.near_miss = (view.decision, view.where(), view.menu_text())
        self.stats["passes"] += 1
        return view.pass_row(), "pass (%s not offered here; the menu: %s)" % (
            x.describe(), "; ".join(m.strip() for m in view.menu_text()))

    def _at_moment(self, view, x):
        if view.turn != x.turn:
            return False
        if x.step is not None and self._step(view, x.step) != view.step:
            return False
        if x.stack is not None and not view.stack_fits(x.stack):
            self.stack_miss = (view.decision, view.where(), [n for n, _k, _c in view.stack])
            return False
        return True

    def _reached(self, view, x):
        """Whether the engine is at or past an intent's turn and step."""
        return (view.turn, step_index(view.step)) >= (x.turn, step_index(x.step))

    def _past(self, view, x):
        """Whether the engine is past an intent's turn and step."""
        if x.turn < 0:
            return view.turn >= 0 and False
        if view.turn != x.turn:
            return view.turn > x.turn
        if x.step is None:
            return False
        return step_index(view.step) > step_index(x.step)

    def _missed(self, view, x):
        detail = ["intent: %s, recorded at %s" % (x.describe(), x.moment()),
                  "record line %s: %s" % (x.line, x.text),
                  "engine: decision %d, %s, Player %s to act, stack %s" % (
                      view.decision, view.where(), view.seat, view.stack_names())]
        if self.near_miss:
            detail.append("at its moment (decision %d, %s) the menu was:" % self.near_miss[:2])
            detail += self.near_miss[2]
        else:
            detail.append("its moment never came to that seat with the recorded stack")
            if self.stack_miss:
                detail.append("the last decision of that seat in its step (decision %d, %s) had the stack %s"
                              % self.stack_miss)
        detail += ["this decision's menu:"] + view.menu_text()
        raise Stop("decision %d: the engine went past the moment of %s" % (view.decision, x.describe()), detail)

    def _mandatory(self, view):
        # The first pending intent of the deciding seat that answers this decision: its optional
        # intents and the other seat's intents ahead of it are passed over (the engines may ask in
        # another order), never one of its own required intents.
        skipped_other = []
        for x in self.queue:
            if x.turn > view.turn:
                break
            if x.seat != view.seat:
                skipped_other.append(x)
                continue
            rows = match_rows(x, view)
            if rows:
                if skipped_other:
                    self.stats["reordered"].append({"intent": x.describe(), "line": x.line, "at": view.decision,
                                                    "ahead": [y.describe() for y in skipped_other]})
                return self._consume(x, view, rows[0])
            if not x.optional:
                break
        return self._default(view)

    def _default(self, view):
        cats = view.cats
        d = None
        if "CONFIRM_ATTACKERS" in cats and not self._pending("attack", view):
            d = ("no attackers", [r for r in view.menu if r.cat == "CONFIRM_ATTACKERS"])
        elif "CONFIRM_BLOCKERS" in cats and not self._pending("block", view):
            d = ("no blockers", [r for r in view.menu if r.cat == "CONFIRM_BLOCKERS"])
        elif cats == {"ATTACK_TARGET"}:
            d = ("attack the defending player",
                 [r for r in view.menu if r.player is not None and r.player != view.seat])
        elif cats == {"ORDER_TRIGGERS"}:
            d = self._trigger_order(view)
        elif cats == {"PAYING_COSTS"} and all(r.desc.endswith("(Convoke)") for r in view.menu) \
                and len({key(r.card) for r in view.menu}) == 1:
            d = ("convoke with one of several creatures of the same name (the record does not say which)",
                 view.menu[:1])
        elif cats == {"ASSIGN_DAMAGE"}:
            died = self._died_in_combat(view)
            hit = [r for r in view.menu if r.card and not r.desc.startswith("Done") and key(r.card) in died]
            done = [r for r in view.menu if r.desc.startswith("Done")]
            d = ("damage assignment: lethal damage to the blockers the record shows dying in combat (%s)"
                 % (", ".join(sorted(died)) or "none"), hit[:1] or done)
        elif "TOP_LIBRARY" in cats:
            d = self._top_order(view)
        elif view.turn == 0 and any(r.desc.startswith("Decline: begin the game with") or r.desc.endswith("opening-hand ability")
                                    for r in view.menu):
            # An opening-hand action (Leyline, Gemstone Caverns) no intent answers: the record
            # shows no such card acting before the first turn (it may be a card of the fill).
            d = ("decline an opening-hand action the record does not show",
                 [r for r in view.menu if r.desc.startswith("Decline: ")])
        elif cats == {"CHOOSE_CARD"} and all(r.desc.lower().startswith("enter as") for r in view.menu):
            own = view.pending_card
            d = ("a clone entered as itself (the record shows its own catalog)",
                 [r for r in view.menu if own and key(r.desc) == key("Enter as " + own)])
        if d is None or not d[1]:
            x = self._next_required()
            raise Stop("decision %d: a choice no intent answers (%s)" % (view.decision, "/".join(sorted(cats))),
                       ["engine: %s, Player %s to choose, pending %s from %s" % (
                           view.where(), view.seat, view.pending_tag, view.pending_card),
                        "next intent: %s at %s, line %s: %s" % (
                            x.describe(), x.moment(), x.line, x.text) if x else "next intent: none"]
                       + view.menu_text())
        name, rows = d
        self.stats["defaults"].append({"default": name, "at": view.decision, "where": view.where(),
                                       "row": rows[0].desc})
        return rows[0].index, "default: %s -> %d %s" % (name, rows[0].index, rows[0].desc)

    def _top_order(self, view):
        """TOP_LIBRARY (a rearrangement or put-back of the top): the card the setup's library model
        has at this row's depth from the top (`intents.library_top_order`: the order the game then
        took the cards from the top, started where the cards now on top fit it best); a row with
        no depth (each pick put on top, the first deepest) takes the deepest of the cards that
        model lists. Cards put back from the hand go one per decision, the put-back's cards in the
        order the model takes them after it."""
        lo = self.last_matched.rec if self.last_matched is not None else 0
        snap = self.mom.snapshot[lo]
        rows = [r for r in view.menu if r.cat == "TOP_LIBRARY"]
        order = intentmod.library_top_order(self.setup, view.seat, snap, self.vocab, [r.card for r in rows])
        keys = [key(n) for n in order]
        if rows and all(view.objects.get(r_src, {}).get("zone") == "HAND" for r_src in self._row_sources(view, rows)):
            # Cards put back from the hand (Brainstorm): which ones the setup's put_back event says
            # (the opponent's are its assumption), deepest first in the order the game drew them.
            back = intentmod.put_back_cards(self.setup, view.seat, snap, self.vocab)
            keys = [key(n) for n in intentmod.library_top_order(self.setup, view.seat, snap, self.vocab,
                                                                after_put_back=True)]
            if back:
                # The put-back's cards not yet put back (one is put back per decision).
                done = self.put_back_done.setdefault((snap, tuple(back)), [])
                pending = collections.Counter(key(n) for n in back) - collections.Counter(done)
                cand = [r for r in rows if pending[key(r.card)] > 0]
                if cand:
                    # A card the game never took from the top again stayed deepest.
                    ranked = sorted(cand, key=lambda r: keys.index(key(r.card)) if key(r.card) in keys else len(keys))
                    done.append(key(ranked[-1].card))
                    return ("put back from the hand per the setup (%s)" % ", ".join(back), [ranked[-1]])
        depth = rows[0].ordinal if rows else -1
        if depth >= 0 and depth < len(keys):
            hit = [r for r in rows if key(r.card) == keys[depth]]
            if hit:
                return ("library order from the setup (depth %d: %s)" % (depth, order[depth]), hit)
        # A card the model does not list was never taken from the top again: it is deepest.
        ranked = sorted((keys.index(key(r.card)) if key(r.card) in keys else len(keys), r.index) for r in rows)
        if ranked and any(key(r.card) in keys for r in rows):
            pick = view.menu[ranked[-1][1]]
            return ("library order from the setup (the deepest: %s)" % pick.card, [pick])
        return ("library order not recorded: the first row", rows[:1])

    def _row_sources(self, view, rows):
        return [view.handles[r.index] for r in rows]

    def _pending(self, kind, view):
        x = self._next_required()
        return x is not None and x.kind == kind and x.seat == view.seat and x.turn == view.turn

    def _trigger_order(self, view):
        """ORDER_TRIGGERS: the trigger whose line the record has first (the first put on the
        stack) among the seat's unused trigger lines from the last matched intent on."""
        lo = self.last_matched.rec if self.last_matched is not None else -1
        for t in self.trigger_lines:
            if t["used"] or t["rec"] < lo or t["seat"] != view.seat:
                continue
            rows = [r for r in view.menu if same(r.card, t["card"])]
            if len({ability_score(t["text"], r.ability or r.desc) for r in rows}) > 1:
                best = max(ability_score(t["text"], r.ability or r.desc) for r in rows)
                rows = [r for r in rows if ability_score(t["text"], r.ability or r.desc) == best]
            if rows:
                t["used"] = True
                return ("trigger order from the record's trigger lines (line %s)" % t["line"], rows)
        return ("trigger order not recorded: the first row", view.menu[:1])

    # ── the comparison ──
    def compare(self, view):
        if view.pending_tag in MID_ACTION_TAGS:
            self.stats["uncompared"] += 1
            return
        lo = self.last_matched.line if self.last_matched is not None else -1
        nxt = self._next_required()
        hi = nxt.line if nxt is not None else 1 << 60
        eng = None
        candidates = []
        for n, (ri, snap) in enumerate(self.mom.snapshots, 1):
            line = snap["line"]
            if line < lo or line >= hi or n in self.unsettled or self.mom.mid_action[n - 1]:
                continue
            if self.mom.turn[ri] != view.turn or self._step(view, self.mom.step[ri]) != view.step:
                continue
            candidates.append((n, ri, snap))
        if not candidates:
            self.stats["uncompared"] += 1
            return
        eng = engine_state(view, self.user)
        best = None
        later = False  # a later snapshot of the step, with another stack, was passed over
        for n, ri, snap in reversed(candidates):
            rec = Recorded(self.header, snap, self.mom.states[n - 1], self.letter_of, self.user,
                           self.mom.spell_ids)
            if not view.stack_fits_keys(rec.zones.get(("stack", None), [])):
                later = True
                continue
            diffs = hard_differences(rec, eng)
            if not diffs:
                self.stats["compared"] += 1
                self.stats["turns_compared"].add(view.turn)
                soft = soft_differences(rec, eng)
                if soft:
                    self.stats["soft"].append({"at": view.decision, "snapshot": n, "where": view.where(),
                                               "differences": soft})
                return
            if best is None and not later:
                best = (n, ri, snap, rec, diffs)
        if best is None:
            # No snapshot shows this moment: the step's last one is at another stack (MTGO took
            # none after the stack emptied), and an earlier one with this stack is an earlier moment.
            self.stats["uncompared"] += 1
            return
        n, ri, snap, rec, diffs = best
        raise Stop("decision %d: the engine's state differs from snapshot %d" % (view.decision, n),
                   self._side_by_side(view, n, ri, rec, eng, diffs, nxt))

    def _side_by_side(self, view, n, ri, rec, eng, diffs, nxt):
        lines = ["engine decision %d, %s, Player %s to act" % (view.decision, view.where(), view.seat),
                 "snapshot %d (log line %s), the record's turn %d %s" % (
                     n, self.records[ri]["line"], self.mom.turn[ri] + 1, self.mom.step[ri]),
                 "last matched intent: %s" % (self.last_matched.describe() if self.last_matched else "none"),
                 "next intent: %s (line %s: %s)" % (nxt.describe(), nxt.line, nxt.text) if nxt else "next intent: none",
                 "differences:"] + ["  " + d for d in diffs]
        counts, zones, hand, _soft = eng
        lines.append("%-44s | %s" % ("record", "engine"))
        for s in ("A", "B"):
            a = rec.counts.get(s, {})
            b = counts.get(s, {})
            lines.append("%-44s | %s" % ("Player %s life %s hand %s library %s" % (s, a.get("life"), a.get("hand"), a.get("library")),
                                         "Player %s life %s hand %s library %s" % (s, b.get("life"), b.get("hand"), b.get("library"))))
        for z in sorted(set(rec.zones) | set(zones), key=str):
            label = z[0] + ("" if z[1] is None else " " + z[1])
            lines.append("%-44s | %s" % ("%s: %s" % (label, ", ".join(rec.zones.get(z, []))),
                                         "%s: %s" % (label, ", ".join(zones.get(z, [])))))
        if hand is not None:
            lines.append("%-44s | %s" % ("user's hand: " + ", ".join(rec.user_hand), "user's hand: " + ", ".join(hand)))
        return lines

    # ── the end ──
    def finish(self, stop):
        """The report: counts, where it stopped and why; then the result check."""
        st = self.stats
        for x in list(self.queue):
            # A declaration whose every creature was declared, its confirmation the engine's last
            # one-row decision before the game ended.
            if (x.kind == "attack" and x.done and x.done >= len(x.cards)) or \
                    (x.kind == "block" and x.pairs and x.done + x.tdone >= len(x.pairs)):
                self.queue.remove(x)
                st["matched"] += 1
        left = [x for x in self.queue if not x.optional]
        report = {
            "game": self.setup["game"]["game_id"], "source": os.path.basename(self.game_path),
            "decisions": st["decisions"], "intents": st["intents"], "matched": st["matched"],
            "passes": st["passes"], "defaults": st["defaults"], "dropped": st["dropped"],
            "reordered": st["reordered"], "comparisons": {"hard_ok": st["compared"], "uncompared": st["uncompared"],
                                                         "turns_compared": sorted(t + 1 for t in st["turns_compared"]),
                                                         "soft": st["soft"]},
            "result": self.result_lines, "converted": False,
            "opponent_list": {k: (self.setup.get("opponent_list") or {}).get(k) for k in ("stem", "score", "status")},
            "provenance": provenance.totals(self.setup, self.provenance)}
        report["provenance"]["errors"] = self.provenance_errors
        if stop is not None:
            report["stopped"] = {"reason": stop.reason, "detail": stop.detail}
            nxt = self._next_required()
            if nxt is not None:
                report["stopped"]["intent"] = nxt.as_json()
        elif left:
            report["stopped"] = {"reason": "the game ended with %d intents left" % len(left),
                                 "detail": [x.describe() + " line %s" % x.line for x in left]}
        else:
            expected = self._expected_result()
            got = self.result_lines[0] if self.result_lines else None
            if expected and got and expected in got and not self.provenance_errors:
                report["converted"] = True
            elif self.provenance_errors:
                report["stopped"] = {"reason": "the opponent's hand differs from the setup's timeline at %d decisions"
                                               % len(self.provenance_errors), "detail": self.provenance_errors[:5]}
            else:
                report["stopped"] = {"reason": "the result differs: record %r, engine %r" % (expected, got)}
        return report

    def _expected_result(self):
        res = self.setup["game"]["result"]
        if not res or res.get("winner") is None:
            return None
        return "Player %s wins" % self.letter_of(res["winner"])


def replay_check(binary, log_path, narrative, result_lines):
    """Replays a written log (`--replay`) and compares its narrative and result lines with the
    driven run's: (ok, message)."""
    proc = subprocess.run([os.path.realpath(binary), "--replay", os.path.abspath(log_path), "--narrative"],
                          cwd=BIN_DIR, capture_output=True, text=True)
    if proc.returncode != 0:
        return False, "the replay exited with %d: %s" % (proc.returncode, proc.stderr.strip()[-300:])
    lines = (proc.stdout + proc.stderr).splitlines()
    got_results = [l for l in lines if l.startswith(("GAME_RESULT:", "MATCH_RESULT:"))]
    if got_results != result_lines:
        return False, "replay result %r, run %r" % (got_results, result_lines)
    # The replay's own lines (its mode, each logged input) and the version banner are no narrative.
    ignore = ("Using seed", "robomage ", "RANDOM-SCRIPT:", "REPLAY MODE:", "(REPLAY)")
    a = [l for l in narrative if l.strip() and not l.startswith(ignore)]
    b = [l for l in lines if l.strip() and not l.startswith(ignore) and not l.startswith(rm_driver._DIAGNOSTIC_PREFIXES_STR)]
    if a != b:
        for i, (x, y) in enumerate(zip(a, b)):
            if x != y:
                return False, "narrative differs at line %d: run %r, replay %r" % (i + 1, x, y)
        return False, "narrative lengths differ: run %d lines, replay %d" % (len(a), len(b))
    return True, "the replay reproduces the run (%d narrative lines, %s)" % (len(a), ", ".join(got_results))


rm_driver._DIAGNOSTIC_PREFIXES_STR = tuple(p.decode() for p in rm_driver._DIAGNOSTIC_PREFIXES)


def load_setup(game, setup_path, match=False, threshold=reconstruct.opplist.DEFAULT_THRESHOLD, opp_deck=None,
               fill_seed=None, match_evidence=None):
    """The setup: read from `setup_path`, else reconstructed (with `match` over the game's match)."""
    if setup_path:
        with open(setup_path, encoding="utf-8") as f:
            return json.load(f)
    for _ev, games in reconstruct.read_games([game], match, cardmod.Vocab(), threshold, opp_deck, fill_seed,
                                             match_evidence):
        for path, setup, _h, _r in games:
            if os.path.abspath(path) == os.path.abspath(game):
                return setup
    raise ValueError("%s: not reconstructed" % game)


def write_sidecar(path, setup, entries, rmlog):
    """The provenance sidecar (provenance.py) of a decision log."""
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(provenance.sidecar(setup, entries, os.path.basename(rmlog)), f, indent=1)
        f.write("\n")
    os.replace(tmp, path)


def sidecar_path(rmlog):
    stem = rmlog[:-len(".rmlog")] if rmlog.endswith(".rmlog") else rmlog
    return stem + ".provenance.json"


def print_report(report, out=print):
    out("game %s (%s): %s" % (report["game"], report["source"], "CONVERTED" if report["converted"] else "stopped"))
    out("  decisions %d, intents %d, matched %d, passes %d, defaults %d, dropped (not asked) %d, reordered %d" % (
        report["decisions"], report["intents"], report["matched"], report["passes"], len(report["defaults"]),
        len(report["dropped"]), len(report["reordered"])))
    ol, pv = report.get("opponent_list") or {}, report.get("provenance") or {}
    if ol.get("stem"):
        out("  opponent list %s (score %.2f, %s)" % (ol["stem"], ol["score"], ol["status"]))
    if pv:
        hc = pv["hand_cards"]
        out("  provenance: %d opponent decisions (%d exact, %d ambiguous); hand cards over them %d certain, "
            "%d assigned, %d list; slots %s" % (pv["opponent_decisions"], pv["opponent_exact"], pv["opponent_ambiguous"],
                                               hc["certain"], hc["assigned"], hc["list"], pv["slots"]))
    c = report["comparisons"]
    out("  comparisons: %d decisions agreed with a snapshot, %d had no comparable snapshot; turns compared %s; "
        "%d soft differences" % (c["hard_ok"], c["uncompared"], c["turns_compared"], len(c["soft"])))
    for d in report["defaults"]:
        out("  default at decision %d (%s): %s -> %s" % (d["at"], d["where"], d["default"], d["row"]))
    for d in report["dropped"]:
        out("  not asked: %s (line %s)" % (d["intent"], d["line"]))
    for s in c["soft"]:
        out("  soft difference at decision %d (snapshot %d, %s): %s" % (s["at"], s["snapshot"], s["where"],
                                                                         "; ".join(s["differences"])))
    if report.get("result"):
        out("  result: %s" % "; ".join(report["result"]))
    if report.get("replay"):
        out("  replay: %s" % report["replay"])
    if report.get("stopped"):
        out("  STOPPED: %s" % report["stopped"]["reason"])
        for line in report["stopped"].get("detail", []):
            out("    " + line)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("game", help="the game file")
    ap.add_argument("--setup", help="the setup file (default: reconstructed from the game file)")
    ap.add_argument("--out", help="the decision log to write (default: none)")
    ap.add_argument("--report", help="write the conversion report (JSON) to this file")
    ap.add_argument("--binary", default=DEFAULT_BINARY, help="the engine (default bin/debug/robomage)")
    ap.add_argument("--stem", help="the engine inputs' stem under bin/resources/decks/temp/ (default mtgo_<game id>)")
    ap.add_argument("--verbose", action="store_true", help="one line per decision: the choice and why")
    ap.add_argument("--no-replay", action="store_true", help="skip the --replay check of the written log")
    ap.add_argument("--narrative", metavar="FILE", help="write the engine's narrative to FILE")
    ap.add_argument("--match", action="store_true",
                    help="reconstruct the game with the other games of its match (the opponent's evidence pooled)")
    reconstruct.add_list_args(ap)
    args = ap.parse_args(argv)
    if not os.path.exists(args.binary):
        print("drive.py: no engine at %s (make NO_PROVISION=1)" % args.binary, file=sys.stderr)
        return 2
    try:
        setup = load_setup(args.game, args.setup, args.match, args.opp_threshold, args.opp_deck, args.fill_seed,
                           reconstruct.load_match_evidence(args.match_evidence))
    except ValueError as e:
        ap.error(str(e))
    why = reconstruct.not_ready_reason(setup)
    if why:
        # No decision log and no sidecar for a game that cannot be played.
        print("drive.py: %s %s" % (args.game, why), file=sys.stderr)
        return 1
    d = Driver(args.game, setup, binary=args.binary, out=args.out, stem=args.stem, verbose=args.verbose)
    stop = d.run()
    report = d.finish(stop)
    if args.narrative:
        with open(args.narrative, "w", encoding="utf-8") as f:
            f.write("\n".join(d.narrative) + "\n")
    if report["converted"] and args.out and not args.no_replay:
        ok, msg = replay_check(args.binary, args.out, d.narrative, d.result_lines)
        report["replay"] = msg
        report["converted"] = ok
    if args.out and os.path.exists(args.out):
        write_sidecar(sidecar_path(args.out), setup, d.provenance, args.out)
    print_report(report)
    if args.report:
        with open(args.report, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=1)
            f.write("\n")
    return 0 if report["converted"] else 1


if __name__ == "__main__":
    sys.exit(main())
