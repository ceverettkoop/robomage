#!/usr/bin/env python3
"""The lockstep driver's intents (docs/roadmap.md §5, item 4): a recorded MTGO game as the ordered
list of the choices its players made, each with the moment it was made at.

An intent is one choice: a text line that is a player's choice (keep, mulligan, play a land, cast,
activate, declare attackers or blockers, a trigger's targets, chooses to use, discard, concede, …)
or a hidden choice the lines do not narrate, read from the setup's timeline (the card a search
took, a dig's pick, the card a mulligan put on the bottom, a surveil's card). Its moment is the
game turn (from the "Turn N: X" lines), the step (from the decoded state message just before the
record, `statemsg.py`) and the public stack (from the snapshot just before the record).

    python3 tools/mtgo_import/intents.py GAMEFILE [--setup SETUP.json]   # prints the intents

The list and its fields are described in README.md ("The lockstep driver").
"""

import argparse
import base64
import collections
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import cards as cardmod  # noqa: E402
import gamefile  # noqa: E402
import statemsg  # noqa: E402

# MTGO's phase numbers (the turn element of a state message) as the engine's steps. 7 is the
# combat damage step (a first-strike damage step was not seen in the sample).
PHASE_STEP = {1: "UPKEEP", 2: "DRAW", 3: "FIRST_MAIN", 4: "BEGIN_COMBAT", 5: "DECLARE_ATTACKERS",
              6: "DECLARE_BLOCKERS", 7: "COMBAT_DAMAGE", 8: "END_OF_COMBAT", 9: "SECOND_MAIN",
              10: "END_STEP"}

# Snapshot zones that are no zone of the game's objects (pending triggers, delayed effects,
# placeholders, the sideboard) and are left out of every comparison.
NON_GAME_ZONES = ("Nowhere", "Effects", "LocalTriggers", "OpponentTriggers", "Sideboard",
                  "LocalExileCanBePlayed")

# Snapshots after a permanent spell arrives on the battlefield in which its catalog is read (a
# clone's copied catalog shows a snapshot after its arrival).
ENTERED_AS_SNAPSHOTS = 3

# Intent kinds a priority decision answers (the seat acts with priority) and those that answer a
# choice the engine asks while an action is being made or an object resolves.
PRIORITY_KINDS = ("play_land", "cast", "activate", "concede")
SUB_KINDS = ("target", "trigger_target", "surveil", "search", "dig", "bottom", "discard",
             "optional", "pay_exile", "shuffle", "x", "enter_as", "sacrifice", "delve", "return_cost")


class Intent:
    """One recorded choice. `seat` is "A" / "B"; `kind` one of README.md's kinds; `card` /
    `cards` / `target` / `how` / `ability_text` / `dest` / `pairs` / `yes` the kind's fields;
    `line` / `rec` / `text` the record it comes from; `turn` (0-based game turn, -1 pregame),
    `step` (an engine step name, None when unknown), `stack` (the public stack's names, top
    last, None when not compared) its moment; `optional`: a choice the engine may not ask (a
    one-row decision it takes itself, a narration that is no decision there); `parent`: the
    intent whose action this choice belongs to."""

    __slots__ = ("seq", "seat", "kind", "card", "cards", "target", "how", "cost", "ability_text", "dest",
                 "pairs", "yes", "line", "rec", "text", "turn", "step", "stack", "optional", "parent",
                 "source", "done", "tdone", "origin", "ids")

    def __init__(self, seat, kind, **kw):
        self.seq = None
        self.seat = seat
        self.kind = kind
        self.card = self.target = self.how = self.cost = self.ability_text = self.dest = None
        self.yes = None
        self.cards = []
        self.pairs = []
        self.line = self.rec = None
        self.text = ""
        self.turn = -1
        self.step = None
        self.stack = None
        self.optional = False
        self.parent = None
        self.source = "line"
        self.done = 0
        self.tdone = 0
        self.origin = None
        self.ids = []  # MTGO object ids parallel to `pairs` (a block's attackers)
        for k, v in kw.items():
            setattr(self, k, v)

    def describe(self):
        bits = [self.kind]
        if self.card:
            bits.append(repr(self.card))
        if self.cards:
            bits.append(repr(self.cards))
        if self.how:
            bits.append("how=%s" % self.how)
        if self.origin:
            bits.append("from %s" % self.origin)
        if self.target is not None:
            bits.append("target=%r" % (self.target,))
        if self.dest:
            bits.append("to %s" % self.dest)
        if self.pairs:
            bits.append("blocks=%r" % (self.pairs,))
        if self.yes is not None:
            bits.append("yes" if self.yes else "no")
        if self.ability_text:
            bits.append("(%s)" % self.ability_text[:50])
        return "%s:%s" % (self.seat, " ".join(bits))

    def moment(self):
        t = "pregame" if self.turn < 0 else "turn %d" % (self.turn + 1)
        return "%s %s%s" % (t, self.step or "?", "" if self.stack is None else " stack=%r" % (self.stack,))

    def as_json(self):
        out = {"seq": self.seq, "seat": self.seat, "kind": self.kind}
        for k in ("card", "cards", "target", "how", "cost", "ability_text", "dest", "origin", "pairs", "yes", "optional",
                  "line", "turn", "step", "stack", "source", "text"):
            v = getattr(self, k)
            if v not in (None, [], False, ""):
                out[k] = v
        if self.parent is not None:
            out["parent"] = self.parent.seq
        return out


# ── The record's moments ────────────────────────────────────────────────────────────────────

class Moments:
    """Per record index of a game file: the game turn and its active seat (from the turn lines),
    the latest snapshot number at or before it (1-based, as `mtgo_log.py show` counts) and the
    decoded state of the latest state message before it with its turn element."""

    def __init__(self, header, records, letter_of):
        self.turn = []         # record index -> 0-based game turn (-1 before the first turn line)
        self.active = []       # record index -> "A" / "B" / None
        self.snapshot = []     # record index -> snapshot number (0 before the first)
        self.step = []         # record index -> engine step name or None
        self.snapshots = []    # snapshot number - 1 -> (record index, record)
        self.states = []       # snapshot number - 1 -> decoded state bytes (its message's) or None
        self.mid_action = []   # snapshot number - 1 -> its state has a prompt and no turn element
        # The ids of spells: a cast line names the spell by its stack object's id; any other
        # stack object is an ability.
        self.spell_ids = {r["parsed"]["card"]["card"]["card_id"] for r in records
                          if r["kind"] == "text" and r["parsed"]["kind"] == "cast" and r["parsed"].get("card")}
        dec = statemsg.StateDecoder()
        turn, active, snap, step = -1, None, 0, None
        own_turn = 0           # the turn line's own number (each player's turns counted apart)
        last_state = None
        for i, r in enumerate(records):
            k = r["kind"]
            if k == "text" and r["parsed"]["kind"] == "turn":
                turn += 1
                active = letter_of(r["parsed"]["actor"])
                own_turn = r["parsed"].get("number") or 0
                step = None
            elif k == "message" and r.get("op") == "0x122c" and "game_id" not in r:
                _m, last_state = dec.feed(base64.b64decode(r["raw"]))
                t = statemsg.turn(last_state)
                if t is not None and turn >= 0:
                    # The state's turn number counts the active player's own turns: a state of a
                    # turn the lines have not started yet tells no step of this one.
                    step = PHASE_STEP.get(t["phase"]) if t["turn"] == own_turn else None
            elif k == "snapshot":
                snap += 1
                self.snapshots.append((i, r))
                self.states.append(last_state)
                # A state with no turn element is a prompt in the middle of an action (a cost
                # being paid, a card being chosen): no engine decision shows it.
                self.mid_action.append(last_state is not None and turn >= 0 and statemsg.turn(last_state) is None)
            self.turn.append(turn)
            self.active.append(active)
            self.snapshot.append(snap)
            self.step.append(step)

    def snapshot_record(self, n):
        """(record index, record) of snapshot n (1-based)."""
        return self.snapshots[n - 1]


def snapshot_cards(header, snap, zones=None):
    """[(id, name, zone, owner seat, controller seat)] of a snapshot's cards, the actual zone
    (a card exiled under a permanent is in exile), left out: NON_GAME_ZONES."""
    table = header["cards"]
    out = []
    for cid, cat, zone, actual, owner, ctrl in snap["cards"]:
        z = actual or zone
        if z in NON_GAME_ZONES or (zones is not None and z not in zones):
            continue
        name = (table.get(str(cat)) or {}).get("name")
        out.append((cid, name, z, owner, ctrl))
    return out


# How a stack ability is named: its source's name and this.
ABILITY = "'s ability"


def snapshot_stack(header, snap, spell_ids):
    """The public stack's names in a snapshot, sorted (the snapshot carries no stack order): a
    spell by its name, an ability (an id no cast line names) by its source's and ABILITY."""
    return sorted((name or "?") + ("" if cid in spell_ids else ABILITY)
                  for cid, name, _z, _o, _c in snapshot_cards(header, snap, ("Stack",)))


# ── Building the intents ────────────────────────────────────────────────────────────────────

def _name(ref, vocab):
    if not ref:
        return None
    c = ref.get("card") if isinstance(ref, dict) else None
    name = c["name"] if c else None
    return vocab.engine_name(name) if name else None


def _target(t, vocab, letter_of):
    if "card" in t:
        return {"card": vocab.engine_name(t["card"]["name"])}
    if "player" in t:
        return {"player": letter_of(t["player"])}
    return {"text": t.get("text")}


def build_intents(header, records, setup, vocab=None):
    """(intents, moments, notes): the game's intents in record order (README.md, "The lockstep
    driver"); `notes` lists the lines read as no intent that a later stage may want (trigger
    order hints)."""
    vocab = vocab or cardmod.Vocab()
    seat_letter = {setup["seats"][x]["mtgo_seat"]: x for x in ("A", "B")}

    def letter_of(seat):
        return seat_letter.get(seat)

    def other(letter):
        return "B" if letter == "A" else "A"

    mom = Moments(header, records, letter_of)
    rec_of_line = {r["line"]: i for i, r in enumerate(records)}
    hidden = _hidden_choices(setup, mom, rec_of_line, vocab)
    intents = []

    def at(rec_index, intent, stack=False):
        intent.rec = rec_index
        intent.line = records[rec_index]["line"]
        intent.turn = mom.turn[rec_index]
        intent.step = mom.step[rec_index]
        if stack:
            n = mom.snapshot[rec_index]
            intent.stack = snapshot_stack(header, mom.snapshot_record(n)[1], mom.spell_ids) if n else []
        intents.append(intent)
        return intent

    for i, r in enumerate(records):
        for h in hidden.get(i, ()):
            at(i, h)
        if r["kind"] != "text":
            continue
        p = r["parsed"]
        k = p["kind"]
        actor = letter_of(p.get("actor"))
        text = r["text"]
        if k == "opening_hand":
            at(i, Intent(actor, "keep", text=text))
        elif k == "mulligan":
            at(i, Intent(actor, "mulligan", text=text))
        elif k == "mulligan_bottom":
            at(i, Intent(actor, "keep", text=text))
            # The cards put on the bottom: the timeline's `bottom` events of this line.
            for ev in setup["timeline"]:
                if ev["kind"] == "bottom" and r["line"] in ev.get("lines", ()):
                    at(i, Intent(actor, "bottom", card=vocab.engine_name(ev["card"]), text=text,
                                 source="timeline"))
        elif k == "play_land":
            at(i, Intent(actor, "play_land", card=_name(p["card"], vocab), text=text), stack=True)
        elif k in ("cast", "activate"):
            how = p.get("how")
            if k == "cast" and how is None and p.get("cost"):
                how = "alt"  # an alternative cost the line spells out (Force of Will's pitch)
            parent = at(i, Intent(actor, k, card=_name(p["card"], vocab), how=how, cost=p.get("cost"),
                                  ability_text=p.get("ability_text"), text=text), stack=True)
            prev = _previous_text(records, i)
            if prev is not None and prev["parsed"]["kind"] == "bounce" and prev["text"].count(" with with ") \
                    and _name(prev["parsed"].get("source"), vocab) == parent.card:
                # "returns P to its owner's hand with with S" just before S's activation: the
                # cost of returning a permanent (Scryb Ranger's).
                at(i, Intent(actor, "return_cost", card=_name(prev["parsed"]["card"], vocab), optional=True,
                             parent=parent, text=prev["text"]))
            xm = re.search(r"\bX is (\d+)", p.get("ability_text") or "")
            if xm:
                at(i, Intent(actor, "x", target=int(xm.group(1)), optional=True, parent=parent, text=text))
            for t in p["targets"]:
                at(i, Intent(actor, "target", target=_target(t, vocab, letter_of), optional=True,
                             parent=parent, text=text))
            for name in _sacrificed(header, records, i, actor, letter_of, p["card"]["card"].get("card_id"), vocab):
                at(i, Intent(actor, "sacrifice", card=name, optional=True, parent=parent, text=text,
                             source="snapshot"))
            if k == "cast":
                delve, pitch = _exiled_for_cost(header, records, i, actor, letter_of, vocab)
                if delve:
                    at(i, Intent(actor, "delve", cards=delve, optional=True, parent=parent, text=text,
                                 source="snapshot"))
                for name in pitch:
                    at(i, Intent(actor, "pay_exile", card=name, optional=True, parent=parent, text=text,
                                 source="snapshot"))
                parent.origin = _cast_origin(header, records, i, actor, letter_of, parent.card, vocab)
                entered = _entered_as(header, records, i, p["card"]["card"].get("card_id"), vocab)
                if entered is not None and key_name(entered) != key_name(parent.card):
                    at(i, Intent(actor, "enter_as", card=entered, optional=True, parent=parent, text=text,
                                 source="snapshot"))
        elif k == "trigger":
            # A trigger's targets; a trigger line with none chose none, if the engine asks (an
            # "up to one" target).
            for t in p["targets"] or [None]:
                at(i, Intent(actor, "trigger_target", card=_name(p["card"], vocab),
                             target=_target(t, vocab, letter_of) if t else {"none": True}, optional=True,
                             ability_text=p.get("ability_text"), text=text))
        elif k == "counter_remove" and p.get("counter") == "energy" and p.get("objects") \
                and "player" in p["objects"][0]:
            # Energy paid: the number a resolving spell asks (Wrath of the Skies), if it asks.
            at(i, Intent(actor, "number", target=p.get("count"), optional=True, text=text))
        elif k == "attacked":
            # "X is being attacked by A and B" (the player X), "X's P is being attacked by A"
            # (X's planeswalker or battle P): the attackers, each with what it attacks.
            defender = actor if actor is not None else letter_of(p.get("defender"))
            target = {"card": _name(p["card"], vocab)} if p.get("card") else {"player": defender}
            attackers = [_name(o, vocab) for o in p.get("objects", [])]
            prev = intents[-1] if intents else None
            if prev is not None and prev.kind == "attack" and prev.rec is not None and _only_kind_between(
                    records, prev.rec, i, "attacked"):
                prev.cards.extend(attackers)
                prev.pairs.extend([a, target] for a in attackers)
            else:
                at(i, Intent(other(defender), "attack", cards=attackers, pairs=[[a, target] for a in attackers],
                             text=text))
        elif k == "block":
            blocker, attacker = (vocab.engine_name(c["name"]) for c in p["cards"][:2])
            defender = _blocker_seat(header, records, i, p["cards"][0].get("card_id"), letter_of)
            prev = intents[-1] if intents else None
            if prev is not None and prev.kind == "block" and _only_kind_between(records, prev.rec, i,
                                                                                 ("block", "stop_blocking")):
                prev.pairs.append([blocker, attacker])
                prev.ids.append(p["cards"][1].get("card_id"))
            else:
                at(i, Intent(defender, "block", pairs=[[blocker, attacker]], ids=[p["cards"][1].get("card_id")],
                             text=text))
        elif k == "stop_blocking" and intents and intents[-1].kind == "block":
            # A block taken back before the declaration was made: its pair is no part of it.
            blocker = vocab.engine_name(p["cards"][0]["name"])
            pairs = intents[-1].pairs
            for n in range(len(pairs) - 1, -1, -1):
                if pairs[n][0] == blocker:
                    del pairs[n]
                    del intents[-1].ids[n]
                    break
        elif k == "library_top":
            # A surveil's "on top" (the card from the setup's look, else unnamed: the opponent's);
            # other put-backs (Brainstorm) are choices of the hand cards, read the same way.
            at(i, Intent(actor, "surveil", dest="top", card=hidden_top_card(setup, actor, r["line"], vocab),
                         optional=True, text=text))
        elif k == "to_graveyard":
            for o in p.get("objects", []):
                at(i, Intent(actor, "surveil", dest="graveyard", card=_name(o, vocab), optional=True, text=text))
        elif k == "discard":
            at(i, Intent(actor, "discard", card=_name(p["card"], vocab) if p.get("card") else None, text=text))
        elif k == "use_ability":
            at(i, Intent(actor, "optional", card=_name(p.get("card") or {"card": p["cards"][0]}, vocab),
                         yes=p.get("how") == "chooses", text=text))
        elif k == "exile" and intents and intents[-1].kind in ("cast", "target") and _cast_pitch(intents):
            at(i, Intent(actor, "pay_exile", card=_name(p["objects"][0], vocab) if p.get("objects") else None,
                         optional=True, text=text))
        elif k == "shuffle":
            at(i, Intent(actor, "shuffle", yes=True, optional=True, text=text))
        elif k == "concede":
            at(i, Intent(actor, "concede", text=text), stack=True)
    for n, x in enumerate(intents):
        x.seq = n
    return intents, mom


def _cast_pitch(intents):
    for x in reversed(intents):
        if x.kind == "cast":
            return bool(x.cost) and "exil" in x.cost
        if x.kind != "target":
            return False
    return False


def _previous_text(records, i):
    """The text record before record i (None for none)."""
    for r in reversed(records[:i]):
        if r["kind"] == "text":
            return r
    return None


def _only_kind_between(records, a, b, kind):
    """Whether every text line strictly between records a and b is of `kind` (a kind or a
    tuple of kinds)."""
    for r in records[a + 1:b]:
        if r["kind"] == "text" and r["parsed"]["kind"] not in ((kind,) if isinstance(kind, str) else kind):
            return False
    return True


def _blocker_seat(header, records, i, card_id, letter_of):
    """The seat controlling the blocking card id: from the latest snapshot listing it."""
    for r in reversed(records[:i + 1]):
        if r["kind"] == "snapshot":
            for c in r["cards"]:
                if c[0] == card_id:
                    return letter_of(c[5])
    for r in records[i:]:
        if r["kind"] == "snapshot":
            for c in r["cards"]:
                if c[0] == card_id:
                    return letter_of(c[5])
    return None


def hidden_top_card(setup, seat, line, vocab):
    """The card a "puts 1 card on top" line kept on top: the setup's latest one-card look of
    that seat before the line, when the user's; None when the record does not show it."""
    best = None
    for ev in setup["timeline"]:
        if ev["kind"] == "look" and ev.get("k") == 1 and ev.get("cards") and ev["seat"] == seat:
            best = ev
        if line in ev.get("lines", ()):
            break
    if best is None:
        return None
    return vocab.engine_name(best["cards"][0])


def key_name(name):
    return cardmod.fold(name or "")


def _entered_as(header, records, i, card_id, vocab):
    """The name a cast permanent spell entered the battlefield as: the catalog of its card id in
    the first snapshot after the cast line that has it on the battlefield (a clone shows the
    catalog of the card it copies); None when it never did."""
    if card_id is None:
        return None
    seen = 0
    name = None
    for r in records[i + 1:]:
        if r["kind"] != "snapshot":
            continue
        where = None
        for cid, cat, zone, actual, _o, _c in r["cards"]:
            if cid == card_id:
                where = actual or zone
                if where == "Battlefield":
                    name = (header["cards"].get(str(cat)) or {}).get("name")
        if where == "Battlefield":
            # A copy shows its new catalog a snapshot or two after the card arrives.
            seen += 1
            if seen >= ENTERED_AS_SNAPSHOTS:
                break
        elif where != "Stack" or seen:
            break
    return vocab.engine_name(name) if name else None


def _around(records, i):
    """The last snapshot before record i and the first after it, with no text line between
    them but trigger lines (what the action caused); (None, None) otherwise."""
    before = after = None
    for r in reversed(records[:i]):
        if r["kind"] == "snapshot":
            before = r
            break
    for r in records[i + 1:]:
        if r["kind"] == "snapshot":
            after = r
            break
        if r["kind"] == "text" and r["parsed"]["kind"] != "trigger":
            return None, None
    return before, after


def _zone_of(c):
    return c[3] or c[2]


def _cast_origin(header, records, i, seat, letter_of, name, vocab):
    """The public zone ("exile" or "graveyard") a spell was cast from, where the record's
    snapshots show one fewer of the card there after the cast line; None (the hand) otherwise."""
    before, after = _around(records, i)
    if before is None or after is None:
        return None

    def count(snap, zone):
        return sum(1 for c in snap["cards"] if _zone_of(c) == zone and letter_of(c[4]) == seat
                   and vocab.engine_name((header["cards"].get(str(c[1])) or {}).get("name") or "") == name)
    for zone, label in (("Exile", "exile"), ("Graveyard", "graveyard")):
        if count(after, zone) < count(before, zone):
            return label
    return None


def _exiled_for_cost(header, records, i, seat, letter_of, vocab):
    """(delve, pitch): the names of the cards of `seat` that a cast line put into exile, per the
    snapshots around it: from the graveyard (delve) and from the hand (an exile cost such as
    Force of Will's)."""
    before, after = _around(records, i)
    if before is None or after is None:
        return [], []

    def names(snap, zone):
        out = {}
        for c in snap["cards"]:
            if _zone_of(c) == zone and letter_of(c[4]) == seat:
                n = vocab.engine_name((header["cards"].get(str(c[1])) or {}).get("name") or "")
                out[n] = out.get(n, 0) + 1
        return out
    ex0, ex1 = names(before, "Exile"), names(after, "Exile")
    gy0, gy1 = names(before, "Graveyard"), names(after, "Graveyard")
    delve, pitch = [], []
    for n in sorted(ex1):
        new = ex1[n] - ex0.get(n, 0)
        from_gy = max(0, min(new, gy0.get(n, 0) - gy1.get(n, 0)))
        delve += [n] * from_gy
        pitch += [n] * (new - from_gy)
    return delve, pitch


def _sacrificed(header, records, i, seat, letter_of, source_id, vocab):
    """The actor's permanents other than the source that left the battlefield for the graveyard
    between the last snapshot before record i and the first after it: what a cost sacrificed."""
    before, after = _around(records, i)
    if before is None or after is None:
        return []
    gone = [c for c in before["cards"] if (c[3] or c[2]) == "Battlefield" and letter_of(c[5]) == seat
            and c[0] != source_id and c[0] not in {a[0] for a in after["cards"] if (a[3] or a[2]) == "Battlefield"}]
    out = []
    for c in gone:
        name = (header["cards"].get(str(c[1])) or {}).get("name")
        if name and any(a[1] == c[1] and (a[3] or a[2]) == "Graveyard" and a[0] not in {b[0] for b in before["cards"]}
                        for a in after["cards"]):
            out.append(vocab.engine_name(name))
    return out


def put_back_cards(setup, seat, from_snapshot, vocab=None):
    """The cards the setup's next `put_back` event of `seat` (from snapshot `from_snapshot` on) puts
    from the hand on top of the library, in the event's order; None when there is none."""
    for ev in setup["timeline"]:
        if ev["seat"] == seat and ev["kind"] == "put_back" and (ev.get("snapshot") or 0) >= from_snapshot:
            return [vocab.engine_name(c) if vocab else c for c in ev["cards"]]
    return None


def library_top_order(setup, seat, from_snapshot, vocab=None, rows=None, after_put_back=False):
    """The cards the setup's library model takes from the top of `seat`'s library from snapshot
    `from_snapshot` on, top first, up to that library's next shuffle: the order a put-back or
    rearrangement of the top must leave (the order the game then drew, milled or looked at).
    A window's events are not in the order they happened, so a card put back on top may come
    after its own earlier draw: with `rows` (the names of the cards now on top), the order starts
    at the window's start or just after one of its put-backs, whichever's first takes hold the
    most of `rows` (the earliest on a tie); with `after_put_back` (the put-back being made now)
    just after the first put-back."""
    takes, starts = [], [0]
    for ev in setup["timeline"]:
        if ev["seat"] != seat or (ev.get("snapshot") or 0) < from_snapshot:
            continue
        if ev["kind"] == "shuffle":
            break
        if ev["kind"] == "put_back" and ev.get("position") != "bottom":
            starts.append(len(takes))
        if ev["kind"] in ("draw", "take_top", "look", "take_from_top"):
            cards = ev.get("cards") or [ev.get("card")]
            slots = ev.get("slots") or [ev.get("slot")]
            takes.extend(zip(cards, slots))

    def order(start):
        out, seen = [], set()
        for c, sl in takes[start:]:
            if sl is not None and sl in seen:
                continue
            seen.add(sl)
            out.append(vocab.engine_name(c) if vocab and c else c)
        return out

    if after_put_back:
        return order(starts[1] if len(starts) > 1 else 0)
    if not rows or len(starts) == 1:
        return order(0)
    want = collections.Counter(cardmod.fold(r or "") for r in rows)

    def held(o):
        return sum((collections.Counter(cardmod.fold(c or "") for c in o[:len(rows)]) & want).values())

    best = max(starts, key=lambda st: (held(order(st)), -st))
    return order(best)


def _hidden_choices(setup, mom, rec_of_line, vocab):
    """{record index: [Intent]}: the choices the lines do not narrate, read from the setup's
    timeline: a search's find (or failure), a dig's pick (Once Upon a Time's reveal names it too).
    Each sits at the snapshot where its result first shows."""
    out = {}
    for ev in setup["timeline"]:
        kind = ev["kind"]
        if kind not in ("search", "search_fail"):
            continue
        n = ev.get("snapshot")
        if not n:
            continue
        rec_index = mom.snapshot_record(n)[0]
        x = Intent(ev["seat"], "search", card=vocab.engine_name(ev["card"]) if kind == "search" else None,
                   source="timeline", text="(%s: %s)" % (kind, ev.get("cause") or "?"))
        out.setdefault(rec_index, []).append(x)
    for ev in setup["timeline"]:
        if ev["kind"] != "take_from_top":
            continue
        lines = ev.get("lines") or []
        rec_index = rec_of_line.get(lines[0]) if lines else mom.snapshot_record(ev["snapshot"])[0]
        x = Intent(ev["seat"], "dig", card=vocab.engine_name(ev["card"]), source="timeline",
                   text="(dig: %s)" % ev["card"])
        out.setdefault(rec_index, []).append(x)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("game")
    ap.add_argument("--setup", help="the setup file (default: reconstructed afresh)")
    args = ap.parse_args(argv)
    header, records = gamefile.read_game(args.game)
    if args.setup:
        with open(args.setup, encoding="utf-8") as f:
            setup = json.load(f)
    else:
        import reconstruct
        setup = reconstruct.reconstruct(args.game)[0]
    intents, _mom = build_intents(header, records, setup)
    for x in intents:
        print("%3d %-6s %s  [%s]  %s" % (x.seq, x.line, x.describe(), x.moment(), x.text[:90]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
