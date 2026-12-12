#!/usr/bin/env python3
"""The decoder of MTGO's game-state messages (opcode 0x122c), as `mtgo.log` records them and a
game file keeps them (`message` records, `raw` in base64). The format is described in
`docs/mtgo_log_format.md`; nothing here needs a raw log.

A message is a full state or a delta against the previous state of its own stream (a game carries
two). `StateDecoder` chains them; a decoded state is a chain of elements, read by `elements`,
`things`, `turn`, `players` and `prompt`.

Run: python3 tools/mtgo_import/statemsg.py GAMEFILE [--at N] [--zone NAME]
"""

import base64
import json
import struct
import sys

OP_GAME_STATE = 0x122C
TRAILER_LEN = 70
FLAG_DELTA = 0x01

# Element types of a decoded state.
EL_PLAYERS = 2
EL_TURN = 3
EL_THING = 5
EL_PROMPT = 9

# Property value types (the key's fourth byte).
T_U8 = (0x20, 0x24)
T_U32 = (0x28, 0x2C)  # 0x2c: a thing id
T_STRING = (0x40, 0x44)
T_NESTED = (0x08, 0x0C)
STRING_REF = 0xFFFF  # a string's length when it is a reference into the client's string table

# A player thing's head; a card's head is 0xffffffff or a zone value.
HEAD_PLAYER = 0x0F8866

# Property keys with a known meaning ("verified": checked against the log's JSON snapshots;
# "inferred": from how the value moves through the sample games).
KEY_THING_ID = 0x0F5E01  # verified
KEY_CATALOG2 = 0x0F550C  # verified: twice the catalog id (the text lines' card number)
KEY_ZONE = 0x0F6004  # verified
KEY_TYPE_BITS = 0x0F550F  # inferred: 4 land, 16 creature
KEY_TAPPED = 0x12310C  # inferred
KEY_ATTACKING = 0x12461E  # inferred
KEY_POWER = 0x120F19  # inferred
KEY_TOUGHNESS = 0x123905  # inferred
KEY_ABILITY_TEXT = 0x0F580B  # verified by reading: a stack object's or trigger's text
KEY_ACTION_BASE = 0x0F4E00  # verified: 0x0f4e00 + i is the i-th action offered on the thing
KEY_ACTION_LABEL = 0x119A19  # verified by reading, inside an action
KEY_NAMES = {
    KEY_THING_ID: "id",
    KEY_CATALOG2: "catalog2",
    KEY_ZONE: "zone",
    KEY_TYPE_BITS: "type_bits",
    KEY_TAPPED: "tapped",
    KEY_ATTACKING: "attacking",
    KEY_POWER: "power",
    KEY_TOUGHNESS: "toughness",
    KEY_ABILITY_TEXT: "ability_text",
}

# Zone values: the high bytes name the zone, the low byte the player it belongs to where it has one.
ZONE_NAMES = {
    0x0F4300: "graveyard",
    0x0F4400: "hand",
    0x0F4500: "library",
    0x0F4600: "battlefield",
    0x0F4700: "triggers",
    0x0F4800: "sideboard",
    0x0F4900: "stack",
    0x0F6F00: "exile",
    0x139000: "effects",
    0x106000: "battlefield",  # 0x106077, for a single message: a card the snapshot has on the battlefield
}

# Phase numbers seen in the turn element (inferred from the phase texts beside them).
PHASE_NAMES = {1: "untap", 3: "first main", 5: "declare attackers", 10: "end step"}


class StateError(ValueError):
    pass


class StateMessage:
    """One 0x122c message's fields. `buffer` is a full state or a delta, by `is_delta`."""

    __slots__ = ("game_id", "stream", "is_delta", "seq", "prompted", "clocks", "full_size", "element_count",
                 "buffer")


class Thing:
    """A type-5 element: `head`, and `props`, a list of (key, type, value); a nested value is such
    a list, a string `bytes`, or `("strref", id)`."""

    __slots__ = ("head", "props")

    def __init__(self, head, props):
        self.head = head
        self.props = props

    def get(self, key, default=None):
        for k, _t, v in self.props:
            if k == key:
                return v
        return default

    @property
    def is_player(self):
        return self.head == HEAD_PLAYER

    def actions(self):
        """The labels of the actions offered on this thing, in order (None for a string reference)."""
        out = []
        for k, _t, v in self.props:
            if KEY_ACTION_BASE <= k < KEY_ACTION_BASE + 0x100 and isinstance(v, list):
                label = None
                for k2, _t2, v2 in v:
                    if k2 == KEY_ACTION_LABEL and isinstance(v2, bytes):
                        label = v2.decode("utf-8", "replace")
                out.append(label)
        return out


def parse_message(raw):
    """A StateMessage of one whole 0x122c message (from its length field on)."""
    if len(raw) < 12 + TRAILER_LEN:
        raise StateError("message too short")
    total, op = struct.unpack_from("<IH", raw, 0)
    if total != len(raw) or op != OP_GAME_STATE:
        raise StateError("not a whole 0x122c message")
    n = struct.unpack_from("<I", raw, 8)[0]
    if 12 + n + TRAILER_LEN != len(raw):
        raise StateError("buffer length %d does not fit the message" % n)
    tr = raw[12 + n:]
    m = StateMessage()
    m.buffer = raw[12:12 + n]
    m.clocks = struct.unpack_from("<II", tr, 0)
    m.prompted, m.game_id, n2, m.full_size, m.element_count, m.stream = struct.unpack_from("<6I", tr, TRAILER_LEN - 38)
    m.is_delta = bool(tr[-5] & FLAG_DELTA)
    m.seq = struct.unpack_from("<I", tr, TRAILER_LEN - 4)[0]
    if n2 != n:
        raise StateError("the trailer's buffer length differs")
    return m


def apply_delta(base, delta):
    """The state a delta makes of `base`: a program of literals and copies, the copies read at a
    source cursor each one first moves by a signed distance."""
    out = bytearray()
    sp = 0
    p = 0
    end = len(delta)
    try:
        while p < end:
            c = delta[p]
            p += 1
            if c == 0x00:  # long copy
                ln, skip = struct.unpack_from("<Hh", delta, p)
                p += 4
            elif c == 0x80:
                if delta[p] == 0:  # long literal
                    ln = struct.unpack_from("<H", delta, p + 1)[0]
                    p += 4
                    if p + ln > end:
                        raise StateError("literal past the delta's end")
                    out += delta[p:p + ln]
                    p += ln
                    continue
                ln, skip = struct.unpack_from("<Bh", delta, p)  # medium copy
                p += 3
            elif c & 0x80:  # short copy
                ln = c & 0x7F
                skip = struct.unpack_from("<b", delta, p)[0]
                p += 1
            else:  # short literal
                if p + c > end:
                    raise StateError("literal past the delta's end")
                out += delta[p:p + c]
                p += c
                continue
            sp += skip
            if sp < 0 or sp + ln > len(base):
                raise StateError("copy outside the base state")
            out += base[sp:sp + ln]
            sp += ln
    except (struct.error, IndexError):
        raise StateError("truncated delta")
    return bytes(out)


def elements(state):
    """[(type, body)] of a decoded state; raises unless the chain covers it exactly."""
    out = []
    p = 0
    while p < len(state):
        if p + 8 > len(state):
            raise StateError("element header past the state's end")
        ln, ty = struct.unpack_from("<II", state, p)
        if ln < 8 or p + ln > len(state):
            raise StateError("bad element length at %d" % p)
        out.append((ty, state[p + 8:p + ln]))
        p += ln
    return out


def _properties(body, p):
    out = []
    while True:
        if p + 4 > len(body):
            raise StateError("property list not terminated")
        key = body[p] | body[p + 1] << 8 | body[p + 2] << 16
        t = body[p + 3]
        p += 4
        if key == 0 and t == 0:
            return out, p
        if t in T_U8:
            v = body[p]
            p += 1
        elif t in T_U32:
            v = struct.unpack_from("<I", body, p)[0]
            p += 4
        elif t in T_STRING:
            n = struct.unpack_from("<H", body, p)[0]
            p += 2
            if n == STRING_REF:
                v = ("strref", struct.unpack_from("<I", body, p)[0])
                p += 4
            else:
                if p + n > len(body):
                    raise StateError("string past the element's end")
                v = bytes(body[p:p + n])
                p += n
        elif t in T_NESTED:
            v, p = _properties(body, p)
        else:
            raise StateError("unknown property type 0x%02x (key 0x%06x)" % (t, key))
        out.append((key, t, v))


def parse_thing(body):
    try:
        head = struct.unpack_from("<I", body, 0)[0]
        props, p = _properties(body, 4)
    except (struct.error, IndexError):
        raise StateError("truncated thing")
    if p != len(body):
        raise StateError("bytes after a thing's properties")
    return Thing(head, props)


def things(state):
    return [parse_thing(body) for ty, body in elements(state) if ty == EL_THING]


def _last_text(body):
    b = body.rstrip(b"\0")
    return b[b.rfind(b"\0") + 1:].decode("utf-8", "replace")


def turn(state):
    """{"turn", "phase", "counter", "text"} of the turn element, or None before the first turn."""
    for ty, body in elements(state):
        if ty == EL_TURN and len(body) >= 12:
            t, phase, counter = struct.unpack_from("<3I", body, 0)
            return {"turn": t, "phase": phase, "counter": counter, "text": _last_text(body)}
    return None


def players(state):
    """Per player slot {"life", "hand", "library"}, for the first two slots."""
    for ty, body in elements(state):
        if ty == EL_PLAYERS and len(body) >= 68:
            life = struct.unpack_from("<2H", body, 0)
            hand = struct.unpack_from("<2H", body, 32)
            lib = struct.unpack_from("<2H", body, 64)
            return [{"life": life[i], "hand": hand[i], "library": lib[i]} for i in range(2)]
    return None


def prompt(state):
    """{"text", "options": [(id, label)]} of the prompt element, or None when there is none."""
    for ty, body in elements(state):
        if ty != EL_PROMPT or len(body) < 16:
            continue
        end = body.find(b"\0", 15)
        if end < 0:
            raise StateError("prompt text not terminated")
        out = {"text": body[15:end].decode("utf-8", "replace"), "options": []}
        p = end + 1
        if p >= len(body):
            return out
        count = body[p]
        p += 1
        for _ in range(count):
            if p + 11 > len(body):
                break
            ln, _one, oid = struct.unpack_from("<IBI", body, p)
            label = body[p + 11:p + ln].rstrip(b"\0").decode("utf-8", "replace")
            out["options"].append((oid, label))
            p += ln
        return out
    return None


def zone_name(value):
    """("hand", 1) of 0x0f4401; (None, None) of an unknown value."""
    name = ZONE_NAMES.get(value & 0xFFFFFF00)
    if name is None:
        return None, None
    return name, value & 0xFF


class StateDecoder:
    """The running states of one game. `feed(raw)` returns (StateMessage, state bytes), checking
    the state against the size the message declares and as an element chain of parsable things."""

    def __init__(self):
        self.current = {}

    def feed(self, raw):
        m = parse_message(raw)
        if m.is_delta:
            base = self.current.get(m.stream)
            if base is None:
                raise StateError("a delta before stream %d's first full state" % m.stream)
            state = apply_delta(base, m.buffer)
        else:
            state = bytes(m.buffer)
        if len(state) != m.full_size:
            raise StateError("decoded %d bytes, the message declares %d" % (len(state), m.full_size))
        if len(elements(state)) != m.element_count:
            raise StateError("the state's element count differs from the message's")
        things(state)
        self.current[m.stream] = state
        return m, state


def game_file_states(path):
    """[(record, StateMessage, state)] of a game file's 0x122c messages, in order."""
    dec = StateDecoder()
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("kind") == "message" and r.get("op") == "0x122c":
                m, state = dec.feed(base64.b64decode(r["raw"]))
                out.append((r, m, state))
    return out


def _describe(th):
    parts = []
    z, who = zone_name(th.get(KEY_ZONE, 0))
    parts.append("id=%s" % th.get(KEY_THING_ID))
    if th.get(KEY_CATALOG2) is not None:
        parts.append("catalog=%d" % (th.get(KEY_CATALOG2) // 2))
    parts.append("zone=%s%s" % (z, "" if who is None else "/%d" % who))
    for key in (KEY_TAPPED, KEY_ATTACKING, KEY_POWER, KEY_TOUGHNESS):
        if th.get(key):
            parts.append("%s=%d" % (KEY_NAMES[key], th.get(key)))
    acts = th.actions()
    if acts:
        parts.append("actions=%r" % acts)
    return " ".join(parts)


def main(argv):
    if len(argv) < 2 or argv[1] in ("-h", "--help"):
        print(__doc__.strip())
        return 2
    at = int(argv[argv.index("--at") + 1]) if "--at" in argv else None
    zone = argv[argv.index("--zone") + 1] if "--zone" in argv else None
    rows = game_file_states(argv[1])
    for i, (r, m, state) in enumerate(rows):
        if at is not None and i != at:
            continue
        t = turn(state)
        pr = prompt(state)
        print("%d %s stream %d seq %d %s %d bytes%s%s" % (
            i, r.get("t", ""), m.stream, m.seq, "delta" if m.is_delta else "full", len(state),
            "" if t is None else " | turn %d phase %d: %s" % (t["turn"], t["phase"], t["text"]),
            "" if pr is None else " | prompt: %s %r" % (pr["text"], [o[1] for o in pr["options"]])))
        if at is not None:
            print("  players:", players(state))
            for th in things(state):
                if th.is_player:
                    continue
                if zone is None or zone_name(th.get(KEY_ZONE, 0))[0] == zone:
                    print("  " + _describe(th))
    print("%d state messages decoded" % len(rows))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
