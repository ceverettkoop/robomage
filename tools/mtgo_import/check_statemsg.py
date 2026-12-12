#!/usr/bin/env python3
"""Checks of the state-message decoder (`statemsg.py`): the delta program on synthetic inputs, and
every 0x122c message of a game file decoded and compared with the JSON snapshot logged beside it
(card ids, zones, catalog ids, the players' counts).
Run: python3 tools/mtgo_import/check_statemsg.py [GAMEFILE ...]
(default: the committed tests/mtgo/first_target_game.jsonl)
"""

import json
import os
import struct
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import statemsg as sm  # noqa: E402

FIXTURE = os.path.join(HERE, "..", "..", "tests", "mtgo", "first_target_game.jsonl")

# The share of a game's cards whose catalog number may differ from the snapshot's (another face
# or rendering of the card).
MAX_CATALOG_DIFF = 0.03

SNAPSHOT_ZONES = {
    "Graveyard": "graveyard",
    "Hand": "hand",
    "Library": "library",
    "Battlefield": "battlefield",
    "Sideboard": "sideboard",
    "Stack": "stack",
    "Exile": "exile",
    "Effects": "effects",
    "LocalTriggers": "triggers",
    "OpponentTriggers": "triggers",
}

failures = []


def check(cond, what):
    if not cond:
        failures.append(what)


def refused(base, delta):
    try:
        sm.apply_delta(base, delta)
    except sm.StateError:
        return True
    return False


def check_delta():
    base = bytes(range(200)) * 4
    check(sm.apply_delta(base, b"\x03abc") == b"abc", "delta: short literal")
    check(sm.apply_delta(base, b"\x85\x00") == base[:5], "delta: short copy")
    check(sm.apply_delta(base, b"\x85\x0a\x82\xfd") == base[10:15] + base[12:14], "delta: signed short skip")
    check(sm.apply_delta(base, b"\x80\x90\x2c\x01") == base[300:444], "delta: medium copy")
    check(sm.apply_delta(base, b"\x85\x64\x00\x2c\x01\x9c\xff") == base[100:105] + base[5:305],
          "delta: long copy, negative skip")
    lit = bytes(range(150))
    check(sm.apply_delta(base, b"\x80\x00" + struct.pack("<H", 150) + b"\x00" + lit) == lit, "delta: long literal")
    check(sm.apply_delta(base, b"\x02xy\x83\x02") == b"xy" + base[2:5], "delta: a literal leaves the cursor")
    check(refused(base, b"\x85\x7f\x85\x7f\x85\x7f\x85\x7f\x85\x7f\x85\x7f\x85\x7f"), "delta: copy past the base")
    check(refused(base, b"\x85\xff"), "delta: copy before the base")
    check(refused(base, b"\x05ab"), "delta: literal past the end")
    check(refused(base, b"\x00\x05"), "delta: truncated op")


def check_game(path):
    name = os.path.basename(path)
    snapshots = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                if r.get("kind") == "snapshot":
                    snapshots.append(r)
                elif r.get("kind") == "header":
                    cols = r["snapshot_card_columns"]
    try:
        rows = sm.game_file_states(path)
    except sm.StateError as e:
        check(False, "%s: %s" % (name, e))
        return 0
    check(len(rows) == len(snapshots), "%s: %d states, %d snapshots" % (name, len(rows), len(snapshots)))
    ci, cc, cz = cols.index("id"), cols.index("catalog_id"), cols.index("actual_zone")
    compared = catalog_diff = 0
    streams = set()
    for (_r, m, state), snap in zip(rows, snapshots):
        streams.add(m.stream)
        by_id = {}
        for th in sm.things(state):
            if not th.is_player:
                by_id[th.get(sm.KEY_THING_ID)] = th
        for card in snap["cards"]:
            if card[ci] < 0:
                continue
            th = by_id.get(card[ci])
            if th is None:
                check(False, "%s line %s: card %d not in the state" % (name, snap.get("line"), card[ci]))
                continue
            compared += 1
            want = SNAPSHOT_ZONES.get(card[cz])
            if want is not None:
                check(sm.zone_name(th.get(sm.KEY_ZONE, 0))[0] == want,
                      "%s line %s: card %d zone" % (name, snap.get("line"), card[ci]))
            if (th.get(sm.KEY_CATALOG2) or 0) // 2 != card[cc]:
                catalog_diff += 1
        pl = sm.players(state)
        check(pl is not None, "%s line %s: no players element" % (name, snap.get("line")))
        if pl is not None:
            for p in snap["players"]:
                got = pl[p["seat"]]
                check((got["life"], got["hand"], got["library"]) == (p["life"], p["hand"], p["library"]),
                      "%s line %s: seat %d counts" % (name, snap.get("line"), p["seat"]))
    check(compared > 0, "%s: no card compared" % name)
    check(catalog_diff <= MAX_CATALOG_DIFF * max(compared, 1),
          "%s: %d of %d catalog ids differ" % (name, catalog_diff, compared))
    check(streams == {0, 1}, "%s: streams %s" % (name, sorted(streams)))
    check(any(sm.prompt(s) and sm.prompt(s)["options"] for _r, _m, s in rows), "%s: no prompt options" % name)
    check(any(sm.turn(s) for _r, _m, s in rows), "%s: no turn element" % name)
    return len(rows)


def main(argv):
    check_delta()
    paths = argv[1:] or [FIXTURE]
    total = 0
    for path in paths:
        if not os.path.exists(path):
            check(False, "%s: missing" % path)
            continue
        total += check_game(path)
    if failures:
        for f in failures[:40]:
            print("FAIL: " + f)
        print("statemsg check: %d failure(s)" % len(failures))
        return 1
    print("statemsg check: ok (%d state messages in %d game file(s))" % (total, len(paths)))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
