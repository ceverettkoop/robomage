#!/usr/bin/env python3
"""Checks of the MTGO log reader that need no raw log: the committed game file
`tests/mtgo/first_target_game.jsonl` (its structure, counts and consistency), the text-line
parser on synthetic lines, and the reconstruction of the committed game (its setup against the
simulator and the committed `tests/mtgo/first_target_game.setup.json`).
Run: python3 tools/mtgo_import/check.py
"""

import json
import os
import struct
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import anonymize  # noqa: E402
import cards as cardmod  # noqa: E402
import gamefile  # noqa: E402
import logfile as lf  # noqa: E402
import reconstruct  # noqa: E402
import textline  # noqa: E402

FIXTURE = os.path.join(HERE, "..", "..", "tests", "mtgo", "first_target_game.jsonl")
SETUP = os.path.join(HERE, "..", "..", "tests", "mtgo", "first_target_game.setup.json")

failures = []


def check(cond, what):
    if not cond:
        failures.append(what)


def check_fixture():
    header, records = gamefile.read_game(FIXTURE)
    counts = {}
    for r in records:
        counts[r["kind"]] = counts.get(r["kind"], 0) + 1
    check(header["game_id"] == 968486808 and header["game_number"] == 1, "fixture: game id / number")
    check(counts.get("snapshot") == 127, "fixture: 127 snapshots, got %s" % counts.get("snapshot"))
    check(counts.get("text") == 61, "fixture: 61 text lines, got %s" % counts.get("text"))
    check(counts.get("deck") == 1, "fixture: one deck record")
    check(header["turns"] == 10, "fixture: 10 turns")
    check(header["counts"]["snapshot"] == 127 and header["counts"]["text"] == 61, "fixture: header counts")
    seats = {p["seat"]: p for p in header["players"]}
    check(sorted(seats) == [0, 1], "fixture: seats 0 and 1")
    local = header["local_seat"]
    check(local == 1 and seats[1]["local"] and not seats[0]["local"], "fixture: the local user is seat 1")
    check(header["play_first"]["seat"] == 0, "fixture: seat 0 plays first")
    check(header["result"] == {"winner": 0, "loser": 1, "ended_by": "concession"}, "fixture: result")
    for p in header["players"]:
        check(p["name"].startswith("User" if p["local"] else "Opp"), "fixture: pseudonym %r" % p["name"])
    check(sum(e["quantity"] for e in header["deck"]["main"]) == 60, "fixture: 60-card main deck")
    check(sum(e["quantity"] for e in header["deck"]["sideboard"]) == 15, "fixture: 15-card sideboard")
    check(all(e["name"] for part in ("main", "sideboard") for e in header["deck"][part]), "fixture: every deck card named")

    # Records in log order, each message's bytes consistent with its op and length.
    lines = [r["line"] for r in records]
    check(lines == sorted(lines), "fixture: records in log order")
    kinds = []
    for r in records:
        if "raw" in r:
            data = lf.unb64(r["raw"])
            n, op = struct.unpack_from("<IH", data, 0)
            check(n == len(data) == r["length"], "fixture: line %d message length" % r["line"])
            check("0x%04x" % op == r["op"], "fixture: line %d opcode" % r["line"])
            if r["kind"] == "text":
                check(lf.log_line_text(data) == r["text"], "fixture: line %d text = raw text" % r["line"])
        if r["kind"] == "text":
            kinds.append(r["parsed"]["kind"])
            for ref in r["parsed"]["cards"]:
                check(str(ref["catalog_id"]) in header["cards"], "fixture: catalog %s in the card table" % ref["catalog_id"])
                check(ref["text_id"] == 2 * ref["catalog_id"], "fixture: text id twice the catalog id")
        if r["kind"] == "snapshot":
            check(len(r["players"]) == 2, "fixture: line %d two players" % r["line"])
            check(all(len(c) == len(header["snapshot_card_columns"]) for c in r["cards"]), "fixture: card rows")
    check("unknown" not in kinds, "fixture: every text line parsed (%s)" % kinds.count("unknown"))
    for k, n in (("mulligan", 1), ("mulligan_bottom", 1), ("concede", 1), ("win", 1), ("reveal", 1), ("bounce", 1),
                 ("library_top", 1), ("to_graveyard", 1)):
        check(kinds.count(k) == n, "fixture: %d %s line(s), got %d" % (n, k, kinds.count(k)))
    first_turn = next(r for r in records if r["kind"] == "text" and r["parsed"]["kind"] == "turn")
    check(first_turn["parsed"]["actor"] == 0 and first_turn["parsed"]["number"] == 1, "fixture: turn 1 is seat 0's")

    # Every card seen in play is in the vocab; names are written from the log.
    for cid, c in header["cards"].items():
        if {"text", "snapshot"} & set(c["seen_in"]) and c["name"]:
            check(c["vocab"] in ("card", "token"), "fixture: %s (%s) in the vocab" % (c["name"], cid))
    seen, _ = gamefile.missing_cards(header)
    check(seen == [], "fixture: no seen card missing from the vocab")

    # No other player's pseudonym or name-like string: the only player names are the two seats'.
    names = {p["name"] for p in header["players"]}
    strings, blobs = gamefile.game_strings_and_blobs(header, records)
    for where, s in strings:
        if "@P" in s and not s.startswith("@P@P"):
            body = s[2:]
            check(any(body.startswith(n) for n in names) or body.startswith("Turn ") or body.startswith("@["),
                  "fixture: %s: a line starts with an unknown player" % where)


def check_parser():
    players = {0: "Bob_7", 1: "Alice"}

    def p(text):
        return textline.parse_line(text, players)

    r = p("@PAlice casts @[Lightning Bolt@:2000,450:@] targeting @[Grizzly Bears@:1000,449:@].")
    check(r["kind"] == "cast" and r["actor"] == 1, "parser: cast")
    check(r["card"]["card"] == {"name": "Lightning Bolt", "catalog_id": 1000, "text_id": 2000, "card_id": 450},
          "parser: cast card %r" % r.get("card"))
    check(r["targets"] == [{"card": {"name": "Grizzly Bears", "catalog_id": 500, "text_id": 1000, "card_id": 449}}],
          "parser: cast target")

    r = p("@PBob_7 activates an ability of @[Wasteland@:20,7:@] (Destroy target nonbasic land.) targeting "
          "@[Karakas@:30,8:@].")
    check(r["kind"] == "activate" and r["actor"] == 0, "parser: activate")
    check(r["ability_text"] == "Destroy target nonbasic land.", "parser: ability text %r" % r["ability_text"])
    check(len(r["targets"]) == 1 and r["targets"][0]["card"]["card_id"] == 8, "parser: activate target")

    r = p("@PAlice puts a triggered ability from @[Lush Portico@:40,9:@] onto the stack (When this land enters, "
          "surveil 1.).")
    check(r["kind"] == "trigger" and r["ability_text"] == "When this land enters, surveil 1.", "parser: trigger")

    r = p("@PBob_7 casts @[Sorcery@:50,10:@] targeting Alice.")
    check(r["targets"] == [{"player": 1}], "parser: player target %r" % r["targets"])

    r = p("@PAlice casts @[Quantum Riddler@:60,11:@] by paying {1U} with warp.")
    check(r.get("cost") == "{1U}" and r.get("how") == "warp", "parser: warp cast")
    r = p("@PAlice casts @[Once Upon a Time@:62,12:@] without paying its mana cost.")
    check(r.get("how") == "free", "parser: free cast")
    r = p("@PAlice casts @[Green Sun's Zenith@:64,13:@].(X is 2.)")
    check(r["kind"] == "cast" and r["ability_text"] == "X is 2.", "parser: cast with X %r" % r)

    r = p("@PTurn 3: Bob_7")
    check(r["kind"] == "turn" and r["number"] == 3 and r["actor"] == 0, "parser: turn")
    r = p("@PAlice mulligans to six cards.")
    check(r["kind"] == "mulligan" and r["count"] == 6, "parser: mulligan")
    r = p("@PAlice puts a card on the bottom of their library and begins the game with six cards in hand.")
    check(r["kind"] == "mulligan_bottom" and r["count"] == 1 and r["hand_size"] == 6, "parser: mulligan bottom")
    r = p("@P@PAlice joined the game.")
    check(r["kind"] == "joined" and r["actor"] == 1 and r.get("prefixes") == 2, "parser: joined")
    r = p("@PBob_7 is being attacked by @[A@:2,1:@], @[B@:4,2:@], and @[C@:6,3:@]")
    check(r["kind"] == "attacked" and r["actor"] == 0 and len(r["objects"]) == 3, "parser: attacked")
    r = p("@P@[Orc Army Token@:8,4:@] blocks @[Moloid@:10,5:@].")
    check(r["kind"] == "block" and r["card"]["card"]["name"] == "Orc Army Token", "parser: block")
    r = p("@PAlice's @[Mole Man, Moloid Master@:12,6:@] creates a Moloid.")
    check(r["kind"] == "token" and r["token"] == "Moloid" and r["actor"] == 1, "parser: token")
    r = p("@PAlice reveals 2 cards with @[Thoughtseize@:14,7:@]: @[X@:16,8:@] and @[Y@:18,9:@].")
    check(r["kind"] == "reveal" and r["count"] == 2 and len(r["revealed"]) == 2, "parser: hand reveal")
    r = p("@PAlice reveals @[Karakas@:20,10:@] with @[Once Upon a Time@:22,11:@].")
    check(r["kind"] == "reveal" and r["objects"][0]["card"]["name"] == "Karakas", "parser: reveal")
    r = p("@PAlice returns @[Phelia@:24,12:@] to its owner's hand with @[Karakas@:20,13:@]'s ability.")
    check(r["kind"] == "bounce" and r["source"]["card"]["name"] == "Karakas", "parser: bounce")
    r = p("@PBob_7 puts a +1/+1 counter on @[Phelia@:24,12:@].")
    check(r["kind"] == "counter_add" and r["counter"] == "+1/+1" and r["count"] == 1, "parser: counter")
    r = p("@PAlice has conceded from the game.")
    check(r["kind"] == "concede" and r["actor"] == 1, "parser: concede")
    r = p("gg")
    check(r["kind"] == "chat", "parser: chat")
    r = p("@PAlice does something new with @[Z@:26,14:@].")
    check(r["kind"] == "unknown" and r["actor"] == 1 and len(r["cards"]) == 1, "parser: unknown line")
    # A player whose name is part of a longer word is not matched.
    r = p("@PAlicetown draws a card.")
    check(r["actor"] is None, "parser: name inside a word")


def check_anonymizer():
    a = anonymize.Anonymizer({"Alice", "Bob_7", "Zed"}, ["Bob_7", "Alice"], {"Alice"}, {1234567})
    check(len(a.pseudonym("Alice")) == 5 and a.pseudonym("Alice").startswith("U"), "anonymizer: user pseudonym")
    check(len(a.pseudonym("Bob_7")) == 5 and a.pseudonym("Bob_7") != a.pseudonym("Alice"), "anonymizer: opponent")
    check(len(a.pseudonym("Zed")) == 3, "anonymizer: short name")
    t = a.text("@PAlice casts X targeting Bob_7. alice. Zedkov Zed 1234567")
    check("Alice" not in t and "alice" not in t and "Bob_7" not in t and " Zed " not in t and "Zedkov" in t
          and "1234567" not in t, "anonymizer: text %r" % t)
    raw = struct.pack("<II", 5, 1234567) + b"Alice" + b"\x00Bob_7"
    out = a.data(raw)
    check(len(out) == len(raw) and b"Alice" not in out and b"Bob_7" not in out
          and struct.pack("<I", 1234567) not in out, "anonymizer: bytes")
    hits = anonymize.find_leaks([("s", "x alice y")], [("b", b"..BOB_7..")], {"Alice": "u", "Bob_7": "o"}, {})
    check(len(hits) == 2, "anonymizer: leak check finds both")


def check_reconstruction():
    """The fixture reconstructed: the setup's key facts, the simulator clean, a corrupted setup
    caught by it, the substitution path under a vocab without two of the user's cards, and the
    committed setup file equal to a fresh one."""
    vocab = cardmod.Vocab()
    setup, header, records = reconstruct.reconstruct(FIXTURE, vocab)
    sim = setup["checks"]["simulator"]
    check(sim["mismatches"] == [], "reconstruct: simulator mismatches: %s" % sim["mismatches"][:3])
    check(sim["checked"] >= 120, "reconstruct: %d snapshots checked" % sim["checked"])
    check(setup["convertible"], "reconstruct: convertible (%s)" % setup["reasons"])
    check(setup["seats"]["A"]["mtgo_seat"] == 0 and not setup["seats"]["A"]["user"]
          and setup["seats"]["A"]["plays_first"], "reconstruct: seat A is the opponent, on the play")
    check(setup["user_seat"] == "B" and setup["seats"]["B"]["mtgo_seat"] == 1, "reconstruct: the user is seat B")
    for k in ("uninterpreted", "conflicts"):
        check(setup[k] == [], "reconstruct: %s %s" % (k, setup[k]))
    check(setup["opening_hands"]["B"] == ["Endurance", "Dryad Arbor", "Gaea's Cradle", "Prismatic Ending", "Forest",
                                          "Windswept Heath", "Windswept Heath"],
          "reconstruct: the user's first seven %s" % setup["opening_hands"]["B"])
    kinds = [(x["kind"], x["seat"]) for x in setup["random_outcomes"]]
    check(kinds == [("shuffle", "B"), ("shuffle", "A"), ("random_order", "B")], "reconstruct: outcomes %s" % kinds)
    sh = setup["shuffles"]
    check(len(sh) == 2 and sh[0]["cause"] == "mulligan" and sh[1]["cause"] == "Arid Mesa (search)",
          "reconstruct: the two shuffles' causes")
    tops = [t["name"] for t in sh[0]["tops"]] if sh else []
    check(len(tops) == 17 and tops[7:9] == ["Swords to Plowshares", "Scryb Ranger"]
          and sorted(tops[9:13]) == ["Birds of Paradise", "Dryad Arbor", "Karakas", "Prismatic Ending"]
          and tops[13:] == ["Knight of the Reliquary", "Badgermole Cub", "Ghost Quarter", "Noble Hierarch"]
          and sorted(tops[:7]) == sorted(["Noble Hierarch", "Green Sun's Zenith", "Once Upon a Time",
                                          "Sylvan Safekeeper", "Collector Ouphe", "Badgermole Cub", "Lush Portico"]),
          "reconstruct: the mulligan shuffle's tops %s" % tops)
    tops = [t["name"] for t in sh[1]["tops"]] if len(sh) > 1 else []
    check(tops[:1] == ["Force of Will"] and len(tops) == 7, "reconstruct: the fetch shuffle's tops %s" % tops)
    opp = setup["decks"]["A"]
    check(opp["known"] == 9 and opp["invented"] == 51, "reconstruct: opponent known %d invented %d" % (
        opp["known"], opp["invented"]))
    names = {e["name"]: e["count"] for e in opp["known_cards"]}
    check(names.get("Wasteland") == 2 and names.get("Phelia, Exuberant Shepherd") == 1
          and names.get("Meticulous Archive") == 1, "reconstruct: the opponent's known cards %s" % names)
    bottom = [e for e in setup["timeline"] if e["kind"] == "bottom"]
    check([e["card"] for e in bottom] == ["Collector Ouphe"], "reconstruct: the mulligan's bottom card")
    search = [e for e in setup["timeline"] if e["kind"] == "search"]
    check([(e["seat"], e["card"]) for e in search] == [("A", "Meticulous Archive")], "reconstruct: the search")
    # The engine's inputs: each deck file's main deck in the initial order, the sideboard under the
    # vocab's names, and the random script's lines in the outcomes' order.
    eng = setup["engine"]
    deck_b = eng["decks"]["B"].split("\n")
    check(deck_b[:7] == ["1 " + n for n in setup["opening_hands"]["B"]] and deck_b[60:62] == ["", "SIDEBOARD:"]
          and "1 Outland Liberator" in deck_b, "reconstruct: the user's deck file %s" % deck_b[:3])
    script = [ln.split(" ")[:2] for ln in eng["random_script"] if not ln.startswith("#")]
    check(script == [["strict"], ["shuffle", "B"], ["shuffle", "A"], ["order", "B"]]
          and eng["random_script"][-1] == "order B unrecorded"
          and eng["random_script"][3].startswith('shuffle A top "Force of Will" "Wastes"'),
          "reconstruct: the random script %s" % eng["random_script"])

    # A corrupted setup is caught: two of the mulligan shuffle's tops swapped.
    bad = json.loads(json.dumps(setup))
    t = bad["shuffles"][0]["tops"]
    t[7], t[13] = t[13], t[7]
    mism, _, _ = reconstruct.simulate(bad, header, records)
    check(len(mism) > 0, "reconstruct: the simulator misses swapped shuffle tops")
    bad = json.loads(json.dumps(setup))
    bad["initial_order"]["A"][0], bad["initial_order"]["A"][10] = bad["initial_order"]["A"][10], \
        bad["initial_order"]["A"][0]
    mism, _, _ = reconstruct.simulate(bad, header, records)
    check(len(mism) > 0, "reconstruct: the simulator misses a wrong opening hand for the opponent")

    # Substitutions: two of the user's deck cards outside the vocab, never seen.
    narrow = cardmod.Vocab()
    narrow.cards -= {cardmod.fold("Questing Beast"), cardmod.fold("Light of Day")}
    s2, _, _ = reconstruct.reconstruct(FIXTURE, narrow)
    subs = sorted((x["name"], x["part"], x["stand_in"]) for x in s2["decks"]["B"]["substitutions"])
    check(subs == [("Light of Day", "sideboard", reconstruct.STAND_IN), ("Questing Beast", "main", reconstruct.STAND_IN)],
          "reconstruct: substitutions %s" % subs)
    check(s2["convertible"] and s2["checks"]["simulator"]["mismatches"] == [], "reconstruct: substituted setup")
    check(sum(e["count"] for e in s2["decks"]["B"]["main"]) == 60, "reconstruct: substituted main deck of 60")

    # The committed setup file is the one the tool writes now.
    if not os.path.exists(SETUP):
        failures.append("reconstruct: %s missing" % SETUP)
        return
    with open(SETUP, encoding="utf-8") as f:
        committed = json.load(f)
    fresh = json.loads(json.dumps(setup, ensure_ascii=False))
    diff = sorted(k for k in set(committed) | set(fresh) if committed.get(k) != fresh.get(k))
    check(not diff, "reconstruct: %s differs from a fresh reconstruction in %s (rewrite it with "
                    "reconstruct.py %s --out %s)" % (os.path.basename(SETUP), diff, "tests/mtgo/first_target_game.jsonl",
                                                     "tests/mtgo/first_target_game.setup.json"))


def main():
    check_fixture()
    check_parser()
    check_anonymizer()
    check_reconstruction()
    for f in failures:
        print("FAIL: " + f)
    print("mtgo_import check: %s" % ("%d failures" % len(failures) if failures else "ok"))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
