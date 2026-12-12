#!/usr/bin/env python3
"""Checks of the MTGO log reader that need no raw log: the committed game file
`tests/mtgo/first_target_game.jsonl` (its structure, counts and consistency), the text-line
parser on synthetic lines, the reconstruction of the committed game (its setup against the
simulator and the committed `tests/mtgo/first_target_game.setup.json`), the lockstep driver's
intent builder and menu matcher on synthetic inputs, and, when the engine `bin/debug/robomage`
is built, the game converted again: the committed `tests/mtgo/first_target_game.rmlog` byte for
byte, its replay and the recorded result.
The opponent's match evidence, its list (score, tie-break, threshold, the game's sixty), the
provenance timeline and sidecar, and the hand placement solver are checked on synthetic inputs;
with the engine, the committed provenance sidecar, the decision index against a trajectory
episode, and the user's frames under another fill of the fixture (README.md, "The checks").
Run: python3 tools/mtgo_import/check.py
"""

import collections
import json
import os
import struct
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import anonymize  # noqa: E402
import cards as cardmod  # noqa: E402
import drive  # noqa: E402
import evidence  # noqa: E402
import intents as intentmod  # noqa: E402
import gamefile  # noqa: E402
import logfile as lf  # noqa: E402
import opponent_list as opplist  # noqa: E402
import placement  # noqa: E402
import provenance  # noqa: E402
import reconstruct  # noqa: E402
import textline  # noqa: E402

FIXTURE = os.path.join(HERE, "..", "..", "tests", "mtgo", "first_target_game.jsonl")
SETUP = os.path.join(HERE, "..", "..", "tests", "mtgo", "first_target_game.setup.json")
RMLOG = os.path.join(HERE, "..", "..", "tests", "mtgo", "first_target_game.rmlog")
PROVENANCE = os.path.join(HERE, "..", "..", "tests", "mtgo", "first_target_game.provenance.json")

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

    r = p("@PAlice casts @[Prismatic Ending@:64,13:@] (with 2 colors) targeting @[Phelia@:24,12:@].(X is 1.)")
    check(r["ability_text"] == "with 2 colors; X is 1." and r["targets"][0]["card"]["name"] == "Phelia",
          "parser: a cast's two parenthesised parts %r" % r)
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
    if not os.path.exists(SETUP):
        failures.append("reconstruct: %s missing" % SETUP)
        return
    with open(SETUP, encoding="utf-8") as f:
        committed = json.load(f)
    # The fixture is one game of its match: the committed setup carries the match's evidence
    # (recorded with --match over the three games), which the fresh reconstruction takes again.
    setup, header, records = reconstruct.reconstruct(FIXTURE, vocab, match_evidence=committed["match_evidence"])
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
    check(tops[:1] == ["Force of Will"] and len(tops) == 7 and None not in tops,
          "reconstruct: the fetch shuffle's tops %s" % tops)
    check([t.get("placement") for t in sh[1]["tops"][1:]] == ["list"] * 6,
          "reconstruct: the fetch shuffle's unseen tops are list cards")
    opp = setup["decks"]["A"]
    check(opp["known"] == 9 and opp["unseen"] == 51, "reconstruct: opponent known %d unseen %d" % (
        opp["known"], opp["unseen"]))
    # The opponent's list: stoneblade over the match's evidence, its 80 cut to the game's 60.
    sel = setup["opponent_list"]
    check(sel["status"] == "chosen" and sel["stem"] == "league/stoneblade" and sel["score"] == 1.0
          and sel["runners_up"][0]["stem"] == "league/uwx_control" and sel["runners_up"][0]["score"] < 1.0
          and not sel.get("tie"), "reconstruct: the opponent's list %s" % {k: sel.get(k) for k in ("status", "stem", "score")})
    check(sum(e["count"] for e in opp["main"]) == 60 and opp["list"] == "league/stoneblade"
          and sum(t["count"] for t in sel["composition"]["trimmed"]) == 20 and sel["composition"]["changes"] == []
          and sum(e["count"] for e in opp["sideboard"]) == 15, "reconstruct: the opponent's sixty and sideboard")
    names = [x["name"] for x in setup["initial_order"]["A"]]
    check(len(names) == 60 and None not in names and "Wastes" not in names
          and collections.Counter(names) == collections.Counter({e["name"]: e["count"] for e in opp["main"]}),
          "reconstruct: the opponent's opening library is its sixty")
    # The game's own evidence alone ties stoneblade with uwx_control (the stem breaks it).
    own = evidence.pool([(header, reconstruct._reconstruct(FIXTURE, vocab)[3], "g")], vocab)
    alone = opplist.select(own, vocab)
    check(alone["stem"] == "league/stoneblade" and [t["stem"] for t in alone.get("tie", [])][:2]
          == ["league/stoneblade", "league/uwx_control"], "reconstruct: the game's own evidence %s" % alone.get("tie"))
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
          and eng["random_script"][3].startswith('shuffle A top "Force of Will" ')
          and "Wastes" not in eng["random_script"][3] and "Wastes" not in eng["decks"]["A"],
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
    s2, _, _ = reconstruct.reconstruct(FIXTURE, narrow, match_evidence=committed["match_evidence"])
    subs = sorted((x["name"], x["part"], x["stand_in"]) for x in s2["decks"]["B"]["substitutions"])
    check(subs == [("Light of Day", "sideboard", reconstruct.STAND_IN), ("Questing Beast", "main", reconstruct.STAND_IN)],
          "reconstruct: substitutions %s" % subs)
    check(s2["convertible"] and s2["checks"]["simulator"]["mismatches"] == [], "reconstruct: substituted setup")
    check(sum(e["count"] for e in s2["decks"]["B"]["main"]) == 60, "reconstruct: substituted main deck of 60")

    # The opponent's placement: every hand slot classified, the bounced Phelia taken to be the
    # card cast again, and the game's evidence alone.
    pl = setup["placement"]
    check(setup["version"] == 3 and pl["seat"] == "A" and pl["feasible"], "reconstruct: placement header")
    check(pl["counts"] == {"hand": {"certain": 0, "assigned": 7, "list": 6},
                           "library": {"certain": 2, "assigned": 0, "list": 0}},
          "reconstruct: placement counts %s" % pl["counts"])
    check(pl["rules"]["left_hand"] == 8 and pl["rules"]["drawn_again_or_returned"] == 1,
          "reconstruct: placement rules %s" % pl["rules"])
    hand = pl["hand_slots"]
    check(sum(1 for d in hand.values() if d["name"] == "Phelia, Exuberant Shepherd" and d["placement"] != "list") == 1,
          "reconstruct: one Phelia slot (the bounced card cast again)")
    check(all(d["name"] is not None for d in hand.values()), "reconstruct: every hand slot named")
    lst = {x["slot"] for x in setup["initial_order"]["A"] if x.get("placement") == "list" and x["slot"]}
    check(lst == {k for k, d in hand.items() if d["placement"] == "list" and k.startswith("A:0.")},
          "reconstruct: the opening order's list slots are the placement's")
    check(all(e.get("card") is not None for e in setup["timeline"] if "slot" in e and e["slot"]),
          "reconstruct: every timeline card named")
    ev = setup["match_evidence"]
    names = {c["name"]: c for c in ev["cards"]}
    check(ev["match_id"] == header["match_id"] and [g["game_number"] for g in ev["games"]] == [1, 2, 3]
          and names.get("Wasteland", {}).get("copies") == 4 and names["Wasteland"]["per_game"]["1"] == 2,
          "reconstruct: the match's evidence %s" % ev.get("games"))
    # Another seed fills the same slots otherwise; the seen cards stay.
    s3, _, _ = reconstruct.reconstruct(FIXTURE, vocab, match_evidence=committed["match_evidence"], fill_seed=7)
    a = [(x["slot"], x["name"]) for x in setup["initial_order"]["A"]]
    b = [(x["slot"], x["name"]) for x in s3["initial_order"]["A"]]
    seen_a = [x for x, y in zip(a, setup["initial_order"]["A"]) if y["slot"] and y.get("placement") != "list"]
    seen_b = [x for x, y in zip(b, s3["initial_order"]["A"]) if y["slot"] and y.get("placement") != "list"]
    check(a != b and seen_a == seen_b and s3["checks"]["simulator"]["mismatches"] == [],
          "reconstruct: another fill seed")

    # The committed setup file is the one the tool writes now.
    fresh = json.loads(json.dumps(setup, ensure_ascii=False))
    diff = sorted(k for k in set(committed) | set(fresh) if committed.get(k) != fresh.get(k))
    check(not diff, "reconstruct: %s differs from a fresh reconstruction in %s (rewrite it with "
                    "reconstruct.py %s --match-evidence %s --out %s)" % (
                        os.path.basename(SETUP), diff, "tests/mtgo/first_target_game.jsonl",
                        "tests/mtgo/first_target_game.setup.json", "tests/mtgo/first_target_game.setup.json"))


def check_evidence():
    """The opponent's evidence pooled over a match: most copies at once in any game, the games,
    game 1 or later only; and the grouping of a directory's game files by match."""
    def h(n, gid=None):
        return {"game_id": gid or 100 + n, "game_number": n, "match_id": 7}
    games = [(h(1), {"Bolt": 2, "Island": 1}, "g1"), (h(3), {"Bolt": 1, "Pyroblast": 2}, "g3"),
             (h(2), {"Bolt": 3, "Pyroblast": 1}, "g2")]
    ev = evidence.pool(games)
    by = {c["name"]: c for c in ev["cards"]}
    check([g["game_number"] for g in ev["games"]] == [1, 2, 3] and ev["game_1_loaded"], "evidence: games")
    check(by["Bolt"]["copies"] == 3 and by["Bolt"]["games"] == [1, 2, 3] and by["Bolt"]["in_game_1"]
          and by["Bolt"]["per_game"] == {"1": 2, "2": 3, "3": 1}, "evidence: Bolt %s" % by["Bolt"])
    check(by["Pyroblast"]["copies"] == 2 and by["Pyroblast"]["games"] == [2, 3] and not by["Pyroblast"]["in_game_1"],
          "evidence: a card first seen in game 2 %s" % by["Pyroblast"])
    check(ev["copies"] == 6 and ev["main_deck_copies"] == 4, "evidence: totals %d %d" % (ev["copies"], ev["main_deck_copies"]))
    ev = evidence.pool(games[1:])
    check(not ev["game_1_loaded"] and not any(c["in_game_1"] for c in ev["cards"]), "evidence: game 1 not loaded")
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        for gid, mid, n in ((11, 7, 2), (10, 7, 1), (20, 8, 1), (12, 7, 3)):
            with open(os.path.join(tmp, "g%d.jsonl" % gid), "w") as f:
                f.write(json.dumps({"kind": "header", "game_id": gid, "match_id": mid, "game_number": n}) + "\n")
        got = evidence.match_games([os.path.join(tmp, "g11.jsonl")])
        check(list(got) == [7] and [os.path.basename(p) for p in got[7]] == ["g10.jsonl", "g11.jsonl", "g12.jsonl"],
              "evidence: a match's games from the directory %s" % got)


def check_needs_deck():
    """Below the threshold with no --opp-deck: no fill, no engine inputs, both tools exit 1 and the
    driver writes no decision log or sidecar; --opp-deck names a list whatever its score."""
    vocab = cardmod.Vocab()
    setup, _, _ = reconstruct.reconstruct(FIXTURE, vocab, threshold=1.01)
    sel = setup["opponent_list"]
    why = reconstruct.not_ready_reason(setup) or ""
    check(sel["status"] == "needs_deck" and setup["engine"] is None and "composition" not in sel
          and why.startswith("needs an opponent deck: pass --opp-deck <stem>")
          and sum(1 for x in setup["initial_order"]["A"] if x["name"] is None) == setup["decks"]["A"]["unseen"]
          and "Wastes" not in [x["name"] for x in setup["initial_order"]["A"]],
          "needs deck: %s %s" % (sel.get("status"), why))
    named, _, _ = reconstruct.reconstruct(FIXTURE, vocab, threshold=1.01, opp_deck="league/uwx_control")
    check(named["opponent_list"]["status"] == "named" and named["opponent_list"]["stem"] == "league/uwx_control"
          and named["engine"] and not reconstruct.not_ready_reason(named), "needs deck: --opp-deck")
    import contextlib
    import io
    with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stderr(io.StringIO()) as err, \
            contextlib.redirect_stdout(io.StringIO()):
        out = os.path.join(tmp, "g.rmlog")
        rc = reconstruct.main([FIXTURE, "--opp-threshold", "1.01", "--out", os.path.join(tmp, "s.json")])
        check(rc == 1 and "needs an opponent deck: pass --opp-deck <stem>" in err.getvalue(),
              "needs deck: reconstruct.py exits %s" % rc)
        if os.path.exists(drive.DEFAULT_BINARY):
            rc = drive.main([FIXTURE, "--opp-threshold", "1.01", "--out", out])
            check(rc == 1 and not os.path.exists(out) and not os.path.exists(drive.sidecar_path(out)),
                  "needs deck: drive.py exits %s, writes %s" % (rc, os.listdir(tmp)))

def _ev(per_game):
    """Match evidence from {game number: {name: copies}}."""
    return evidence.pool([({"game_id": 500 + n, "game_number": n, "match_id": 9}, cards, "g%d" % n)
                          for n, cards in sorted(per_game.items())])


def _land(name):
    return name in ("Island", "Mountain", "Volcanic Island", "Wasteland")


def check_opponent_list():
    """The list's score and tie-break, the threshold and --opp-deck, and the game's sixty."""
    vocab = cardmod.Vocab()
    L = opplist.DeckList
    a = L("t/a", {"Lightning Bolt": 4, "Counterspell": 4, "Island": 8, "Mountain": 8}, {"Pyroblast": 2})
    b = L("t/b", {"Lightning Bolt": 4, "Island": 8, "Mountain": 8, "Brainstorm": 4}, {"Counterspell": 4})
    c = L("t/c", {"Lightning Bolt": 2, "Island": 10, "Mountain": 12}, {})
    lists = [a, b, c]
    ev = _ev({1: {"Lightning Bolt": 3, "Counterspell": 2, "Island": 1}})
    sc = {x.stem: opplist.score(x, ev, vocab) for x in lists}
    # 6 copies seen: a holds all 6, b all 6 (Counterspell from its sideboard), c 3 of them.
    check(sc["t/a"]["score"] == 1.0 and sc["t/b"]["score"] == 1.0 and sc["t/c"]["score"] == 0.5,
          "opponent list: scores %s" % {k: v["score"] for k, v in sc.items()})
    check(sc["t/a"]["main_game_1"] == 6 and sc["t/b"]["main_game_1"] == 4 and sc["t/b"]["contradicted"] == 2,
          "opponent list: tie-break measures %s" % sc["t/b"])
    sel = opplist.select(ev, vocab, lists=lists)
    check(sel["status"] == "chosen" and sel["stem"] == "t/a" and [t["stem"] for t in sel["tie"]] == ["t/a", "t/b"],
          "opponent list: game-1 copies in the main deck break the tie %s" % sel.get("tie"))
    # Equal on every measure: the stem decides.
    a2 = L("t/0a", dict(a.main), dict(a.side))
    check(opplist.select(ev, vocab, lists=[a, a2])["stem"] == "t/0a", "opponent list: the stem breaks the last tie")
    # Later games' cards beyond the main deck count against a list.
    ev2 = _ev({1: {"Lightning Bolt": 1}, 2: {"Pyroblast": 1, "Lightning Bolt": 1}})
    d = L("t/d", {"Lightning Bolt": 4, "Pyroblast": 1, "Island": 19}, {})
    e = L("t/e", {"Lightning Bolt": 4, "Island": 20}, {"Pyroblast": 1})
    s2 = opplist.select(ev2, vocab, lists=[e, d])
    check(s2["stem"] == "t/d" and s2["tie"][1]["contradicted"] == 1, "opponent list: fewer copies beyond the main %s" % s2)
    # The threshold: below it no list; --opp-deck names one whatever its score.
    low = opplist.select(ev, vocab, threshold=1.01, lists=lists)
    check(low["status"] == "needs_deck" and low["stem"] is None and [x["stem"] for x in low["candidates"]][:2]
          == ["t/a", "t/b"], "opponent list: below the threshold %s" % low)
    named = opplist.select(ev, vocab, threshold=1.01, opp_deck="t/c", lists=lists)
    check(named["status"] == "named" and named["stem"] == "t/c" and named["score"] == 0.5
          and named["lacking"] == [{"name": "Counterspell", "seen": 2, "in_list": 0},
                                   {"name": "Lightning Bolt", "seen": 3, "in_list": 2}],
          "opponent list: --opp-deck %s" % named)
    check(opplist.find_list("c", lists) is c and opplist.find_list("t/zz", lists) is None, "opponent list: find_list")
    try:
        opplist.select(ev, vocab, opp_deck="nope", lists=lists)
        failures.append("opponent list: an unknown --opp-deck accepted")
    except ValueError:
        pass

    # The game's sixty. Game 1: a seen card not in the list comes in for an unseen nonland,
    # the one with the most unseen copies; a seen land for an unseen land.
    lst = L("t/m", {"Lightning Bolt": 4, "Counterspell": 4, "Brainstorm": 2, "Island": 6, "Mountain": 4},
            {"Pyroblast": 2, "Volcanic Island": 1})
    ev3 = _ev({1: {"Daze": 1, "Wasteland": 1, "Lightning Bolt": 4}})
    comp = opplist.compose(lst, ev3, 1, 20, vocab, is_land=_land)
    ch = [(x["in"], x["out"]) for x in comp["changes"]]
    check(sorted(ch) == [("Daze", "Counterspell"), ("Wasteland", "Island")] and sum(comp["cards"].values()) == 20
          and all("deviation" in x["why"] for x in comp["changes"]) and comp["outside_list"] == ["Daze", "Wasteland"],
          "compose: game-1 deviations %s" % comp["changes"])
    check(sum(comp["sideboard"].values()) == 3, "compose: a deviation leaves the sideboard as it is")
    # Game 2: a sideboard card of the list is sided in, land for land; game 1's cards stay in.
    ev4 = _ev({1: {"Lightning Bolt": 4}, 2: {"Pyroblast": 2, "Volcanic Island": 1}})
    comp = opplist.compose(lst, ev4, 2, 20, vocab, is_land=_land)
    ch = sorted((x["in"], x["out"], x["why"]) for x in comp["changes"])
    check(ch == [("Pyroblast", "Counterspell", "sided in (the list's sideboard)")] * 2
          + [("Volcanic Island", "Island", "sided in (the list's sideboard)")]
          and comp["cards"][opplist.card_key("Lightning Bolt", vocab)] == 4
          and sum(comp["sideboard"].values()) == 3
          and comp["sideboard"][opplist.card_key("Counterspell", vocab)] == 2,
          "compose: sided in %s" % ch)
    # The guide's outs go first.
    comp = opplist.compose(lst, ev4, 2, 20, vocab, guide_outs={"Brainstorm": 2}, is_land=_land)
    check(sorted(x["out"] for x in comp["changes"]) == ["Brainstorm", "Brainstorm", "Island"],
          "compose: the guide's outs %s" % comp["changes"])
    # A card seen in game 1 that is a sideboard card of the list is in the main deck in game 2.
    ev5 = _ev({1: {"Pyroblast": 1}, 2: {"Lightning Bolt": 1}})
    comp = opplist.compose(lst, ev5, 2, 20, vocab, is_land=_land)
    check([x["why"] for x in comp["changes"]] == ["seen in game 1, a sideboard card of the list: in the main deck"],
          "compose: game 1's sideboard card %s" % comp["changes"])
    # A larger list is cut to the game's size in its land proportion, seen copies kept.
    comp = opplist.compose(lst, _ev({1: {"Island": 6}}), 1, 15, vocab, is_land=_land)
    land = sum(c for k, c in comp["cards"].items() if _land(comp["names"][k]))
    check(sum(comp["cards"].values()) == 15 and land == 8 and comp["cards"][opplist.card_key("Island", vocab)] == 6
          and sum(t["count"] for t in comp["trimmed"]) == 5, "compose: cut to 15 %s" % comp["trimmed"])
    try:
        opplist.compose(lst, ev3, 1, 40, vocab, is_land=_land)
        failures.append("compose: a list smaller than the game accepted")
    except opplist.ComposeError:
        pass


class _Mom:
    def __init__(self, n):
        self.snapshots = [(i * 10, None) for i in range(n)]


def check_provenance():
    """The opponent's hand per decision from the setup's timeline, the sidecar's totals."""
    setup = {
        "game": {"game_id": 1, "match_id": 2, "game_number": 1}, "user_seat": "B",
        "opponent_list": {"stem": "t/a", "score": 1.0, "status": "chosen"},
        "placement": {"seat": "A", "counts": {"hand": {"certain": 1, "assigned": 1, "list": 1},
                                               "library": {"certain": 0, "assigned": 0, "list": 0}},
                      "hand_slots": {"A:0.0": {"name": "Island", "placement": "certain"},
                                     "A:0.1": {"name": "Lightning Bolt", "placement": "assigned"},
                                     "A:0.2": {"name": "Lightning Bolt", "placement": "list"}},
                      "library_slots": {}},
        "timeline": [
            {"seq": 0, "kind": "draw", "seat": "A", "snapshot": 1, "card": "Island", "slot": "A:0.0"},
            {"seq": 1, "kind": "draw", "seat": "A", "snapshot": 1, "card": "Lightning Bolt", "slot": "A:0.1"},
            {"seq": 2, "kind": "draw", "seat": "A", "snapshot": 1, "card": "Lightning Bolt", "slot": "A:0.2"},
            {"seq": 3, "kind": "draw", "seat": "B", "snapshot": 1, "card": "Mountain", "slot": "B:0.0"},
            {"seq": 4, "kind": "hand_out", "seat": "A", "snapshot": 3, "card": "Island", "slot": "A:0.0"},
            {"seq": 5, "kind": "hand_out", "seat": "A", "snapshot": 4, "card": "Lightning Bolt", "slot": "A:0.1"},
        ]}
    ht = provenance.HandTimeline(setup, _Mom(5))
    c, amb = ht.at(["Island", "Lightning Bolt", "Lightning Bolt"], 100)
    check(c == {"certain": 1, "assigned": 1, "list": 1} and not amb, "provenance: the dealt hand %s" % c)
    c, amb = ht.at(["Lightning Bolt", "Lightning Bolt"], 100)
    check(c == {"certain": 0, "assigned": 1, "list": 1} and not amb, "provenance: a land played %s" % c)
    c, amb = ht.at(["Lightning Bolt"], 100)
    check(c == {"certain": 0, "assigned": 0, "list": 1}, "provenance: the assigned Bolt cast %s" % c)
    c, why = ht.at(["Counterspell"], 100)
    check(c is None and "no state" in why, "provenance: a hand the timeline never has")
    # Within one window the events' order is not the game's: the cast before the draw fits.
    s2 = json.loads(json.dumps(setup))
    s2["timeline"][5]["snapshot"] = 3
    ht = provenance.HandTimeline(s2, _Mom(5))
    ht.at(["Island", "Lightning Bolt", "Lightning Bolt"], 100)
    c, _ = ht.at(["Island", "Lightning Bolt"], 100)
    check(c == {"certain": 1, "assigned": 0, "list": 1}, "provenance: one event of a window %s" % c)
    entries = {1: {"seat": "A", "hand": {"certain": 1, "assigned": 1, "list": 1}}, 2: {"seat": "B"},
               3: {"seat": "A", "hand": {"certain": 1, "assigned": 0, "list": 0}, "ambiguous": True}}
    sc = provenance.sidecar(setup, entries, "g.rmlog")
    t = sc["totals"]
    check(sc["format"] == "robomage-mtgo-provenance" and sc["version"] == 1 and list(sc["decisions"]) == ["1", "2", "3"]
          and t["decisions"] == 3 and t["user_decisions"] == 1 and t["opponent_decisions"] == 2
          and t["opponent_exact"] == 1 and t["opponent_ambiguous"] == 1
          and t["hand_cards"] == {"certain": 2, "assigned": 1, "list": 1}
          and t["slots"]["hand"] == {"certain": 1, "assigned": 1, "list": 1}, "provenance: the sidecar %s" % t)


def check_placement():
    """The hand placement on synthetic hands: each constraint, the classification and the
    tie-break."""
    def solve(build):
        p = placement.Problem()
        build(p)
        return placement.solve(p)

    def slot(sol, key):
        d = sol.slots[key]
        return d["name"], d["placement"], d["alternatives"]

    # A forced slot: a hand of one card, then a draw into an empty hand.
    def b(p):
        p.draw("o0", opening=True)
        p.leave("x1", "Bolt")
        p.draw("d1", turn=2, draw_step=True)
        p.leave("x2", "Island")
    sol = solve(b)
    check(sol.feasible and slot(sol, "o0") == ("Bolt", "certain", []) and slot(sol, "d1") == ("Island", "certain", []),
          "placement: forced slots %s" % sol.slots)

    # A card leaves only after it was drawn: the draw can hold the later cards, not the earlier.
    def b(p):
        p.draw("o0", opening=True)
        p.draw("o1", opening=True)
        p.leave("x1", "A")
        p.draw("d1", turn=2, draw_step=True)
        p.leave("x2", "B")
        p.leave("x3", "C")
    sol = solve(b)
    check(slot(sol, "o0") == ("A", "assigned", ["B", "C"]) and slot(sol, "d1") == ("C", "assigned", ["B"]),
          "placement: drawn before it left %s" % sol.slots)

    # A two-way ambiguity: one card seen of a hand of two.
    def b(p):
        p.draw("o0", opening=True)
        p.draw("o1", opening=True)
        p.leave("x1", "A")
    sol = solve(b)
    check(slot(sol, "o0") == ("A", "assigned", [None]) and slot(sol, "o1") == (None, "unseen", ["A"]),
          "placement: two-way ambiguity %s" % sol.slots)

    # A revealed hand: its cards hold the slots then in hand; a card it did not show was drawn after.
    def b(p):
        p.draw("o0", opening=True)
        p.draw("o1", opening=True)
        p.reveal(["A", "B"])
        p.draw("d1", turn=2, draw_step=True)
        p.leave("x1", "C")
    sol = solve(b)
    check(slot(sol, "d1") == ("C", "certain", []) and slot(sol, "o0") == ("A", "assigned", ["B"])
          and slot(sol, "o1") == ("B", "assigned", ["A"]), "placement: a revealed hand %s" % sol.slots)
    # … and a card it did not show, with no draw since, is a conflict.
    def b(p):
        p.draw("o0", opening=True, what="o0")
        p.draw("o1", opening=True, what="o1")
        p.reveal(["A", "B"], what="the reveal")
        p.leave("x1", "C", what="C cast")
    sol = solve(b)
    check(not sol.feasible and sol.conflicts and "C cast" in sol.conflicts[0], "placement: infeasible %s" % sol.conflicts)
    # A partial reveal (fewer cards than the hand) only says those cards are in it.
    def b(p):
        for k in ("o0", "o1", "o2"):
            p.draw(k, opening=True)
        p.reveal(["A"])
        p.leave("x1", "B")
        p.leave("x2", "C")
    sol = solve(b)
    check(sol.feasible and sorted(sol.names.values()) == ["A", "B", "C"], "placement: a partial reveal %s" % sol.names)

    # A mulligan: the earlier hand went back; the later cards are the new hand's.
    def b(p):
        p.draw("o0", opening=True)
        p.draw("o1", opening=True)
        p.mulligan()
        p.draw("m0", opening=True)
        p.leave("x1", "A")
    sol = solve(b)
    check(slot(sol, "o0") == (None, "unseen", []) and slot(sol, "m0") == ("A", "certain", []),
          "placement: a mulligan %s" % sol.slots)

    # A card put back and drawn again is the card put back; one put back and named in the
    # library (milled) is too.
    def b(p):
        p.draw("o0", opening=True)
        p.put_away("p1")
        p.draw("p1", slot=False)
        p.leave("x1", "A")
    sol = solve(b)
    check(slot(sol, "o0") == ("A", "certain", []), "placement: put back, drawn again %s" % sol.slots)
    def b(p):
        p.draw("o0", opening=True)
        p.put_away("p1")
        p.draw("d1", turn=2, draw_step=True)
        p.name_away("p1", "B")
        p.leave("x1", "A")
    sol = solve(b)
    check(slot(sol, "o0") == ("B", "certain", []) and slot(sol, "d1") == ("A", "certain", []),
          "placement: put back, named in the library %s" % sol.slots)
    # The put-back choice is constrained by what is seen later: of two cards, the one put back
    # (and milled as B) cannot be the one that is later cast as A.
    def b(p):
        p.draw("o0", opening=True)
        p.draw("o1", opening=True)
        p.leave("x1", "A")
        p.put_away("p1")
        p.name_away("p1", "B")
    sol = solve(b)
    check(sorted(sol.names.values()) == ["A", "B"] and slot(sol, "o0")[2] == ["B"], "placement: put back then named %s" % sol.slots)

    # A bounce: the card back in the hand is known; cast again, it is taken to be that card.
    def b(p):
        p.draw("o0", opening=True)
        p.draw("o1", opening=True)
        p.leave("x1", "A")
        p.draw("x1", name="A", slot=False)
        p.leave("x2", "A")
    sol = solve(b)
    check(sol.root("x2") == sol.root("x1") == "o0" and slot(sol, "o1") == (None, "unseen", ["A"]),
          "placement: a bounced card cast again %s %s" % (sol.link, sol.slots))

    # The land tie-break: a land played in turn 3 after a turn 2 without one is turn 3's draw.
    def b(p):
        p.draw("o0", opening=True)
        p.draw("o1", opening=True)
        p.leave("x1", "Island", what="turn 1 land")
        p.draw("d2", turn=2, draw_step=True)
        p.draw("d3", turn=3, draw_step=True)
        p.leave("x2", "Mountain", prefer_turn=3, what="turn 3 land")
    sol = solve(b)
    check(sol.names.get("d3") == "Mountain" and sol.names.get("o0") == "Island" and len(sol.tie_breaks) == 1
          and slot(sol, "d3") == ("Mountain", "assigned", [None]), "placement: the land tie-break %s" % sol.names)
    # Without the rule the earliest card is taken.
    def b(p):
        p.draw("o0", opening=True)
        p.draw("o1", opening=True)
        p.leave("x1", "Island")
        p.draw("d2", turn=2, draw_step=True)
        p.draw("d3", turn=3, draw_step=True)
        p.leave("x2", "Mountain")
    sol = solve(b)
    check(sol.names.get("o1") == "Mountain" and not sol.tie_breaks, "placement: earliest first %s" % sol.names)
    # A choice the rest of the record rules out is not taken: o0 would be first, but only it
    # can be the card revealed later as B (o1 left as A before it... ) — the known-name rule
    # yields to necessity.
    def b(p):
        p.draw("o0", opening=True)
        p.draw("o1", opening=True)
        p.leave("x1", "A")
        p.draw("x1", name="A", slot=False)
        p.reveal(["A", "B"])
        p.leave("x2", "A")
        p.leave("x3", "B")
    sol = solve(b)
    check(sol.feasible and sorted(sol.names.values()) == ["A", "B"] and not sol.conflicts,
          "placement: a reveal after a bounce %s %s" % (sol.names, sol.conflicts))


def _text(line, text, players):
    return {"kind": "text", "line": line, "text": text, "parsed": textline.parse_line(text, players)}


def _snap(line, cards, life=(20, 20)):
    return {"kind": "snapshot", "line": line, "cards": cards,
            "players": [{"seat": 0, "life": life[0], "hand": 7, "library": 53},
                        {"seat": 1, "life": life[1], "hand": 7, "library": 53}]}


def check_intents():
    """The intent builder on a synthetic game: lines, snapshots and a setup timeline."""
    players = {0: "Alice", 1: "Bob"}
    header = {"cards": {"1": {"name": "Wasteland"}, "2": {"name": "Tundra"}, "3": {"name": "Murktide Regent"},
                        "4": {"name": "Brainstorm"}, "5": {"name": "Ponder"}, "6": {"name": "Grizzly Bears"},
                        "7": {"name": "Llanowar Elves"}}}
    records = [
        _text(10, "@PAlice's turn 1.", players),
        _text(11, "@PTurn 1: Alice", players),
        _snap(12, [[100, 1, "Battlefield", "Battlefield", 0, 0], [101, 2, "Battlefield", "Battlefield", 1, 1],
                   [102, 4, "Graveyard", "Graveyard", 0, 0], [103, 5, "Graveyard", "Graveyard", 0, 0]]),
        _text(13, "@PAlice activates an ability of @[Wasteland@:9,100:@] (Destroy target nonbasic land.) "
                  "targeting @[Tundra@:9,101:@].", players),
        _snap(14, [[101, 2, "Battlefield", "Battlefield", 1, 1], [104, 1, "Graveyard", "Graveyard", 0, 0],
                   [102, 4, "Graveyard", "Graveyard", 0, 0], [103, 5, "Graveyard", "Graveyard", 0, 0]]),
        _text(15, "@PAlice casts @[Murktide Regent@:9,110:@].", players),
        _snap(16, [[101, 2, "Battlefield", "Battlefield", 1, 1], [104, 1, "Graveyard", "Graveyard", 0, 0],
                   [112, 4, "Exile", "Exile", 0, 0], [113, 5, "Exile", "Exile", 0, 0],
                   [110, 3, "Stack", "Stack", 0, 0]]),
        _snap(16.5, [[120, 6, "Battlefield", "Battlefield", 0, 0], [121, 7, "Battlefield", "Battlefield", 0, 0],
                     [130, 6, "Battlefield", "Battlefield", 1, 1], [131, 7, "Battlefield", "Battlefield", 1, 1]]),
        _text(17, "@PBob is being attacked by @[Grizzly Bears@:9,120:@] and @[Llanowar Elves@:9,121:@]", players),
        _text(18, "@P@[Grizzly Bears@:9,130:@] blocks @[Grizzly Bears@:9,120:@].", players),
        _text(19, "@P@[Grizzly Bears@:9,130:@] stops blocking.", players),
        _text(20, "@P@[Llanowar Elves@:9,131:@] blocks @[Llanowar Elves@:9,121:@].", players),
        _text(21, "@PBob has conceded from the game.", players),
    ]
    setup = {"seats": {"A": {"mtgo_seat": 0}, "B": {"mtgo_seat": 1}}, "timeline": []}
    got, _mom = intentmod.build_intents(header, records, setup)
    kinds = [(x.seat, x.kind) for x in got]
    check(kinds == [("A", "activate"), ("A", "target"), ("A", "cast"), ("A", "delve"), ("A", "attack"),
                    ("B", "block"), ("B", "concede")], "intents: kinds %s" % kinds)
    by = {x.kind: x for x in got}
    check(by["target"].target == {"card": "Tundra"} and by["target"].optional and by["target"].parent is by["activate"],
          "intents: the activation's target")
    check(sorted(by["delve"].cards) == ["Brainstorm", "Ponder"], "intents: delve from the snapshots %s" % by["delve"].cards)
    check(by["cast"].stack == [] and by["cast"].origin is None, "intents: the cast's moment and origin")
    check(by["attack"].cards == ["Grizzly Bears", "Llanowar Elves"]
          and by["attack"].pairs == [["Grizzly Bears", {"player": "B"}], ["Llanowar Elves", {"player": "B"}]],
          "intents: the attack %s" % by["attack"].pairs)
    check(by["block"].pairs == [["Llanowar Elves", "Llanowar Elves"]] and by["block"].ids == [121],
          "intents: a block taken back is no part of the declaration %s" % by["block"].pairs)


class _FakeView:
    """A decision as the matcher reads it, built by hand."""

    def __init__(self, rows, objects=None, handles=None, stack=()):
        self.menu = rows
        self.cats = {r.cat for r in rows}
        self.objects = objects or {}
        self.handles = handles or [0] * len(rows)
        self.stack = list(stack)
        self.pending_card = None
        self.record_pt = None

    def by_record_pt(self, rows, mtgo_id, line):
        return drive.View.by_record_pt(self, rows, mtgo_id, line)


def check_matcher():
    """The menu matcher on synthetic menus: by meaning, never by index."""
    I = intentmod.Intent
    R = drive.Row
    v = _FakeView([R(0, "PASS_PRIORITY", "Pass priority", type_="PASS"),
                   R(1, "CAST_SPELL", "Cast Force of Will", card="Force of Will"),
                   R(2, "CAST_SPELL", "Cast Force of Will (alternate cost)", card="Force of Will", variants=["ALT_COST"]),
                   R(3, "PLAY_LAND", "Play Wasteland", card="Wasteland")])
    rows = drive.match_rows(I("A", "cast", card="Force of Will", how="alt"), v)
    check([r.index for r in rows] == [2], "matcher: the pitch cast %s" % [r.index for r in rows])
    rows = drive.match_rows(I("A", "cast", card="Force of Will"), v)
    check([r.index for r in rows] == [1], "matcher: the cast for mana")
    rows = drive.match_rows(I("A", "play_land", card="Wasteland"), v)
    check([r.index for r in rows] == [3], "matcher: the land")
    check(drive.match_rows(I("A", "cast", card="Brainstorm"), v) == [], "matcher: a card not offered")
    # A spell cast from exile is the row whose card is in exile.
    v = _FakeView([R(0, "CAST_SPELL", "Cast Quantum Riddler", card="Quantum Riddler"),
                   R(1, "CAST_SPELL", "Cast Quantum Riddler (from exile)", card="Quantum Riddler")],
                  objects={7: {"zone": "HAND"}, 8: {"zone": "EXILE"}}, handles=[7, 8])
    x = I("B", "cast", card="Quantum Riddler")
    x.origin = "exile"
    check([r.index for r in drive.match_rows(x, v)] == [1], "matcher: the cast from exile")
    # Targets: a card, a player, a spell on the stack, no target.
    v = _FakeView([R(0, "SELECT_TARGET", "No target"), R(1, "SELECT_TARGET", "Tundra", card="Tundra"),
                   R(2, "SELECT_TARGET", "Player B (20 life)", player="B"),
                   R(3, "SELECT_TARGET", "Misty Rainforest's ability", card="Misty Rainforest")])
    for t, want in (({"card": "Tundra"}, [1]), ({"player": "B"}, [2]), ({"text": "Misty Rainforest"}, [3]),
                    ({"none": True}, [0])):
        got = [r.index for r in drive.match_rows(I("A", "target", target=t), v)]
        check(got == want, "matcher: target %s -> %s" % (t, got))
    # Delve: how many, then which; a yes / no by its negative row.
    v = _FakeView([R(0, "CHOOSE_X", "Exile 1 cards from graveyard (Delve)"),
                   R(1, "CHOOSE_X", "Exile 2 cards from graveyard (Delve)")])
    x = I("A", "delve", cards=["Brainstorm", "Ponder"])
    check([r.index for r in drive.match_rows(x, v)] == [1], "matcher: the delve count")
    v = _FakeView([R(0, "CHOOSE_CARD", "Exile Brainstorm (Delve)"), R(1, "CHOOSE_CARD", "Exile Ponder (Delve)")])
    drive.advance(x, v, v.menu[0])
    check([r.index for r in drive.match_rows(x, v)] == [1], "matcher: the delve card left")
    v = _FakeView([R(0, "OPTIONAL_YESNO", "Don't search"), R(1, "OPTIONAL_YESNO", "Search")])
    check([r.index for r in drive.match_rows(I("B", "optional", card="Erode", yes=False), v)] == [0]
          and [r.index for r in drive.match_rows(I("B", "optional", card="Erode", yes=True), v)] == [1],
          "matcher: a may by its negative row")
    # Of two same-named attackers a block is the one with the record's power / toughness.
    v = _FakeView([R(0, "BLOCK_TARGET", "Moonshadow [4/4]", card="Moonshadow"),
                   R(1, "BLOCK_TARGET", "Moonshadow [1/1]", card="Moonshadow")],
                  objects={5: {"power": 4, "toughness": 4}, 6: {"power": 1, "toughness": 1}}, handles=[5, 6])
    v.record_pt = lambda mid, line: {464: (4, 4), 530: (1, 1)}.get(mid)
    x = I("B", "block", pairs=[["Knight of the Reliquary", "Moonshadow"]], ids=[530])
    check([r.index for r in drive.match_rows(x, v)] == [1], "matcher: the block by the record's P/T")
    # The stack as recorded: a spell and an ability of the same card are told apart.
    check(drive.stack_fits([{"quantumriddler"}], ["quantumriddler"])
          and not drive.stack_fits([{"quantumriddler+ability"}], ["quantumriddler"])
          and drive.stack_fits([{"a+ability", "b+ability"}, {"b+ability"}], ["a+ability", "b+ability"]),
          "matcher: stack fits")


def check_conversion():
    """The committed game converted again by the lockstep driver: the committed decision log's
    bytes, its replay and the recorded result. Skipped without a built engine."""
    if not os.path.exists(drive.DEFAULT_BINARY):
        print("mtgo_import check: no %s, the conversion check is skipped (make NO_PROVISION=1)"
              % os.path.relpath(drive.DEFAULT_BINARY))
        return
    with open(SETUP, encoding="utf-8") as f:
        setup = json.load(f)
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "game.rmlog")
        # The default stem: the decks' names are in the log's header.
        d = drive.Driver(FIXTURE, setup, out=out, log=lambda *a, **k: None)
        report = d.finish(d.run())
        check(report["converted"], "conversion: %s" % report.get("stopped"))
        check(d.result_lines == ["GAME_RESULT: 1 Player A wins"], "conversion: result %s" % d.result_lines)
        if not os.path.exists(out):
            failures.append("conversion: no decision log written")
            return
        with open(out, "rb") as f, open(RMLOG, "rb") as g:
            check(f.read() == g.read(), "conversion: %s differs from the committed %s" % (out, RMLOG))
        ok, msg = drive.replay_check(drive.DEFAULT_BINARY, out, d.narrative, d.result_lines)
        check(ok, "conversion: replay: %s" % msg)
        check(report["comparisons"]["soft"] == [] and report["defaults"] and len(report["defaults"]) == 1,
              "conversion: soft differences or defaults changed")
        check(report["provenance"]["errors"] == [], "conversion: provenance %s" % report["provenance"]["errors"][:3])
        sc = provenance.sidecar(setup, d.provenance, os.path.basename(RMLOG))
        if not os.path.exists(PROVENANCE):
            failures.append("conversion: %s missing" % PROVENANCE)
        else:
            with open(PROVENANCE, encoding="utf-8") as f:
                check(json.load(f) == sc, "conversion: %s differs from the run's sidecar (rewrite it with the "
                                          "decision log)" % os.path.basename(PROVENANCE))
        check_episode_index(sc, out)
        check_other_fill(setup, out, tmp)


def check_episode_index(sc, rmlog):
    """The sidecar's keys are a trajectory episode's `step.decision`: the replay's episode has one
    step per sidecar decision, in order, with its seat."""
    sys.path.insert(0, os.path.join(HERE, "..", "..", "python"))
    import rmtraj
    with tempfile.TemporaryDirectory() as tdir:
        p = subprocess.run([os.path.abspath(drive.DEFAULT_BINARY), "--replay", os.path.abspath(rmlog),
                            "--trajectory-out", tdir], cwd=drive.BIN_DIR, capture_output=True, text=True)
        eps = sorted(f for f in os.listdir(tdir) if f.endswith(".rmtraj"))
        if p.returncode or len(eps) != 1:
            failures.append("conversion: the trajectory replay (exit %d, %d episodes)" % (p.returncode, len(eps)))
            return
        ep = rmtraj.read(os.path.join(tdir, eps[0]))
    got = [(str(st.decision), "AB"[st.seat]) for st in ep.steps]
    want = [(k, v["seat"]) for k, v in sc["decisions"].items()]
    check(got == want, "conversion: the episode's decisions and seats differ from the sidecar's (%d vs %d steps)"
          % (len(got), len(want)))


def _user_stream(rmlog, seat, rec):
    """The decoded frames the RMSTATE stream sends `seat` in the replay of `rmlog` (a teacher's
    recorded input), [(payload, frame)]."""
    sys.path.insert(0, os.path.join(HERE, "..", "..", "python"))
    import rmstate
    with tempfile.TemporaryDirectory() as tdir:
        p = subprocess.run([os.path.abspath(drive.DEFAULT_BINARY), "--replay", os.path.abspath(rmlog),
                            "--trajectory-out", tdir, "--trajectory-seats", seat, "--teacher-" + seat.lower(),
                            "python3 ../python/teacher.py --record %s" % rec],
                           cwd=drive.BIN_DIR, capture_output=True, text=True)
    if p.returncode:
        return None
    dec = rmstate.StreamDecoder()
    with open(rec, "rb") as f:
        return [(pl, dec.feed(pl)) for pl in rmstate.records(f)]


def frame_differences(a, b):
    """{(table, column)} where two decoded frames differ ("rows" for a table's row count)."""
    out = set()
    for t in sorted(set(a.tables) | set(b.tables)):
        ra, rb = a.tables.get(t, []), b.tables.get(t, [])
        if ra == rb:
            continue
        if len(ra) != len(rb):
            out.add((t, "rows"))
            continue
        for x, y in zip(ra, rb):
            out.update((t, c) for c in set(x) | set(y) if x.get(c) != y.get(c))
    return out


# The one field of the user's frames another fill of the fixture changes: the decision number,
# counted over both seats' decisions (a filled instant the opponent could cast makes it decide at
# more priority windows).
FILL_DEPENDENT_FIELDS = {("header", "decision")}


def check_other_fill(setup, rmlog, tmp):
    """The user's seat frames under another fill (fill seed 7) of the fixture: frame for frame on
    the user's own decisions, equal but for FILL_DEPENDENT_FIELDS."""
    s7, _, _ = reconstruct.reconstruct(FIXTURE, cardmod.Vocab(), match_evidence=setup["match_evidence"], fill_seed=7)
    out7 = os.path.join(tmp, "fill7.rmlog")
    d = drive.Driver(FIXTURE, s7, out=out7, log=lambda *a, **k: None)
    report = d.finish(d.run())
    check(report["converted"] and report["provenance"]["errors"] == [], "other fill: %s" % report.get("stopped"))
    if not os.path.exists(out7):
        return
    u = setup["user_seat"]
    a = _user_stream(rmlog, u, os.path.join(tmp, "user.a.bin"))
    b = _user_stream(out7, u, os.path.join(tmp, "user.b.bin"))
    if a is None or b is None:
        failures.append("other fill: the user's stream could not be recorded")
        return
    check(len(a) == len(b), "other fill: %d vs %d user frames" % (len(a), len(b)))
    diff = collections.Counter()
    for (_, fa), (_, fb) in zip(a, b):
        diff.update(frame_differences(fa, fb))
    extra = sorted(set(diff) - FILL_DEPENDENT_FIELDS)
    check(not extra, "other fill: the user's frames differ in %s" % ["%s.%s (%d frames)" % (t, c, diff[(t, c)])
                                                                  for t, c in extra])


def main():
    check_fixture()
    check_parser()
    check_anonymizer()
    check_reconstruction()
    check_evidence()
    check_opponent_list()
    check_needs_deck()
    check_provenance()
    check_placement()
    check_intents()
    check_matcher()
    check_conversion()
    for f in failures:
        print("FAIL: " + f)
    print("mtgo_import check: %s" % ("%d failures" % len(failures) if failures else "ok"))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
