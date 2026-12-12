"""The opponent's evidence over a match (docs/roadmap.md §5, item 12): the games of one match read
together, and per card name the most copies of it the opponent showed at one moment in any game
(a lower bound on its count in the 75), the games it was seen in, and whether game 1 showed it
(the main deck for certain) or only games 2 and 3 did (perhaps a sideboard card).

    python3 tools/mtgo_import/reconstruct.py --match GAMEFILE... [--out-dir DIR] [--report]

The reconstruction of each game stays per game; this module only pools what the games showed.
"""

import collections
import glob
import json
import os


def game_header(path):
    """The header (first line) of a game file."""
    with open(path, encoding="utf-8") as f:
        return json.loads(f.readline())


def match_games(paths):
    """{match id: [game file, …] in game-number order}: the named game files grouped by match,
    each with every game file of its directory that has the same match id."""
    out = collections.OrderedDict()
    seen = set()
    for path in paths:
        h = game_header(path)
        mid = h["match_id"]
        if mid in out:
            continue
        group = []
        for p in sorted(glob.glob(os.path.join(os.path.dirname(os.path.abspath(path)), "*.jsonl"))):
            try:
                g = game_header(p)
            except (ValueError, OSError):
                continue
            if g.get("kind") == "header" and g.get("match_id") == mid and g["game_id"] not in seen:
                seen.add(g["game_id"])
                group.append((g["game_number"], g["game_id"], p))
        for p in paths:
            g = game_header(p)
            if g["match_id"] == mid and g["game_id"] not in seen:
                seen.add(g["game_id"])
                group.append((g["game_number"], g["game_id"], p))
        out[mid] = [p for _, _, p in sorted(group)]
    return out


def pool(games, vocab=None):
    """The match evidence of `games`, [(header, {name: copies seen at once}, game file name)] of
    one match: the setup's `match_evidence` (README.md, "The setup file")."""
    games = sorted(games, key=lambda g: g[0]["game_number"])
    per = collections.defaultdict(dict)  # name → {game number: copies}
    listed = []
    for header, seen, source in games:
        n = header["game_number"]
        listed.append({"game_id": header["game_id"], "game_number": n, "source": source})
        for name, c in seen.items():
            per[name][n] = max(per[name].get(n, 0), c)
    numbers = [g["game_number"] for g in listed]
    cards = []
    for name in sorted(per):
        by_game = per[name]
        d = {"name": name, "copies": max(by_game.values()), "games": sorted(by_game),
             "in_game_1": 1 in by_game,
             "per_game": {str(k): v for k, v in sorted(by_game.items())}}
        if vocab is not None:
            d["vocab"] = vocab.status(name)
        cards.append(d)
    return {
        "match_id": games[0][0]["match_id"] if games else None,
        "games": listed,
        "game_1_loaded": 1 in numbers,
        "cards": cards,
        "copies": sum(c["copies"] for c in cards),
        "main_deck_copies": sum(c["copies"] for c in cards if c["in_game_1"]),
    }


def report(ev):
    """Human-readable lines of a match's evidence."""
    out = ["match %s: the opponent's cards over games %s%s: %d distinct, %d copies (%d seen in game 1)" % (
        ev["match_id"], ",".join(str(g["game_number"]) for g in ev["games"]),
        "" if ev["game_1_loaded"] else " (game 1 not loaded)", len(ev["cards"]), ev["copies"],
        ev["main_deck_copies"])]
    for c in ev["cards"]:
        out.append("  %d %s  [games %s%s]%s" % (
            c["copies"], c["name"], ",".join("%s:%d" % kv for kv in sorted(c["per_game"].items())),
            "" if c["in_game_1"] else "; not in game 1",
            "" if c.get("vocab") in (None, "card") else "  (%s)" % c["vocab"]))
    return out
