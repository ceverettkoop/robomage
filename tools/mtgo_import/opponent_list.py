"""The opponent's list and the fill (docs/roadmap.md §5, item 14): the deck list that best holds
the opponent's cards seen over the match, the game's sixty built from it, and the unseen hand
slots and library filled from it.

    python3 tools/mtgo_import/reconstruct.py --match GAMEFILE... [--opp-deck STEM] [--opp-threshold T]

- `rank` scores every deck list under `bin/resources/decks/` (but `temp/` and `tests/`) by the
  share of the match's pooled seen copies (`match_evidence`: per card the most copies seen at
  once) its 75 holds; `select` takes the best list at or above the threshold, or the list
  `--opp-deck` names, or none (the game needs a deck).
- `compose` builds the game's sixty from the list's main deck (README.md, "The opponent's list").
- `fill` names every unseen opponent slot from the sixty less the game's seen cards, in an order
  drawn from `random.Random(game id)`, following the cards physically through the setup's
  library and hand events so that every shuffle's tops are cards then in the library.

Names are compared as `cards.py` compares them to the vocab (`card_key`).
"""

import collections
import os
import random
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(HERE)), "python"))

import cards as cardmod  # noqa: E402
import forge_script  # noqa: E402

DECKS_DIR = os.path.join(cardmod.REPO, "bin", "resources", "decks")
SKIP_DIRS = ("temp", "tests")
DEFAULT_THRESHOLD = 0.85
RUNNERS_UP = 5
# The placement classes of an opponent slot once the game is filled: seen and forced, seen and
# assigned by the tie-break, or never seen and filled from the list.
KINDS = ("certain", "assigned", "list")
# How many extra copies the fill may add when the seen copies at once fall short of the cards a
# game's events need by name.
MAX_EXTRA = 20


def card_key(name, vocab):
    """A card name as compared across MTGO, the deck files and the vocab: folded, a double-faced
    card under its front face (the vocab's entry when it has one)."""
    n = vocab.engine_name(name)
    if not vocab.has_card(n):
        n = re.split(r"\s*//?\s*", n)[0] or n
    return cardmod.fold(n)


# ── The lists ──────────────────────────────────────────────────────────────────────────────────


class DeckList:
    """One `.dk` file: its stem relative to the decks directory (`league/stoneblade`), its main
    deck and sideboard as {name: copies} in file order."""

    def __init__(self, stem, main, side):
        self.stem, self.main, self.side = stem, main, side

    def counts(self, vocab):
        """(main, side, display): {key: copies} of each part and {key: the vocab's spelling}."""
        main, side, disp = collections.Counter(), collections.Counter(), {}
        for part, out in ((self.main, main), (self.side, side)):
            for n, c in part.items():
                k = card_key(n, vocab)
                out[k] += c
                disp.setdefault(k, vocab.engine_name(n))
        return main, side, disp


def parse_deck(path):
    """A `.dk` file as (main, side): {name: copies}, names as the file spells them."""
    main, side = collections.OrderedDict(), collections.OrderedDict()
    cur = main
    with open(path, encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            if s.upper().startswith("SIDEBOARD"):
                cur = side
                continue
            qty, _, name = s.partition(" ")
            if qty.isdigit() and name.strip():
                cur[name.strip()] = cur.get(name.strip(), 0) + int(qty)
    return main, side


def read_lists(decks_dir=DECKS_DIR):
    """Every deck list under `decks_dir` but its `temp/` and `tests/`, by stem."""
    out = []
    for root, dirs, files in os.walk(decks_dir):
        rel = os.path.relpath(root, decks_dir)
        if rel == ".":
            dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS)
        else:
            dirs.sort()
        for fn in sorted(files):
            if fn.endswith(".dk"):
                stem = os.path.normpath(os.path.join(rel, fn[:-3])).replace(os.sep, "/")
                out.append(DeckList(stem, *parse_deck(os.path.join(root, fn))))
    return sorted(out, key=lambda d: d.stem)


def find_list(stem, lists):
    """The list a `--opp-deck` names: its stem (`league/stoneblade`), or a unique last part."""
    stem = stem[:-3] if stem.endswith(".dk") else stem
    exact = [d for d in lists if d.stem == stem]
    if exact:
        return exact[0]
    tail = [d for d in lists if d.stem.split("/")[-1] == stem]
    return tail[0] if len(tail) == 1 else None


def seen_copies(ev, vocab, game=None):
    """({key: copies}, {key: name}) of the match evidence: the pooled copies, or with `game` (a
    game number) those that game showed at once."""
    out, names = collections.Counter(), {}
    for c in ev["cards"]:
        n = c["copies"] if game is None else c["per_game"].get(str(game), 0)
        if n:
            k = card_key(c["name"], vocab)
            out[k] += n
            names.setdefault(k, c["name"])
    return out, names


def score(lst, ev, vocab):
    """A list against the match evidence: `score` (the share of the pooled seen copies its 75
    holds) and the tie-break's measures: `main_game_1` (the game-1 copies its main deck holds) and
    `contradicted` (the seen copies beyond its main deck's count, over every game)."""
    main, side, _ = lst.counts(vocab)
    seen, names = seen_copies(ev, vocab)
    g1, _ = seen_copies(ev, vocab, 1)
    total = sum(seen.values())
    held = sum(min(c, main[k] + side[k]) for k, c in seen.items())
    lacking = [{"name": names[k], "seen": c, "in_list": main[k] + side[k]}
               for k, c in sorted(seen.items()) if c > main[k] + side[k]]
    return {"stem": lst.stem, "score": round(held / total, 4) if total else 0.0, "held": held, "seen": total,
            "main_game_1": sum(min(c, main[k]) for k, c in g1.items()),
            "contradicted": sum(max(0, c - main[k]) for k, c in seen.items()),
            "lacking": lacking}


def rank_key(s):
    """The ranking's order: the score, then the game-1 seen copies the main deck holds, then the
    fewest seen copies beyond the main deck, then the stem."""
    return (-s["score"], -s["main_game_1"], s["contradicted"], s["stem"])


def rank(ev, vocab, lists=None):
    lists = read_lists() if lists is None else lists
    return sorted((score(d, ev, vocab) for d in lists), key=rank_key)


def select(ev, vocab, threshold=DEFAULT_THRESHOLD, opp_deck=None, lists=None):
    """The opponent's list for a match (the setup's `opponent_list`, README.md): `status`
    `chosen` (the best list, at or above the threshold), `named` (`--opp-deck`) or `needs_deck`;
    the list's `stem`, `score`, `lacking` (seen cards it holds fewer of), the `runners_up` and,
    when the best lists tie on the score, `tie` (the measures that decided). Raises ValueError for
    an `--opp-deck` naming no list."""
    lists = read_lists() if lists is None else lists
    ranked = rank(ev, vocab, lists)
    out = {"threshold": threshold, "rule": "share of the match's seen copies (most at once) the list's 75 holds; "
           "ties: more game-1 copies in the main deck, fewer seen copies beyond the main deck, the stem"}
    if opp_deck:
        lst = find_list(opp_deck, lists)
        if lst is None:
            raise ValueError("--opp-deck %s: no such deck list under %s" % (opp_deck, os.path.relpath(DECKS_DIR)))
        best = next(s for s in ranked if s["stem"] == lst.stem)
        out.update(status="named", by="--opp-deck")
    else:
        best = ranked[0] if ranked else None
        if best is None or best["score"] < threshold:
            out.update(status="needs_deck", stem=None, score=None,
                       candidates=[_brief(s) for s in ranked[:RUNNERS_UP]])
            return out
        out.update(status="chosen", by="score")
    out.update(stem=best["stem"], score=best["score"], held=best["held"], seen=best["seen"],
               main_game_1=best["main_game_1"], contradicted=best["contradicted"], lacking=best["lacking"],
               runners_up=[_brief(s) for s in ranked if s["stem"] != best["stem"]][:RUNNERS_UP])
    tied = [s for s in ranked if s["score"] == best["score"] and s["stem"] != best["stem"]]
    if tied and out["status"] == "chosen":
        out["tie"] = [_brief(best)] + [_brief(s) for s in tied]
    return out


def _brief(s):
    return {k: s[k] for k in ("stem", "score", "main_game_1", "contradicted")}


def list_by_stem(stem, lists=None):
    lists = read_lists() if lists is None else lists
    return next(d for d in lists if d.stem == stem)


# ── The game's sixty ───────────────────────────────────────────────────────────────────────────


class ComposeError(Exception):
    pass


def compose(lst, ev, game_number, size, vocab, guide_outs=None, extra=None, is_land=None):
    """The game's main deck from list `lst` (README.md, "The opponent's list"): {"cards": {key:
    copies}, "names": {key: name}, "changes", "trimmed", "notes"}. `size` is the game's library
    size, `guide_outs` the sideboard guide's outs for the matchup ({name: copies}, games 2 and 3),
    `extra` copies the fill found the seen copies short of ({key: copies})."""
    is_land = is_land or forge_script.is_land
    main, side, disp = lst.counts(vocab)
    seen_g, names_g = seen_copies(ev, vocab, game_number)
    seen_1, names_1 = seen_copies(ev, vocab, 1) if game_number != 1 else (collections.Counter(), {})
    for k, n in (extra or {}).items():
        seen_g[k] += n
    names = dict(disp)
    names.update(names_1)
    names.update(names_g)
    names = {k: vocab.engine_name(v) for k, v in names.items()}
    protected = collections.Counter({k: max(seen_g[k], seen_1[k]) for k in set(seen_g) | set(seen_1)})
    land = {}

    def kind(k):
        if k not in land:
            v = is_land(names[k])
            if v is None:
                raise ComposeError("no card script for %s" % names[k])
            land[k] = v
        return land[k]

    cards = collections.Counter(main)
    changes, trimmed, notes = [], [], []

    def removable(k):
        return cards[k] - protected[k]

    def take_out(want_land, prefer=None):
        """Removes one copy no seen card needs, of the kind wanted: a card of `prefer` (the guide's
        outs, in order) first, else the card with the most such copies (then by name)."""
        for pk in prefer or []:
            if removable(pk) > 0 and kind(pk) == want_land and prefer[pk] > 0:
                prefer[pk] -= 1
                cards[pk] -= 1
                return pk
        for same in (True, False):
            cands = [k for k in cards if removable(k) > 0 and (kind(k) == want_land) == same]
            if cands:
                k = min(cands, key=lambda k: (-removable(k), k))
                cards[k] -= 1
                if not same:
                    notes.append("no unseen %s left to go out for one coming in: %s went out" % (
                        "land" if want_land else "nonland", names[k]))
                return k
        raise ComposeError("no card the seen cards leave free can go out")

    # The list's main deck at the game's size: a larger list (an 80-card one) loses unseen copies,
    # lands and nonlands in the list's proportion, each time the card with the most unseen copies.
    n_main = sum(cards.values())
    if n_main < size:
        raise ComposeError("the list's main deck has %d cards, fewer than the game's %d" % (n_main, size))
    if n_main > size:
        n_land = sum(c for k, c in cards.items() if kind(k))
        want_land = int(round(size * n_land / n_main))
        cut = collections.Counter()
        for is_l, target in ((True, n_land - want_land), (False, (n_main - n_land) - (size - want_land))):
            for _ in range(max(0, target)):
                cands = [k for k in cards if removable(k) > 0 and kind(k) == is_l]
                if not cands:
                    raise ComposeError("the list's main deck cannot be cut to %d without a seen card" % size)
                k = min(cands, key=lambda k: (-removable(k), k))
                cards[k] -= 1
                cut[k] += 1
        trimmed = [{"name": names[k], "count": c} for k, c in sorted(cut.items())]

    sb_left = collections.Counter(side)
    prefer = None
    if guide_outs:
        prefer = collections.OrderedDict()
        for n, c in guide_outs.items():
            prefer[card_key(n, vocab)] = c

    sideboard = collections.Counter(side)

    def bring_in(k, why, pref, from_side=False):
        """One copy of k in, one unseen copy out. A card from the list's sideboard trades places
        with the card going out; a deviation's card going out leaves the 75."""
        cards[k] += 1
        out = take_out(kind(k), pref)
        changes.append({"in": names[k], "out": names[out], "why": why})
        if from_side:
            sideboard[k] -= 1
            sideboard[out] += 1

    # Game 1 showed the main deck: its cards are in it.
    for k in sorted(seen_1):
        while cards[k] < seen_1[k]:
            if sb_left[k] > 0:
                sb_left[k] -= 1
                bring_in(k, "seen in game 1, a sideboard card of the list: in the main deck", None, True)
            else:
                bring_in(k, "seen in game 1, not in the list: a deviation", None)
    # This game's seen copies; in games 2 and 3 a sideboard card of the list is sided in.
    for k in sorted(seen_g):
        while cards[k] < seen_g[k]:
            if game_number >= 2 and sb_left[k] > 0:
                sb_left[k] -= 1
                bring_in(k, "sided in (the list's sideboard)", prefer, True)
            elif game_number == 1 and sb_left[k] > 0:
                sb_left[k] -= 1
                bring_in(k, "a sideboard card of the list in the main deck of game 1: a deviation", None, True)
            else:
                bring_in(k, "not in the list: a deviation", None)
    cards = +cards
    total = collections.Counter(main) + collections.Counter(side)
    sideboard = +sideboard
    return {"cards": cards, "names": names, "seen": +seen_g, "changes": changes, "trimmed": trimmed, "notes": notes,
            "sideboard": sideboard, "outside_list": sorted(names[k] for k in cards if k not in total)}


def guide_row(setup, lst, vocab):
    """The sideboard guide's row (`python/sideboard_guides.json`) of the opponent's list against
    the user's deck, both pool decks (`league/`) the guides are written for, the user's deck
    identified by its 75: {"deck", "against", "in", "out"}, or None when the matchup has none."""
    import sideboard_guides
    if not lst.stem.startswith("league/"):
        return None
    g = sideboard_guides.guides()
    u = setup["user_seat"]
    mine = collections.Counter()
    for part in ("main", "sideboard"):
        for e in setup["decks"][u][part]:
            mine[card_key(e.get("stands_in_for") or e["name"], vocab)] += e["count"]
    user = None
    for stem, (dmain, dside) in sorted(g.decks.items()):
        theirs = collections.Counter()
        for part in (dmain, dside):
            for n, c in part.items():
                theirs[card_key(n, vocab)] += c
        if theirs == mine:
            user = stem
            break
    opp = lst.stem.split("/", 1)[1]
    row = g.row(opp, user) if user else None
    if row is None:
        return None
    return {"deck": opp, "against": user, "in": row["in"], "out": row["out"]}


def composition_json(comp):
    names = comp["names"]
    return {"main": [{"name": names[k], "count": c} for k, c in sorted(comp["cards"].items(), key=lambda kv: names[kv[0]])],
            "sideboard": [{"name": names[k], "count": c}
                          for k, c in sorted(comp["sideboard"].items(), key=lambda kv: names[kv[0]])],
            "changes": comp["changes"], "trimmed": comp["trimmed"], "notes": comp["notes"]}


# ── The fill ───────────────────────────────────────────────────────────────────────────────────


class Shortage(Exception):
    """A seen card the events need by name has no copy left where it must be."""

    def __init__(self, key, what):
        super().__init__(what)
        self.key, self.what = key, what


def _event_order(setup):
    return sorted(setup["timeline"], key=lambda e: (e["snapshot"], e["seq"]))


def physical_fill(setup, comp, seed, vocab):
    """Follows the opponent's cards through the setup (its opening order, its shuffles' tops and
    its timeline) as physical cards of the composition, each a seen copy (one of the game's seen
    copies at once) or a list card, and names every slot: a seen slot takes a seen copy of its
    name where it must be, an unseen slot a list card. The order the list cards take comes from
    `random.Random(seed)`: one draw for the opening order's unseen slots, one for the rest of the
    opening library, one per shuffle for its unseen tops. Returns ({slot label: (name, kind)},
    the opening library as [(name, slot label or None, kind)]) where kind is "seen" or "list";
    raises Shortage."""
    o = setup["placement"]["seat"]
    rng = random.Random(seed)
    names = comp["names"]
    phys = []  # [(key, "seen" | "list")]
    pools = {"seen": collections.defaultdict(list), "list": collections.defaultdict(list)}
    seen_left = collections.Counter(comp["seen"])
    for k in sorted(comp["cards"]):
        for _ in range(comp["cards"][k]):
            tag = "seen" if seen_left[k] > 0 else "list"
            seen_left[k] -= 1
            pools[tag][k].append(len(phys))
            phys.append((k, tag))
    slot_phys = {}
    order = setup["initial_order"][o]
    rec0 = [x for x in order if x.get("slot")]
    used = set()

    def take_named(k, where, avail):
        """A copy of key k among `avail` (phys ids): a seen copy first, else a list card."""
        for tag in ("seen", "list"):
            for p in avail:
                if p not in used and phys[p] == (k, tag):
                    return p
        raise Shortage(k, "%s: no %s left" % (where, names.get(k, k)))

    lib_all = list(range(len(phys)))
    for x in rec0:
        if x["name"] is not None:
            p = take_named(card_key(x["name"], vocab), "the opening order's %s" % x["slot"], lib_all)
            used.add(p)
            slot_phys[x["slot"]] = p
    lst = sorted(p for p in lib_all if phys[p][1] == "list" and p not in used)
    rng.shuffle(lst)
    it = iter(lst)
    for x in rec0:
        if x["name"] is None:
            p = next(it, None)
            if p is None:
                rest = sorted(p for p in lib_all if p not in used)
                if not rest:
                    raise Shortage(None, "the opening order's %s: the deck is used up" % x["slot"])
                p = rest[0]
            used.add(p)
            slot_phys[x["slot"]] = p
    tail = sorted(p for p in lib_all if p not in used)
    rng.shuffle(tail)
    lib = [slot_phys[x["slot"]] for x in rec0] + tail
    opening = [(names[phys[p][0]], x["slot"], phys[p][1]) for p, x in zip(lib, rec0)]
    opening += [(names[phys[p][0]], None, phys[p][1]) for p in tail]
    reserved = {slot_phys[x["slot"]] for x in rec0}  # library cards a slot of the record will take
    hand, public = [], {}
    shuffles = setup["shuffles"]

    def remove_lib(p):
        if p in lib:
            lib.remove(p)
        reserved.discard(p)

    for e in _event_order(setup):
        if e["seat"] != o:
            continue
        k = e["kind"]
        if k == "draw" or (k == "take_from_top"):
            p = slot_phys.get(e["slot"])
            if p is None:
                raise Shortage(None, "event %d: slot %s was never placed" % (e["seq"], e["slot"]))
            remove_lib(p)
            if k == "draw" or e.get("to") == "Hand":
                hand.append(p)
            else:
                public[e["slot"]] = p
        elif k == "take_top":
            p = slot_phys.get(e["slot"])
            if p is None:
                raise Shortage(None, "event %d: slot %s was never placed" % (e["seq"], e["slot"]))
            remove_lib(p)
            public[e["slot"]] = p
        elif k == "mulligan_return":
            back = [slot_phys[s] for s in e["slots"]]
            for p in back:
                if p in hand:
                    hand.remove(p)
            lib[0:0] = back
        elif k in ("bottom", "put_back"):
            labels = e.get("slots") or [e["slot"]]
            back = [slot_phys[s] for s in labels]
            for p in back:
                if p in hand:
                    hand.remove(p)
            if k == "bottom" or e.get("position") == "bottom":
                lib.extend(back)
            else:
                lib[0:0] = back
            reserved.update(back)
        elif k == "shuffle":
            d = shuffles[e["shuffle"]]
            reserved.clear()
            tops = []
            chosen = set()
            for t in d["tops"]:
                if t["name"] is not None:
                    avail = [p for p in reversed(lib) if p not in chosen]
                    p = None
                    for tag in ("seen", "list"):
                        p = next((q for q in avail if phys[q] == (card_key(t["name"], vocab), tag)), None)
                        if p is not None:
                            break
                    if p is None:
                        raise Shortage(card_key(t["name"], vocab), "shuffle %d's top %s: no %s in the library" % (
                            d["index"], t["slot"], t["name"]))
                    chosen.add(p)
                    slot_phys[t["slot"]] = p
            free = sorted(p for p in lib if p not in chosen and phys[p][1] == "list")
            rng.shuffle(free)
            others = sorted(p for p in lib if p not in chosen and phys[p][1] == "seen")
            rng.shuffle(others)
            it = iter(free + others)
            for t in d["tops"]:
                if t["name"] is None:
                    p = next(it, None)
                    if p is None:
                        raise Shortage(None, "shuffle %d's top %s: the library is used up" % (d["index"], t["slot"]))
                    chosen.add(p)
                    slot_phys[t["slot"]] = p
            for t in d["tops"]:
                tops.append(slot_phys[t["slot"]])
            lib[:] = tops + [p for p in lib if p not in chosen]
            reserved.update(tops)
        elif k == "search":
            p = slot_phys.get(e["slot"])
            if p is None or p not in lib:
                key = card_key(e["card"], vocab)
                avail = [q for q in reversed(lib) if q not in reserved]
                p = None
                for tag in ("seen", "list"):
                    p = next((q for q in avail if phys[q] == (key, tag)), None)
                    if p is not None:
                        break
                if p is None:
                    raise Shortage(key, "the search for %s (%s): none left in the library" % (e["card"], e["slot"]))
                slot_phys[e["slot"]] = p
            remove_lib(p)
            public[e["slot"]] = p
        elif k == "top_to_bottom":
            back = [slot_phys[s] for s in e["slots"] if s in slot_phys]
            for p in back:
                if p in lib:
                    lib.remove(p)
            lib.extend(back)
        elif k == "hand_out":
            p = slot_phys.get(e["slot"])
            if p is None or p not in hand:
                raise Shortage(None, "event %d: %s (%s) is not in the hand" % (e["seq"], e["card"], e["slot"]))
            hand.remove(p)
            public[e["slot"]] = p
        elif k == "hand_in":
            p = public.pop(e["slot"], None)
            if p is None:
                p = slot_phys.get(e["slot"])
            if p is None:
                raise Shortage(None, "event %d: %s comes back from nowhere" % (e["seq"], e["card"]))
            hand.append(p)
        elif k == "public_to_library":
            p = public.pop(e["slot"], None)
            if p is None:
                p = slot_phys.get(e["slot"])
            if p is None:
                key = card_key(e["card"], vocab)
                avail = [q for q in reversed(lib) if q not in reserved]
                p = next((q for q in avail if phys[q][0] == key), None)
                if p is None:
                    raise Shortage(key, "%s put into the library: no copy left" % e["card"])
                lib.remove(p)
                slot_phys[e["slot"]] = p
            if e["position"] == "bottom":
                lib.append(p)
            else:
                lib.insert(0, p)
    out = {label: (names[phys[p][0]], phys[p][1]) for label, p in slot_phys.items()}
    return out, opening


def fill(setup, comp, seed, vocab):
    """Names the setup's unseen opponent slots from the composition (README.md, "The fill"): the
    opening order, the shuffles' tops and the random outcomes, the timeline's cards, the
    placement's unseen hand slots (class `list`), the opponent's deck. Iterates while the seen
    copies at once fall short of what the events need by name, adding a copy (to `extra`)."""
    named, opening = physical_fill(setup, comp, seed, vocab)
    o = setup["placement"]["seat"]
    filled = {label for label, (_n, tag) in named.items() if tag == "list"}
    unseen = set()
    for x in setup["initial_order"][o]:
        if x.get("slot") and x["name"] is None:
            unseen.add(x["slot"])
    for d in setup["shuffles"]:
        for t in d["tops"]:
            if d["seat"] == o and t["name"] is None:
                unseen.add(t["slot"])

    def name_of(label, cur):
        if label in unseen:
            return named[label][0]
        return cur

    order = []
    for name, label, tag in opening:
        d = {"name": name, "slot": label}
        if label is None:
            if tag == "list":
                d["placement"] = "list"
        else:
            prev = next(x for x in setup["initial_order"][o] if x.get("slot") == label)
            if "placement" in prev:
                d["placement"] = prev["placement"]
            if label in unseen:
                d["placement"] = "list"
        order.append(d)
    setup["initial_order"][o] = order
    setup["opening_hands"][o] = [x["name"] for x in order[:7]]
    for d in setup["shuffles"]:
        if d["seat"] != o:
            continue
        for t in d["tops"]:
            if t["slot"] in unseen:
                t["name"] = named[t["slot"]][0]
                t["placement"] = "list"
    for x in setup["random_outcomes"]:
        if x["seat"] != o:
            continue
        if x["kind"] == "shuffle":
            x["top"] = [t["name"] for t in setup["shuffles"][x["shuffle"]]["tops"]]
        elif x.get("slots"):
            x["cards"] = [name_of(s, c) if s else c for s, c in zip(x["slots"], x["cards"])]
    for e in setup["timeline"]:
        if e["seat"] != o:
            continue
        if e.get("slot") in unseen:
            e["card"] = named[e["slot"]][0]
            e["filled"] = True
        if e.get("slots"):
            e["cards"] = [name_of(s, c) for s, c in zip(e["slots"], e["cards"])]
    pl = setup["placement"]
    for role in ("hand", "library"):
        for label, d in pl[role + "_slots"].items():
            if d["placement"] == "unseen":
                d["name"] = named[label][0] if label in named else None
                d["placement"] = "list"
        c = collections.Counter(d["placement"] for d in pl[role + "_slots"].values())
        pl["counts"][role] = {k: c[k] for k in KINDS}
    return filled


def hand_kind(setup, label):
    """The provenance class of an opponent slot: its placement class; a slot the placement does
    not list is a card the record named (`certain`)."""
    pl = setup["placement"]
    for role in ("hand", "library"):
        d = pl[role + "_slots"].get(label)
        if d is not None:
            return d["placement"]
    return "certain"
