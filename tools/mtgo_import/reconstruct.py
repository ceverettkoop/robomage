#!/usr/bin/env python3
"""The reconstruction (docs/roadmap.md §5, item 2): from one recorded MTGO game (a game file),
everything the engine must be set up with to reproduce it, as a setup file (format in
README.md), and a simulator that checks the setup against the game's snapshots.

    python3 tools/mtgo_import/reconstruct.py GAMEFILE [--out SETUP.json] [--report]

The game is read as a sequence of windows: from one snapshot to the first later one at which
every change of both players' hand and library counts, and of the user's hand, is explained by
the text lines and the card ids that changed zones (a window is usually one snapshot; it spans
several when a count changes a snapshot before or after the line that explains it). Each
window's explanation is a list of library and hand events (draw, shuffle, search, look, …),
applied in order to a model of both libraries in which every physical card is a slot: a card
taken from the top of a library after its n-th shuffle is the next of that shuffle's tops.
"""

import argparse
import collections
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import cards as cardmod  # noqa: E402
import forge_script  # noqa: E402
import gamefile  # noqa: E402

FORMAT = "robomage-mtgo-setup"
VERSION = 2
# The vocab card the opponent's unseen cards are, and the stand-in for a deck card of the user's
# that is not in the vocab and was never seen. A basic land with no basic land type: inert in a
# hand, and no fetch land (which searches by land type) can find it.
PADDING_CARD = "Wastes"
STAND_IN = "Wastes"
PUBLIC = ("Stack", "Battlefield", "Graveyard", "Exile")
MAX_WINDOW = 8  # snapshots a window may span before it is closed unexplained
WORDS = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven"}


def _letter_order(letter):
    return 0 if letter == "A" else 1


# ── The model ────────────────────────────────────────────────────────────────────────────────────


class Slot:
    """One physical card of a seat: where it entered the reconstruction (`origin`: the opening
    order or a shuffle's tops, `("epoch", e, i)`; a search below the known top, `("deep",)`),
    its name once known, and its current library id (the user's, from a library view)."""

    def __init__(self, seat, label, origin, name=None):
        self.seat, self.label, self.origin, self.name = seat, label, origin, name
        self.lib_id = None
        self.named_by = None  # the record line that revealed the name

    def __repr__(self):
        return "<%s %s>" % (self.label, self.name)


class Library:
    """A library as the reconstruction knows it: the slots known in order from the top, a
    shuffled middle of `rest` cards nobody has reached since the last shuffle, and the slots
    put on the bottom since. `records[e]` lists, in order, the slots taken out of the middle
    after shuffle e (0: the opening order)."""

    def __init__(self, seat, size):
        self.seat = seat
        self.epoch = 0
        self.records = {0: []}
        self.top, self.bottom = [], []
        self.rest = size
        self._n = 0

    def count(self):
        return len(self.top) + self.rest + len(self.bottom)

    def new_slot(self, origin, name=None):
        self._n += 1
        if origin[0] == "epoch":
            label = "%s:%d.%d" % (self.seat, origin[1], origin[2])
        else:
            label = "%s:%s%d" % (self.seat, origin[0], self._n)
        return Slot(self.seat, label, origin, name)

    def materialize(self, k):
        """Make sure the top k slots exist: the next cards of the middle, then the bottom."""
        while len(self.top) < k:
            if self.rest > 0:
                rec = self.records[self.epoch]
                s = self.new_slot(("epoch", self.epoch, len(rec)))
                rec.append(s)
                self.rest -= 1
                self.top.append(s)
            elif self.bottom:
                self.top.append(self.bottom.pop(0))
            else:
                return False
        return True

    def take_top(self):
        if not self.materialize(1):
            return None
        return self.top.pop(0)

    def take_deep(self, name):
        """A card a search takes from below the known top: a new slot out of the middle."""
        if self.rest > 0:
            self.rest -= 1
            return self.new_slot(("deep",), name)
        for part in (self.bottom, self.top):
            for s in part:
                if s.name == name or s.name is None:
                    part.remove(s)
                    return s
        return None

    def remove(self, slot):
        for part in (self.top, self.bottom):
            if slot in part:
                part.remove(slot)
                return True
        return False

    def shuffle(self):
        self.rest = self.count()
        self.top, self.bottom = [], []
        self.epoch += 1
        self.records[self.epoch] = []


class Cause:
    """A spell or ability that will do something to a library when it resolves (its script's
    `library_steps`), from the line that put it on the stack until its stack object leaves."""

    def __init__(self, kind, actor, source, line_idx, line_no, steps, stack_id=None, targets=None):
        self.kind, self.actor, self.source = kind, actor, source
        self.line_idx, self.line_no = line_idx, line_no
        self.steps = steps
        self.stack_id = stack_id
        self.targets = targets or []
        self.choice = None  # an optional search: (seat, True/False) from "chooses/declines to use"
        self.state = "pending"
        self.view = None  # the user's partial library view taken while it resolves (a dig)

    def has(self, step):
        return any(s["step"] == step for s in self.steps)

    def search_step(self):
        for s in self.steps:
            if s["step"] == "search":
                return s
        return None


# ── The game ─────────────────────────────────────────────────────────────────────────────────────


class Reconstruction:
    def __init__(self, header, records, vocab=None):
        self.header, self.records = header, records
        self.vocab = vocab or cardmod.Vocab()
        self.local = header["local_seat"]
        self.first = header["play_first"]["seat"] if header.get("play_first") else None
        self.seats = sorted(p["seat"] for p in header["players"])
        self.opp = [s for s in self.seats if s != self.local][0]
        self.letter = {self.first: "A", [s for s in self.seats if s != self.first][0]: "B"}
        # A double-faced card turned over by leaving and coming back (Tamiyo, Ajani) is the same
        # card under its other face's name: names are taken to the face a "transforms into" line
        # turned from.
        self.alias = {}
        for r in records:
            if r["kind"] == "text" and r["parsed"]["kind"] == "transform":
                p = r["parsed"]
                self.alias[p["into"]["card"]["name"]] = p["card"]["card"]["name"]
        self.names = {int(k): self.alias.get(v["name"], v["name"]) for k, v in header["cards"].items()}
        self.tokens = {int(k) for k, v in header["cards"].items() if v["vocab"] == "token"}
        self.snaps = [(i, r) for i, r in enumerate(records) if r["kind"] == "snapshot"]
        self.spell_ids = set()
        for r in records:
            if r["kind"] == "text" and r["parsed"]["kind"] == "cast":
                self.spell_ids.add(r["parsed"]["card"]["card"]["card_id"])
        first = self.snaps[0][1]
        size = {p["seat"]: p["library"] + p["hand"] for p in first["players"]}
        self.deck_size = size
        self.libs = {s: Library(self.letter[s], size[s]) for s in self.seats}
        self.hands = {s: [] for s in self.seats}
        self.hand_by_id = {}  # the user's hand: hand id → slot
        self.pub = {}  # public card id → slot
        self.causes = []
        self.claimed = set()
        self.dealt = set()
        self.timeline, self.outcomes = [], []
        self.unsettled = []
        self.windows = 0
        self.assumptions, self.unknowns, self.uninterpreted, self.conflicts = [], [], [], []
        self._phys_cache = {}
        self._mull_shuffles = {s: [] for s in self.seats}

    # ── snapshot reading ──

    def name(self, cid):
        n = self.names.get(cid)
        if n is None:
            n = self.names.get(cid - 1)
        return n

    def phys(self, pos):
        """{id: (name, zone, owner, controller)} of a snapshot's physical cards: hand, library
        and public zones; no ability on the stack, token, placeholder or unnamed object."""
        if pos in self._phys_cache:
            return self._phys_cache[pos]
        out = {}
        for c in self.snaps[pos][1]["cards"]:
            cid, cat, zone, actual, owner, ctrl = c
            if cid < 0 or cat <= 0 or cat in self.tokens:
                continue
            z = actual
            if z not in PUBLIC and z not in ("Hand", "Library"):
                continue
            if z == "Stack" and cid not in self.spell_ids:
                continue
            name = self.name(cat)
            if not name:
                continue
            out[cid] = (name, z, owner, ctrl)
        self._phys_cache[pos] = out
        return out

    def counts(self, pos):
        return {p["seat"]: (p["library"], p["hand"]) for p in self.snaps[pos][1]["players"]}

    def stack_rows(self, pos):
        return [c for c in self.snaps[pos][1]["cards"] if c[3] == "Stack"]

    def user_lib_view(self, pos):
        return [(i, v[0]) for i, v in self.phys(pos).items() if v[1] == "Library" and v[2] == self.local]

    def user_hand_ids(self, pos):
        return sorted(i for i, v in self.phys(pos).items() if v[1] == "Hand" and v[2] == self.local)

    def snap_pos_after(self, rec_idx):
        for k, (i, _) in enumerate(self.snaps):
            if i > rec_idx:
                return k
        return len(self.snaps) - 1

    # ── causes ──

    def make_cause(self, idx, rec):
        p = rec["parsed"]
        kind = p["kind"]
        if kind not in ("cast", "activate", "trigger"):
            return None
        card = p["card"]["card"]
        script = forge_script.load_script(card["name"])
        ability = forge_script.find_ability(script, kind, p.get("ability_text"), card["name"])
        steps = forge_script.library_steps(script, ability)
        if not steps:
            return None
        return Cause(kind, p["actor"], card["name"], idx, rec["line"], steps,
                     stack_id=card["card_id"] if kind == "cast" else None, targets=p.get("targets", []))

    def stack_life(self, cause, upto, claimed_now=()):
        """(stack id, the snapshot position at which it is gone or None) of a cause, up to
        snapshot position `upto`. An activation's or trigger's object is the first stack
        object with the source's name and the actor as controller that appears after its line
        and that no other cause has claimed."""
        start = self.snap_pos_after(cause.line_idx)
        sid = cause.stack_id
        seen = False
        if sid is None:
            for pos in range(max(0, start - 1), upto + 1):
                cands = [c[0] for c in self.stack_rows(pos)
                         if c[0] not in self.claimed and c[0] not in self.spell_ids and c[5] == cause.actor
                         and self.name(c[1]) == self.alias.get(cause.source, cause.source)
                         and c[0] not in claimed_now]
                if cands:
                    # Objects get increasing ids as they are put on the stack, in the order of
                    # their lines.
                    sid = min(cands)
                    break
            if sid is None:
                return None, None
        for pos in range(max(0, start - 1), upto + 1):
            present = any(c[0] == sid for c in self.stack_rows(pos))
            if present:
                seen = True
            elif seen:
                return sid, pos
        return sid, None

    # ── windows ──

    def run(self):
        a = 0
        n = len(self.snaps)
        while a < n - 1:
            plan = None
            for b in range(a + 1, min(n, a + 1 + MAX_WINDOW)):
                plan = self.explain(a, b)
                if plan is not None:
                    break
            if plan is None:
                b = a + 1
                plan = self.explain(a, b, force=True)
            if b > a + 1:
                self.unsettled.extend(range(a + 2, b + 1))  # 1-based snapshot numbers inside
            self.apply(plan, b)
            self.windows += 1
            a = b
        for c in self.causes:
            if c.state == "pending" and (c.has("search") or c.has("hand_to_library")):
                self.unknowns.append("line %d: %s's %s (%s) never resolved in the record; no library event "
                                     "taken for it" % (c.line_no, self.pseudo(c.actor), c.source, c.kind))

    def pseudo(self, seat):
        for p in self.header["players"]:
            if p["seat"] == seat:
                return p["name"]
        return "seat %s" % seat

    def link(self, gone, new):
        """new id → gone id: the same physical card under a new id (same name and owner).
        Hand → hand and library → library are not links (a mulligan, a library view)."""
        def score(gz, nz):
            if gz == "Hand":
                return 3
            if gz == "Stack" and nz in ("Battlefield", "Graveyard", "Exile"):
                return 3
            if gz == "Battlefield" and nz in ("Graveyard", "Exile", "Hand"):
                return 3
            if gz == "Library":
                return 2
            if gz == nz:
                return 0
            return 1

        pairs = []
        for nid, (nname, nz, nown, _) in new.items():
            if nz == "Library":
                continue
            for gid, (gname, gz, gown, _) in gone.items():
                if gname != nname or gown != nown:
                    continue
                if gz == nz and gz in ("Hand", "Library"):
                    continue
                pairs.append((-score(gz, nz), nid, gid))
        pairs.sort()
        out, used = {}, set()
        for _, nid, gid in pairs:
            if nid in out or gid in used:
                continue
            out[nid] = gid
            used.add(gid)
        return out

    def explain(self, a, b, force=False):
        """The ops that explain the change from snapshot position a to b, or None."""
        ia, ib = self.snaps[a][0], self.snaps[b][0]
        lines = [(i, self.records[i]) for i in range(ia + 1, ib) if self.records[i]["kind"] == "text"]
        prev, cur = self.phys(a), self.phys(b)
        pc, cc = self.counts(a), self.counts(b)
        # A public card is the card its slot is, whatever it shows now (a copy, the other face).
        prev = {i: ((self.pub[i].name or v[0],) + v[1:]) if self.pub.get(i) is not None else v
                for i, v in prev.items()}
        gone = {i: v for i, v in prev.items() if i not in cur}
        new = {i: v for i, v in cur.items() if i not in prev}
        links = self.link(gone, new)
        linked_gone = set(links.values())
        u, o = self.local, self.opp

        def first_pos_with(cid):
            for pos in range(a + 1, b + 1):
                if cid in self.phys(pos):
                    return self.snaps[pos][0]
            return ib

        # Line tallies.
        tal = {s: {"draws": [], "mull": [], "bottom": [], "shuffle": [], "lib_named": [], "hand_ids": set()}
               for s in self.seats}
        bounces, uses, cancels = [], [], []
        new_causes = []
        for i, r in lines:
            p = r["parsed"]
            k, actor = p["kind"], p["actor"]
            t = tal.get(actor)
            if k == "draw" and t is not None:
                t["draws"].append((i, r, p.get("count") or 1))
            elif k == "mulligan" and t is not None:
                t["mull"].append((i, r))
            elif k == "mulligan_bottom" and t is not None:
                t["bottom"].append((i, r, p.get("count") or 1))
            elif k == "shuffle" and t is not None:
                t["shuffle"].append((i, r))
            elif k in ("mill", "to_graveyard") and t is not None:
                for ref in p.get("objects", []):
                    if "card" in ref:
                        t["lib_named"].append((i, r, self.alias.get(ref["card"]["name"], ref["card"]["name"]),
                                               ref["card"]["card_id"]))
            elif k in ("play_land", "cast") and t is not None:
                t["hand_ids"].add(p["card"]["card"]["card_id"])
            elif k == "bounce":
                nm = p["card"]["card"]["name"]
                bounces.append((i, r, self.alias.get(nm, nm), p["card"]["card"]["card_id"]))
            elif k == "use_ability":
                uses.append((i, r, actor, p["card"]["card"]["name"], p.get("how") == "chooses"))
            elif k in ("counter_spell", "fizzle"):
                obj = p.get("object") or {}
                nm = obj.get("card", {}).get("name") or obj.get("text", "")
                cancels.append((i, nm.split("'s ")[-1].strip()))
            c = self.make_cause(i, r)
            if c is not None:
                new_causes.append(c)

        causes = [c for c in self.causes if c.state == "pending"] + new_causes
        # Optional search choices and cancellations seen so far (this window's lines included).
        choice = {}
        for c in causes:
            if c.choice is not None:
                choice[id(c)] = c.choice
        for i, r, actor, name, chooses in uses:
            for c in causes:
                if c.source == name and c.line_idx < i and id(c) not in choice and c.search_step() \
                        and c.search_step()["optional"]:
                    choice[id(c)] = (actor, chooses)
                    break
        cancelled = set()
        for i, nm in cancels:
            for c in reversed(causes):
                if c.source == nm and c.line_idx < i and id(c) not in cancelled:
                    cancelled.add(id(c))
                    break

        # Which causes resolve in this window: their stack object is gone by b.
        resolving = []  # (pos gone, cause)
        unclaimed = []
        claims = {}
        for c in causes:
            if id(c) in cancelled:
                continue
            sid, gone_pos = self.stack_life(c, b, set(v for v in claims.values() if v is not None))
            claims[id(c)] = sid
            if sid is not None and gone_pos is not None and gone_pos > a:
                resolving.append((gone_pos, c))
            elif sid is None:
                unclaimed.append(c)
        resolving.sort(key=lambda x: (x[0], x[1].line_idx))

        def search_seat(c):
            st = c.search_step()
            if st is None:
                return None
            if st["optional"]:
                ch = choice.get(id(c))
                return ch[0] if ch and ch[1] else None
            if st["player"] in ("You", ""):
                return c.actor
            for tgt in c.targets:
                if "player" in tgt:
                    return tgt["player"]
                if "card" in tgt:
                    info = prev.get(tgt["card"]["card_id"]) or cur.get(tgt["card"]["card_id"])
                    if info:
                        return info[3]
            return c.actor

        ops = []

        def op(key, sub, kind, seat, **kw):
            d = {"key": (key, sub, len(ops)), "op": kind, "seat": seat}
            d.update(kw)
            ops.append(d)

        # Deal.
        deal = {}
        for s in sorted(self.seats, key=lambda s: _letter_order(self.letter[s])):
            if s not in self.dealt and pc[s][1] == 0 and cc[s][1] > 0:
                deal[s] = 7

        ok = True
        why = []
        found_for = {}  # cause id → (seat, new id, gone library id or None)
        p2l = {}  # seat → [gone ids to library]

        # ── The user ──
        hand_new = sorted(i for i, v in new.items() if v[1] == "Hand" and v[2] == u)
        hand_gone = sorted(i for i, v in gone.items() if v[1] == "Hand" and v[2] == u)
        hand_new_unl = [i for i in hand_new if i not in links]
        hand_gone_unl = [i for i in hand_gone if i not in linked_gone]
        user_pub_lib = []  # (new id, gone library id or None)
        for i, v in sorted(new.items()):
            if v[2] != u or v[1] not in PUBLIC:
                continue
            g = links.get(i)
            if g is None:
                user_pub_lib.append((i, None))
            elif gone[g][1] == "Library":
                user_pub_lib.append((i, g))
        e_u = sum(n for _, _, n in tal[u]["draws"]) + deal.get(u, 0) + 7 * len(tal[u]["mull"])
        h2l_u = 7 * len(tal[u]["mull"]) + sum(n for _, _, n in tal[u]["bottom"])
        pb_causes_u = [c for _, c in resolving if c.has("hand_to_library") and c.actor == u]
        pb_u = sum(st["num"] for c in pb_causes_u for st in c.steps if st["step"] == "hand_to_library")
        if len(hand_new_unl) != e_u:
            ok = False
            why.append("user: %d new hand cards from the library, lines say %d" % (len(hand_new_unl), e_u))
        if len(hand_gone_unl) != h2l_u + pb_u:
            ok = False
            why.append("user: %d hand cards gone unseen, lines say %d" % (len(hand_gone_unl), h2l_u + pb_u))
        if cc[u][1] != len(self.user_hand_ids(b)):
            ok = False
            why.append("user: hand count %d, hand ids %d" % (cc[u][1], len(self.user_hand_ids(b))))
        # Library cards that became public: named by a mill / surveil line, else a search.
        named = list(tal[u]["lib_named"])
        user_take_top, user_search = [], []
        for nid, gid in user_pub_lib:
            nm = new[nid][0]
            hit = None
            for j, x in enumerate(named):
                if x[2] == nm:
                    hit = j
                    break
            if hit is not None:
                user_take_top.append((nid, gid, named.pop(hit)))
            else:
                user_search.append((nid, gid))
        searches_u = [(pos, c) for pos, c in resolving if search_seat(c) == u]
        extra = [c for c in unclaimed if search_seat(c) == u]
        if len(user_search) > len(searches_u) + len(extra):
            ok = False
            why.append("user: %d library cards made public with no search to explain them" % len(user_search))
        else:
            pool = [c for _, c in searches_u] + extra
            for (nid, gid), c in zip(user_search, pool):
                found_for[id(c)] = (u, nid, gid)
                if c in extra:
                    resolving.append((b, c))
        user_pub_gone = [i for i, v in gone.items() if v[2] == u and v[1] in PUBLIC and i not in linked_gone]
        p2l[u] = user_pub_gone
        if user_pub_gone and not any(c.has("self_to_library") or c.has("all_to_library") for _, c in resolving):
            ok = False
            why.append("user: %d public cards gone unseen" % len(user_pub_gone))
        from_lib_hand = [i for i in hand_new if i in links and gone[links[i]][1] == "Library"]
        dl_u = -len(hand_new_unl) - len(from_lib_hand) - len(user_pub_lib) + len(hand_gone_unl) + len(user_pub_gone)
        if cc[u][0] - pc[u][0] != dl_u:
            ok = False
            why.append("user: library %d→%d, explained %+d" % (pc[u][0], cc[u][0], dl_u))

        # ── The opponent ──
        opp_new_unl = sorted(i for i, v in new.items() if v[2] == o and v[1] in PUBLIC and i not in links)
        opp_gone_unl = sorted(i for i, v in gone.items() if v[2] == o and v[1] in PUBLIC and i not in linked_gone)
        e_o = sum(n for _, _, n in tal[o]["draws"]) + deal.get(o, 0) + 7 * len(tal[o]["mull"])
        h2l_o = 7 * len(tal[o]["mull"]) + sum(n for _, _, n in tal[o]["bottom"])
        named = list(tal[o]["lib_named"])
        opp_take_top, rest = [], []
        for nid in opp_new_unl:
            nm = new[nid][0]
            hit = None
            for j, x in enumerate(named):
                if x[2] == nm:
                    hit = j
                    break
            if hit is not None and new[nid][1] == "Graveyard":
                opp_take_top.append((nid, named.pop(hit)))
            else:
                rest.append(nid)
        if named:
            ok = False
            why.append("opponent: %d library cards named by lines not seen" % len(named))
        opp_bounce, gone_rest = [], list(opp_gone_unl)
        for i, r, nm, hid in bounces:
            for g in gone_rest:
                if gone[g][0] == nm:
                    opp_bounce.append((i, r, g, hid))
                    gone_rest.remove(g)
                    break
        to_lib_o = any((c.has("self_to_library") or c.has("all_to_library")) for _, c in resolving)
        p2l[o] = gone_rest if to_lib_o else []
        if gone_rest and not to_lib_o:
            ok = False
            why.append("opponent: %d public cards gone unseen" % len(gone_rest))
        pb_causes_o = [c for _, c in resolving if c.has("hand_to_library") and c.actor == o]
        pb_o = sum(st["num"] for c in pb_causes_o for st in c.steps if st["step"] == "hand_to_library")
        dh_o = cc[o][1] - pc[o][1]
        dl_o = cc[o][0] - pc[o][0]
        x = e_o + len(opp_bounce) - h2l_o - pb_o - dh_o  # cards that came out of the hand
        s_o = len(rest) - x
        searches_o = [(pos, c) for pos, c in resolving if search_seat(c) == o]
        extra_o = [c for c in unclaimed if search_seat(c) == o]
        if x < 0 or s_o < 0 or s_o > len(searches_o) + len(extra_o):
            ok = False
            why.append("opponent: hand %d→%d, %d public cards appeared unseen, %d draws" % (
                pc[o][1], cc[o][1], len(rest), e_o))
        elif dl_o != -e_o - len(opp_take_top) - s_o + h2l_o + pb_o + len(p2l[o]):
            ok = False
            why.append("opponent: library %d→%d unexplained" % (pc[o][0], cc[o][0]))
        opp_search = []
        if ok or force:
            s_o = max(0, min(s_o, len(rest)))
            cands = sorted(rest, key=lambda i: (i in tal[o]["hand_ids"], new[i][1] != "Battlefield", i))
            opp_search = cands[:s_o]
            pool = [c for _, c in searches_o] + extra_o
            for nid, c in zip(opp_search, pool):
                found_for[id(c)] = (o, nid, None)
                if c in extra_o:
                    resolving.append((b, c))
        opp_from_hand = [i for i in rest if i not in opp_search]

        if not ok and not force:
            return None
        if not ok:
            self.uninterpreted.append("snapshots %d→%d: %s" % (a + 1, b + 1, "; ".join(why)))

        # ── Ops, keyed by record index ──
        for s in sorted(deal, key=lambda s: _letter_order(self.letter[s])):
            ids = hand_new_unl[:7] if s == u else [None] * 7
            for hid in ids:
                op(ib, 0, "draw", s, hand_id=hid, cause="deal", lines=[])
        used_hand_new = set(hid for hid in (hand_new_unl[:7] if u in deal else []))
        avail_new = [i for i in hand_new_unl if i not in used_hand_new]
        avail_gone = list(hand_gone_unl)
        for s in self.seats:
            t = tal[s]
            for i, r in t["mull"]:
                if s == u:
                    ret, avail_gone = avail_gone[:7], avail_gone[7:]
                    drawn, avail_new = avail_new[:7], avail_new[7:]
                else:
                    ret, drawn = None, [None] * 7
                op(i, 0, "mulligan_return", s, hand_ids=ret, lines=[r["line"]])
                op(i, 1, "shuffle", s, cause="mulligan", lines=[r["line"]])
                for hid in drawn:
                    op(i, 2, "draw", s, hand_id=hid, cause="mulligan", lines=[r["line"]])
            for i, r, n in t["bottom"]:
                for _ in range(n):
                    hid = avail_gone.pop(0) if s == u and avail_gone else None
                    op(i, 0, "bottom", s, hand_id=hid, lines=[r["line"]])
            for i, r, n in t["draws"]:
                src = r["parsed"].get("source")
                cause = "draw" if not src else "draw with %s" % src["card"]["name"]
                for _ in range(n):
                    hid = avail_new.pop(0) if s == u and avail_new else None
                    op(i, 0, "draw", s, hand_id=hid, cause=cause, lines=[r["line"]])
            for i, r in t["shuffle"]:
                op(i, 0, "shuffle", s, cause="shuffle line", lines=[r["line"]])
        # The user's library views at every snapshot of the window.
        for pos in range(a + 1, b + 1):
            view = self.user_lib_view(pos)
            before = set(i for i, _ in self.user_lib_view(pos - 1))
            if view and set(i for i, _ in view) != before:
                op(self.snaps[pos][0], 0, "look", u, view=view, library=self.counts(pos)[u][0],
                   snapshot=pos + 1, lines=[])
        def naming(*ids):
            """The record lines of the window that name one of these card ids."""
            return [r["line"] for _, r in lines if any(c["card_id"] in ids for c in r["parsed"]["cards"])]

        # The user's links.
        for nid, gid in sorted(links.items()):
            nv, gv = new[nid], gone[gid]
            key = first_pos_with(nid)
            if nv[2] != u:
                op(key, 1, "relink", nv[2], new_id=nid, gone_id=gid)
                continue
            if gv[1] == "Hand" and nv[1] in PUBLIC:
                op(key, 1, "hand_out", u, hand_id=gid, new_id=nid, name=nv[0], to=nv[1], lines=naming(nid, gid))
            elif gv[1] in PUBLIC and nv[1] == "Hand":
                op(key, 1, "hand_in", u, gone_id=gid, hand_id=nid, name=nv[0], lines=naming(nid, gid))
            elif gv[1] == "Library" and nv[1] == "Hand":
                op(key, 1, "take_viewed", u, lib_id=gid, hand_id=nid, name=nv[0], to="Hand",
                   lines=naming(nid, gid))
            elif gv[1] in PUBLIC and nv[1] in PUBLIC:
                op(key, 1, "relink", u, new_id=nid, gone_id=gid)
        for nid, gid, (i, r, nm, lid) in user_take_top:
            op(i, 0, "take_top", u, lib_id=gid or lid, new_id=nid, name=nm, to=new[nid][1], lines=[r["line"]])
        # The opponent's public cards out of the hand and of the library, and bounces.
        for nid in opp_from_hand:
            line = None
            for i, r in lines:
                p = r["parsed"]
                if p.get("card") and p["card"]["card"]["card_id"] == nid:
                    line = (i, r)
                    break
            key = line[0] if line else first_pos_with(nid)
            op(key, 1, "hand_out", o, new_id=nid, name=new[nid][0], to=new[nid][1],
               lines=[line[1]["line"]] if line else [])
        for nid, (i, r, nm, lid) in opp_take_top:
            op(i, 0, "take_top", o, new_id=nid, name=nm, to="Graveyard", lines=[r["line"]])
        for i, r, g, hid in opp_bounce:
            op(i, 0, "hand_in", o, gone_id=g, hand_id=None, name=gone[g][0], lines=[r["line"]])
        for g in gone_rest if not p2l[o] else []:
            op(ib, 1, "hand_in", o, gone_id=g, hand_id=None, name=gone[g][0], lines=[], note="unexplained")
        # Resolutions.
        for pos, c in resolving:
            key = self.snaps[pos][0]
            seat = search_seat(c)
            for st in c.steps:
                k = st["step"]
                if k == "search":
                    if seat is None:
                        continue
                    f = found_for.get(id(c))
                    if f is not None:
                        s, nid, gid = f
                        op(key, 2, "search", s, new_id=nid, lib_id=gid, name=new[nid][0], to=new[nid][1],
                           cause=c.source, lines=[c.line_no])
                    else:
                        op(key, 2, "search_fail", seat, cause=c.source, lines=[c.line_no])
                        if st["nonmandatory"] and not st["optional"]:
                            continue
                    if st["shuffle"]:
                        op(key, 2, "shuffle", seat, cause="%s (search)" % c.source, lines=[c.line_no])
                elif k == "self_to_library":
                    sid = claims.get(id(c))
                    seat_c = c.actor
                    if sid in p2l.get(seat_c, []):
                        op(key, 2, "public_to_library", seat_c, gone_id=sid, name=gone[sid][0], position="top",
                           lines=[c.line_no])
                        p2l[seat_c] = [g for g in p2l[seat_c] if g != sid]
                    if st["shuffle"]:
                        op(key, 2, "shuffle", seat_c, cause="%s (into its library)" % c.source, lines=[c.line_no])
                elif k == "hand_to_library":
                    s = c.actor
                    ids = avail_gone[:st["num"]] if s == u else None
                    if s == u:
                        avail_gone = avail_gone[st["num"]:]
                    op(key, 2, "put_back", s, hand_ids=ids, n=st["num"], bottom=st["bottom"], cause=c.source,
                       lines=[c.line_no])
                elif k == "shuffle":
                    op(key, 2, "shuffle", c.actor, cause=c.source, lines=[c.line_no])
                elif k == "dig":
                    if st["rest_bottom"]:
                        op(key, 3, "dig_rest", c.actor, cause_obj=c, random=st["random"], lines=[c.line_no])
                elif k == "all_to_library":
                    for s in self.seats:
                        gl = [g for g in p2l.get(s, []) if gone[g][1] in st["origin"]]
                        for g in gl:
                            op(key, 2, "public_to_library", s, gone_id=g, name=gone[g][0],
                               position="bottom" if st["bottom"] else "top", lines=[c.line_no])
                        if gl and st["random"]:
                            op(key, 2, "random_order", s, gone_ids=gl, cause=c.source, lines=[c.line_no])
                        if st["shuffle"]:
                            op(key, 2, "shuffle", s, cause=c.source, lines=[c.line_no])
                        p2l[s] = [g for g in p2l.get(s, []) if g not in gl]
        ops.sort(key=lambda d: d["key"])
        return {"ops": ops, "new_causes": new_causes, "resolved": [c for _, c in resolving],
                "cancelled": cancelled, "choice": choice, "claims": claims, "deal": deal, "a": a, "b": b,
                "new": new, "gone": gone, "lines": lines}

    # ── applying a window ──

    def event(self, kind, seat, plan, **kw):
        e = {"kind": kind, "seat": self.letter[seat], "snapshot": plan["b"] + 1}
        e.update(kw)
        self.timeline.append(e)
        return e

    def hand_slot_by_name(self, seat, name, line):
        """The opponent's hand card a public card of this name came from: a known card of that
        name in the hand, else the hand's earliest unnamed card, which takes the name."""
        hand = self.hands[seat]
        for s in hand:
            if s.name == name:
                return s
        for s in hand:
            if s.name is None:
                s.name, s.named_by = name, line
                return s
        self.conflicts.append("line %s: %s's %s came out of a hand with no unnamed card left" % (
            line, self.pseudo(seat), name))
        return hand[-1] if hand else None

    def apply(self, plan, b):
        for c in plan["new_causes"]:
            self.causes.append(c)
        for c in self.causes:
            if id(c) in plan["cancelled"]:
                c.state = "cancelled"
            if id(c) in plan["choice"]:
                c.choice = plan["choice"][id(c)]
            sid = plan["claims"].get(id(c))
            if sid is not None and c.stack_id is None:
                c.stack_id = sid
                self.claimed.add(sid)
        for s in plan["deal"]:
            self.dealt.add(s)
        new, gone = plan["new"], plan["gone"]
        u = self.local
        for d in plan["ops"]:
            k, seat = d["op"], d["seat"]
            lib, hand = self.libs[seat], self.hands[seat]
            lines = d.get("lines", [])
            if k == "draw":
                slot = lib.take_top()
                if slot is None:
                    self.conflicts.append("snapshot %d: %s draws from an empty library" % (b + 1, self.pseudo(seat)))
                    continue
                if d.get("hand_id") is not None:
                    nm = new[d["hand_id"]][0]
                    self._name(slot, nm, lines)
                    self.hand_by_id[d["hand_id"]] = slot
                slot.lib_id = None
                hand.append(slot)
                self.event("draw", seat, plan, slot=slot, cause=d["cause"], lines=lines,
                           ids=[d["hand_id"]] if d.get("hand_id") else [])
            elif k == "mulligan_return":
                if seat == u:
                    slots = [self.hand_by_id.pop(h) for h in d["hand_ids"] if h in self.hand_by_id]
                else:
                    slots = list(hand)
                for s in slots:
                    hand.remove(s)
                lib.rest += len(slots)
                self.event("mulligan_return", seat, plan, slots=slots, lines=lines)
            elif k == "shuffle":
                lib.shuffle()
                e = {"kind": "shuffle", "seat": self.letter[seat], "seat_index": lib.epoch, "epoch": lib.epoch,
                     "cause": d["cause"], "lines": lines, "snapshot": plan["b"] + 1}
                self.outcomes.append(e)
                if d["cause"] == "mulligan":
                    self._mull_shuffles[seat].append(e)
                self.event("shuffle", seat, plan, epoch=lib.epoch, cause=d["cause"], lines=lines)
            elif k == "bottom":
                if seat == u and d.get("hand_id") in self.hand_by_id:
                    slot = self.hand_by_id.pop(d["hand_id"])
                else:
                    unnamed = [s for s in hand if s.name is None]
                    slot = (unnamed or hand)[-1]
                    if seat != u:
                        self.assumptions.append("line %s: the card %s put on the bottom after the mulligan is "
                                                "taken to be an unseen one" % (lines[0] if lines else "?",
                                                                               self.pseudo(seat)))
                hand.remove(slot)
                lib.bottom.append(slot)
                self.event("bottom", seat, plan, slot=slot, lines=lines,
                           ids=[d["hand_id"]] if d.get("hand_id") else [])
            elif k == "put_back":
                if seat == u and d.get("hand_ids"):
                    slots = [self.hand_by_id.pop(h) for h in d["hand_ids"] if h in self.hand_by_id]
                else:
                    unnamed = [s for s in hand if s.name is None]
                    slots = (unnamed[-d["n"]:] if len(unnamed) >= d["n"] else hand[-d["n"]:])
                    self.assumptions.append("line %s: the %d card(s) %s put back with %s are taken to be its "
                                            "latest unseen ones" % (lines[0] if lines else "?", d["n"],
                                                                    self.pseudo(seat), d["cause"]))
                for s in slots:
                    hand.remove(s)
                if d.get("bottom"):
                    lib.bottom.extend(slots)
                else:
                    lib.top[0:0] = slots
                self.event("put_back", seat, plan, slots=slots, position="bottom" if d.get("bottom") else "top",
                           cause=d["cause"], lines=lines)
            elif k == "look":
                self._look(seat, d, plan)
            elif k == "take_viewed":
                slot = self._lib_slot(lib, d["lib_id"], d["name"])
                k_top = self._view_k(seat)
                self._name(slot, d["name"], lines)
                slot.lib_id = None
                hand.append(slot)
                self.hand_by_id[d["hand_id"]] = slot
                self.event("take_from_top", seat, plan, slot=slot, k=k_top, to="Hand", lines=lines,
                           ids=[d["lib_id"], d["hand_id"]])
            elif k == "take_top":
                slot = None
                if d.get("lib_id") is not None:
                    for s in lib.top:
                        if s.lib_id == d["lib_id"]:
                            slot = s
                            break
                if slot is not None:
                    lib.top.remove(slot)
                else:
                    slot = lib.take_top()
                if slot is None:
                    continue
                self._name(slot, d["name"], lines)
                slot.lib_id = None
                self.pub[d["new_id"]] = slot
                self.event("take_top", seat, plan, slot=slot, to=d["to"], lines=lines, ids=[d["new_id"]])
            elif k == "search":
                slot = None
                if d.get("lib_id") is not None:
                    for s in lib.top + lib.bottom:
                        if s.lib_id == d["lib_id"]:
                            slot = s
                            break
                    if slot is not None:
                        lib.remove(slot)
                if slot is None:
                    slot = lib.take_deep(d["name"])
                if slot is None:
                    self.conflicts.append("snapshot %d: %s's search finds nothing to take" % (b + 1, d["name"]))
                    continue
                self._name(slot, d["name"], lines)
                slot.lib_id = None
                self.pub[d["new_id"]] = slot
                self.event("search", seat, plan, slot=slot, to=d["to"], cause=d["cause"], lines=lines,
                           ids=[d["new_id"]])
            elif k == "search_fail":
                self.event("search_fail", seat, plan, cause=d["cause"], lines=lines)
            elif k == "hand_out":
                if seat == u:
                    slot = self.hand_by_id.pop(d["hand_id"], None)
                    if slot is None:
                        slot = lib.new_slot(("public",), d["name"])
                    elif slot in hand:
                        hand.remove(slot)
                else:
                    slot = self.hand_slot_by_name(seat, d["name"], lines[0] if lines else None)
                    if slot is not None:
                        hand.remove(slot)
                        if slot.named_by is None:
                            slot.named_by = lines[0] if lines else "snapshot %d" % (b + 1)
                self.pub[d["new_id"]] = slot
                self.event("hand_out", seat, plan, slot=slot, to=d["to"], lines=lines, ids=[d["new_id"]])
            elif k == "hand_in":
                slot = self.pub.pop(d["gone_id"], None)
                if slot is None:
                    slot = lib.new_slot(("public",), d["name"])
                self._name(slot, d["name"], lines)
                hand.append(slot)
                if seat == u and d.get("hand_id") is not None:
                    self.hand_by_id[d["hand_id"]] = slot
                self.event("hand_in", seat, plan, slot=slot, lines=lines,
                           ids=[x for x in (d["gone_id"], d.get("hand_id")) if x is not None],
                           **({"note": d["note"]} if d.get("note") else {}))
            elif k == "relink":
                slot = self.pub.pop(d["gone_id"], None)
                if slot is not None:
                    self.pub[d["new_id"]] = slot
            elif k == "public_to_library":
                slot = self.pub.pop(d["gone_id"], None)
                if slot is None:
                    slot = lib.new_slot(("public",), d["name"])
                if d["position"] == "bottom":
                    lib.bottom.append(slot)
                else:
                    lib.top.insert(0, slot)
                self.event("public_to_library", seat, plan, slot=slot, position=d["position"], lines=lines,
                           ids=[d["gone_id"]])
            elif k == "random_order":
                e = {"kind": "random_order", "seat": self.letter[seat], "cards_slots":
                     [self.pub.get(g) for g in d["gone_ids"]], "cause": d["cause"], "lines": lines,
                     "snapshot": plan["b"] + 1, "order": None}
                self.outcomes.append(e)
                self.unknowns.append("line %s: the random order %s's %d card(s) went to the bottom in (%s) is "
                                     "not in the record" % (lines[0] if lines else "?", self.pseudo(seat),
                                                            len(d["gone_ids"]), d["cause"]))
            elif k == "dig_rest":
                c = d["cause_obj"]
                view = c.view or []
                rest = [s for s in view if s in lib.top]
                for s in rest:
                    lib.top.remove(s)
                    s.lib_id = None
                lib.bottom.extend(rest)
                self.event("top_to_bottom", seat, plan, slots=rest, random=d["random"], cause=c.source,
                           lines=lines)
                if d["random"] and rest:
                    self.outcomes.append({"kind": "random_order", "seat": self.letter[seat], "cards_slots": rest,
                                          "cause": c.source, "lines": lines, "snapshot": plan["b"] + 1,
                                          "order": None})
                    self.unknowns.append("line %s: the random order of the %d card(s) %s put on the bottom "
                                         "with %s is not in the record (the engine draws it from its "
                                         "generator)" % (lines[0] if lines else "?", len(rest),
                                                         self.pseudo(seat), c.source))
        for c in plan["resolved"]:
            c.state = "resolved"

    def _name(self, slot, name, lines):
        if slot.name is None:
            slot.name = name
            slot.named_by = lines[0] if lines else None
        elif slot.name != name:
            self.conflicts.append("%s: slot %s is %s, the record says %s" % (
                "line %s" % lines[0] if lines else "a snapshot", slot.label, slot.name, name))

    def _lib_slot(self, lib, lib_id, name):
        for s in lib.top + lib.bottom:
            if s.lib_id == lib_id:
                lib.remove(s)
                return s
        return lib.take_deep(name)

    def _view_k(self, seat):
        for c in reversed(self.causes):
            if c.actor == seat and c.view:
                return len(c.view)
        return None

    def _look(self, seat, d, plan):
        """A library view of the user's: the whole library (a search: nothing to place) or its
        top k cards, which become the next k slots, the ones already known matched by id or
        name and the rest named in the view's listed order (the snapshot lists a library by id,
        not by position: their order among themselves is not in the record)."""
        lib = self.libs[seat]
        view, size = d["view"], d["library"]
        if len(view) >= size:
            return
        k = len(view)
        lib.materialize(k)
        top = lib.top[:k]
        left = list(view)
        for s in top:
            for x in left:
                if s.lib_id == x[0]:
                    left.remove(x)
                    break
        for s in top:
            if s.lib_id is None and s.name is not None:
                for x in left:
                    if x[1] == s.name:
                        s.lib_id = x[0]
                        left.remove(x)
                        break
        free = [s for s in top if s.lib_id is None and s.name is None]
        if len(free) > 1:
            self.assumptions.append("snapshot %d: the order of %d cards among the top %d of %s's library is not "
                                    "in the record; taken in the snapshot's listing order" % (
                                        d["snapshot"], len(free), k, self.pseudo(seat)))
        for s, x in zip(free, left):
            s.lib_id, s.name = x[0], x[1]
            s.named_by = "snapshot %d" % d["snapshot"]
        for s in top:
            if s.lib_id is None and left:
                self.conflicts.append("snapshot %d: the top %d of %s's library do not match the view" % (
                    d["snapshot"], k, self.pseudo(seat)))
                break
        for c in reversed(self.causes):
            if c.state == "pending" and c.actor == seat and c.has("dig"):
                c.view = list(top)
                break
        self.event("look", seat, plan, slots=list(top), k=k, lines=[], ids=[x[0] for x in view])

    # ── the setup file ──

    def build(self):
        h = self.header
        u, o = self.local, self.opp
        lu, lo = self.letter[u], self.letter[o]
        reasons = []
        seen_missing = []
        # Vocab membership is judged against the live vocab (`src/card_vocab.h` now), not the
        # game file's `vocab` flags (the vocab when the file was written).
        for cid, c in h["cards"].items():
            status = self.vocab.status(self.alias.get(c["name"], c["name"])) if c["name"] else None
            if status == "missing" and ({"text", "snapshot"} & set(c["seen_in"])):
                seen_missing.append(c["name"])
            if status is None and ({"text"} & set(c["seen_in"])):
                reasons.append("catalog %s seen in a line has no name" % cid)
        for n in sorted(set(seen_missing)):
            reasons.append("%s was seen in play and is not in the vocab" % n)
        if not h.get("deck"):
            reasons.append("no deck record for the user")

        # The user's deck, with substitutions.
        subs = []
        main, side = [], []
        missing_seen = set(seen_missing)
        for part, entries in self._user_deck_parts():
            out = main if part == "main" else side
            for nm, cid, qty in entries:
                if nm and self.vocab.has_card(nm):
                    out.append({"name": nm, "count": qty})
                    continue
                seen = nm in missing_seen
                subs.append({"name": nm, "catalog_id": cid, "count": qty, "part": part,
                             "seen": seen, "stand_in": None if seen else STAND_IN})
                if seen:
                    # Kept under its own name: the game is not convertible, the rest still holds.
                    out.append({"name": nm, "count": qty, "not_in_vocab": True})
                else:
                    out.append({"name": STAND_IN, "count": qty, "stands_in_for": nm})
        n_main = sum(e["count"] for e in main)
        if n_main != self.deck_size[u]:
            reasons.append("the user's main deck has %d cards, the game's library %d" % (n_main, self.deck_size[u]))
        user_deck = collections.Counter()
        for e in main:
            user_deck[e["name"]] += e["count"]

        # Name every opponent slot; count known vs invented.
        all_opp = self._all_slots(o)
        known = [s for s in all_opp if s.name is not None]
        opp_deck = collections.Counter(s.name for s in known)
        n_opp = self.deck_size[o]
        n_known = sum(opp_deck.values())
        if n_known > n_opp:
            reasons.append("the opponent shows %d distinct cards, more than its %d-card library" % (n_known, n_opp))
        opp_deck[PADDING_CARD] += max(0, n_opp - n_known)
        for s in all_opp:
            if s.name is None:
                s.invented = True
                s.name = PADDING_CARD
            else:
                s.invented = False
        for s in self._all_slots(u):
            s.invented = False

        def slot_json(s):
            d = {"name": s.name, "slot": s.label}
            if getattr(s, "invented", False):
                d["invented"] = True
            return d

        initial = {}
        for seat, deck in ((u, user_deck), (o, opp_deck)):
            rec0 = self.libs[seat].records[0]
            order = [slot_json(s) for s in rec0]
            left = collections.Counter(deck)
            for s in rec0:
                left[s.name] -= 1
            bad = [n for n, c in left.items() if c < 0]
            if bad:
                self.conflicts.append("seat %s: the opening order takes more %s than the deck has" % (
                    self.letter[seat], ", ".join(bad)))
            fill_order = [e["name"] for e in main] if seat == u else (
                sorted(n for n in left if n != PADDING_CARD) + [PADDING_CARD])
            done = set()
            for nm in fill_order:
                if nm in done:
                    continue
                done.add(nm)
                for _ in range(max(0, left[nm])):
                    d = {"name": nm, "slot": None}
                    if seat == o and nm == PADDING_CARD:
                        d["invented"] = True
                    order.append(d)
            initial[self.letter[seat]] = order

        # Shuffles and random outcomes, in the engine's order.
        shuffles = []
        pregame, game = [], []
        for e in self.outcomes:
            (pregame if e.get("cause") == "mulligan" else game).append(e)
        pregame = self._engine_mulligan_order(pregame)
        outcomes = []
        for e in pregame + game:
            if e["kind"] == "shuffle":
                seat = u if e["seat"] == lu else o
                tops = [slot_json(s) for s in self.libs[seat].records[e["epoch"]]]
                d = {"kind": "shuffle", "index": len(shuffles), "seat": e["seat"], "seat_index": e["seat_index"],
                     "cause": e["cause"], "lines": e["lines"], "snapshot": e["snapshot"], "tops": tops}
                shuffles.append(d)
                outcomes.append({"kind": "shuffle", "seat": e["seat"], "shuffle": d["index"],
                                 "top": [t["name"] for t in tops]})
            else:
                outcomes.append({"kind": "random_order", "seat": e["seat"], "cause": e["cause"], "lines": e["lines"],
                                 "snapshot": e["snapshot"],
                                 "cards": [s.name if s else None for s in e["cards_slots"]], "order": None})

        timeline = []
        epoch_to_shuffle = {(d["seat"], d["seat_index"]): d["index"] for d in shuffles}
        for i, e in enumerate(self.timeline):
            d = {"seq": i}
            for k, v in e.items():
                if k == "slot":
                    d["card"] = v.name if v else None
                    d["slot"] = v.label if v else None
                    if v is not None and getattr(v, "invented", False):
                        d["invented"] = True
                elif k == "slots":
                    d["cards"] = [s.name for s in v]
                    d["slots"] = [s.label for s in v]
                else:
                    d[k] = v
            if e["kind"] == "shuffle":
                d["shuffle"] = epoch_to_shuffle.get((e["seat"], e["epoch"]))
            timeline.append(d)

        opp_known_list = sorted(collections.Counter(s.name for s in known).items())
        seats = {}
        for p in h["players"]:
            seats[self.letter[p["seat"]]] = {"mtgo_seat": p["seat"], "name": p["name"], "user": p["local"],
                                            "plays_first": p["seat"] == self.first}
        n_shuffles = {lu: sum(1 for d in shuffles if d["seat"] == lu), lo: sum(1 for d in shuffles if d["seat"] == lo)}
        opp_main = [{"name": n, "count": c} for n, c in sorted(opp_deck.items()) if n != PADDING_CARD]
        if opp_deck[PADDING_CARD]:
            opp_main.append({"name": PADDING_CARD, "count": opp_deck[PADDING_CARD], "invented": True})
        self._notes()
        setup = {
            "kind": "setup", "format": FORMAT, "version": VERSION,
            "game": {"game_id": h["game_id"], "match_id": h["match_id"], "game_number": h["game_number"],
                     "turns": h["turns"], "result": h["result"]},
            "seats": seats, "user_seat": lu,
            "convertible": not reasons, "reasons": reasons,
            "decks": {
                lu: {"main": main, "sideboard": side, "substitutions": subs},
                lo: {"main": opp_main, "sideboard": [], "known": n_known, "invented": max(0, n_opp - n_known),
                     "known_cards": [{"name": n, "count": c} for n, c in opp_known_list],
                     "padding_card": PADDING_CARD},
            },
            "initial_order": initial,
            "opening_hands": {letter: [x["name"] for x in order[:7]] for letter, order in initial.items()},
            "shuffles": shuffles,
            "random_outcomes": outcomes,
            "shuffle_counts": n_shuffles,
            "timeline": timeline,
            "checks": {"windows": self.windows, "unsettled_snapshots": sorted(set(self.unsettled))},
            "assumptions": self.assumptions,
            "unknowns": self.unknowns,
            "uninterpreted": self.uninterpreted,
            "conflicts": self.conflicts,
        }
        setup["engine"] = engine_inputs(setup, self.vocab)
        return setup

    def _user_deck_parts(self):
        """[("main", [(name, catalog id, count)]), ("sideboard", …)]. The deck record is the
        registered list (in a game after sideboarding too); when the first snapshot shows the
        user's Sideboard zone, the main deck is the registered 75 minus those cards."""
        deck = self.header.get("deck") or {"main": [], "sideboard": []}
        reg = collections.OrderedDict()
        for part in ("main", "sideboard"):
            for e in deck[part]:
                key = e["name"] or "#%d" % e["catalog_id"]
                if key not in reg:
                    reg[key] = [e["catalog_id"], 0, 0]
                reg[key][1 if part == "main" else 2] += e["quantity"]
        sb = collections.Counter()
        for c in self.snaps[0][1]["cards"]:
            if c[2] == "Sideboard" and c[4] == self.local:
                sb[self.name(c[1]) or "#%d" % c[1]] += 1
        if not sb:
            return [(part, [(e["name"], e["catalog_id"], e["quantity"]) for e in deck[part]])
                    for part in ("main", "sideboard")]
        main, side = [], []
        for key, (cid, m, s) in reg.items():
            total = m + s
            in_sb = min(sb.get(key, 0), total)
            if total - in_sb:
                main.append((key, cid, total - in_sb))
            if in_sb:
                side.append((key, cid, in_sb))
        moved = [(k, (m + s - min(sb.get(k, 0), m + s)) - m) for k, (cid, m, s) in reg.items()]
        moved = [(k, d) for k, d in moved if d]
        if moved:
            self.assumptions.append("the deck record is the registered list; the main deck is it minus the user's "
                                    "Sideboard zone at the first snapshot (sideboarded: %s)" % "; ".join(
                                        "%s %+d" % kd for kd in moved))
        return [("main", main), ("sideboard", side)]

    def _all_slots(self, seat):
        seen, out = set(), []
        lib = self.libs[seat]
        pools = [s for rec in lib.records.values() for s in rec] + lib.top + lib.bottom + self.hands[seat]
        pools += [s for s in self.pub.values() if s is not None and s.seat == self.letter[seat]]
        for e in self.timeline:
            for s in ([e.get("slot")] if e.get("slot") else []) + list(e.get("slots", [])):
                if s is not None and s.seat == self.letter[seat]:
                    pools.append(s)
        for s in pools:
            if id(s) not in seen:
                seen.add(id(s))
                out.append(s)
        return out

    def _engine_mulligan_order(self, pregame):
        """The mulligan shuffles in the order the engine takes them (`pregame_mull_decide`,
        src/game_driver.cpp): rounds of decisions, the first seat (A) first; a seat that kept
        no longer decides."""
        by = {"A": [e for e in pregame if e["seat"] == "A"], "B": [e for e in pregame if e["seat"] == "B"]}
        out = []
        r = 0
        while r < max(len(by["A"]), len(by["B"])):
            for letter in ("A", "B"):
                if r < len(by[letter]):
                    out.append(by[letter][r])
            r += 1
        return out

    def _notes(self):
        o = self.opp
        self.assumptions.insert(0, "the opponent's seen cards are placed in its hand by the earliest unnamed card "
                                   "there when each first comes out of the hand (an opening-hand card before a "
                                   "drawn one); a card of a name already known to be in its hand (one returned "
                                   "to it) is taken to be that card")
        self.assumptions.insert(1, "cards drawn together (a mulligan's seven, a draw of several) were drawn in "
                                   "the order of their new hand ids")
        self.assumptions.insert(2, "every opponent card never seen is a %s (invented): the %d it held or drew "
                                   "unseen and the rest of its library" % (
                                       PADDING_CARD, sum(1 for s in self._all_slots(o) if getattr(s, "invented", False))))
        self.assumptions.insert(3, "the library order below the cards a game reached is the decklist order "
                                   "(the opening order) or left to the generator (after a shuffle)")


# ── The simulator ───────────────────────────────────────────────────────────────────────────────


def simulate(setup, header, records):
    """Play the setup's libraries forward from its initial orders, shuffle tops and timeline only,
    and compare with the game's snapshots: both players' hand and library counts, the user's
    hand by name, and the user's library views (the whole library as a multiset, or its top k).
    Returns (mismatches, checked snapshots, skipped snapshots)."""
    names = {int(k): v["name"] for k, v in header["cards"].items()}

    def name(cid):
        return names.get(cid) or names.get(cid - 1)

    letter = {v["mtgo_seat"]: k for k, v in setup["seats"].items()}
    user = setup["user_seat"]
    user_seat = setup["seats"][user]["mtgo_seat"]
    lib = {k: [x["name"] for x in v] for k, v in setup["initial_order"].items()}
    hand = {k: [] for k in lib}
    shuffles = setup["shuffles"]
    events = sorted(setup["timeline"], key=lambda e: (e["snapshot"], e["seq"]))
    unsettled = set(setup["checks"]["unsettled_snapshots"])
    bad = []
    snaps = [r for r in records if r["kind"] == "snapshot"]
    ei = 0
    checked = skipped = 0

    def fail(e, what):
        bad.append("snapshot %d (event %s %s %s): %s" % (e["snapshot"], e["seq"], e["seat"], e["kind"], what))

    def remove_name(lst, nm, deepest=False):
        idxs = [i for i, x in enumerate(lst) if x == nm]
        if not idxs:
            return False
        del lst[idxs[-1] if deepest else idxs[0]]
        return True

    for n, snap in enumerate(snaps, 1):
        while ei < len(events) and events[ei]["snapshot"] <= n:
            e = events[ei]
            ei += 1
            s, k = e["seat"], e["kind"]
            L, H = lib[s], hand[s]
            if k == "draw":
                if not L:
                    fail(e, "draw from an empty library")
                    continue
                c = L.pop(0)
                if c != e["card"]:
                    fail(e, "drew %s, the record says %s" % (c, e["card"]))
                H.append(c)
            elif k == "mulligan_return":
                for c in e["cards"]:
                    if not remove_name(H, c):
                        fail(e, "%s not in hand" % c)
                L[0:0] = e["cards"]
            elif k == "shuffle":
                d = shuffles[e["shuffle"]]
                tops = [t["name"] for t in d["tops"]]
                rest = list(L)
                for c in tops:
                    if not remove_name(rest, c):
                        fail(e, "shuffle %d: %s is not in the library" % (d["index"], c))
                lib[s] = L = tops + rest
            elif k in ("bottom", "put_back"):
                cs = e.get("cards") or [e["card"]]
                for c in cs:
                    if not remove_name(H, c):
                        fail(e, "%s not in hand" % c)
                if k == "bottom" or e.get("position") == "bottom":
                    L.extend(cs)
                else:
                    L[0:0] = cs
            elif k == "look":
                top = L[:e["k"]]
                if sorted(top) != sorted(e["cards"]):
                    fail(e, "top %d are %s, the view shows %s" % (e["k"], top, e["cards"]))
            elif k == "take_from_top":
                kk = e.get("k") or len(L)
                if e["card"] not in L[:kk]:
                    fail(e, "%s is not in the top %d" % (e["card"], kk))
                    remove_name(L, e["card"])
                else:
                    del L[L[:kk].index(e["card"])]
                if e.get("to") == "Hand":
                    H.append(e["card"])
            elif k == "take_top":
                if not L or L[0] != e["card"]:
                    fail(e, "top card is %s, the record says %s" % (L[0] if L else None, e["card"]))
                    remove_name(L, e["card"])
                else:
                    L.pop(0)
            elif k == "search":
                if not remove_name(L, e["card"], deepest=True):
                    fail(e, "%s is not in the library" % e["card"])
            elif k == "top_to_bottom":
                for c in e["cards"]:
                    if not remove_name(L, c):
                        fail(e, "%s not in the library" % c)
                L.extend(e["cards"])
            elif k == "hand_out":
                if not remove_name(H, e["card"]):
                    fail(e, "%s is not in hand" % e["card"])
            elif k == "hand_in":
                H.append(e["card"])
            elif k == "public_to_library":
                if e["position"] == "bottom":
                    L.append(e["card"])
                else:
                    L.insert(0, e["card"])
        if n in unsettled:
            skipped += 1
            continue
        checked += 1
        for p in snap["players"]:
            s = letter[p["seat"]]
            if len(lib[s]) != p["library"] or len(hand[s]) != p["hand"]:
                bad.append("snapshot %d: seat %s library %d hand %d, simulated %d / %d" % (
                    n, s, p["library"], p["hand"], len(lib[s]), len(hand[s])))
        uh = sorted(name(c[1]) for c in snap["cards"] if c[3] == "Hand" and c[4] == user_seat and c[0] >= 0)
        if uh != sorted(hand[user]):
            bad.append("snapshot %d: user hand %s, simulated %s" % (n, uh, sorted(hand[user])))
        view = sorted(name(c[1]) for c in snap["cards"] if c[3] == "Library" and c[4] == user_seat)
        if view:
            L = lib[user]
            ref = sorted(L) if len(view) >= len(L) else sorted(L[:len(view)])
            if view != ref:
                bad.append("snapshot %d: user library view %s, simulated %s" % (n, view, ref))
    return bad, checked, skipped


# ── Report ───────────────────────────────────────────────────────────────────────────────────────


def report(setup, sim):
    out = []
    g = setup["game"]
    out.append("game %s  match %s g%s  turns %s  convertible: %s" % (
        g["game_id"], g["match_id"], g["game_number"], g["turns"], "yes" if setup["convertible"] else "no"))
    for r in setup["reasons"]:
        out.append("  not convertible: " + r)
    for letter in ("A", "B"):
        s = setup["seats"][letter]
        out.append("seat %s: MTGO seat %d, %s%s%s" % (letter, s["mtgo_seat"], s["name"], " (user)" if s["user"] else "",
                                                     ", plays first" if s["plays_first"] else ""))
    u = setup["user_seat"]
    o = "A" if u == "B" else "B"
    du, do = setup["decks"][u], setup["decks"][o]
    out.append("")
    out.append("user's deck (seat %s): %d main, %d sideboard" % (
        u, sum(e["count"] for e in du["main"]), sum(e["count"] for e in du["sideboard"])))
    for sub in du["substitutions"]:
        out.append("  substitution: %d %s (%s) %s" % (sub["count"], sub["name"], sub["part"],
                                                     "-> %s (never seen)" % sub["stand_in"] if sub["stand_in"]
                                                     else "SEEN: not convertible"))
    out.append("opponent's deck (seat %s): %d known, %d invented (%s)" % (o, do["known"], do["invented"],
                                                                         do["padding_card"]))
    out.append("  known: " + ", ".join("%d %s" % (e["count"], e["name"]) for e in do["known_cards"]))
    for letter in ("A", "B"):
        order = setup["initial_order"][letter]
        reached = [x for x in order if x.get("slot")]
        out.append("")
        out.append("seat %s initial order (%d cards; the first %d reached before its first shuffle):" % (
            letter, len(order), len(reached)))
        out.append("  opening seven: " + "; ".join(_label(x) for x in order[:7]))
        if len(reached) > 7:
            out.append("  then: " + "; ".join(_label(x) for x in reached[7:]))
    out.append("")
    out.append("shuffles (%d), in the engine's order:" % len(setup["shuffles"]))
    for d in setup["shuffles"]:
        out.append("  #%d seat %s (its %d), %s, line %s, snapshot %d: %d on top: %s" % (
            d["index"], d["seat"], d["seat_index"], d["cause"], ",".join(str(x) for x in d["lines"]) or "-",
            d["snapshot"], len(d["tops"]), "; ".join(_label(x) for x in d["tops"]) or "(none)"))
    others = [x for x in setup["random_outcomes"] if x["kind"] != "shuffle"]
    for x in others:
        out.append("  random order seat %s (%s, line %s): %s; order not in the record" % (
            x["seat"], x["cause"], ",".join(str(l) for l in x["lines"]), "; ".join(str(c) for c in x["cards"])))
    out.append("")
    out.append("random outcomes in order: " + "; ".join(
        ("shuffle %s #%d" % (x["seat"], x["shuffle"])) if x["kind"] == "shuffle" else "random order %s" % x["seat"]
        for x in setup["random_outcomes"]))
    out.append("")
    out.append("timeline (library and hand events):")
    for e in setup["timeline"]:
        what = e.get("card") or "; ".join(e.get("cards", [])) or ""
        extra = []
        for k in ("cause", "to", "position", "k"):
            if e.get(k) not in (None, ""):
                extra.append("%s=%s" % (k, e[k]))
        if e["kind"] == "shuffle":
            extra.append("shuffle #%s" % e.get("shuffle"))
        out.append("  s%-4d %s %-17s %s%s%s%s" % (
            e["snapshot"], e["seat"], e["kind"], what, " (invented)" if e.get("invented") else "",
            "  [" + ", ".join(extra) + "]" if extra else "",
            "  lines " + ",".join(str(x) for x in e["lines"]) if e.get("lines") else ""))
    for title, key in (("assumptions", "assumptions"), ("unknowns", "unknowns"),
                       ("uninterpreted", "uninterpreted"), ("conflicts", "conflicts")):
        out.append("")
        out.append("%s (%d):" % (title, len(setup[key])))
        out.extend("  - " + x for x in setup[key])
    bad, checked, skipped = sim
    out.append("")
    out.append("simulator: %d snapshots checked, %d inside multi-snapshot windows skipped, %d mismatches" % (
        checked, skipped, len(bad)))
    out.extend("  " + b for b in bad)
    return out


def _label(x):
    return x["name"] + (" (invented)" if x.get("invented") else "")


def summary(setup, sim):
    do = setup["decks"]["A" if setup["user_seat"] == "B" else "B"]
    bad, checked, skipped = sim
    return ("game %s m%s g%s: convertible %s%s; shuffles %s; opponent known %d invented %d; "
            "uninterpreted %d; conflicts %d; simulator %d checked, %d skipped, %d mismatches" % (
                setup["game"]["game_id"], setup["game"]["match_id"], setup["game"]["game_number"],
                "yes" if setup["convertible"] else "no",
                " (%s)" % "; ".join(setup["reasons"]) if setup["reasons"] else "",
                " ".join("%s=%d" % kv for kv in sorted(setup["shuffle_counts"].items())),
                do["known"], do["invented"], len(setup["uninterpreted"]), len(setup["conflicts"]),
                checked, skipped, len(bad)))


def reconstruct(path, vocab=None):
    """(setup, header, records) of a game file, the simulator's result in
    `setup["checks"]["simulator"]`."""
    header, records = gamefile.read_game(path)
    r = Reconstruction(header, records, vocab)
    r.run()
    setup = r.build()
    setup["game"]["source"] = os.path.basename(path)
    bad, checked, skipped = simulate(setup, header, records)
    setup["checks"]["simulator"] = {"checked": checked, "skipped": skipped, "mismatches": bad}
    return setup, header, records


def _quoted(name):
    return '"' + name.replace("\\", "\\\\").replace('"', '\\"') + '"'


def engine_inputs(setup, vocab):
    """The engine's inputs for a setup (README.md, "The engine's inputs"): per seat the deck file's
    text, its main deck one card per line in `initial_order` (the draw order under --no-shuffle)
    and its sideboard, each card under the vocab's spelling of its name (a double-faced card's
    `A // B` is its front face), and the random script's lines (--random-script, docs/game_running.md):
    `random_outcomes` in their order, the engine taking them one after another and checking each
    against the event it is given to (kind and seat). A random order of fewer than two cards is no
    random event to the engine and is left out."""
    decks = {}
    for letter in ("A", "B"):
        lines = ["1 %s" % vocab.engine_name(x["name"]) for x in setup["initial_order"][letter]]
        lines += ["", "SIDEBOARD:"]
        lines += ["%d %s" % (e["count"], vocab.engine_name(e["name"])) for e in setup["decks"][letter]["sideboard"]]
        decks[letter] = "\n".join(lines) + "\n"
    script = ["# the random outcomes of MTGO game %s, in the engine's order" % setup["game"]["game_id"], "strict"]
    for x in setup["random_outcomes"]:
        if x["kind"] == "shuffle":
            if any(n is None for n in x["top"]):
                raise ValueError("shuffle %d of seat %s has a top card with no name" % (x["shuffle"], x["seat"]))
            script.append(" ".join(["shuffle", x["seat"], "top"] + [_quoted(vocab.engine_name(n)) for n in x["top"]]))
        elif x["kind"] == "random_order":
            if len(x["cards"]) < 2:
                continue
            if x["order"] is None:
                script.append("order %s unrecorded" % x["seat"])
            else:
                script.append(" ".join(["order", x["seat"]] + [_quoted(vocab.engine_name(n)) for n in x["order"]]))
        else:
            raise ValueError("an outcome of an unknown kind: %r" % x["kind"])
    return {"decks": decks, "random_script": script}


def write_engine_inputs(setup, stem):
    """Writes `setup`'s engine inputs under bin/resources/decks/temp/ (git-ignored): the decks
    `<stem>_a.dk`, `<stem>_b.dk` and the random script `<stem>.random`; returns the engine's command
    line (run from bin/)."""
    inputs = setup["engine"]
    temp = os.path.join(cardmod.REPO, "bin", "resources", "decks", "temp")
    os.makedirs(temp, exist_ok=True)
    for letter in ("A", "B"):
        with open(os.path.join(temp, "%s_%s.dk" % (stem, letter.lower())), "w", encoding="utf-8") as f:
            f.write(inputs["decks"][letter])
    with open(os.path.join(temp, stem + ".random"), "w", encoding="utf-8") as f:
        f.write("\n".join(inputs["random_script"]) + "\n")
    return ("cd bin && ./debug/robomage --deck-a temp/%s_a --deck-b temp/%s_b --no-shuffle "
            "--random-script resources/decks/temp/%s.random" % (stem, stem, stem))


def write_setup(path, setup):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(setup, f, ensure_ascii=False, indent=1)
        f.write("\n")
    os.replace(tmp, path)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("game", nargs="+", help="game file(s)")
    ap.add_argument("--out", help="write the setup file (one game only)")
    ap.add_argument("--report", action="store_true", help="print the human-readable account")
    ap.add_argument("--engine", metavar="STEM",
                    help="write the engine's inputs (one game only) under bin/resources/decks/temp/ "
                         "and print the engine's command line")
    args = ap.parse_args(argv)
    if args.out and len(args.game) != 1:
        ap.error("--out takes one game file")
    if args.engine and len(args.game) != 1:
        ap.error("--engine takes one game file")
    vocab = cardmod.Vocab()
    status = 0
    for path in args.game:
        setup, header, records = reconstruct(path, vocab)
        sim = setup["checks"]["simulator"]
        sim = (sim["mismatches"], sim["checked"], sim["skipped"])
        if args.out:
            write_setup(args.out, setup)
        if args.engine:
            print(write_engine_inputs(setup, args.engine))
        if args.report:
            print("\n".join(report(setup, sim)))
        else:
            print(summary(setup, sim))
        if sim[0]:
            status = 1
    return status


if __name__ == "__main__":
    sys.exit(main())
