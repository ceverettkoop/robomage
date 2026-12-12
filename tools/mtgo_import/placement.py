"""Placement by necessity (docs/roadmap.md §5, item 13): which of a player's hand slots each of
its seen cards can have been, from what the record forces, one assignment of them, and each
slot's classification.

The hand is a sequence of events, in record order:

- `draw(key)`: a card enters the hand. A library slot (`slot=True`) is a hand slot to classify; a
  key that an earlier `put_away` made is that card coming back (a put-back card drawn again), a
  key an earlier `leave` made is that card back in the hand (a bounce); a `name` makes it a card
  known by name (bounced, or put on the library by name and drawn).
- `leave(key, name)`: a seen card leaves the hand (played, cast, discarded, pitched, revealed and
  taken). It is one of the cards in the hand at that moment; `key` names it from now on.
- `put_away(key)`: a card leaves the hand unseen into the library (a mulligan's bottom card, a
  put-back); `key` is that card in the library, drawn again by a later `draw(key)`.
- `name_away(key, name)`: a card put away is named in the library (milled, surveilled, searched).
- `mulligan()`: the whole hand goes back into the library, to be shuffled away.
- `reveal(names)`: these cards are in the hand at that moment; as many as the hand holds is the
  whole hand.

A solution chooses, at each `leave` and `put_away`, which card in the hand it was. Any choice that
keeps every later event possible is allowed: the record's counts already agree with the events,
so a choice is ruled out only by names (a seen card cannot be a card known under another name, a
revealed hand must hold exactly what it showed, a card put away and named in the library must be
the card it was) and by time (a card leaves only after it was drawn; a mulligan takes the hand
before any later card). A card is a chain of stays: drawn, perhaps put away and drawn again or
bounced and drawn again, until it leaves for good; its name is the one a `leave`, a reveal or a
`name_away` gives any stay of the chain, and the library slot it was first drawn from holds it.

The feasibility test reduces a state to types: a card in the hand (or put away) is free (no name
yet), named, or, for the classification's queries, the one slot under test with the name it is
required to end with. Free cards are interchangeable for everything that follows, so the state
is small and the test exact.

`solve` makes one assignment in record order, each choice the first by the tie-break that keeps
the rest feasible, then classifies each hand slot: `certain` when no feasible assignment gives it
another name (or none), `assigned` when the assignment named it and others could, `unseen` when
the assignment left it unnamed.
"""

import collections
import sys

FREE = "F"
NONE_TAG = "T-"  # the slot under test, required to end unnamed


def _named(c):
    return "N:" + c


def _tag(v):
    return NONE_TAG if v is None else "T:" + v


def _name_of(t):
    return t[2:] if t.startswith("N:") or t.startswith("T:") else None


class Problem:
    """One player's hand events, in record order. Keys are any hashable objects."""

    def __init__(self):
        self.events = []
        self._away = {}  # put_away key → the index of its event

    def draw(self, key, name=None, slot=True, **info):
        self.events.append({"kind": "in", "key": key, "name": name, "slot": slot and name is None, "info": info})

    def leave(self, key, name, prefer_turn=None, **info):
        self.events.append({"kind": "out", "key": key, "name": name, "prefer_turn": prefer_turn, "info": info})

    def put_away(self, key, **info):
        self._away[key] = len(self.events)
        self.events.append({"kind": "away", "key": key, "info": info})

    def name_away(self, key, name, **info):
        if key in self._away:
            self.events.append({"kind": "named", "key": key, "name": name, "info": info})

    def mulligan(self, **info):
        self.events.append({"kind": "mulligan", "info": info})

    def reveal(self, names, **info):
        self.events.append({"kind": "reveal", "names": list(names), "info": info})


class Stay:
    """A card in the hand during the assignment: its key, its type, the event it came in at."""

    __slots__ = ("key", "type", "t_in", "info")

    def __init__(self, key, type_, t_in, info):
        self.key, self.type, self.t_in, self.info = key, type_, t_in, info


class Solution:
    def __init__(self):
        self.feasible = True
        self.link = {}  # a leave's or put_away's key → the key of the card in the hand it was
        self.names = {}  # root key → name
        self.named_by = {}  # root key → the event info that named it
        self.slots = {}  # hand slot key → {"name", "placement", "alternatives", "info"}
        self.conflicts = []
        self.tie_breaks = []  # (event info, chosen key) where the land rule chose
        self.forced = []  # (event info) where the preferred choice was infeasible
        self.counts = collections.Counter()

    def root(self, key):
        seen = 0
        while key in self.link and seen < 10000:
            key = self.link[key]
            seen += 1
        return key


class _Solver:
    def __init__(self, problem):
        self.p = problem
        self.ev = problem.events
        self.away_idx = dict(problem._away)
        self.memo = {}
        need = 4 * len(self.ev) + 200
        if sys.getrecursionlimit() < need:
            sys.setrecursionlimit(need)

    # ── the abstract state ──

    def _in_type(self, i, e, pending, tag):
        """(type, pending') of the card an `in` event brings."""
        if tag is not None and tag[0] == i:
            return _tag(tag[1]), pending
        if e["key"] in self.away_idx:
            p = self.away_idx[e["key"]]
            for j, (q, t) in enumerate(pending):
                if q == p:
                    return t, pending[:j] + pending[j + 1:]
        return (_named(e["name"]) if e["name"] is not None else FREE), pending

    def succ(self, i, state, tag):
        present, pending = state
        e = self.ev[i]
        k = e["kind"]
        if k == "in":
            t, pending2 = self._in_type(i, e, pending, tag)
            yield tuple(sorted(present + (t,))), pending2
        elif k == "out":
            c = e["name"]
            for t in sorted(set(present)):
                if t == FREE or t == _named(c) or t == _tag(c):
                    yield _remove(present, t), pending
        elif k == "away":
            p = self.away_idx[e["key"]]
            for t in sorted(set(present)):
                yield _remove(present, t), tuple(sorted(pending + ((p, t),)))
        elif k == "named":
            p = self.away_idx[e["key"]]
            c = e["name"]
            for j, (q, t) in enumerate(pending):
                if q != p:
                    continue
                if t == FREE or t == _named(c) or t == _tag(c):
                    yield present, tuple(sorted(pending[:j] + ((p, _named(c)),) + pending[j + 1:]))
                return
            yield present, pending  # drawn again before it was named: nothing to check
        elif k == "mulligan":
            if any(t.startswith("T:") for t in present):
                return
            yield (), pending
        elif k == "reveal":
            for s in _reveal_states(present, e["names"]):
                yield s, pending

    def end_ok(self, state):
        present, pending = state
        return not any(t.startswith("T:") for t in present) and not any(t.startswith("T:") for _, t in pending)

    def ok(self, i, state, tag=None, memo=None):
        """Whether events i.. can all happen from `state`."""
        memo = self.memo if memo is None else memo
        key = (i, state)
        r = memo.get(key)
        if r is not None:
            return r
        if i == len(self.ev):
            r = self.end_ok(state)
        else:
            r = any(self.ok(i + 1, s, tag, memo) for s in self.succ(i, state, tag))
        memo[key] = r
        return r

    def first_infeasible(self):
        """The index of the first event no state reaching it can take, or None."""
        states = {((), ())}
        for i in range(len(self.ev)):
            nxt = set()
            for s in states:
                nxt.update(self.succ(i, s, None))
            if not nxt:
                return i
            states = nxt
        return None

    # ── the assignment ──

    def assign(self, sol):
        lookahead = sol.feasible
        present = []  # [Stay]
        pending = {}  # put_away key → Stay (as it was put away)
        named_events = []  # (key whose root is named, name, info)

        def abstract(pres, pend):
            return (tuple(sorted(s.type for s in pres)),
                    tuple(sorted((self.away_idx[k], s.type) for k, s in pend.items())))

        def choose(i, options):
            """The first option (a (present, pending, payload) triple) whose state keeps the rest
            feasible; the first one when none does (an infeasible game)."""
            for n, (pres, pend, payload) in enumerate(options):
                if not lookahead or self.ok(i + 1, abstract(pres, pend)):
                    return n, pres, pend, payload
            return None

        for i, e in enumerate(self.ev):
            k = e["kind"]
            if k == "in":
                key = e["key"]
                if key in pending:
                    s = pending.pop(key)
                    t = s.type
                else:
                    t = _named(e["name"]) if e["name"] is not None else FREE
                present.append(Stay(key, t, i, e["info"]))
                continue
            if k == "mulligan":
                present = []
                continue
            if k == "named":
                s = pending.get(e["key"])
                if s is not None:
                    s.type = _named(e["name"])
                named_events.append((e["key"], e["name"], e["info"]))
                continue
            if k == "reveal":
                opts = []
                for pres in _reveal_assign(present, e["names"]):
                    opts.append((pres, pending, None))
                got = choose(i, opts)
                if got is None:
                    sol.conflicts.append("%s: the revealed hand %s does not fit the hand" % (
                        _what(e), ", ".join(e["names"])))
                    continue
                _, pres, _, _ = got
                for s_old, s_new in zip(present, pres):
                    if s_old.type == FREE and s_new.type != FREE:
                        named_events.append((s_new.key, _name_of(s_new.type), e["info"]))
                present = pres
                continue
            # A choice of the card in the hand: a leave or a put_away.
            if k == "out":
                c = e["name"]
                cands = [s for s in present if s.type in (FREE, _named(c))]
                known = [s for s in cands if s.type == _named(c)]
                free = sorted((s for s in cands if s.type == FREE), key=lambda s: s.t_in)
                pref = []
                if e["prefer_turn"] is not None:
                    pref = [s for s in free if s.info.get("draw_step") and s.info.get("turn") == e["prefer_turn"]]
                order = known + pref + [s for s in free if s not in pref]
            else:
                free = sorted((s for s in present if s.type == FREE), key=lambda s: -s.t_in)
                named = sorted((s for s in present if s.type != FREE), key=lambda s: -s.t_in)
                order = free + named
            opts = []
            for s in order:
                pres = [x for x in present if x is not s]
                pend = dict(pending)
                if k == "away":
                    pend[e["key"]] = Stay(s.key, s.type, s.t_in, s.info)
                opts.append((pres, pend, s))
            got = choose(i, opts)
            if got is None:
                if k == "out":
                    sol.conflicts.append("%s: %s left a hand that holds no card it can be" % (_what(e), e["name"]))
                else:
                    sol.conflicts.append("%s: a card left a hand that holds none" % _what(e))
                continue
            n, present, pending, s = got
            sol.link[e["key"]] = s.key
            if k == "out":
                named_events.append((s.key, e["name"], e["info"]))
                if pref and s is pref[0] and s is not free[0]:
                    sol.tie_breaks.append((e["info"], s.key))
            if lookahead and n > 0:
                sol.forced.append(e["info"])
        for key, name, info in named_events:
            r = sol.root(key)
            if sol.names.get(r, name) != name:
                sol.conflicts.append("%s: %s is %s, also named %s" % (_what({"info": info}), r, sol.names[r], name))
                continue
            sol.names[r] = name
            sol.named_by.setdefault(r, info)


def _remove(present, t):
    lst = list(present)
    lst.remove(t)
    return tuple(lst)


def _reveal_states(present, names):
    """The abstract hands after a reveal of `names`: the named cards of those names show first,
    then the slot under test (when its name is revealed), then free cards take the rest. A
    reveal as large as the hand must account for every card."""
    if len(names) > len(present):
        return []
    whole = len(names) == len(present)
    cnt = collections.Counter(present)
    need = collections.Counter(names)
    tag = next((t for t in cnt if t.startswith("T")), None)
    out = []
    for use_tag in ((False, True) if tag else (False,)):
        if use_tag and (tag == NONE_TAG or not need.get(tag[2:])):
            continue
        hand = collections.Counter(cnt)
        rem = collections.Counter(need)
        if use_tag:
            hand[tag] -= 1
            rem[tag[2:]] -= 1
        shown = collections.Counter()  # named cards shown
        for n in rem:
            shown[n] = min(hand.get(_named(n), 0), rem[n])
            rem[n] -= shown[n]
        nf = sum(rem.values())
        if hand.get(FREE, 0) < nf:
            continue
        if whole:
            # Every card of the hand is one of the revealed: no named card unshown, the slot under
            # test shown, the free cards exactly the rest.
            if any(t.startswith("N:") and m != shown.get(t[2:], 0) for t, m in hand.items()):
                continue
            if any(t.startswith("T") and m for t, m in hand.items()):
                continue
            if hand.get(FREE, 0) != nf:
                continue
        lst = [t for t, m in hand.items() for _ in range(m) if t != FREE]
        lst += [FREE] * (hand.get(FREE, 0) - nf)
        lst += [_named(n) for n, r in rem.items() for _ in range(r)]
        if use_tag:
            lst.append(_named(tag[2:]))
        out.append(tuple(sorted(lst)))
    return list(dict.fromkeys(out))


def _reveal_assign(present, names):
    """The concrete hands after a reveal: named cards of a revealed name show first, then free
    cards, earliest drawn first, take the rest."""
    if len(names) > len(present):
        return []
    need = collections.Counter(names)
    new = [Stay(s.key, s.type, s.t_in, s.info) for s in present]
    for s in new:
        n = _name_of(s.type)
        if s.type.startswith("N:") and need.get(n, 0) > 0:
            need[n] -= 1
    rest = [n for n, r in sorted(need.items()) for _ in range(r)]
    free = sorted((s for s in new if s.type == FREE), key=lambda s: s.t_in)
    if len(free) < len(rest):
        return []
    if len(names) == len(present):
        if len(free) != len(rest):
            return []
    for s, n in zip(free, rest):
        s.type = _named(n)
    return [new]


def _what(e):
    info = e.get("info") or {}
    return info.get("what") or "an event"


def solve(problem):
    """The assignment and the classification of `problem` (a Solution)."""
    sv = _Solver(problem)
    sol = Solution()
    start = ((), ())
    if not sv.ok(0, start):
        sol.feasible = False
        i = sv.first_infeasible()
        if i is not None:
            sol.conflicts.append("the hand's events cannot all hold: %s is impossible after the ones before it" % (
                _what(sv.ev[i])))
        else:
            sol.conflicts.append("the hand's events cannot all hold: a card required by name never leaves "
                                 "the hand under it")
    sv.assign(sol)
    for e in sv.ev:
        sol.counts[e["kind"]] += 1
    # The classification: per hand slot, the names it can end with over every feasible assignment.
    for i, e in enumerate(sv.ev):
        if e["kind"] != "in" or not e["slot"]:
            continue
        key = e["key"]
        chosen = sol.names.get(key)
        d = {"name": chosen, "info": e["info"]}
        if not sol.feasible:
            d["placement"] = "assigned" if chosen is not None else "unseen"
            d["alternatives"] = []
            sol.slots[key] = d
            continue
        cands = [None]
        for f in sv.ev[i + 1:]:
            if f["kind"] in ("out", "named") and f["name"] not in cands:
                cands.append(f["name"])
            elif f["kind"] == "reveal":
                cands += [n for n in f["names"] if n not in cands]
        possible = [v for v in cands if v == chosen or sv.ok(0, start, (i, v), {})]
        if chosen not in possible:
            sol.conflicts.append("%s: the assignment's %s is not among the feasible names" % (_what(e), chosen))
        alts = [v for v in possible if v != chosen]
        if not alts:
            d["placement"] = "certain" if chosen is not None else "unseen"
        else:
            d["placement"] = "assigned" if chosen is not None else "unseen"
        d["alternatives"] = sorted(alts, key=lambda v: (v is not None, v or ""))
        sol.slots[key] = d
    return sol
