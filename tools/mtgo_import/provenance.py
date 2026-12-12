"""Provenance (docs/roadmap.md §5, item 15): per decision of a converted game, how much of the
opponent's hand the record shows. Each opponent card is `certain` (the record forces its slot),
`assigned` (seen, its slot chosen by the placement's tie-break) or `list` (never seen, filled from
the opponent's list); the counts of each in the opponent's hand at each of its decisions go into
the sidecar `<stem>.provenance.json` beside the decision log (schema in README.md, "Provenance").

The hand at a decision is the setup timeline's: the opponent's hand events replayed by slot (the
deal and draws, a dig's card to the hand, a card returned to it; a card played, cast, discarded,
put back or bottomed, a mulligan), each state with its names. One window's events (snapshot to
snapshot) are not listed in the order they happened, so the states of a window are the hand
before it with any subset of its events applied, in order (only its prefixes past
MAX_SUBSET_EVENTS events); a put-back's cards leave one at a time. A decision is matched to a
state, from the previous decision's window on, whose names are the engine's hand at that decision
(the deciding seat's own frame), so the engine's hand count and names check the timeline's. Of the
matching states, those at or before the record's next required intent are taken; when they
differ in their counts (a seen card and a filled copy of one name swapped places) the latest is
taken and the decision is counted as `ambiguous`; a decision no state matches is an error.
"""

import collections

import cards as cardmod
import opponent_list as opplist

FORMAT = "robomage-mtgo-provenance"
VERSION = 1
KINDS = ("certain", "assigned", "list")


def _key(name):
    return cardmod.fold(name or "")


# A window with more hand events than this has only its in-order prefixes as states.
MAX_SUBSET_EVENTS = 10


class HandTimeline:
    """The opponent's hand states from the setup's timeline: [(window, record index bound, names
    key, counts)], the first the empty hand before the deal. The events of one window (from one
    snapshot to the next that explains them, README.md "How it reads a game") are in the order
    the reconstruction lists them, not the order they happened in, so a window's states are the
    hand before it with any of its events applied (a card's draw before its leaving)."""

    def __init__(self, setup, mom):
        self.setup = setup
        o = setup["placement"]["seat"]
        self.seat = o
        windows = collections.OrderedDict()
        for e in sorted(setup["timeline"], key=lambda e: (e["snapshot"], e["seq"])):
            if e["seat"] == o and _hand_event(e):
                if e["kind"] == "put_back":
                    # The cards of a put-back leave the hand one decision at a time.
                    for sl, c in zip(e["slots"], e["cards"]):
                        windows.setdefault(e["snapshot"], []).append({"kind": "hand_out", "slot": sl, "card": c})
                else:
                    windows.setdefault(e["snapshot"], []).append(e)
        hand = []  # [(label, name)]
        self.states = [(0, -1, (), {k: 0 for k in KINDS})]
        for w, (n, evs) in enumerate(windows.items(), 1):
            rec = mom.snapshots[n - 1][0] if 0 < n <= len(mom.snapshots) else -1
            seen = set()
            for sub in _subsets(len(evs)):
                h = list(hand)
                ok = True
                for i in sub:
                    h, ok = _apply(h, evs[i])
                    if not ok:
                        break
                if not ok:
                    continue
                state = self._state(h)
                if (len(sub) == len(evs)) or state[0] not in seen:
                    seen.add(state[0])
                    self.states.append((w,) + (rec,) + state)
            for e in evs:
                hand, _ok = _apply(hand, e)
        self.pos = 0

    def _state(self, hand):
        counts = collections.Counter(opplist.hand_kind(self.setup, label) for label, _ in hand)
        return tuple(sorted(_key(nm) for _, nm in hand)), {k: counts[k] for k in KINDS}

    def at(self, engine_names, hi_rec):
        """(counts, ambiguous) of the state the engine's hand `engine_names` is at, the record's
        next required intent at record index `hi_rec`; (None, why) when none fits. The states
        searched are those of the last matched state's window and later."""
        want = tuple(sorted(_key(n) for n in engine_names))
        w0 = self.states[self.pos][0]
        cands = [j for j in range(len(self.states)) if self.states[j][0] >= w0 and self.states[j][2] == want]
        if not cands:
            return None, "the engine's hand %s is no state of the timeline's hand from window %d on" % (
                sorted(engine_names), w0)
        bounded = [j for j in cands if self.states[j][1] <= hi_rec] or cands[:1]
        counts = {tuple(sorted(self.states[j][3].items())) for j in bounded}
        if len(counts) == 1:
            j, ambiguous = bounded[0], False
        else:
            j, ambiguous = bounded[-1], True
        self.pos = j
        return dict(self.states[j][3]), ambiguous


def _hand_event(e):
    k = e["kind"]
    return k in ("draw", "hand_in", "hand_out", "bottom", "put_back", "mulligan_return") or (
        k == "take_from_top" and e.get("to") == "Hand")


def _apply(hand, e):
    """(hand', ok): `hand` with event e applied; ok False when e takes a card the hand lacks."""
    k = e["kind"]
    if k in ("draw", "take_from_top", "hand_in"):
        return hand + [(e["slot"], e["card"])], True
    labels = [e["slot"]] if k in ("hand_out", "bottom") else e["slots"]
    out = list(hand)
    for label in labels:
        i = next((i for i, (lb, _) in enumerate(out) if lb == label), None)
        if i is None:
            return hand, False
        del out[i]
    return out, True


def _subsets(m):
    """The index subsets of a window's m events to try, each in order, the whole window last:
    every subset for a small window, else the prefixes."""
    if m > MAX_SUBSET_EVENTS:
        return [tuple(range(i)) for i in range(m + 1)]
    out = []
    for mask in range(1 << m):
        out.append(tuple(i for i in range(m) if mask >> i & 1))
    out.sort(key=len)
    return out


def totals(setup, entries):
    """The per-kind totals over the recorded decisions (`entries`: {decision: entry})."""
    o = setup["placement"]["seat"]
    opp = [e for e in entries.values() if e["seat"] == o]
    hand = collections.Counter()
    for e in opp:
        hand.update(e.get("hand") or {})
    pl = setup["placement"]["counts"]
    return {
        "decisions": len(entries),
        "user_decisions": sum(1 for e in entries.values() if e["seat"] != o),
        "opponent_decisions": len(opp),
        "opponent_exact": sum(1 for e in opp if e.get("hand") and not e["hand"]["assigned"] and not e["hand"]["list"]),
        "opponent_ambiguous": sum(1 for e in opp if e.get("ambiguous")),
        "hand_cards": {k: hand[k] for k in KINDS},
        "slots": {role: {k: pl[role].get(k, 0) for k in KINDS} for role in ("hand", "library")},
    }


def sidecar(setup, entries, rmlog_name):
    """The sidecar's JSON (README.md, "Provenance")."""
    g = setup["game"]
    sel = setup.get("opponent_list") or {}
    return {
        "format": FORMAT, "version": VERSION, "rmlog": rmlog_name,
        "game_id": g["game_id"], "match_id": g["match_id"], "game_number": g["game_number"],
        "user_seat": setup["user_seat"], "opponent_seat": setup["placement"]["seat"],
        "opponent_list": {"stem": sel.get("stem"), "score": sel.get("score"), "status": sel.get("status")},
        "decision_key": "header.decision of the deciding seat's STATE frame: the engine's decision number in the "
                        "game, from 1, over the decisions the engine asks (one-row decisions are taken unasked "
                        "and neither numbered nor logged); a trajectory episode's step.decision",
        "totals": totals(setup, entries),
        "decisions": {str(d): entries[d] for d in sorted(entries)},
    }
