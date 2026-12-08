"""The plan input's tallies (docs/plan_input_plan.md §7; docs/rmtrain.md §4, §7.1): how often a policy
reserves mana for a card and how its plans end, from what the actors already write. Stdlib only.

    w = PlanWindow(400)                  # the orchestrator: the training actors' recent seat-games
    w.add(results_line)                  # every nn: seat of a game with the plan counters
    w.summary()                          # {"games", "plans", "plans_per_game", "outcomes": {name: share}}
    s = bench_tally(lines, side="a", names={id: name})   # a benchmark policy's: + plan steps, per deck, per card

**Results lines** (docs/actor.md §4) carry, under ``--feature-plan`` and per ``nn:`` seat, the plans made
in the game (``plans_<x>``) and how they ended (``plans_<outcome>_<x>``, ``OUTCOMES``); they do not carry
the plan steps, at which "no plan" was also a choice. **Decision logs** do: a ``PLAN`` line per plan step
(``log_plan_steps``: the seat, the decision's key, the row chosen, 0 no plan, and the reserved card's
vocab id; docs/game_running.md), so ``bench_tally`` reads the kept logs of a benchmark for the plan steps,
the share of them that reserved, per deck, and the reserves per card.
"""

import collections
import os

OUTCOMES = ("cast_end_step", "cast_response", "cast_own_turn", "dropped", "left_hand")


def seat_plans(line, x):
    """Seat `x`'s ("a" / "b") plan counters of a results line ({"plans", outcome: n}), or None when the line
    has none for it (no --feature-plan, or the seat no nn: agent)."""
    if "plans_" + x not in line:
        return None
    out = {"plans": int(line["plans_" + x])}
    for o in OUTCOMES:
        out[o] = int(line.get("plans_%s_%s" % (o, x), 0))
    return out


def _summary(games, plans, outcomes):
    return {"games": games, "plans": plans, "plans_per_game": plans / games if games else None,
            "outcomes": {o: (outcomes[o] / plans if plans else None) for o in OUTCOMES}}


class PlanWindow:
    """The plan counters of the last `size` seat-games (each nn: seat of a game is one)."""

    def __init__(self, size=400):
        self.recent = collections.deque(maxlen=size)

    def add(self, line):
        for x in "ab":
            p = seat_plans(line, x)
            if p is not None:
                self.recent.append(p)

    def summary(self):
        """{"games", "plans", "plans_per_game", "outcomes": {outcome: share of the plans}}; None before
        any seat-game with the counters."""
        if not self.recent:
            return None
        out = collections.Counter()
        for p in self.recent:
            out.update(p)
        return _summary(len(self.recent), out["plans"], out)


def log_plan_steps(path):
    """The PLAN lines of a decision log: [{"seat": "A"|"B", "game": g (0-based), "sideboarding", "decision",
    "row", "card"}] in order; [] for a log without them or that does not open."""
    out = []
    try:
        with open(path) as fp:
            for line in fp:
                if line.startswith("PLAN "):
                    f = line.split()
                    if len(f) == 7:
                        out.append({"seat": f[1], "game": int(f[2]), "sideboarding": int(f[3]),
                                    "decision": int(f[4]), "row": int(f[5]), "card": int(f[6])})
    except OSError:
        pass
    return out


def short_deck(deck):
    """A deck as the benchmark names it: a league deck without ``league/``, any other as it is."""
    return deck[len("league/"):] if deck.startswith("league/") else deck


def bench_tally(lines, side="a", names=None):
    """A benchmark policy's plans (`side`: the schedule's side, "a" the policy; `lines` its results lines):
    ``games`` (the seat-games with the counters), ``plans``, ``plans_per_game``, ``outcomes`` (shares of the
    plans); from each game's decision log (the line's ``rmlog``) ``plan_steps``, ``reserves`` (plan steps
    choosing a card), ``reserve_share``; ``by_deck`` (the policy's deck: games, plans per game, plan steps,
    reserve share) and ``by_card`` ([[card, reserves]] most first, the card named by `names`, {vocab id:
    name}, else its id). None when no line has the counters for the side."""
    names = names or {}
    games, plans, outcomes = 0, 0, collections.Counter()
    deck = collections.defaultdict(lambda: {"games": 0, "plans": 0, "plan_steps": 0, "reserves": 0})
    seat_of = {}                    # (log, 0-based game) -> (the policy's seat, its deck)
    for ln in lines:
        seat_a = ln.get("side_a_seat", "A")
        seat = seat_a if side == "a" else ("B" if seat_a == "A" else "A")
        x = seat.lower()
        p = seat_plans(ln, x)
        if p is None:
            continue
        d = short_deck(ln.get("deck_" + x, ""))
        games += 1
        plans += p["plans"]
        outcomes.update({o: p[o] for o in OUTCOMES})
        deck[d]["games"] += 1
        deck[d]["plans"] += p["plans"]
        if ln.get("rmlog"):
            seat_of[(ln["rmlog"], int(ln["game"]) - 1)] = (seat, d)
    if not games:
        return None
    steps = reserves = 0
    cards = collections.Counter()
    for log in sorted({k[0] for k in seat_of}):
        for st in log_plan_steps(log):
            hit = seat_of.get((log, st["game"]))
            if hit is None or hit[0] != st["seat"]:
                continue
            steps += 1
            deck[hit[1]]["plan_steps"] += 1
            if st["row"] > 0:
                reserves += 1
                deck[hit[1]]["reserves"] += 1
                cards[names.get(st["card"], str(st["card"]))] += 1
    out = _summary(games, plans, outcomes)
    out.update({"plan_steps": steps, "reserves": reserves, "reserve_share": reserves / steps if steps else None,
                "by_deck": {k: {"games": v["games"], "plans_per_game": v["plans"] / v["games"],
                                "plan_steps": v["plan_steps"],
                                "reserve_share": v["reserves"] / v["plan_steps"] if v["plan_steps"] else None}
                            for k, v in sorted(deck.items())},
                "by_card": [[c, n] for c, n in cards.most_common()]})
    return out


def card_names(tables_dir):
    """{vocab id: name} of a tables directory's manifest (empty when it has none)."""
    import json
    try:
        with open(os.path.join(tables_dir, "manifest.json")) as fp:
            return {int(i): str(n) for i, n in json.load(fp).get("vocab", [])}
    except (OSError, ValueError):
        return {}


def format_line(s):
    """One line of a plan summary (``PlanWindow.summary`` or ``bench_tally``)."""
    if not s:
        return "-"
    oc = ", ".join("%s %s" % (o, "-" if s["outcomes"][o] is None else "%.2f" % s["outcomes"][o]) for o in OUTCOMES)
    head = "%.2f plans/game over %d seat-games" % (s["plans_per_game"] or 0.0, s["games"])
    if s.get("plan_steps") is not None:
        head += ", %d plan steps, reserve share %s" % (s["plan_steps"], "-" if s["reserve_share"] is None
                                                        else "%.3f" % s["reserve_share"])
    return "%s; outcomes: %s" % (head, oc)
