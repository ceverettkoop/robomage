"""The actor schedules of the phases (docs/actor.md §2; docs/rmtrain.md §6): the teacher corpus (B0),
DAgger rounds (B2) and R-NaD self-play (B4, B5). Each is a dict the orchestrator writes whole to the
run's ``schedule.json``; its ``version`` names the phase (and round), and the actors' results lines
carry it, so the orchestrator counts each phase's games from them. Every builder's entries go through
``closed_split``: share league.closed_frac of each entry's weight is played closed-decklist."""

import itertools
import os

from ..corpus import teacher_command
from . import sb_explore as SBX


def league_pairs(cfg):
    """[(deck_a, deck_b, weight)] of the league: league.pairs, or every pair of league.decks."""
    lg = cfg["league"]
    if lg["pairs"]:
        return [(p[0], p[1], float(p[2]) if len(p) > 2 else 1.0) for p in lg["pairs"]]
    return [(a, b, 1.0) for a, b in itertools.combinations(lg["decks"], 2)]


def deck(stem):
    return stem if "/" in stem else "league/" + stem


def nn_remote(sock, policies, options=""):
    spec = "nn:remote:%s:policies=%s" % (sock, policies)
    return spec + (":" + options.strip(":") if options else "")


def nn_local(model, options=""):
    """The in-process nn: agent on an export (reloaded between matches when the file is replaced)."""
    if ":" in model:
        raise ValueError("an nn: model path cannot contain ':' (%s)" % model)
    return "nn:%s" % model + (":" + options.strip(":") if options else "")


def live_export(run, cfg):
    """The local actors' export of the current policy (exports/live/current.ts.pt or .pt2), replaced
    atomically by the live exporter."""
    return os.path.join(run.exports, "live", "current" + (".ts.pt" if cfg["actors"]["export_format"] == "ts"
                                                           else ".pt2"))


def local(cfg):
    return cfg["actors"]["policy_eval"] == "local"


def _defaults(cfg, omniscient):
    lg = cfg["league"]
    return {"format": lg["format"], "knowledge_a": lg["knowledge"], "knowledge_b": lg["knowledge"],
            "max_game_decisions": lg["max_game_decisions"], "trajectory_omniscient": bool(omniscient)}


def closed_split(entries, frac):
    """`entries` with share `frac` of each one's weight played closed-decklist (docs/actor.md
    ``closed_decklist``): an open copy at weight × (1 − frac) and a closed copy ``<id>:closed`` at
    weight × frac. At frac 0 `entries` itself (no closed copy, no key added), at frac 1 only the
    closed copies."""
    if frac <= 0:
        return entries
    out = []
    for e in entries:
        if frac < 1:
            out.append(dict(e, weight=e["weight"] * (1 - frac)))
        out.append(dict(e, id=e["id"] + ":closed", weight=e["weight"] * frac, closed_decklist=True))
    return out


def _train(cfg, entries):
    return closed_split(entries, cfg["league"]["closed_frac"])


def _outputs(run, phase, episodes=True):
    out = {"rmlog_dir": run.rmlog_dir(phase)}
    out["trajectory_dir"] = run.episode_dir(phase) if episodes else None
    for d in out.values():
        if d:
            os.makedirs(d, exist_ok=True)
    return out


def teacher(cfg):
    """The scripted teacher's command at ``actors.teacher_tier``: B0's scripted seats and DAgger's
    labels (evaluations play scripted:hard, ``evaluate.opponent_side``)."""
    return teacher_command(cfg["actors"]["teacher_tier"], cfg["run"]["seed"])


def b0(run, cfg):
    """The teacher tier against itself over the league (both seats ``first`` + the teacher at mix 1,
    swap decks: with a sideboarding tier both seats' sideboarding is demonstrated), and with share
    b0.explore_frac the teacher vs explore (the scripted side recorded)."""
    pairs = league_pairs(cfg)
    total = sum(w for _, _, w in pairs) or 1.0
    frac = cfg["b0"]["explore_frac"]
    t = teacher(cfg)
    entries = []
    for a, b, w in pairs:
        if w <= 0:
            continue
        entries.append({"id": "ss-%s-%s" % (a, b), "weight": (1 - frac) * w / total, "deck_a": deck(a),
                        "deck_b": deck(b), "swap": "decks", "agent_a": "first", "agent_b": "first", "teacher_a": t,
                        "teacher_b": t, "teacher_mix": 1})
        if frac > 0:
            for x, y in ((a, b), (b, a)):
                entries.append({"id": "se-%s-%s" % (x, y), "weight": frac * w / total / 2, "deck_a": deck(x),
                                "deck_b": deck(y), "swap": "sides", "agent_a": "first", "agent_b": "explore",
                                "teacher_a": t, "teacher_mix": 1, "trajectory_seats": "A"})
    return {"version": "b0", "outputs": {"train": _outputs(run, "b0")},
            "defaults": _defaults(cfg, cfg["league"]["omniscient"]), "entries": _train(cfg, entries)}


def dagger(run, cfg, round_no, mix):
    """The current BC policy (server policy 0, sampled; local: its export at the round's start) on
    both seats with the teacher labelling every decision of both, its choice played with probability
    `mix`."""
    t = teacher(cfg)
    agent = nn_local(live_export(run, cfg), cfg["b2"]["nn_options"]) if local(cfg) else \
        nn_remote(run.rmip_sock, "0", cfg["b2"]["nn_options"])
    entries = []
    for a, b, w in league_pairs(cfg):
        if w <= 0:
            continue
        e = {"id": "dg-%s-%s" % (a, b), "weight": w, "deck_a": deck(a), "deck_b": deck(b), "swap": "decks",
             "agent_a": agent, "agent_b": agent, "teacher_a": t, "teacher_b": t}
        if mix > 0:
            e["teacher_mix"] = float(mix)
        entries.append(e)
    return {"version": "b2-r%d" % round_no, "outputs": {"train": _outputs(run, "dagger")},
            "defaults": _defaults(cfg, cfg["league"]["omniscient"]), "entries": _train(cfg, entries)}


def selfplay(run, cfg, version, sb=None):
    """R-NaD self-play: policies 0, 1, 2 evaluated at every decision (the regularisation policies'
    log π recorded), sampled from 0, on both seats; with actors.policy_eval local, the current
    policy's live export in process on both seats (the learner computes the regularisation log π).
    `sb`: structured sideboard exploration's snapshot (``sb_explore.snapshot``; B4 only): each entry
    carries its ``sb_explore`` when p > 0."""
    agent = nn_local(live_export(run, cfg), cfg["b4"]["nn_options"]) if local(cfg) else \
        nn_remote(run.rmip_sock, "0,1,2", cfg["b4"]["nn_options"])
    entries = []
    for a, b, w in league_pairs(cfg):
        if w <= 0:
            continue
        e = {"id": "sp-%s-%s" % (a, b), "weight": w, "deck_a": deck(a), "deck_b": deck(b), "swap": "decks",
             "agent_a": agent, "agent_b": agent}
        sx = SBX.entry_sb_explore(sb, deck(a), deck(b))
        if sx is not None:
            e["sb_explore"] = sx
        entries.append(e)
    return {"version": version, "outputs": {"train": _outputs(run, "selfplay")},
            "defaults": _defaults(cfg, cfg["model"]["omniscient_critic"]), "entries": _train(cfg, entries)}
