"""hold2, task 5, part (b): matches of the holding network (seat A) against the unedited network (seat B), so the
release and the exemptions meet the situations they act on. Seat A's trajectories are recorded.

    learn/.venv/bin/python learn/weight_edits/t5_games.py [--model PATH.ts.pt] [--jobs 28] [--plan-only]

**Matchups** (``GROUPS``, decks of ``bin/resources/decks/league/``): per group seat A's decks hold a rule's
responder cards and seat B's decks what they respond to:

- ``draw``: Orcish Bowmasters decks against decks with draw spells and draw abilities; ``hullbreacher``: the one
  deck with Hullbreacher (sideboard) against such decks;
- ``activated``: the Disruptor Flute decks against decks with permanents that have non-mana activated abilities;
- ``uncast``: the Containment Priest decks (sideboard) against Reanimate / Animate Dead / Shallow Grave / Show and
  Tell, Natural Order / Green Sun's Zenith and Aether Vial decks;
- ``ambush``: decks with the flash creatures against creature decks.

Every match is bo3 with ``--max-game-decisions 4000``. Seat A samples from its policy (both seats do) in the matches
whose seed is not a multiple of ``ARGMAX_EVERY``, and plays argmax (both seats) in the rest. A match is
``<group>__<deck A>__<deck B>__s<seed>`` under ``GAMES``; its directory holds the episodes, ``out.txt``,
``err.txt`` and ``exit.txt``. A match already finished (``exit.txt`` present) is not replayed.

Writes ``GAMES/summary.json``: per match the exit code, FATAL lines, the result and the episodes written."""
import argparse
import concurrent.futures as cf
import json
import os
import re
import subprocess
import time

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
HOLD2 = os.path.join(REPO, "runs/weight-edits/hold2")
GAMES = os.path.join(HOLD2, "t5/games")
MODEL = os.path.join(HOLD2, "hold2-holdonly.ts.pt")
OPPONENT = os.path.join(REPO, "runs/pointer-links-12h-2/exports/final.ts.pt")
ENGINE = "./release/robomage_nn"
ARGMAX_EVERY = 3
MAX_GAME_DECISIONS = 4000

DRAW_DECKS = ["ur_tempo", "uw_control", "uwx_control", "stoneblade", "wubg_doomsday", "doomsday", "reanimator"]
GROUPS = {
    "draw": (["bug", "dimir_tempo", "hogaak", "maverick", "wrb_energy"], DRAW_DECKS, 12),
    "hullbreacher": (["cloudpost_tron_ramp"], ["ur_tempo", "uw_control", "stoneblade", "wubg_doomsday"], 10),
    "activated": (["death_and_taxes", "artifacts_prison"],
                  ["stoneblade", "artifacts_blue", "mystic_forge", "welder_cam", "painter", "elves",
                   "cloudpost_tron_ramp", "uw_control"], 20),
    "uncast": (["stoneblade", "uw_control", "uwx_control", "wrb_energy", "death_and_taxes"],
               ["reanimator", "reanimator_top8", "elves", "cradle_control"], 15),
    "ambush": (["bug", "dimir_tempo", "maverick", "death_and_taxes", "stoneblade", "uwx_control", "cradle_control",
                "doomsday", "hogaak", "wrb_energy"], ["burn", "boros_aggro", "eldrazi_aggro", "wrb_energy", "elves"], 8),
}


def plan():
    """[(name, group, deck A, deck B, seed, argmax)] in a fixed order."""
    out = []
    for group, (decks_a, decks_b, seeds) in GROUPS.items():
        for da in decks_a:
            for db in decks_b:
                for seed in range(1, seeds + 1):
                    out.append(("%s__%s__%s__s%d" % (group, da, db, seed), group, da, db, seed,
                                seed % ARGMAX_EVERY == 0))
    return out


def play(job, model):
    name, group, da, db, seed, argmax = job
    d = os.path.join(GAMES, name)
    if os.path.exists(os.path.join(d, "exit.txt")):
        return name
    os.makedirs(d, exist_ok=True)
    opt = ":argmax" if argmax else ""
    cmd = [ENGINE, "--bo3", "--game-seed", str(seed), "--deck-a", "league/" + da, "--deck-b", "league/" + db,
           "--agent-a", "nn:%s%s" % (model, opt), "--agent-b", "nn:%s%s" % (OPPONENT, opt),
           "--trajectory-out", d, "--trajectory-seats", "A", "--max-game-decisions", str(MAX_GAME_DECISIONS)]
    with open(os.path.join(d, "out.txt"), "w") as fo, open(os.path.join(d, "err.txt"), "w") as fe:
        rc = subprocess.call(cmd, cwd=os.path.join(REPO, "bin"), stdout=fo, stderr=fe)
    with open(os.path.join(d, "exit.txt"), "w") as f:
        f.write("%d\n" % rc)
    return name


def summarize(jobs):
    out = {}
    for name, group, da, db, seed, argmax in jobs:
        d = os.path.join(GAMES, name)
        text = open(os.path.join(d, "err.txt")).read() + open(os.path.join(d, "out.txt")).read()
        m = re.search(r"MATCH_RESULT: Player (A|B) wins (\d)-(\d)", text)
        out[name] = {"group": group, "deck_a": da, "deck_b": db, "seed": seed, "argmax": argmax,
                     "exit": int(open(os.path.join(d, "exit.txt")).read()),
                     "fatal": [l for l in text.splitlines() if "FATAL" in l][:5],
                     "winner": m.group(1) if m else None,
                     "games": len(re.findall(r"GAME_RESULT:", text)),
                     "caps": len(re.findall(r"^GAME_CAP:", text, re.M)),
                     "episodes": sorted(f for f in os.listdir(d) if f.endswith(".rmtraj"))}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--jobs", type=int, default=28)
    ap.add_argument("--plan-only", action="store_true")
    args = ap.parse_args()
    jobs = plan()
    print("%d matches: %s; argmax in %d" % (len(jobs), ", ".join(
        "%s %d" % (g, sum(j[1] == g for j in jobs)) for g in GROUPS), sum(j[5] for j in jobs)), flush=True)
    if args.plan_only:
        return
    os.makedirs(GAMES, exist_ok=True)
    t0 = time.time()
    done = 0
    with cf.ThreadPoolExecutor(args.jobs) as pool:
        for _ in pool.map(lambda j: play(j, args.model), jobs):
            done += 1
            if done % 50 == 0:
                print("  %d / %d matches  %.0fs" % (done, len(jobs), time.time() - t0), flush=True)
    s = summarize(jobs)
    json.dump({"model": args.model, "opponent": OPPONENT, "matches": s}, open(os.path.join(GAMES, "summary.json"), "w"),
              indent=1)
    bad = [n for n, r in s.items() if r["exit"] != 0 or r["fatal"] or r["winner"] is None]
    print("matches %d, nonzero exits %d, with FATAL %d, without a match result %d, games stopped at the cap %d, episodes %d" % (
        len(s), sum(r["exit"] != 0 for r in s.values()), sum(bool(r["fatal"]) for r in s.values()),
        sum(r["winner"] is None for r in s.values()), sum(r["caps"] for r in s.values()),
        sum(len(r["episodes"]) for r in s.values())), flush=True)
    for n in bad[:20]:
        print("   %s exit %d %s" % (n, s[n]["exit"], s[n]["fatal"][:1]))
    print("T5 GAMES DONE %.0fs" % (time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
