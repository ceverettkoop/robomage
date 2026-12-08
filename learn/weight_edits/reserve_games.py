"""reserve (the plan input's seed edit, docs/plan_input_plan.md §6): fresh matches on today's engine with the plan
input, both seats an `nn:` export of the plan spec, both seats' trajectories recorded.

    learn/.venv/bin/python learn/weight_edits/reserve_games.py --name near --options temp=0.1 [--model M.ts.pt]
        [--opponent O.ts.pt] [--per-pair 2] [--seed0 1] [--every 1] [--jobs 28] [--out DIR]

**Matches**: every ordered pair of the league and held-out decks (``rmlearn.matches.resolve_decks("league,heldout")``),
`--per-pair` matches each (with `--every K` every K-th of them, the same subset for every model; `--matches-like DIR`
the matches of an earlier set, its decks by stem in today's pool), bo3, ``--max-game-decisions 4000``, game seeds `--seed0` upwards (one per match). A match is
``<deck A>__<deck B>__s<seed>`` under ``OUT/games/<name>``; its directory holds the episodes, the decision log
(``match.rmlog``, with the plan steps' ``PLAN`` lines), ``out.txt``, ``err.txt`` and ``exit.txt``. A match already
finished is not replayed.

**Options.** `--options` are both seats' `nn:` options. ``temp=0.1`` is near-argmax play at the engine's decisions and
uniform at a plan step of a network whose plan-step logits are equal (the widened and the control network), so plans
are made at random: half the plan steps with one candidate. ``""`` samples (temperature 1), as R-NaD's actors do.

Writes ``summary.json``: per match the exit code, FATAL lines, the result, the episodes and the seats' NN-STATS."""
import argparse
import concurrent.futures as cf
import json
import os
import re
import subprocess
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "learn"))
from rmlearn import matches as MT  # noqa: E402

OUT = os.path.join(REPO, "runs/plan-input/seed")
MODEL = os.path.join(REPO, "runs/plan-input/base-widened.ts.pt")
ENGINE = "./release/robomage_nn"
MAX_GAME_DECISIONS = 4000


def stem(deck):
    return deck if "/" in deck else "league/" + deck


def plan(per_pair, seed0):
    """[(name, deck A, deck B, seed)] in a fixed order: every ordered deck pair `per_pair` times."""
    decks = MT.resolve_decks("league,heldout")
    out = []
    seed = seed0
    for k in range(per_pair):
        for a in decks:
            for b in decks:
                if a == b:
                    continue
                out.append(("%s__%s__s%d" % (a.replace("/", "-"), b.replace("/", "-"), seed), a, b, seed))
                seed += 1
    return out


def play(job, games, model, opponent, options):
    name, da, db, seed = job
    d = os.path.join(games, name)
    if os.path.exists(os.path.join(d, "exit.txt")):
        return name
    os.makedirs(d, exist_ok=True)
    opt = (":" + options) if options else ""
    cmd = [ENGINE, "--bo3", "--game-seed", str(seed), "--deck-a", stem(da), "--deck-b", stem(db),
           "--agent-a", "nn:%s%s:stats" % (model, opt), "--agent-b", "nn:%s%s:stats" % (opponent, opt),
           "--feature-plan", "--trajectory-out", d, "--decision-log", os.path.join(d, "match.rmlog"),
           "--max-game-decisions", str(MAX_GAME_DECISIONS)]
    with open(os.path.join(d, "out.txt"), "w") as fo, open(os.path.join(d, "err.txt"), "w") as fe:
        rc = subprocess.call(cmd, cwd=os.path.join(REPO, "bin"), stdout=fo, stderr=fe)
    with open(os.path.join(d, "exit.txt"), "w") as f:
        f.write("%d\n" % rc)
    return name


def stats_line(line):
    return {k: v for k, v in re.findall(r"(\w+)=(\S+)", line)}


def summarize(games, jobs):
    out = {}
    for name, da, db, seed in jobs:
        d = os.path.join(games, name)
        text = open(os.path.join(d, "err.txt")).read() + open(os.path.join(d, "out.txt")).read()
        m = re.search(r"MATCH_RESULT: Player (A|B) wins (\d)-(\d)", text)
        seats = {}
        for line in text.splitlines():
            if line.startswith("NN-STATS: seat "):
                seats[line.split()[2]] = stats_line(line)
        out[name] = {"deck_a": da, "deck_b": db, "seed": seed, "exit": int(open(os.path.join(d, "exit.txt")).read()),
                     "fatal": [l for l in text.splitlines() if "FATAL" in l][:5],
                     "winner": m.group(1) if m else None, "games": len(re.findall(r"GAME_RESULT:", text)),
                     "caps": len(re.findall(r"^GAME_CAP:", text, re.M)),
                     "episodes": sorted(f for f in os.listdir(d) if f.endswith(".rmtraj")), "stats": seats}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, help="the set's directory under OUT/games")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--opponent", help="seat B's export (default: --model)")
    ap.add_argument("--options", default="temp=0.1", help="both seats' nn: options")
    ap.add_argument("--per-pair", type=int, default=2)
    ap.add_argument("--seed0", type=int, default=1)
    ap.add_argument("--every", type=int, default=1, help="every K-th match of the plan only")
    ap.add_argument("--jobs", type=int, default=28)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--matches-like", help="an earlier set's directory: play its matches (decks and seeds from its "
                                           "summary.json) in place of --per-pair / --seed0 / --every")
    args = ap.parse_args()
    games = os.path.join(args.out, "games", args.name)
    opponent = args.opponent or args.model
    if args.matches_like:
        prior = json.load(open(os.path.join(args.matches_like, "summary.json")))["matches"]
        jobs = [(n, r["deck_a"].split("/")[-1], r["deck_b"].split("/")[-1], r["seed"]) for n, r in prior.items()]
    else:
        jobs = plan(args.per_pair, args.seed0)[::args.every]
    print("%d matches into %s (%s vs %s, options %r)" % (len(jobs), games, args.model, opponent, args.options),
          flush=True)
    os.makedirs(games, exist_ok=True)
    t0 = time.time()
    done = 0
    with cf.ThreadPoolExecutor(args.jobs) as pool:
        for _ in pool.map(lambda j: play(j, games, args.model, opponent, args.options), jobs):
            done += 1
            if done % 100 == 0:
                print("  %d / %d matches  %.0fs" % (done, len(jobs), time.time() - t0), flush=True)
    s = summarize(games, jobs)
    json.dump({"model": args.model, "opponent": opponent, "options": args.options, "matches": s},
              open(os.path.join(games, "summary.json"), "w"), indent=1)
    bad = [n for n, r in s.items() if r["exit"] != 0 or r["fatal"] or r["winner"] is None]
    print("matches %d, nonzero exits %d, with FATAL %d, without a match result %d, games at the cap %d, episodes %d"
          % (len(s), sum(r["exit"] != 0 for r in s.values()), sum(bool(r["fatal"]) for r in s.values()),
             sum(r["winner"] is None for r in s.values()), sum(r["caps"] for r in s.values()),
             sum(len(r["episodes"]) for r in s.values())), flush=True)
    for n in bad[:20]:
        print("   %s exit %d %s" % (n, s[n]["exit"], s[n]["fatal"][:1]))
    print("GAMES DONE %.0fs" % (time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
