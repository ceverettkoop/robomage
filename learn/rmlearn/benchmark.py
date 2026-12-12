"""The end-of-run benchmark (docs/rmtrain.md §7.1): a run's policies against scripted:hard (or another
``--opponent``) over every league pair (or the pairs of ``--decks``), the same matches for each, scored
per game and per deck.

    learn/rmtrain bench <run> [--wait] [--policies bc-final,m3,final,final@thresh=0.03:disc=16]
    learn/rmtrain bench <run> --opponent scripted:hard+sb      # under bench/end-vs-hard_sb/
    learn/rmtrain bench <run> --decks league,heldout --label heldout   # held-out decks too
    learn/rmtrain bench <run> --closed                         # closed-decklist, under bench/end-closed/
    python -m rmlearn.benchmark --run runs/league12h [--matches 480] [--actors 12] [--label end]

A policy is an export name of the run (``exports/<name>.ts.pt``: ``bc-final``, ``m<k>``, ``final``) or
an export path, optionally with ``@<nn options>`` (default ``argmax``) and a ``<label>=`` prefix (to
tell apart policies of several runs: ``ref-m3=runs/r1/exports/m3.ts.pt``). A run's policy without an
export but with a checkpoint (an R-NaD fixed point ``ckpt/fixed/m<k>.pt``, ``ckpt/rnad-final.pt``
for ``final``, a BC ``ckpt/<name>.pt``) is exported first (TorchScript, on the CPU). The default set is the
DAgger policy (``bc-final``, the baseline), every R-NaD fixed point ``m<k>``, and the final network
at argmax and with the fine-tuning projection (the run's ``eval.nn_options_finetune``). Each policy
plays `matches` matches (side a, both decks of each pair and both seats: ``matches.eval_schedule``)
on `actors` actors with the same run seed, actor ids and match counts, so every policy meets the
same deck pairs, seats and game seeds (common random numbers): differences between policies are
the policies'. ``--wait`` waits for the run to stop first (its shutdown finishes the final export). ``--closed``
plays every match closed-decklist (each seat sees only its own registered list), ``--open`` open,
default the run's ``eval.closed``; the reports and the summary record ``closed``, and a closed
benchmark writes ``<label>-closed`` (``bench_dir``), so the two modes never share a directory.
The actors run with the run's ``run.feature_history`` (the engine's ``--feature-history``) and its
``model.plan_input`` (``--feature-plan``), so the run's exports, of its tables' spec, load;
``--feature-history N`` and ``--feature-plan`` / ``--no-feature-plan`` override them (exports of another
spec: every policy of one benchmark, and an export opponent, is of one: an engine process featurizes
with one spec). A network without the plan input plays a plan-input benchmark as its widened copy
(``python -m rmlearn.migrate CKPT --plan-input --tables <the run's tables> --out W.pt --export W``:
the same policy at every engine decision; it makes no plan at argmax, docs/rmtrain.md §1.3); an export
of another spec is refused before the actors start.

**Plans** (a plan-input benchmark, ``plans.bench_tally``): per policy the plans per game and how they
ended (the results lines), the plan steps and the share that reserved a card, per deck and the
reserves per card (the kept decision logs' ``PLAN`` lines), and the same of an export opponent.

**Decks** (``--decks``, ``matches.resolve_decks``): the schedule is every pair of the listed decks —
``league`` (every training deck of the pool ``decks/league/``), ``heldout`` (every held-out one: the
designation manifest ``decks/designation.json``, ``designation.py``) or single decks, comma separated —
and ``--focus`` keeps the pairs holding one of its decks. The default is the eleven league decks
(``LEAGUE``), as before. Per deck the summary has the policy **playing** it and **facing** it, each
policy's paired difference from the baseline for both, and the deck **groups** (``deck_groups``:
the training decks, ``LEAGUE``'s eleven when the training decks are more, the held-out decks)
played, faced and played among themselves. A report played over other pairs is not reused.

Writes ``<run>/bench/<label>/`` (``<label>-vs-<opponent>`` for an opponent other than scripted:hard,
``bench_dir``): per policy a directory (the actors' files, ``report.json`` — the
``matches.report`` —, ``report.txt``), then ``summary.json`` and ``summary.md``: per policy the
per-game win rate (Wilson 95%, match-clustered SE), game 1 apart from games 2–3; per deck the
policy's win rate playing it and facing it, each policy's difference from the baseline with its
two-SE half-width; per policy the deck-vs-deck matrix; the sideboarding report (``sb_report``: the
policy's phases, and the opponent's when it is not scripted:hard). A policy whose ``report.json``
exists (against the same opponent) is not played again (an interrupted benchmark resumes), and its
export is not needed: a policy played on an earlier engine or tables (its export no longer loads, its
directory copied in) is compared like the others.
"""

import argparse
import glob
import json
import math
import os
import re
import subprocess
import sys
import time

from . import matches as MT
from . import plans as PL
from . import sb_report as SB
from .corpus import BIN_DIR, CPU_ENV, LEAGUE
from .designation import held_out
from .orchestrator.control import alive
from .orchestrator.rundir import RunDir, read_json, resolve_run

DEFAULT_MATCHES = 480
DEFAULT_ACTORS = 12
OPPONENT = "scripted:hard"     # the benchmark's default opponent, whatever tier a run's teacher had


def default_policies(run):
    """bc-final, every exported fixed point m<k> (in order), final at argmax and projected."""
    names = ["bc-final"]
    fixed = [os.path.basename(p)[:-len(".ts.pt")] for p in glob.glob(os.path.join(run.exports, "m*.ts.pt"))]
    names += sorted((n for n in fixed if re.fullmatch(r"m\d+", n)), key=lambda n: int(n[1:]))
    names.append("final")
    proj = ((read_json(run.config) or {}).get("eval") or {}).get("nn_options_finetune", "thresh=0.03:disc=16")
    if proj:
        names.append("final@" + proj)
    return names


def resolve_policy(run, item):
    """(label, export path, nn options) of a policy item ``[label=]name[@options]``."""
    label, eq, spec = item.partition("=")
    if not eq or any(c in label for c in "/:@"):
        label, spec = None, item
    name, _, opts = spec.partition("@")
    opts = opts or "argmax"
    path = name if MT.is_export(name) else os.path.join(run.exports, name + ".ts.pt")
    if label is None:
        label = os.path.basename(name)[:-len(".ts.pt")] if name.endswith(".ts.pt") else os.path.basename(name)
        if opts != "argmax":
            label += "@" + opts
    return label, os.path.abspath(path), opts


def checkpoint_of(run, name):
    """The checkpoint an export name of the run comes from, or None."""
    for p in (os.path.join(run.fixed, name + ".pt"), os.path.join(run.ckpt, "rnad-%s.pt" % name),
              os.path.join(run.ckpt, name + ".pt")):
        if os.path.exists(p):
            return p
    return None


def run_tables(run):
    return (read_json(run.config) or {}).get("run", {}).get("tables") or run.tables


def export_missing(run, path, log=print):
    """Exports the run's checkpoint behind an export `path` (``exports/<name>.ts.pt``) that is missing
    or not of the run's tables (an export is built for one vocab and tables, docs/featurizer.md §6.2:
    after ``rmtrain retable`` it is rebuilt from its checkpoint); True when it now exists and is current."""
    if os.path.exists(path):
        why = export_stale(run, path)
        if why is None:
            return True
        log("rebuilding %s: %s" % (path, why))
    if os.path.dirname(path) != os.path.abspath(run.exports) or not path.endswith(".ts.pt"):
        return False
    ck = checkpoint_of(run, os.path.basename(path)[:-len(".ts.pt")])
    if ck is None:
        return False
    tables = run_tables(run)
    argv = [sys.executable, "-m", "rmlearn.orchestrator.exporter", "--tables", tables, "--checkpoint", ck,
            "--prefix", path[:-len(".ts.pt")], "--formats", "ts"]
    log("exporting %s from %s" % (path, ck))
    r = subprocess.run(argv, cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))), env=CPU_ENV,
                       capture_output=True, text=True)
    if r.returncode != 0:
        log("export failed (exit %d): %s" % (r.returncode, r.stderr[-2000:]))
    return os.path.exists(path) and export_stale(run, path) is None


def export_stale(run, path):
    """None when the export `path` is of the run's tables, else why not (rmlearn.export.export_refusal)."""
    from . import export as EX
    from . import spec as S
    try:
        now = S.read_manifest(run_tables(run))
    except ValueError as err:
        return str(err)
    return EX.export_refusal(path, now)


def slug(label):
    return re.sub(r"[^A-Za-z0-9_.-]", "_", label)


def normal_opponent(opponent):
    """The opponent spec as reports name it (``scripted`` is ``scripted:hard``)."""
    return OPPONENT if opponent in (None, "", "scripted") else opponent


def bench_dir(label, opponent=OPPONENT, closed=False):
    """The benchmark's directory name under ``<run>/bench/``: the label against scripted:hard, else
    ``<label>-vs-<opponent>`` (``scripted:`` dropped, slugged: ``end-vs-hard_sb``), the label
    ``<label>-closed`` when closed-decklist, so results against different opponents or of the other
    decklist mode never share a directory."""
    opponent = normal_opponent(opponent)
    label = label + "-closed" if closed else label
    if opponent == OPPONENT:
        return label
    short = opponent[len("scripted:"):] if opponent.startswith("scripted:") else os.path.basename(opponent)
    return "%s-vs-%s" % (label, slug(short))


def results_lines(out_dir):
    """Every results line of a policy's directory, each actor's file in its order."""
    return MT.ResultsReader(out_dir).poll()


def sideboarding(out_dir, opponent=OPPONENT):
    """A policy's sideboarding report (``sb_report``): the policy's side, and the opponent's when it
    is not scripted:hard (which always takes Done)."""
    lines = results_lines(out_dir)
    out = {"policy": SB.report(lines, "a")}
    if normal_opponent(opponent) != OPPONENT:
        out["opponent"] = SB.report(lines, "b")
    return out


def plan_summary(out_dir, names, opponent=OPPONENT):
    """A policy's plans (``plans.bench_tally``) and its opponent's when that is an export: {"policy", "opponent"}
    (each None without the plan counters)."""
    lines = results_lines(out_dir)
    out = {"policy": PL.bench_tally(lines, "a", names)}
    if MT.is_export(normal_opponent(opponent)):
        out["opponent"] = PL.bench_tally(lines, "b", names)
    return out


def pairs_key(pairs):
    """A deck pair list as a report records it (sorted "a:b" items)."""
    return sorted("%s:%s" % tuple(p) for p in pairs)


def play_policy(label, path, opts, out_dir, matches, actors, seed, engine=None, extra_args=(), log=print,
                opponent=OPPONENT, pairs=None, closed=False):
    """The policy's report (``matches.report``) against `opponent` over the deck `pairs` (default every
    league pair), closed-decklist when `closed`; reuses an existing ``report.json`` played against the
    same opponent over the same pairs in the same decklist mode (one without the keys was played
    against scripted:hard over the league pairs, open) and refuses one played otherwise."""
    opponent = normal_opponent(opponent)
    pairs = list(pairs or MT.league_pairs())
    done = os.path.join(out_dir, "report.json")
    rep = read_json(done)
    if rep is not None:
        pol = rep.get("policy") or {}
        had = normal_opponent(pol.get("opponent"))
        if had != opponent:
            raise SystemExit("benchmark: %s was played against %s, not %s (use another --label)" % (done, had, opponent))
        if pol.get("pairs", pairs_key(MT.league_pairs())) != pairs_key(pairs):
            raise SystemExit("benchmark: %s was played over other deck pairs (use another --label)" % done)
        if bool(pol.get("closed", False)) != bool(closed):
            raise SystemExit("benchmark: %s was played %s-decklist (use another --label)"
                             % (done, "closed" if pol.get("closed") else "open"))
        log("%s: already played (%s)" % (label, done))
        return rep
    sched = MT.eval_schedule(path, opponent, out_dir, pairs=pairs, policy_options=opts, version="bench",
                             closed=closed)
    per = int(math.ceil(matches / float(actors)))
    pool = MT.ActorPool(sched, out_dir, actors=actors, engine=engine, seed=seed, matches_per_actor=per,
                        extra_args=extra_args)
    t0 = time.time()
    log("%s: %d matches on %d actors in %s" % (label, per * actors, actors, out_dir))
    pool.start()
    pool.wait()
    lines = pool.poll()
    failed = pool.failures()
    if failed:
        log("%s: %d actors failed: %s" % (label, len(failed), json.dumps(failed)[:2000]))
    rep = MT.report([MT.game_record(ln) for ln in lines])
    rep["policy"] = {"label": label, "export": path, "options": opts, "seconds": round(time.time() - t0, 1),
                     "failed_actors": len(failed), "opponent": opponent, "pairs": pairs_key(pairs),
                     "closed": bool(closed)}
    with open(os.path.join(out_dir, "report.txt"), "w") as fp:
        fp.write(MT.format_report(rep, "%s vs %s" % (label, opponent)) + "\n")
    MT.write_json(done, rep)
    a = rep["all"]
    log("%s: %s over %d games (%.0f s)" % (label, _pct(a), a["decisive"], time.time() - t0))
    return rep


def by_opponent_deck(rep):
    """{opponent deck: tally} from a report's by_matchup groups (sums of their counts)."""
    out = {}
    for key, t in rep["by_matchup"].items():
        opp = key.split(" vs ", 1)[1]
        o = out.setdefault(opp, {"wins": 0, "losses": 0})
        o["wins"] += t["wins"]
        o["losses"] += t["losses"]
    for o in out.values():
        n = o["wins"] + o["losses"]
        o["decisive"] = n
        o["win_rate"] = o["wins"] / n if n else None
    return out


def _se(t):
    """The match-clustered SE when there is one, else the binomial one."""
    return t.get("se_clustered") or t.get("se")


def _pct(t):
    return "-" if t.get("win_rate") is None else "%.3f" % t["win_rate"]


def _cell(t):
    return "-" if not t or t.get("win_rate") is None else "%.3f (%d)" % (t["win_rate"], t["decisive"])


def match_records(out_dir):
    """{(actor, match): {"wins", "decisive", "deck", "opp_deck", "decisions"}} of a policy's results
    files: its decisive games per match and the decisions of each game (equal across policies when the
    policies chose alike)."""
    out = {}
    for line in MT.ResultsReader(out_dir).poll():
        r = MT.game_record(line)
        m = out.setdefault(r["key"], {"wins": 0, "decisive": 0, "deck": r["deck"], "opp_deck": r["opp_deck"],
                                      "decisions": []})
        if r["end"] != "cap" and r["result"] != 0:
            m["wins"] += r["result"] > 0
            m["decisive"] += 1
        m["decisions"].append(r["decisions"])
    return out


def paired_delta(base, other, deck=None, keep=None):
    """The win rate difference of `other` from `base` over the matches both played (``match_records``),
    paired by match (the same seeds, decks and seats: common random numbers), with two SEs of the
    ratio estimators' linearisation over matches; the share of matches played identically. Only the
    matches of the policy's `deck`, and those whose record `keep` accepts. None with fewer than two
    matches."""
    keys = [k for k in base if k in other and base[k]["decisive"] and other[k]["decisive"]
            and (deck is None or base[k]["deck"] == deck) and (keep is None or keep(base[k]))]
    if len(keys) < 2:
        return None
    nb = sum(base[k]["decisive"] for k in keys)
    no = sum(other[k]["decisive"] for k in keys)
    pb = sum(base[k]["wins"] for k in keys) / nb
    po = sum(other[k]["wins"] for k in keys) / no
    m = len(keys)
    z = [m * ((other[k]["wins"] - po * other[k]["decisive"]) / no - (base[k]["wins"] - pb * base[k]["decisive"]) / nb)
         for k in keys]
    mean = sum(z) / m
    se = math.sqrt(sum((x - mean) ** 2 for x in z) / (m - 1) / m)
    same = sum(base[k]["decisions"] == other[k]["decisions"] for k in keys)
    return {"delta": po - pb, "two_se": 2 * se, "matches": m, "identical": same / m}


def _delta(d):
    s = "%+.3f ± %.3f" % (d["delta"], d["two_se"])
    return s + (" (same %.0f%%)" % (100 * d["identical"]) if "identical" in d else "")


def deck_groups(decks, held):
    """{group: [decks]} of a benchmark's decks when they fall into more than one: ``league`` (the
    training decks), ``league:original`` (the eleven of ``LEAGUE``, when ``league`` holds others too),
    ``heldout`` (the decks of `held`, the designation manifest's); {} otherwise."""
    league = [d for d in decks if d not in held]
    held = [d for d in decks if d in held]
    orig = [d for d in league if d in LEAGUE]
    out = {}
    if league:
        out["league"] = league
    if orig and len(orig) != len(league):
        out["league:original"] = orig
    if held:
        out["heldout"] = held
    return out if len(out) > 1 else {}


GROUP_KINDS = (("plays", "the policy plays a deck of the group"),
               ("faces", "the opponent plays a deck of the group"),
               ("within", "both decks are of the group"))


def _group_keep(kind, members):
    members = set(members)
    if kind == "plays":
        return lambda r: r["deck"] in members
    if kind == "faces":
        return lambda r: r.get("opp_deck") in members
    return lambda r: r["deck"] in members and r.get("opp_deck") in members


def group_tally(rep, kind, members):
    """{"wins", "losses", "decisive", "win_rate"} of a report's matchups in a deck group."""
    keep = _group_keep(kind, members)
    w = n = 0
    for key, t in rep["by_matchup"].items():
        d, o = key.split(" vs ", 1)
        if keep({"deck": d, "opp_deck": o}):
            w += t["wins"]
            n += t["wins"] + t["losses"]
    return {"wins": w, "losses": n - w, "decisive": n, "win_rate": w / n if n else None}


def summarize(reports, baseline=None, matches=None, sideboards=None, decks=None, plans=None, held=None):
    """The summary dict of {label: report} (in order; the first is the baseline unless named). With
    `matches` ({label: match_records}) the differences from the baseline are paired by match, else
    the two policies' samples are taken as independent (playing a deck only); `sideboards` ({label:
    ``sideboarding``}) goes into each policy's ``sideboarding``, `plans` ({label: ``plan_summary``}) into
    its ``plans``. `decks`: the benchmark's decks in
    order (default the league decks and any other deck played). `held`: the held-out deck names
    (default the designation manifest's, ``designation.held_out``)."""
    labels = list(reports)
    base = baseline or labels[0]
    held = held_out(BIN_DIR) if held is None else set(held)
    if decks is None:
        seen = {d for r in reports.values() for k in r["by_matchup"] for d in k.split(" vs ", 1)}
        decks = sorted(seen | set(LEAGUE), key=lambda d: (LEAGUE.index(d) if d in LEAGUE else len(LEAGUE),
                                                          d in held, d))
    groups = deck_groups(decks, held)
    out = {"baseline": base, "policies": {}, "decks": list(decks), "groups": groups}
    for lab, rep in reports.items():
        p = {"all": rep["all"], "game1": rep["game1"], "games23": rep["games23"], "plays": rep["by_deck"],
             "faces": by_opponent_deck(rep), "matchups": rep["by_matchup"], "findings": rep["findings"],
             "groups": {"%s:%s" % (kind, g): group_tally(rep, kind, ms) for g, ms in groups.items()
                        for kind, _ in GROUP_KINDS},
             "delta_plays": {}, "delta_faces": {}, "delta_groups": {}}
        if sideboards and lab in sideboards:
            p["sideboarding"] = sideboards[lab]
        if plans and lab in plans and plans[lab].get("policy"):
            p["plans"] = plans[lab]
        if lab != base and matches and lab in matches and base in matches:
            p["paired"] = True
            mb, mo = matches[base], matches[lab]
            for d in decks:
                pd = paired_delta(mb, mo, d)
                if pd:
                    p["delta_plays"][d] = pd
                pd = paired_delta(mb, mo, keep=lambda r, d=d: r.get("opp_deck") == d)
                if pd:
                    p["delta_faces"][d] = pd
            for g, ms in groups.items():
                for kind, _ in GROUP_KINDS:
                    pd = paired_delta(mb, mo, keep=_group_keep(kind, ms))
                    if pd:
                        p["delta_groups"]["%s:%s" % (kind, g)] = pd
            pd = paired_delta(mb, mo)
            if pd:
                p["delta_all"] = pd
        elif lab != base:
            for d in decks:
                t, b = rep["by_deck"].get(d), reports[base]["by_deck"].get(d)
                if t and b and t["win_rate"] is not None and b["win_rate"] is not None:
                    p["delta_plays"][d] = {"delta": t["win_rate"] - b["win_rate"],
                                           "two_se": 2 * math.hypot(_se(t) or 0, _se(b) or 0)}
            a, b = rep["all"], reports[base]["all"]
            if a["win_rate"] is not None and b["win_rate"] is not None:
                p["delta_all"] = {"delta": a["win_rate"] - b["win_rate"],
                                  "two_se": 2 * math.hypot(_se(a) or 0, _se(b) or 0)}
        out["policies"][lab] = p
    return out


def short_deck(deck):
    """A deck's name without its directory (``candidates/x`` → ``x``)."""
    return deck.rsplit("/", 1)[-1]


def _delta_table(s, others, key, rows):
    L = ["| %s | " % ("group" if key == "delta_groups" else "deck") + " | ".join(others) + " |",
         "|---|" + "---|" * len(others)]
    for row in rows:
        cells = []
        for lab in others:
            d = s["policies"][lab][key].get(row)
            cells.append(_delta(d) if d else "-")
        L.append("| %s | " % row + " | ".join(cells) + " |")
    return L


def format_summary(s, title):
    """summary.md: the tables of ``summarize``."""
    labs = list(s["policies"])
    base = s["baseline"]
    opp = s.get("opponent", OPPONENT)
    npairs = len(s.get("pairs") or MT.league_pairs())
    L = ["# %s" % title, "",
         "Every policy against %s over %d deck pairs (%d decks: %s), %s, both decks and seats, the same "
         "matches for each (common random numbers). Win rates are per decisive game; draws and caps "
         "are excluded and listed under findings. ± is two standard errors (match-clustered). A "
         "difference from the baseline is paired by match: the policies played the same matches, so "
         "the shared luck of the deal cancels and its ± is smaller than the win rates' (`same` is the "
         "share of matches a policy played exactly as the baseline did)."
         % (opp, npairs, len(s["decks"]), ", ".join(s["decks"]),
            "closed-decklist (each seat sees only its own registered list)" if s.get("closed") else "open-decklist"), "",
         "## Overall", "",
         "| policy | games | win rate | 95%% (Wilson) | ± 2 SE | game 1 | games 2–3 | Δ vs %s | draws | caps |" % base,
         "|---|---|---|---|---|---|---|---|---|---|"]
    for lab in labs:
        p = s["policies"][lab]
        a = p["all"]
        lo, hi = a["wilson95"] or (0, 0)
        d = p.get("delta_all")
        L.append("| %s | %d | %s | %.3f–%.3f | %s | %s | %s | %s | %d | %d |" % (
            lab, a["decisive"], _pct(a), lo, hi, "%.3f" % (2 * _se(a)) if _se(a) else "-", _pct(p["game1"]),
            _pct(p["games23"]), _delta(d) if d else "baseline", a["draws"], a["caps"]))
    others = [lab for lab in labs if lab != base]
    groups = s.get("groups") or {}
    if groups:
        rows = ["%s:%s" % (kind, g) for g in groups for kind, _ in GROUP_KINDS]
        L += ["", "## Deck groups", "",
              "Groups: %s. `plays:G` the policy plays a deck of G, `faces:G` the opponent does, `within:G` "
              "both; win rate (decisive games), then Δ from %s ± two SEs, paired by match."
              % ("; ".join("%s = %s" % (g, ", ".join(short_deck(d) for d in ms)) for g, ms in groups.items()), base),
              "", "| group | " + " | ".join(labs) + " |", "|---|" + "---|" * len(labs)]
        for row in rows:
            L.append("| %s | " % row + " | ".join(_cell(s["policies"][lab]["groups"].get(row)) for lab in labs) + " |")
        if others:
            L += [""] + _delta_table(s, others, "delta_groups", rows)
    for head, key, note in (("The policy playing each deck", "plays", "win rate (decisive games)"),
                            ("The policy facing each deck", "faces", "win rate (decisive games)")):
        L += ["", "## %s" % head, "", "%s; rows are decks, columns policies." % note, "",
              "| deck | " + " | ".join(labs) + " |", "|---|" + "---|" * len(labs)]
        for dk in s["decks"]:
            L.append("| %s | " % dk + " | ".join(_cell(s["policies"][lab][key].get(dk)) for lab in labs) + " |")
    if others:
        for head, key in (("playing", "delta_plays"), ("facing", "delta_faces")):
            if not any(s["policies"][lab].get(key) for lab in others):
                continue
            L += ["", "## Difference from %s, %s each deck" % (base, head), "",
                  "Δ win rate ± two SEs; a difference larger than its ± is unlikely to be noise.", ""]
            L += _delta_table(s, others, key, s["decks"])
    ab = {d: short_deck(d)[:6] for d in s["decks"]}
    for lab in labs:
        p = s["policies"][lab]
        L += ["", "## Matchups: %s" % lab, "", "Rows: the policy's deck; columns: %s's deck." % opp, "",
              "| deck | " + " | ".join(ab[d] for d in s["decks"]) + " |", "|---|" + "---|" * len(s["decks"])]
        for x in s["decks"]:
            row = []
            for y in s["decks"]:
                t = p["matchups"].get("%s vs %s" % (x, y))
                row.append("-" if x == y or not t or t["win_rate"] is None else "%.2f" % t["win_rate"])
            L.append("| %s | " % x + " | ".join(row) + " |")
    L += plan_section(s, labs)
    sbs = {lab: s["policies"][lab]["sideboarding"] for lab in labs if s["policies"][lab].get("sideboarding")}
    if sbs:
        L += SB.format_section(sbs, s["decks"], opp)
    fnd = [(lab, f) for lab in labs for f in s["policies"][lab]["findings"]]
    if fnd:
        L += ["", "## Findings (draws and caps)", ""]
        L += ["- %s: %s, game %d after %d decisions: `%s`" % (lab, f["end"], f["game"], f["decisions"], f["rmlog"])
              for lab, f in fnd]
    return "\n".join(L) + "\n"


def _share(x):
    return "-" if x is None else "%.3f" % x


def plan_section(s, labs, top=12):
    """summary.md's plan tables (policies with the plan input only)."""
    have = [lab for lab in labs if s["policies"][lab].get("plans")]
    if not have:
        return []
    L = ["", "## Plans", "",
         "The plan input (docs/featurizer.md §3.8): per policy the plans made per game (seat-games), the plan steps "
         "(its decision logs' `PLAN` lines) and the share that reserved a card, and how the plans ended (shares of "
         "the plans: cast at the opponent's end step with an empty stack, at another time in the opponent's turn, in "
         "its own turn; dropped at the next main phase or the game's end; the card left the hand otherwise).", "",
         "| policy | seat-games | plans / game | plan steps | reserve share | " + " | ".join(PL.OUTCOMES) + " |",
         "|---|---|---|---|---|" + "---|" * len(PL.OUTCOMES)]
    rows = []
    for lab in have:
        rows.append((lab, s["policies"][lab]["plans"]["policy"]))
        if s["policies"][lab]["plans"].get("opponent"):
            rows.append((lab + " (opponent)", s["policies"][lab]["plans"]["opponent"]))
    for name, t in rows:
        L.append("| %s | %d | %.2f | %d | %s | %s |" % (name, t["games"], t["plans_per_game"] or 0.0, t["plan_steps"],
                                                        _share(t["reserve_share"]),
                                                        " | ".join(_share(t["outcomes"][o]) for o in PL.OUTCOMES)))
    L += ["", "Per deck (the policy's): plans per game / reserve share of its plan steps.", "",
          "| deck | " + " | ".join(have) + " |", "|---|" + "---|" * len(have)]
    for dk in s["decks"]:
        cells = []
        for lab in have:
            t = s["policies"][lab]["plans"]["policy"]["by_deck"].get(PL.short_deck(dk))
            cells.append("-" if not t else "%.2f / %s" % (t["plans_per_game"], _share(t["reserve_share"])))
        L.append("| %s | " % dk + " | ".join(cells) + " |")
    for lab in have:
        cards = s["policies"][lab]["plans"]["policy"]["by_card"]
        if cards:
            L += ["", "Reserves per card, %s: %s" % (lab, ", ".join("%s ×%d" % (c, n) for c, n in cards[:top])) +
                  (" and %d more cards" % (len(cards) - top) if len(cards) > top else "")]
    return L


def wait_for_run(run, poll=60, settle=600, log=print):
    """Returns once the run has finished (phase ``done``, not running), or has stayed down for
    `settle` seconds: a run that failed is restarted by systemd after ``run.restart_delay_s``."""
    if alive(run.control_sock):
        log("waiting for run %s to stop" % run.name)
    down = None
    while True:
        if alive(run.control_sock):
            down = None
        else:
            if (read_json(run.state) or {}).get("phase") == "done":
                return
            down = down or time.time()
            if time.time() - down >= settle:
                log("run %s stopped without finishing (phase %s)" % (run.name, (read_json(run.state) or {}).get("phase")))
                return
        time.sleep(poll)


def run_benchmark(run, policies=None, label="end", matches=DEFAULT_MATCHES, actors=DEFAULT_ACTORS, seed=11,
                  engine=None, extra_args=(), wait=False, log=print, opponent=OPPONENT, decks=None, focus=None,
                  closed=False):
    """Plays every policy (``play_policy``) against `opponent` over the pairs of `decks` (a ``--decks``
    spec, ``matches.resolve_decks``; default the league decks), with `focus` (deck names) only the pairs
    holding one of them, closed-decklist when `closed`, and writes the summary under
    ``bench/<bench_dir(label, opponent, closed)>``; the summary dict."""
    opponent = normal_opponent(opponent)
    try:
        deck_list = MT.resolve_decks(decks)
        pairs = MT.deck_pairs(deck_list, focus)
    except ValueError as err:
        raise SystemExit("benchmark: %s" % err)
    if focus:
        keep = {d for p in pairs for d in p}
        deck_list = [d for d in deck_list if d in keep]
    if wait:
        wait_for_run(run, log=log)
    elif alive(run.control_sock):
        log("note: run %s is running; the benchmark's actors compete with its actors for the CPU" % run.name)
    items = policies or default_policies(run)
    if MT.is_export(opponent) and ("--feature-plan" in extra_args) == run_plan_input(run):
        why = export_stale(run, os.path.abspath(opponent))
        if why is not None:
            raise SystemExit("benchmark: the opponent %s is not of the run's tables: %s%s" % (
                opponent, why, PLAN_HINT if run_plan_input(run) else ""))
    root = os.path.join(run.path, "bench", bench_dir(label, opponent, closed))
    os.makedirs(root, exist_ok=True)
    names = PL.card_names(run_tables(run))
    reports, records, sbs, plans = {}, {}, {}, {}
    for item in items:
        lab, path, opts = resolve_policy(run, item)
        played = read_json(os.path.join(root, slug(lab), "report.json")) is not None
        if not played and not export_missing(run, path, log):
            log("%s: no export %s of the run's tables; skipped%s" % (lab, path,
                                                                     PLAN_HINT if run_plan_input(run) else ""))
            continue
        reports[lab] = play_policy(lab, path, opts, os.path.join(root, slug(lab)), matches, actors, seed,
                                   engine=engine, extra_args=extra_args, log=log, opponent=opponent, pairs=pairs,
                                   closed=closed)
        records[lab] = match_records(os.path.join(root, slug(lab)))
        sbs[lab] = sideboarding(os.path.join(root, slug(lab)), opponent)
        plans[lab] = plan_summary(os.path.join(root, slug(lab)), names, opponent)
        if plans[lab]["policy"]:
            log("%s: plans %s" % (lab, PL.format_line(plans[lab]["policy"])))
        if sbs[lab]["policy"]["explored"]:
            log("%s: %d explored sideboarding phases (left out of the report)" % (lab, sbs[lab]["policy"]["explored"]))
    if not reports:
        raise SystemExit("benchmark: no policy to play (%s)" % ", ".join(items))
    s = summarize(reports, matches=records, sideboards=sbs, decks=deck_list if decks else None, plans=plans)
    s.update({"run": run.path, "label": label, "dir": bench_dir(label, opponent, closed), "matches": matches,
              "actors": actors, "seed": seed, "opponent": opponent, "closed": bool(closed), "decks_spec": decks or "",
              "focus": list(focus or []), "pairs": [list(p) for p in pairs], "at": time.time()})
    MT.write_json(os.path.join(root, "summary.json"), s)
    with open(os.path.join(root, "summary.md"), "w") as fp:
        fp.write(format_summary(s, "Benchmark %s of %s" % (bench_dir(label, opponent, closed), run.name)))
    log("summary: %s" % os.path.join(root, "summary.md"))
    return s


def add_args(ap):
    ap.add_argument("--policies", help="comma-separated [label=]name[@options] (default: bc-final, every m<k>, "
                                       "final, final@<eval.nn_options_finetune>)")
    ap.add_argument("--label", default="end", help="the benchmark's directory under <run>/bench/ (with -vs-<opponent> "
                                                   "appended for an opponent other than scripted:hard)")
    ap.add_argument("--opponent", default=OPPONENT, help="the opponent: scripted:<tier> (default scripted:hard; "
                                                         "scripted:hard+sb sideboards per the guides) or an export "
                                                         "path (a fixed policy at argmax)")
    ap.add_argument("--decks", help="the decks whose every pair is played: comma-separated league (every training "
                                    "deck of the pool decks/league/), heldout (every held-out one: decks/designation.json) "
                                    "or deck stems (x = league/x); default: the eleven league decks")
    ap.add_argument("--focus", help="comma-separated decks of --decks: only the pairs holding one of them")
    ap.add_argument("--matches", type=int, default=DEFAULT_MATCHES, help="matches per policy")
    ap.add_argument("--actors", type=int, default=DEFAULT_ACTORS)
    ap.add_argument("--seed", type=int, default=11, help="the actors' run seed (the same for every policy)")
    ap.add_argument("--engine", help="robomage_nn (default bin/release/robomage_nn)")
    ap.add_argument("--feature-history", type=int, help="the policies' recent-event history cap (the engine's "
                                                        "--feature-history; default: the run's run.feature_history)")
    ap.add_argument("--feature-plan", dest="feature_plan", action="store_true", default=None,
                    help="the policies' plan input (the engine's --feature-plan; default: the run's model.plan_input)")
    ap.add_argument("--no-feature-plan", dest="feature_plan", action="store_false",
                    help="without the plan input, whatever the run's")
    ap.add_argument("--closed", dest="closed", action="store_true", default=None,
                    help="play every match closed-decklist (each seat sees only its own registered list; under "
                         "bench/<label>-closed...; default: the run's eval.closed)")
    ap.add_argument("--open", dest="closed", action="store_false", help="open-decklist, whatever the run's eval.closed")
    ap.add_argument("--wait", action="store_true", help="wait for the run to stop first")


def run_feature_history(run):
    """The run's recent-event history cap (run.feature_history of its config; 0 off)."""
    return int(((read_json(run.config) or {}).get("run") or {}).get("feature_history", 0))


PLAN_HINT = (" (a network without the plan input plays a plan-input benchmark widened: python -m rmlearn.migrate "
             "CHECKPOINT --plan-input --tables <the run's tables> --out WIDE.pt --export WIDE, docs/rmtrain.md §1.3)")


def run_plan_input(run):
    """Whether the run has the plan input (model.plan_input of its config)."""
    return bool(((read_json(run.config) or {}).get("model") or {}).get("plan_input", False))


def run_eval_closed(run):
    """Whether the run's evaluations play closed-decklist (eval.closed of its config)."""
    return bool(((read_json(run.config) or {}).get("eval") or {}).get("closed", False))


def run_from_args(run, a):
    history = run_feature_history(run) if a.feature_history is None else a.feature_history
    plan = run_plan_input(run) if getattr(a, "feature_plan", None) is None else a.feature_plan
    extra = (["--feature-history", str(history)] if history > 0 else []) + (["--feature-plan"] if plan else [])
    pol = [p for p in a.policies.split(",") if p] if a.policies else None
    focus = [f for f in a.focus.split(",") if f] if a.focus else None
    run_benchmark(run, pol, a.label, a.matches, a.actors, a.seed, a.engine, extra, a.wait,
                  log=lambda m: print(time.strftime("%Y-%m-%d %H:%M:%S ") + m, flush=True), opponent=a.opponent,
                  decks=a.decks, focus=focus,
                  closed=run_eval_closed(run) if getattr(a, "closed", None) is None else a.closed)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--run", required=True, help="a run name (runs/<name>) or path")
    add_args(ap)
    a = ap.parse_args(argv)
    return run_from_args(RunDir(resolve_run(a.run)), a)


if __name__ == "__main__":
    sys.exit(main())
