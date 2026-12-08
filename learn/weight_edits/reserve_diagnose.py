"""Why the seeded network's plans end as they do, plan by plan (stage 7's follow-up; analysis only).

Every match of a self-play set (default ``seeded_argmax``, ``reserve_games.py``) is replayed with the release
engine (``--replay … --rmstate-dump``) into a scratch directory; each seat's frame at every decision of the match is
read (the seat's own view: its hand, its mana, the turn, the stack and, at its own decisions, its menu). Each plan of
the match's ``PLAN`` annotations is followed from its plan step to its end with ``featurize::PlanState``'s rules
(src/featurize/plan.h: the plan ends at the seat's first decision that shows the reserved card out of its hand,
or a later turn of its own at or after its precombat main phase, or another game), and put in exactly one bucket:

  1 cast            the seat cast the reserved card while the plan was in force (own turn / response / end step)
  7 other end       the game ended with the plan in force; the card left the hand uncast; no opponent's turn
  2 own-turn spend  the seat entered the opponent's turn without the mana for the card (``mana_ok``)
  3 opp-turn spend  it entered the opponent's turn with the mana, and left it without
  5 passed          the card was offered at one or more of the seat's decisions in the opponent's turn
  4 not castable    never offered at a priority decision of the seat's in the opponent's turn with the mana
  6 not asked       the seat had no priority decision in the opponent's turn while it had the mana

``mana_ok``: the seat's ``potential_total`` at least the card's mana value and, for each colour of its cost, a source
of that colour (``potential_<c>``); the cost's alternatives (Force of Will, Daze) are not read. Unit pre-activations
and the cast row's probability at bucket 5's decisions come from the seeded network on the CPU and the episodes'
``eval_log_pi``.

**Counted share**: the plans cast at the opponent's end step or in response, over all plans and over the plans
that could have been (``counted``): left out are those the game ended with in force, those short of the card's mana
at the plan step (colours included; a land drop the plan counted on and that was then played makes up for it), those
in buckets 4 and 6 (never castable or never asked with the mana) and pure reactions (``is_reaction``) never offered
with an object of the opponent's on the stack.

Writes ``runs/plan-input/seed/diagnose/report_tables.md`` and ``report.json`` (``--out``: another directory).
``--root`` reads the sets under another directory (``<root>/games/<set>``); the units' pre-activations at bucket 5
are read only when ``<root>/units/units.json`` exists.

  learn/.venv/bin/python learn/weight_edits/reserve_diagnose.py [--set seeded_argmax] [--workers 3]
      [--net runs/plan-input/seeded.pt] [--out DIR] [--root DIR]
"""
import argparse
import collections
import glob
import json
import multiprocessing as mp
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "python"))
import rmstate  # noqa: E402

OUT = os.path.join(ROOT, "runs", "plan-input", "seed")
ENGINE = os.path.join(ROOT, "bin", "release", "robomage")
TABLES = {"header", "turn", "player", "object", "menu", "stack", "event_card"}
COLOURS = ("w", "u", "b", "r", "g")
PERMANENT = {"Artifact", "Creature", "Enchantment", "Planeswalker", "Land", "Battle"}


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


# ── frames (workers: the standard library and python/rmstate.py only) ───────────────────────────

class Names:
    """A schema's enum and mask columns as names."""

    def __init__(self, schema):
        self.conv = {}
        for t in schema.tables.values():
            if t.name not in TABLES:
                continue
            cols = {}
            for c in t.columns:
                if c.tag.startswith("enum:"):
                    cols[c.name] = ("enum", schema.enums.get(c.tag[5:], []))
                elif c.tag.startswith("mask:"):
                    cols[c.name] = ("mask", schema.enums.get(c.tag[5:], []))
            self.conv[t.name] = cols

    def rows(self, name, rows):
        cols = self.conv.get(name, {})
        out = []
        for r in rows:
            r = dict(r)
            for k, (kind, names) in cols.items():
                v = r[k]
                if kind == "enum":
                    r[k] = names[v] if 0 <= v < len(names) else None
                else:
                    r[k] = [names[b] for b in range(v.bit_length()) if (v >> b) & 1 and b < len(names)]
            out.append(r)
        return out


def seat_view(f, nm):
    """The fields of one seat's frame this diagnosis reads."""
    t = f.tables
    turn = nm.rows("turn", t.get("turn", []))
    turn = turn[0] if turn else None
    me = [p for p in nm.rows("player", t.get("player", [])) if p["player_rel"] == 1]
    me = me[0] if me else None
    objs = nm.rows("object", t.get("object", []))
    hand = {o["handle"]: (o["card"], o["types"], o["mana_value"]) for o in objs
            if o["zone"] == "HAND" and o["owner_rel"] == 1}
    zone = {o["handle"]: o["zone"] for o in objs}
    types = {o["handle"]: o["types"] for o in objs}
    stack = [(s["controller_rel"], s["kind"], s["source_card"]) for s in nm.rows("stack", t.get("stack", []))]
    menu = [(m["category"], m["source"], m["source_card"]) for m in nm.rows("menu", t.get("menu", []))]
    links = [(e["handle_before"], e["handle_after"]) for e in t.get("event_card", [])
             if e["handle_before"] and e["handle_before"] != e["handle_after"]]
    h = t["header"][0]
    return {"game": h["game"], "decision": h["decision"], "sb": bool(h["sideboarding"]),
            "turn": turn["turn"] if turn else -1, "step": turn["step"] if turn else None,
            "active": turn["active_rel"] == 1 if turn else False,
            "pot": me["potential_total"] if me else 0,
            "pot_c": {c: me["potential_" + c] for c in COLOURS} if me else {},
            "land_drops": me["land_drops_left"] if me else 0,
            "hand": hand, "zone": zone, "types": types, "stack": stack, "menu": menu, "links": links}


def read_match(d):
    """One match: its plans and each seat's views at every decision (the worker's job)."""
    rmlog = os.path.join(d, "match.rmlog")
    plans = []
    for line in open(rmlog):
        if line.startswith("PLAN "):
            _, seat, game, sb, dec, row, card = line.split()
            if int(row) > 0:
                plans.append({"seat": seat, "game": int(game), "decision": int(dec), "row": int(row),
                              "card": int(card)})
    if not plans:
        return {"dir": d, "plans": []}
    tmp = tempfile.mkdtemp(prefix="rmdiag-")
    try:
        dump = os.path.join(tmp, "m.rms")
        r = subprocess.run([ENGINE, "--replay", rmlog, "--rmstate-dump", dump], cwd=os.path.join(ROOT, "bin"),
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if r.returncode != 0:
            return {"dir": d, "plans": plans, "error": "replay exit %d" % r.returncode}
        dec = rmstate.StreamDecoder()
        nm, cards = None, {}
        views = {"A": [], "B": []}
        with open(dump, "rb") as fp:
            for payload in rmstate.records(fp):
                f = dec.feed(payload, TABLES | {"card"})
                if f.kind == "SCHEMA":
                    nm = Names(dec.schema)
                    continue
                if f.kind == "CARDS" and not cards:
                    cn = {c.name: c.tag for c in dec.schema.by_name["card"].columns}
                    tnames = dec.schema.enums.get(cn["types"][5:], [])
                    for c in f.tables.get("card", []):
                        if c["face"] != 0:
                            continue
                        cards[c["card"]] = {"name": c["name"], "mv": c["mana_value"], "oracle": c["oracle"],
                                            "cost": {k: c["cost_" + k] for k in COLOURS},
                                            "types": [tnames[b] for b in range(c["types"].bit_length())
                                                      if (c["types"] >> b) & 1 and b < len(tnames)]}
                if f.kind != "STATE" or f.viewer not in ("A", "B"):
                    continue
                views[f.viewer].append(seat_view(f, nm))
        return {"dir": d, "plans": plans, "views": views, "cards": cards}
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ── a plan, followed ───────────────────────────────────────────────────────────────────────────

def mana_ok(v, card):
    if v["pot"] < card["mv"]:
        return False
    return all(v["pot_c"].get(c, 0) >= 1 for c in COLOURS if card["cost"][c] > 0)


def follow(plan, views, cards, steps):
    """The plan's trace and bucket. `views`: the seat's views in order; `steps`: (game, decision) → the seat's
    episode step (chosen row, log π per row) for the seat's own decisions."""
    card = cards.get(plan["card"], {"name": str(plan["card"]), "mv": 0, "cost": {c: 0 for c in COLOURS},
                                    "oracle": "", "types": []})
    idx = [i for i, v in enumerate(views) if v["game"] == plan["game"] and not v["sb"]]
    start = [i for i in idx if views[i]["decision"] == plan["decision"]]
    if not start:
        return {"bucket": "7", "sub": "no frame", "card": card["name"]}
    i0 = start[0]
    v0 = views[i0]
    copies = sorted(h for h, (c, _, _) in v0["hand"].items() if c == plan["card"])
    if not copies:
        return {"bucket": "7", "sub": "card not in hand at the plan step", "card": card["name"]}
    handle = copies[0]
    made_turn = v0["turn"]
    own_d = steps.get((plan["game"], plan["decision"]))
    land_in_hand = any("Land" in t for _, t, _ in v0["hand"].values())
    credit = 1 if land_in_hand and v0["land_drops"] > 0 else 0
    at_step = {"offered": any(m[0] == "CAST_SPELL" and m[1] == handle for m in v0["menu"]),
               "mana_ok": mana_ok(v0, card), "pot": v0["pot"],
               # the candidate rule's count (plan.h): potential_total, plus 1 with a land and a land drop
               "needs_land_drop": v0["pot"] < card["mv"] <= v0["pot"] + credit}
    tr = {"card": card["name"], "mv": card["mv"], "made_turn": made_turn, "at_plan_step": at_step,
          "own_spends": [], "opp_spends": [], "opp_decisions": [], "opp_offered": [], "opp_end_decision": False,
          "decisions_any_opp_end": False}
    end, cast_kind, end_view = None, None, None
    action = None
    opp_start_mana = None
    opp_last = None
    for k, i in enumerate(idx[idx.index(i0):]):
        v = views[i]
        # the handle across zone changes (the frame's old → new links)
        for b, a in v["links"]:
            if b == handle:
                handle = a
        own_decision = bool(v["menu"]) and (v["game"], v["decision"]) in steps
        if own_decision and k > 0:
            # PlanState.observe at the seat's own frames: the ends
            if handle not in v["hand"]:
                end = "left_hand"
            elif v["turn"] != made_turn and v["active"] and v["step"] not in (
                    "UNTAP", "UPKEEP", "DRAW"):
                end = "next_main"
            if end:
                end_view = v
                break
        if v["turn"] != made_turn and not v["active"]:
            if opp_start_mana is None:
                opp_start_mana = (v["pot"], mana_ok(v, card), v["decision"])
            opp_last = v
            if v["step"] == "END_STEP":
                tr["decisions_any_opp_end"] = True
        if own_decision:
            st = steps[(v["game"], v["decision"])]
            row = st["chosen"]
            m = v["menu"][row] if 0 <= row < len(v["menu"]) else (None, 0, None)
            offered = [j for j, r in enumerate(v["menu"]) if r[0] == "CAST_SPELL" and r[1] == handle]
            if offered and cast_kind is None and m[0] == "CAST_SPELL" and m[1] == handle:
                cast_kind = ("cast_own_turn" if v["active"] else
                             "cast_end_step" if v["step"] == "END_STEP" and not v["stack"] else "cast_response")
            if v["turn"] != made_turn and not v["active"]:
                prio = any(r[0] == "PASS_PRIORITY" for r in v["menu"])
                if prio:
                    tr["opp_decisions"].append({"decision": v["decision"], "step": v["step"],
                                                "stack": [s[0] for s in v["stack"]], "mana_ok": mana_ok(v, card)})
                    if v["step"] == "END_STEP":
                        tr["opp_end_decision"] = True
                if offered:
                    lp = st["log_pi"][offered[0]] if st["log_pi"] is not None else None
                    tr["opp_offered"].append({"decision": v["decision"], "step": v["step"],
                                              "opp_on_stack": any(s[0] == 2 for s in v["stack"]),
                                              "stack": len(v["stack"]), "row": offered[0],
                                              "p_cast": None if lp is None else float(2.718281828459045 ** lp),
                                              "chosen": row, "chosen_cat": m[0], "step_key": st["key"]})
            # what spent mana: the seat's chosen row and the drop in its potential to its next view
            # a cast or an activation pays after its targets and choices: a drop is the latest such row's
            if m[0] in ("CAST_SPELL", "ACTIVATE_ABILITY"):
                action = (m, v)
            nxt = views[i + 1] if i + 1 < len(views) else None
            if nxt is not None and nxt["game"] == v["game"] and nxt["pot"] < v["pot"] and m[0] is not None:
                if m[0] not in ("CAST_SPELL", "ACTIVATE_ABILITY") and action is not None and \
                        action[1]["turn"] == v["turn"]:
                    m, v_act = action
                else:
                    v_act = v
                src_types = v_act["types"].get(m[1], [])
                kind = m[0]
                if kind == "CAST_SPELL":
                    kind = "cast permanent" if set(src_types) & PERMANENT else "cast instant/sorcery"
                elif kind == "ACTIVATE_ABILITY":
                    kind = "activated ability"
                src_card = m[2]
                row_mana = (cards.get(src_card, {}).get("mv", 0) if m[0] == "CAST_SPELL"
                            else v_act["pot"] - nxt["pot"])
                margin = v_act["pot"] - row_mana - card["mv"]
                spend = {"decision": v["decision"], "kind": kind, "card": cards.get(src_card, {}).get("name"),
                         "pot_before": v_act["pot"], "pot_after": nxt["pot"], "margin": margin,
                         "is_reserved": m[1] == handle, "step": v["step"]}
                if v["turn"] == made_turn:
                    tr["own_spends"].append(spend)
                elif not v["active"]:
                    tr["opp_spends"].append(spend)
    if end is None:
        end = "game_end"
    tr["end"] = end
    seq = [views[i] for i in idx[idx.index(i0):] if views[i]["turn"] == made_turn]
    tr["land_played"] = bool(seq) and seq[-1]["land_drops"] < v0["land_drops"]
    tr["cast"] = cast_kind
    tr["opp_start"] = opp_start_mana
    tr["opp_end_mana_ok"] = mana_ok(opp_last, card) if opp_last else None
    if end_view is not None and end == "left_hand":
        tr["left_to"] = end_view["zone"].get(handle)
    # the bucket
    if cast_kind and end == "left_hand":
        b, sub = "1", cast_kind
    elif end == "game_end":
        b, sub = "7", "game ended with the plan in force"
    elif end == "left_hand":
        b, sub = "7", "left the hand uncast (to %s)" % (tr.get("left_to") or "?")
    elif opp_start_mana is None:
        b, sub = "7", "no opponent's turn seen before the plan ended"
    elif not opp_start_mana[1]:
        b, sub = "2", None
    elif not tr["opp_end_mana_ok"]:
        b, sub = "3", None
    elif tr["opp_offered"]:
        b, sub = "5", None
    elif any(d["mana_ok"] for d in tr["opp_decisions"]):
        b, sub = "4", None
    else:
        b, sub = "6", None
    tr["bucket"], tr["sub"] = b, sub
    return tr


# ── the episodes (main process) ────────────────────────────────────────────────────────────────

def episode_steps(d):
    """{seat: {(game, decision): {chosen, log_pi, key}}} of the match's engine decisions (plan steps left out)."""
    sys.path.insert(0, os.path.join(ROOT, "learn", "weight_edits"))
    import reserve_common as R  # sets the lab's run before the lab loads
    E = R.E
    out = {"A": {}, "B": {}}
    for f in sorted(glob.glob(os.path.join(d, "*.rmtraj"))):
        ep = E.read_episode(f)
        lp = ep.evals.get("eval_log_pi") if ep.evals else None
        for s in range(ep.steps):
            if ep.plan_step[s]:
                continue
            a, b = int(ep.menu_off[s]), int(ep.menu_off[s + 1])
            out["AB"[int(ep.seat[s])]][(int(ep.game[s]), int(ep.decision[s]))] = {
                "chosen": int(ep.chosen[s]), "log_pi": None if lp is None else [float(x) for x in lp[a:b, 0]],
                "key": (f, s), "plan_card": int(ep.plan_card[s])}
        deck = (ep.attrs["deck_a"], ep.attrs["deck_b"])
    return out, deck


# ── pre-activations at bucket 5's decisions (CPU) ──────────────────────────────────────────────

def unit_pre(keys, threads, net_path=None, root=OUT):
    sys.path.insert(0, os.path.join(ROOT, "learn", "weight_edits"))
    import torch
    import reserve_common as R
    torch.set_num_threads(threads)
    units = json.load(open(os.path.join(root, "units", "units.json")))["units"]
    net = R.load_net(net_path or R.SEEDED, "cpu")
    out = {}
    keys = sorted(set(keys))
    with torch.no_grad():
        for items, x, L in R.batches_par(keys, 64, workers=1):
            t = R.to_torch(x, "cpu")
            o = R.forward(net, t)
            for j, it in enumerate(items):
                out[it] = {k: [float(p) for p in o["pre"][j, :, u]] for k, u in units.items() if k in ("release",
                                                                                                    "respond")}
    return out


# ── report ─────────────────────────────────────────────────────────────────────────────────────

BUCKETS = [("1", "reserved card cast"), ("2", "mana spent in the seat's own turn"),
           ("3", "mana spent in the opponent's turn"), ("4", "mana there, card never castable"),
           ("5", "castable in the opponent's turn, passed"), ("6", "no decision in the opponent's turn"),
           ("7", "other end")]


def pct(n, d):
    return "%.1f%%" % (100.0 * n / d) if d else "-"


def bucket_table(rows, key, top, title):
    by = collections.defaultdict(collections.Counter)
    for r in rows:
        by[key(r)][r["bucket"]] += 1
    order = sorted(by, key=lambda k: -sum(by[k].values()))[:top]
    md = ["### %s" % title, "", "| %s | plans | %s |" % (title.split(" ")[-1], " | ".join(b for b, _ in BUCKETS)),
          "|---|---|%s" % ("---|" * len(BUCKETS))]
    for k in order:
        n = sum(by[k].values())
        md.append("| %s | %d | %s |" % (k, n, " | ".join(pct(by[k][b], n) for b, _ in BUCKETS)))
    return md, {k: dict(by[k]) for k in order}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="seeded_argmax")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--net", default="", help="the network whose units are read at bucket 5 (default the seeded)")
    ap.add_argument("--out", default="", help="the report's directory (default OUT/diagnose)")
    ap.add_argument("--root", default=OUT, help="the directory whose games/<set> is read (default OUT)")
    a = ap.parse_args()
    dirs = sorted(d for d in glob.glob(os.path.join(a.root, "games", a.set, "*"))
                  if os.path.isdir(d) and os.path.exists(os.path.join(d, "exit.txt")))
    dirs = [d for d in dirs if any(l.startswith("PLAN ") and l.split()[5] != "0"
                                   for l in open(os.path.join(d, "match.rmlog")))]
    if a.limit:
        dirs = dirs[:a.limit]
    log("%d matches with a plan" % len(dirs))
    rows, errors, stats_check = [], [], collections.Counter()
    ctx = mp.get_context("spawn")
    with ctx.Pool(a.workers) as pool:
        for n, res in enumerate(pool.imap_unordered(read_match, dirs, chunksize=2)):
            d = res["dir"]
            if "error" in res:
                errors.append((d, res["error"]))
                continue
            steps, deck = episode_steps(d)
            cards = res["cards"]
            for p in res["plans"]:
                tr = follow(p, res["views"][p["seat"]], cards, steps[p["seat"]])
                tr.update({"match": os.path.basename(d), "seat": p["seat"], "game": p["game"],
                           "plan_decision": p["decision"], "deck": deck[0 if p["seat"] == "A" else 1],
                           "reaction": is_reaction(cards.get(p["card"], {}))})
                rows.append(tr)
            for line in open(os.path.join(d, "out.txt")):
                if line.startswith("NN-STATS"):
                    for k in ("plans", "plans_cast_end_step", "plans_cast_response", "plans_cast_own_turn",
                              "plans_left_hand", "plans_dropped"):
                        stats_check[k] += int(re.search(r"\b%s=(\d+)" % k, line).group(1))
            if n % 50 == 0:
                log("  %d / %d matches, %d plans" % (n + 1, len(dirs), len(rows)))
    log("%d plans followed, %d replay errors" % (len(rows), len(errors)))
    # bucket 5: the units at the offered decisions
    keys = [o["step_key"] for r in rows if r["bucket"] == "5" for o in r["opp_offered"]]
    has_units = os.path.exists(os.path.join(a.root, "units", "units.json"))
    pre = unit_pre(keys, 3, a.net or None, a.root) if keys and has_units else {}
    for r in rows:
        for o in r["opp_offered"]:
            pr = pre.get(o["step_key"])
            o["release_pre"] = pr["release"][o["row"]] if pr else None
            o["respond_pre"] = pr["respond"][o["row"]] if pr else None
            o["step_key"] = [os.path.relpath(o["step_key"][0], ROOT), o["step_key"][1]]
    write(rows, errors, stats_check, a)


def write(rows, errors, stats_check, a):
    dd = a.out or os.path.join(OUT, "diagnose")
    os.makedirs(dd, exist_ok=True)
    N = len(rows)
    cnt = collections.Counter(r["bucket"] for r in rows)
    md = ["# Why the seeded network's plans end as they do (%s)" % a.set, "",
          "%d plans of %d matches (replayed with `bin/release/robomage`); `learn/weight_edits/reserve_diagnose.py`."
          % (N, len({r["match"] for r in rows})), ""]
    # check against the engine's own counters
    mine = collections.Counter()
    for r in rows:
        mine["plans"] += 1
        if r["bucket"] == "1":
            mine["plans_" + r["sub"]] += 1
        elif r["end"] == "left_hand":
            mine["plans_left_hand"] += 1
        else:
            mine["plans_dropped"] += 1
    md += ["## The engine's counters (NN-STATS) and this replay's", "",
           "| counter | NN-STATS | replay |", "|---|---|---|"]
    for k in ("plans", "plans_cast_end_step", "plans_cast_response", "plans_cast_own_turn", "plans_left_hand",
              "plans_dropped"):
        md.append("| %s | %d | %d |" % (k, stats_check[k], mine[k]))
    cs = counted_share(rows)
    md += ["", "## Cast at the opponent's end step or in response", "",
           "| counting | plans | end step | response | share |", "|---|---|---|---|---|",
           "| all plans | %d | %d | %d | %s |" % (cs["all"]["plans"], cs["all"]["cast_end_step"],
                                                 cs["all"]["cast_response"], pct(cs["all"]["hits"], cs["all"]["plans"])),
           "| counted (the plans that could have been) | %d | %d | %d | %s |" % (
               cs["counted"]["plans"], cs["counted"]["cast_end_step"], cs["counted"]["cast_response"],
               pct(cs["counted"]["hits"], cs["counted"]["plans"])), "",
           "Left out of the counted: %s." % ", ".join("%s %d" % kv for kv in cs["left_out"].items())]
    md += ["", "## Buckets", "", "| bucket | what | plans | share |", "|---|---|---|---|"]
    for b, what in BUCKETS:
        md.append("| %s | %s | %d | %s |" % (b, what, cnt[b], pct(cnt[b], N)))
    # sub-splits
    sub1 = collections.Counter(r["sub"] for r in rows if r["bucket"] == "1")
    sub7 = collections.Counter(r["sub"] for r in rows if r["bucket"] == "7")
    md += ["", "Bucket 1 by when: " + ", ".join("%s %d" % kv for kv in sub1.most_common()),
           "", "Bucket 7 by reason: " + ", ".join("%s %d" % kv for kv in sub7.most_common()), ""]
    # bucket 2
    b2 = [r for r in rows if r["bucket"] == "2"]
    brk = collections.Counter()
    brk_margin = collections.Counter()
    any_spend = 0
    for r in b2:
        need = r["mv"]
        breaker = None
        for s in r["own_spends"]:
            if s["pot_after"] < need and s["pot_before"] >= need:
                breaker = s
                break
        if r["own_spends"]:
            any_spend += 1
        if breaker is None:
            if not r["at_plan_step"]["mana_ok"] and r["at_plan_step"]["needs_land_drop"] and not r["land_played"]:
                brk["none: the plan counted this turn's land drop, no land was played"] += 1
            elif not r["at_plan_step"]["mana_ok"]:
                brk["none: short at the plan step itself (a colour, or the land drop counted)"] += 1
            else:
                brk["none: mana lost without a spend of the seat's (sources lost, a colour)"] += 1
            continue
        brk[breaker["kind"]] += 1
        brk_margin[(breaker["kind"], breaker["margin"] < 0)] += 1
    md += ["## Bucket 2: the spend that took the seat below the reserved card's mana", "",
           "%d plans; %d with any spend in the own turn after the plan step." % (len(b2), any_spend), "",
           "| row that spent it | plans | of them with reserve_margin < 0 (a keep rule would apply) |", "|---|---|---|"]
    for k, n in brk.most_common():
        md.append("| %s | %d | %s |" % (k, n, "-" if k.startswith("no spend") else
                                        "%d (%s)" % (brk_margin[(k, True)], pct(brk_margin[(k, True)], n)) if not k.startswith("none") else "-"))
    short_at_step = sum(1 for r in b2 if not r["at_plan_step"]["mana_ok"])
    md += ["", "Of bucket 2, the card's mana was already short at the plan step itself (counted with this "
           "turn's land drop) in %d (%s)." % (short_at_step, pct(short_at_step, len(b2))), ""]
    # bucket 3
    b3 = [r for r in rows if r["bucket"] == "3"]
    s3 = collections.Counter()
    for r in b3:
        ks = [s["kind"] + ("" if not s["card"] else ": " + s["card"]) for s in r["opp_spends"]]
        s3[ks[0] if ks else "no spend of the seat's (sources lost, tapped or a colour)"] += 1
    md += ["## Bucket 3: what spent the mana in the opponent's turn (first spend)", "", "| spend | plans |",
           "|---|---|"] + ["| %s | %d |" % kv for kv in s3.most_common(15)] + [""]
    # bucket 4
    b4 = [r for r in rows if r["bucket"] == "4"]
    c4 = collections.Counter(r["card"] for r in b4)
    md += ["## Bucket 4: never offered with the mana, by card", "", "| card | plans | an end-step decision of the "
           "seat's | its priority decisions there: empty stack / with an object |", "|---|---|---|---|"]
    for c, n in c4.most_common(20):
        rs = [r for r in b4 if r["card"] == c]
        e = sum(1 for r in rs if r["opp_end_decision"])
        emp = sum(1 for r in rs for d in r["opp_decisions"] if d["mana_ok"] and not d["stack"])
        stk = sum(1 for r in rs for d in r["opp_decisions"] if d["mana_ok"] and d["stack"])
        md.append("| %s | %d | %d | %d / %d |" % (c, n, e, emp, stk))
    md.append("")
    # bucket 5
    b5 = [r for r in rows if r["bucket"] == "5"]
    st5 = collections.Counter()
    for r in b5:
        for o in r["opp_offered"]:
            st5[(o["step"], "opponent's object on the stack" if o["opp_on_stack"] else
                 ("stack, own object" if o["stack"] else "empty stack"))] += 1
    md += ["## Bucket 5: offered in the opponent's turn and passed", "",
           "%d plans, %d offered decisions; with an end-step decision of the seat's: %d plans." % (
               len(b5), sum(len(r["opp_offered"]) for r in b5), sum(1 for r in b5 if r["opp_end_decision"])), "",
           "| step | stack | decisions | cast row's π median | release pre median | respond pre median |",
           "|---|---|---|---|---|---|"]
    for (s, k), n in sorted(st5.items(), key=lambda kv: -kv[1]):
        os_ = [o for r in b5 for o in r["opp_offered"] if o["step"] == s and
               (("opponent's object on the stack" if o["opp_on_stack"] else
                 ("stack, own object" if o["stack"] else "empty stack")) == k)]
        md.append("| %s | %s | %d | %s | %s | %s |" % (s, k, n, med([o["p_cast"] for o in os_]),
                                                       med([o["release_pre"] for o in os_]),
                                                       med([o["respond_pre"] for o in os_])))
    md.append("")
    # bucket 6
    b6 = [r for r in rows if r["bucket"] == "6"]
    md += ["## Bucket 6: no decision of the seat's in the opponent's turn while it had the mana", "",
           "%d plans; a decision of anyone's in the opponent's end step in %d of them." % (
               len(b6), sum(1 for r in b6 if r["decisions_any_opp_end"]))]
    for r in b6[:2]:
        md.append("- `%s/games/%s/%s/match.rmlog`: seat %s, game %d, plan at decision %d, "
                  "the opponent's turn from decision %s, the plan's end %s" % (
                      os.path.relpath(a.root, ROOT), a.set, r["match"], r["seat"], r["game"], r["plan_decision"],
                      r["opp_start"][2] if r["opp_start"] else "?", r["end"]))
    md.append("")
    # the plan step itself
    off = sum(1 for r in rows if "at_plan_step" in r and not r["at_plan_step"]["offered"])
    short = sum(1 for r in rows if "at_plan_step" in r and not r["at_plan_step"]["mana_ok"])
    land = sum(1 for r in rows if "at_plan_step" in r and r["at_plan_step"]["needs_land_drop"])
    land_np = sum(1 for r in rows if "at_plan_step" in r and r["at_plan_step"]["needs_land_drop"]
                  and not r.get("land_played"))
    react = [r for r in rows if r.get("reaction")]
    md += ["## The plan step", "",
           "- The reserved card's cast row was not offered at the plan step's decision itself in %d of %d plans (%s); "
           "its mana (colours included, this turn's land drop not) was short there in %d (%s)." % (
               off, N, pct(off, N), short, pct(short, N)),
           "- Plans whose card was a candidate only through this turn's land drop: %d (%s); no land was then "
           "played in %d." % (land, pct(land, N), land_np),
           "- Pure reactions (`is_reaction`: counter target with no other use): %d plans (%s): %s." % (
               len(react), pct(len(react), N),
               ", ".join("%s %d" % kv for kv in collections.Counter(r["card"] for r in react).most_common())),
           "  Their buckets: %s." % ", ".join("%s %d" % kv for kv in sorted(
               collections.Counter(r["bucket"] for r in react).items())), ""]
    t, card_tab = bucket_table(rows, lambda r: r["card"], 12, "By reserved card")
    md += t + [""]
    t, deck_tab = bucket_table(rows, lambda r: r["deck"], 10, "By deck")
    md += t + [""]
    if errors:
        md += ["Replay errors: %d (%s)" % (len(errors), errors[:3]), ""]
    open(os.path.join(dd, "report_tables.md"), "w").write("\n".join(md) + "\n")
    json.dump({"set": a.set, "plans": N, "buckets": dict(cnt), "stats_check": dict(stats_check),
               "mine": dict(mine), "counted_share": cs, "bucket2_breaker": dict(brk),
               "bucket2_breaker_margin_neg": {"%s|%s" % k: v for k, v in brk_margin.items()},
               "by_card": card_tab, "by_deck": deck_tab, "errors": errors, "rows": rows},
              open(os.path.join(dd, "report.json"), "w"), indent=0, default=str)
    log("wrote %s" % os.path.join(dd, "report_tables.md"))


def left_out(r):
    """Why plan row `r` is left out of the counted share (None: it counts)."""
    if r["bucket"] == "7" and r["sub"] == "game ended with the plan in force":
        return "game ended with the plan in force"
    st = r.get("at_plan_step")
    if st and not st["mana_ok"] and not (st["needs_land_drop"] and r.get("land_played")):
        return "short at the plan step"
    if r["bucket"] in ("4", "6"):
        return "never castable or asked with the mana (buckets 4, 6)"
    if r.get("reaction") and r["bucket"] != "1" and not any(o["opp_on_stack"] for o in r.get("opp_offered", [])):
        return "pure reaction, nothing to counter"
    return None


def counted_share(rows):
    """{"all", "counted": {plans, cast_end_step, cast_response, hits}, "left_out": {reason: plans}}."""
    out = {"left_out": collections.Counter()}
    for name, rs in (("all", rows), ("counted", [r for r in rows if left_out(r) is None])):
        c = collections.Counter(r["sub"] for r in rs if r["bucket"] == "1")
        out[name] = {"plans": len(rs), "cast_end_step": c["cast_end_step"], "cast_response": c["cast_response"],
                     "hits": c["cast_end_step"] + c["cast_response"]}
    for r in rows:
        why = left_out(r)
        if why:
            out["left_out"][why] += 1
    out["left_out"] = dict(out["left_out"].most_common())
    return out


def is_reaction(card):
    """A pure reaction: its oracle text counters (``Counter target``) and has no mode or other effect to use at an
    end step (no "Choose", no "draw", no "damage", no "destroy", no "exile target")."""
    o = card.get("oracle", "")
    return "Counter target" in o and not re.search(r"Choose|[Dd]raw|damage|[Dd]estroy|[Ee]xile target|[Rr]eturn", o)


def med(v):
    v = sorted(x for x in v if x is not None)
    if not v:
        return "-"
    return "%.3g" % v[len(v) // 2]


if __name__ == "__main__":
    main()
