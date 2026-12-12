"""The game file: one MTGO game, anonymized, as JSON lines (format in README.md).

`Session` reads a log once (its records, games, account names, the log-wide catalog id → name
table); `build_game` turns one of its games into the game file's header and records;
`write_game` / `read_game` store and load one; `summary` and `show_lines` render one.
"""

import json
import os

import anonymize
import cards as cardmod
import logfile as lf
import textline

FORMAT = "robomage-mtgo-game"
VERSION = 1
SNAPSHOT_CARD_COLUMNS = ["id", "catalog_id", "zone", "actual_zone", "owner", "controller"]


class Session:
    """One log, read: records, games, the players of each game, the account names and login
    ids, the anonymizer, and the catalog names its text lines give."""

    def __init__(self, path, scryfall=None, vocab=None):
        self.path = path
        self.records = lf.read_records(path)
        self.games = lf.find_games(self.records)
        names, logins = lf.collect_account_names(self.records)
        self.local = set()
        players = []
        self.seats = {}  # game id → {seat: real name}
        for g in self.games:
            seats = {}
            for role, rec in g.records:
                if role != "game":
                    continue
                d = lf.deck_of(rec)
                if d:
                    self.local.add(d[0])
                snap = lf.snapshot_of(rec)
                if snap and not seats:
                    seats = {p["Id"]: p["Name"] for p in snap["Players"]}
            self.seats[g.game_id] = seats
            for seat in sorted(seats):
                if seats[seat] not in players:
                    players.append(seats[seat])
        self.account_names = names | set(players) | self.local
        self.logins = logins
        self.anon = anonymize.Anonymizer(self.account_names, players, self.local, logins)
        self.log_names, self.inferred_names = _catalog_names(self.games)
        self.scryfall = scryfall
        self.vocab = vocab or cardmod.Vocab()

    def leak_labels(self):
        """({real name: label}, {login id: label}) for the leak check: each account by its
        pseudonym."""
        return ({n: "'%s'" % self.anon.pseudonym(n) for n in self.account_names},
                {x: "login %d" % self.anon.logins[x] for x in self.logins})

    def game(self, game_id):
        for g in self.games:
            if g.game_id == game_id:
                return g
        return None


def _catalog_names(games):
    """({catalog id: name} the text lines give, {catalog id: name} inferred through card ids).

    A text line's card reference gives its catalog id (half its `text_id`) a name. A snapshot
    may show the same card id under another catalog id (a premium printing, the other face of a
    double-faced card, a copy); such an id takes the name the references to that card id give
    in the snapshots just before and after the line, when at least three quarters of them
    agree."""
    exact = {}
    votes = {}
    for g in games:
        before = {}
        pending = []  # references since the last snapshot
        for role, rec in g.records:
            snap = lf.snapshot_of(rec) if role == "game" else None
            if snap is not None:
                after = {c["Id"]: c["CatalogID"] for c in snap["Cards"]}
                for ref in pending:
                    for side in (before, after):
                        cat = side.get(ref["card_id"])
                        if cat is not None and cat != ref["catalog_id"]:
                            votes.setdefault(cat, {}).setdefault(ref["name"], 0)
                            votes[cat][ref["name"]] += 1
                before, pending = after, []
                continue
            for msg in lf.record_messages(rec):
                if msg.opcode == lf.OP_LOG_LINE and msg.game_id == g.game_id:
                    for ref in textline.card_refs(lf.log_line_text(msg.data) or ""):
                        if ref["catalog_id"] is not None:
                            exact.setdefault(ref["catalog_id"], ref["name"])
                        pending.append(ref)
    inferred = {}
    for cat, by_name in votes.items():
        name, n = max(by_name.items(), key=lambda kv: kv[1])
        if cat not in exact and n * 4 >= sum(by_name.values()) * 3:
            inferred[cat] = name
    return exact, inferred


def _snapshot_record(rec, snap):
    return {
        "kind": "snapshot", "line": rec.line, "t": rec.time,
        "players": [{"seat": p["Id"], "name": p["Name"], "library": p["LibraryCount"], "hand": p["HandCount"],
                     "life": p["Life"]} for p in snap["Players"]],
        "cards": [[c["Id"], c["CatalogID"], c["Zone"], c["ActualZone"], c["Owner"], c["Controller"]]
                  for c in snap["Cards"]],
    }


def _event_body(rec):
    """A record's text without the client's stack traces."""
    lines = [rec.body] + [l for l in rec.cont if not l.startswith("   at ") and not l.startswith("Stack:")]
    while lines and not lines[-1].strip():
        lines.pop()
    return "\n".join(lines)


def build_game(session, g):
    """(header, records) of a game, anonymized."""
    anon = session.anon
    seats = session.seats[g.game_id]
    records = []
    deck = None
    for role, rec in g.records:
        snap = lf.snapshot_of(rec) if role == "game" else None
        if snap is not None:
            records.append(_snapshot_record(rec, snap))
            continue
        d = lf.deck_of(rec) if role == "game" else None
        if d is not None:
            deck = d[2]
            records.append({"kind": "deck", "line": rec.line, "t": rec.time, "user": d[0], "entries": d[2]})
            continue
        msgs = lf.record_messages(rec)
        if msgs:
            for msg in msgs:
                if msg.game_id != g.game_id and msg.match_id != g.match_id:
                    continue
                r = {"kind": "message", "line": rec.line, "t": rec.time, "op": "0x%04x" % msg.opcode,
                     "length": msg.length}
                if msg.opcode in lf.OPCODE_NAMES:
                    r["opname"] = lf.OPCODE_NAMES[msg.opcode]
                if msg.game_id != g.game_id:
                    r["game_id"] = msg.game_id
                if msg.opcode == lf.OP_LOG_LINE:
                    r["kind"] = "text"
                    r["text"] = lf.log_line_text(msg.data)
                r["raw"] = lf.b64(anon.data(msg.data))
                records.append(r)
            continue
        if rec.category == "DEFAULT":
            records.append({"kind": "send", "line": rec.line, "t": rec.time,
                            "class": lf.SEND_CLASS.match(rec.body).group(1)})
            continue
        records.append({"kind": "event", "line": rec.line, "t": rec.time, "level": rec.level, "role": role,
                        "category": rec.category, "subject": rec.subject, "body": _event_body(rec)})

    # Anonymize every string (raw message bytes were done above), then parse the text lines
    # against the pseudonyms.
    records = [anon.walk(r) for r in records]
    pseudo_seats = {seat: anon.pseudonym(name) for seat, name in seats.items()}
    for r in records:
        if r["kind"] == "text":
            r["parsed"] = textline.parse_line(r["text"], pseudo_seats)

    header = _header(session, g, records, pseudo_seats, deck)
    return header, records


def _header(session, g, records, pseudo_seats, deck):
    local_seats = [seat for seat, name in session.seats[g.game_id].items() if name in session.local]
    texts = [r for r in records if r["kind"] == "text"]
    play_first = None
    turns = 0
    winner = loser = ended_by = None
    for r in texts:
        p = r["parsed"]
        k = p["kind"]
        if k == "turn":
            turns += 1
            if p["number"] == 1 and play_first is None:
                play_first = {"seat": p["actor"]}
        elif k == "play_first" and play_first is None:
            play_first = {"seat": p["actor"] if p["how"] == "play" else None, "chosen_by": p["actor"],
                          "choice": p["how"]}
        elif k == "concede":
            loser, ended_by = p["actor"], "concession"
        elif k == "left" and ended_by is None:
            loser, ended_by = p["actor"], "left"
        elif k == "win":
            winner = p["actor"]
    if play_first is not None and play_first.get("seat") is None:
        for r in texts:
            if r["parsed"]["kind"] == "turn":
                play_first["seat"] = r["parsed"]["actor"]
                break
    if winner is not None and loser is None:
        others = [s for s in pseudo_seats if s != winner]
        loser = others[0] if others else None
        ended_by = _end_from_snapshot(records, loser)
    counts = {}
    for r in records:
        key = r["kind"] if r["kind"] != "message" else "message " + r["op"]
        counts[key] = counts.get(key, 0) + 1
    return {
        "kind": "header", "format": FORMAT, "version": VERSION,
        "source": {"log": os.path.basename(session.path), "first_line": records[0]["line"] if records else 0,
                   "last_line": records[-1]["line"] if records else 0},
        "game_id": g.game_id, "match_id": g.match_id, "match_token": g.match_token, "event_id": g.event_id,
        "game_number": g.number,
        "players": [{"seat": seat, "name": name, "local": seat in local_seats}
                    for seat, name in sorted(pseudo_seats.items())],
        "local_seat": local_seats[0] if local_seats else None,
        "play_first": play_first,
        "turns": turns,
        "result": {"winner": winner, "loser": loser, "ended_by": ended_by},
        "deck": _deck(session, deck),
        "anonymized": {
            "account_names": "every account name replaced by a pseudonym of the same UTF-8 byte length, "
                             "in every string and inside the raw message bytes",
            "login_ids": "every player login id replaced by a number of the same digit count (as a u32 LE "
                         "inside the raw message bytes)",
            "raw_messages": "edited in place: lengths unchanged, any checksum they carry no longer matches",
        },
        "counts": counts,
        "snapshot_card_columns": SNAPSHOT_CARD_COLUMNS,
        "cards": _card_table(session, records, deck),
    }


def _end_from_snapshot(records, loser):
    """How a game without a concession ended, read from its last snapshot: "life" (the loser at
    0 life or less), "library" (the loser's library empty), else "unstated"."""
    last = None
    for r in records:
        if r["kind"] == "snapshot":
            last = r
    for p in (last["players"] if last else []):
        if p["seat"] == loser:
            if p["life"] <= 0:
                return "life"
            if p["library"] == 0:
                return "library"
    return "unstated"


def card_name(session, catalog_id):
    """(name, source, layout) of a catalog id: the log's text lines ("log"), else Scryfall
    ("scryfall"), else the name the log's card ids imply ("log_card_id", `_catalog_names`)."""
    name = session.log_names.get(catalog_id)
    if name:
        return name, "log", None
    if session.scryfall:
        e = session.scryfall.get(catalog_id)
        if e and e.get("name"):
            return e["name"], "scryfall", e.get("layout")
    name = session.inferred_names.get(catalog_id)
    if name:
        return name, "log_card_id", None
    return None, None, None


def _deck(session, deck):
    if deck is None:
        return None
    out = {"main": [], "sideboard": []}
    for e in deck:
        name, source, _ = card_name(session, e["CatalogId"])
        out["sideboard" if e.get("InSideboard") else "main"].append(
            {"catalog_id": e["CatalogId"], "quantity": e["Quantity"], "name": name,
             "annotation": e.get("Annotation")})
    return out


def _card_table(session, records, deck):
    """Every catalog id of the game (text lines, snapshots, the deck) with its name, where the
    name came from, the vocab status and where the id was seen."""
    seen = {}

    def note(cid, where):
        if cid is None or cid < 0:
            return
        seen.setdefault(cid, set()).add(where)

    for r in records:
        if r["kind"] == "text":
            for ref in r["parsed"]["cards"]:
                note(ref["catalog_id"], "text")
        elif r["kind"] == "snapshot":
            for c in r["cards"]:
                note(c[1], "sideboard" if c[2] == "Sideboard" else "snapshot")
    for e in deck or []:
        note(e["CatalogId"], "deck")
    table = {}
    for cid in sorted(seen):
        name, source, layout = card_name(session, cid)
        table[str(cid)] = {"name": name, "name_source": source, "vocab": session.vocab.status(name, layout),
                           "seen_in": sorted(seen[cid])}
    return table


# ── Files ────────────────────────────────────────────────────────────────────────────────────────


def write_game(path, header, records):
    """The game file: the header on the first line, then one record per line."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(json.dumps(header, ensure_ascii=False, separators=(",", ":")) + "\n")
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")
    os.replace(tmp, path)


def read_game(path):
    """(header, records) of a game file."""
    with open(path, encoding="utf-8") as f:
        lines = [json.loads(l) for l in f if l.strip()]
    if not lines or lines[0].get("kind") != "header" or lines[0].get("format") != FORMAT:
        raise ValueError("%s: not a %s file" % (path, FORMAT))
    if lines[0].get("version") != VERSION:
        raise ValueError("%s: version %s, this reader reads %d" % (path, lines[0].get("version"), VERSION))
    return lines[0], lines[1:]


def game_strings_and_blobs(header, records):
    """Every string of a game file (with where it is) and every raw message's decoded bytes, for
    the leak check."""
    strings, blobs = [], []

    def walk(obj, where):
        if isinstance(obj, str):
            strings.append((where, obj))
        elif isinstance(obj, list):
            for x in obj:
                walk(x, where)
        elif isinstance(obj, dict):
            for k, v in obj.items():
                strings.append((where, k))
                walk(v, where)

    walk(header, "header")
    for r in records:
        where = "line %s %s" % (r.get("line"), r.get("kind"))
        walk({k: v for k, v in r.items() if k != "raw"}, where)
        if "raw" in r:
            blobs.append((where + " raw", lf.unb64(r["raw"])))
    return strings, blobs


# ── Rendering ────────────────────────────────────────────────────────────────────────────────────


def missing_cards(header):
    """(seen, deck only): the names not in the vocab of the cards seen in play (a text line or a
    snapshot outside the sideboard), and of the deck's other cards."""
    seen, deck = set(), set()
    for c in header["cards"].values():
        if c["vocab"] != "missing":
            continue
        (seen if {"text", "snapshot"} & set(c["seen_in"]) else deck).add(c["name"])
    return sorted(seen), sorted(deck - seen)


def summary(header, records):
    """One line describing a game."""
    names = {p["seat"]: p["name"] + ("*" if p["local"] else "") for p in header["players"]}
    res = header["result"]
    if res["winner"] is not None:
        result = "%s wins (%s)" % (names.get(res["winner"], res["winner"]), res["ended_by"])
    elif res["loser"] is not None:
        result = "%s loses (%s)" % (names.get(res["loser"], res["loser"]), res["ended_by"])
    else:
        result = "unfinished"
    first = header["play_first"]["seat"] if header["play_first"] else None
    seen, deck = missing_cards(header)
    return ("game %d  match %d g%d  %s  first %s  turns %d  snapshots %d  lines %d  %s  "
            "not in vocab: seen %s; deck only %s" % (
        header["game_id"], header["match_id"], header["game_number"],
        " vs ".join(names[s] for s in sorted(names)), names.get(first, "?"), header["turns"],
        header["counts"].get("snapshot", 0), header["counts"].get("text", 0), result,
        ", ".join(seen) if seen else "-", ", ".join(deck) if deck else "-"))


def _card_label(cards_table, cid):
    e = cards_table.get(str(cid))
    return (e["name"] if e and e["name"] else "?") + "#%d" % cid


def snapshot_diff(prev, cur, cards_table):
    """The changes from one snapshot to the next, as short lines."""
    out = []
    pp = {p["seat"]: p for p in (prev["players"] if prev else [])}
    for p in cur["players"]:
        o = pp.get(p["seat"])
        ch = []
        for k in ("life", "hand", "library"):
            if o is None or o[k] != p[k]:
                ch.append("%s %s%s" % (k, "" if o is None else "%s→" % o[k], p[k]))
        if ch:
            out.append("seat %d: %s" % (p["seat"], ", ".join(ch)))
    before = {c[0]: c for c in (prev["cards"] if prev else [])}
    after = {c[0]: c for c in cur["cards"]}

    def desc(c):
        zone = c[2] if c[2] == c[3] else "%s/%s" % (c[2], c[3])
        return "%d %s %s o%d c%d" % (c[0], _card_label(cards_table, c[1]), zone, c[4], c[5])

    for cid, c in after.items():
        o = before.get(cid)
        if o is None:
            out.append("+ " + desc(c))
        elif o != c:
            moved = []
            if o[2:4] != c[2:4]:
                moved.append("%s→%s" % (o[2] if o[2] == o[3] else "%s/%s" % (o[2], o[3]),
                                        c[2] if c[2] == c[3] else "%s/%s" % (c[2], c[3])))
            if o[1] != c[1]:
                moved.append("catalog %s→%s" % (_card_label(cards_table, o[1]), _card_label(cards_table, c[1])))
            if o[4:] != c[4:]:
                moved.append("o%d c%d→o%d c%d" % (o[4], o[5], c[4], c[5]))
            out.append("~ %d %s %s" % (cid, _card_label(cards_table, c[1]), "; ".join(moved)))
    for cid, c in before.items():
        if cid not in after:
            out.append("- " + desc(c))
    return out


def show_lines(header, records, messages=False, events=True):
    """A game file as text: the header, then the text lines in order with the changes each
    snapshot brings, the events, and (optionally) the raw messages."""
    out = [summary(header, records)]
    out.append("players: " + ", ".join("seat %d %s%s" % (p["seat"], p["name"], " (local)" if p["local"] else "")
                                       for p in header["players"]))
    if header["deck"]:
        for part in ("main", "sideboard"):
            out.append("deck %s: %s" % (part, ", ".join("%d %s" % (e["quantity"], e["name"] or "#%d" % e["catalog_id"])
                                                       for e in header["deck"][part])))
    prev = None
    n = 0
    for r in records:
        k = r["kind"]
        head = "%6d %s " % (r["line"], r["t"])
        if k == "snapshot":
            n += 1
            diff = snapshot_diff(prev, r, header["cards"]) if prev else ["(first snapshot: %d cards)" % len(r["cards"])]
            if not diff:
                diff = ["(no change)" if prev["cards"] == r["cards"] else "(order of the cards only)"]
            out.append(head + "snapshot %d" % n)
            out.extend("                     " + d for d in diff)
            prev = r
        elif k == "text":
            p = r["parsed"]
            out.append(head + "[%s] %s" % (p["kind"], r["text"]))
        elif k == "message":
            if messages:
                out.append(head + "msg %s %d bytes" % (r["op"], r["length"]))
        elif k == "deck":
            out.append(head + "deck used")
        elif k == "send":
            if events:
                out.append(head + "send %s" % r["class"])
        elif k == "event":
            if events:
                out.append(head + "event (%s|%s) %s" % (r["category"], r["subject"], r["body"].split("\n")[0][:100]))
    return out
