"""Reading the MTGO client's log files: `mtgo.log` into records, records into games, the raw
game messages they carry, and the `Match_GameLog_*.dat` per-match text logs.

Standard library only. Nothing here anonymizes: the game files are built from these records by
`gamefile.py`, which replaces the account names.
"""

import base64
import json
import re
import struct

# A record starts on a line `HH:MM:SS [LVL] (Category|Subject) body`; the lines after it up to
# the next such line (stack traces, multi-line details) are its continuation.
RECORD_START = re.compile(r"^(\d\d:\d\d:\d\d) \[([A-Z]{3})\] (.*)$")
CATEGORY = re.compile(r"^\(([^|)]*)\|(.*?)\)(?: (.*))?$")

SNAPSHOT_SUBJECT = re.compile(r"^Game Play Status Update for Game ID: (\d+), Match ID: (\d+), Event ID: (\d+)$")
DECK_SUBJECT = re.compile(r"^Username: (.+) Deck Used in Game ID: (\d+)$")
META_MESSAGE = re.compile(
    r'\{"MatchToken":"([0-9a-f-]{36})","MatchID":(\d+),"GameID":(\d+),"MetaMessage":\[([0-9,]*)\]\}')
SEND_CLASS = re.compile(r"^Send Class: (\S+)")

# Patterns that tie a record to a game or a match (searched over the record's whole text).
GAME_ID_PATTERNS = [
    re.compile(r"Game ID: (\d+)"),
    re.compile(r'"GameID":(\d+)'),
    re.compile(r"GameId=(\d+)"),
    re.compile(r"[0-9a-f-]{36}:(\d+)"),
    re.compile(r"for Game: (\d+)"),
]
MATCH_ID_PATTERNS = [
    re.compile(r"Match ID: (\d+)"),
    re.compile(r'"MatchID":(\d+)'),
    re.compile(r"MatchId=(\d+)"),
    re.compile(r"Match Id:(\d+)"),
]
UUID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")
LOGIN_IDS = re.compile(r"PlayerIds=([0-9,]+)")

# The user's outgoing messages kept with a game (type only; the log has no content for them).
GAME_SEND_CLASSES = {
    "GsMessageMessage", "GsConnectMessage", "GsCloseMatchMessage", "FlsGameSubmitSideboardMessage",
    "FlsMatchDeckGetReqMessage",
}

OP_GAME_STATE = 0x122C
OP_LOG_LINE = 0x1103
OP_PLAYERS = 0x1104
OPCODE_NAMES = {
    OP_GAME_STATE: "game_state",
    OP_LOG_LINE: "log_line",
    OP_PLAYERS: "players",
}

# Client chatter that names a game's cards by id but says nothing the snapshots do not.
DROPPED_SUBJECT_PREFIXES = ("+++++++++ UpdateBFCardDefault",)


class Record:
    """One log record: its first line's number (1-based), time, level, category, subject, body
    (the rest of the first line) and continuation lines."""

    __slots__ = ("line", "time", "level", "category", "subject", "body", "cont")

    def __init__(self, line, time, level, category, subject, body, cont):
        self.line, self.time, self.level = line, time, level
        self.category, self.subject, self.body, self.cont = category, subject, body, cont

    def text(self):
        """The record's whole text: the first line's content after the level, then the
        continuation lines."""
        head = "(%s|%s) %s" % (self.category, self.subject, self.body) if self.category is not None else self.body
        return "\n".join([head] + self.cont)


def read_records(path):
    """The log's records, in file order."""
    with open(path, encoding="utf-8", errors="surrogateescape", newline="") as f:
        lines = f.read().split("\n")
    records = []
    cur = None
    for n, raw in enumerate(lines, 1):
        line = raw[:-1] if raw.endswith("\r") else raw
        m = RECORD_START.match(line)
        if m:
            time, level, rest = m.groups()
            c = CATEGORY.match(rest)
            if c:
                cur = Record(n, time, level, c.group(1), c.group(2), c.group(3) or "", [])
            else:
                cur = Record(n, time, level, None, None, rest, [])
            records.append(cur)
        elif cur is not None:
            cur.cont.append(line)
    return records


class Message:
    """A raw server game message (`GsMessageMessage`'s `MetaMessage`): the bytes, their declared
    length (u32 LE) and opcode (u16 LE)."""

    __slots__ = ("match_token", "match_id", "game_id", "data", "length", "opcode")

    def __init__(self, match_token, match_id, game_id, data):
        self.match_token, self.match_id, self.game_id, self.data = match_token, match_id, game_id, data
        self.length, self.opcode = struct.unpack_from("<IH", data, 0) if len(data) >= 6 else (0, 0)


def record_messages(rec):
    """The raw game messages a record carries (any line of it)."""
    out = []
    for line in [rec.body] + rec.cont:
        if '"MetaMessage"' not in line:
            continue
        for m in META_MESSAGE.finditer(line):
            data = bytes(int(x) for x in m.group(4).split(",")) if m.group(4) else b""
            out.append(Message(m.group(1), int(m.group(2)), int(m.group(3)), data))
    return out


def log_line_text(data):
    """The UTF-8 text of an opcode 0x1103 message: a u32 length at offset 20, then the text."""
    if len(data) < 24:
        return None
    n = struct.unpack_from("<I", data, 20)[0]
    return data[24:24 + n].decode("utf-8", errors="replace")


def players_entries(data):
    """The (login id, name) entries of an opcode 0x1104 message: u16 count at offset 18, then per
    entry (from offset 22) u32 login id, u32 name length, the name, three bytes. Empty when the
    layout does not fit."""
    out = []
    try:
        count = struct.unpack_from("<H", data, 18)[0]
        off = 22
        for _ in range(count):
            login, n = struct.unpack_from("<II", data, off)
            if n > 64:
                return []
            out.append((login, data[off + 8:off + 8 + n].decode("utf-8")))
            off += 8 + n + 3
    except (struct.error, UnicodeDecodeError):
        return []
    return out


def b64(data):
    return base64.b64encode(data).decode("ascii")


def unb64(text):
    return base64.b64decode(text)


# ── Games ────────────────────────────────────────────────────────────────────────────────────────


class Game:
    """A game found in the log: its ids, its records (in log order) and its match."""

    def __init__(self, game_id, match_id, event_id):
        self.game_id, self.match_id, self.event_id = game_id, match_id, event_id
        self.match_token = None
        self.number = 0           # 1-based number within its match, in log order
        self.records = []         # (role, Record); role "game" or "match"
        self.first_line = self.last_line = 0  # the first and last record naming the game


def find_games(records):
    """The games of the log (those with at least one state snapshot), in order of their first
    snapshot, each with the records that belong to it.

    A record belongs to a game when it names the game's id. A record that names only the game's
    match (by id or token) belongs to the game in whose stretch of the match it falls: the
    stretch of game i runs from just after game i-1's last record to game i's last record (the
    last game's to the match's last record), so the sideboarding before a game goes with it. The
    user's outgoing game messages (`Send Class: …`, `GAME_SEND_CLASSES`) belong the same way."""
    games = {}
    order = []
    for rec in records:
        if rec.category == "Twitch Info":
            m = SNAPSHOT_SUBJECT.match(rec.subject or "")
            if m and int(m.group(1)) not in games:
                g = Game(int(m.group(1)), int(m.group(2)), int(m.group(3)))
                games[g.game_id] = g
                order.append(g)
    token_to_match = {}
    for rec in records:
        for msg in record_messages(rec):
            token_to_match[msg.match_token] = msg.match_id
    for g in order:
        for tok, mid in token_to_match.items():
            if mid == g.match_id:
                g.match_token = tok
    match_ids = {g.match_id for g in order}

    # Tag every record with the game or match it names.
    tagged = []  # (rec, game_id or None, match_id or None)
    for rec in records:
        if rec.category == "DuelScene" and (rec.subject or "") == "" and rec.body.startswith(DROPPED_SUBJECT_PREFIXES):
            continue
        text = rec.text()
        gid = None
        for p in GAME_ID_PATTERNS:
            for m in p.finditer(text):
                if int(m.group(1)) in games:
                    gid = int(m.group(1))
                    break
            if gid:
                break
        mid = None
        if gid is None:
            for p in MATCH_ID_PATTERNS:
                for m in p.finditer(text):
                    if int(m.group(1)) in match_ids:
                        mid = int(m.group(1))
                        break
                if mid:
                    break
            if mid is None:
                for m in UUID.finditer(text):
                    if token_to_match.get(m.group(0)) in match_ids:
                        mid = token_to_match[m.group(0)]
                        break
        tagged.append((rec, gid, mid))

    # A game's last line ignores the client's disposal of its scene, logged after the next game
    # has started.
    for rec, gid, _ in tagged:
        if gid is not None:
            g = games[gid]
            g.first_line = g.first_line or rec.line
            if not (rec.subject or "").startswith("Dispose DuelScene"):
                g.last_line = rec.line
    by_match = {}
    for g in order:
        by_match.setdefault(g.match_id, []).append(g)
    for mid, gs in by_match.items():
        gs.sort(key=lambda g: g.first_line)
        for i, g in enumerate(gs, 1):
            g.number = i
    match_last = {}
    for rec, gid, mid in tagged:
        m = games[gid].match_id if gid is not None else mid
        if m is not None:
            match_last[m] = rec.line

    def stretch_game(match_id, line):
        gs = by_match[match_id]
        for g in gs:
            if line <= g.last_line:
                return g
        return gs[-1] if line <= match_last.get(match_id, 0) else None

    # The span of every game's stretch, for the untagged outgoing messages.
    spans = []
    for mid, gs in by_match.items():
        start = 0
        for g in gs:
            end = g.last_line if g is not gs[-1] else match_last[mid]
            spans.append((start, end, g))
            start = end + 1
    first_tagged = {}
    for rec, gid, mid in tagged:
        m = games[gid].match_id if gid is not None else mid
        if m is not None and m not in first_tagged:
            first_tagged[m] = rec.line

    for rec, gid, mid in tagged:
        if gid is not None:
            games[gid].records.append(("game", rec))
        elif mid is not None:
            g = stretch_game(mid, rec.line)
            if g is not None:
                g.records.append(("match", rec))
        elif rec.category == "DEFAULT":
            m = SEND_CLASS.match(rec.body)
            if not m or m.group(1) not in GAME_SEND_CLASSES:
                continue
            for start, end, g in spans:
                if first_tagged.get(g.match_id, 0) <= rec.line and start <= rec.line <= end:
                    g.records.append(("match", rec))
                    break
    return order


def snapshot_of(rec):
    """A snapshot record's parsed JSON, or None."""
    if rec.category != "Twitch Info" or not SNAPSHOT_SUBJECT.match(rec.subject or ""):
        return None
    return json.loads(rec.body)


def deck_of(rec):
    """A `Deck Used` record's (account name, game id, entries), or None."""
    if rec.category != "Twitch Info":
        return None
    m = DECK_SUBJECT.match(rec.subject or "")
    if not m:
        return None
    return m.group(1), int(m.group(2)), json.loads(rec.body)


# ── Account names and login ids ──────────────────────────────────────────────────────────────────

NAME_PATTERNS = [
    re.compile(r'"(?:ScreenName|PlayerName|UserName|Username)":"((?:[^"\\]|\\.)+)"'),
    re.compile(r"Username[:=] ?([^\s,)]+)"),
    re.compile(r"User Name: ([^\s,)]+)"),
]


def collect_account_names(records):
    """Every account name the log mentions: the snapshots' players, the deck lines' users, the
    names in JSON user fields (standings, leaderboards, pairings), trade participants, and the
    names in the raw player-list messages (opcode 0x1104). Returns (names, login ids), the login
    ids being those of the games' players (`PlayerIds=`, the player-list messages)."""
    names = set()
    logins = set()
    for rec in records:
        snap = None
        if rec.category == "Twitch Info":
            snap = snapshot_of(rec)
        if snap:
            for p in snap.get("Players", []):
                names.add(p["Name"])
            continue
        text = rec.text()
        for p in NAME_PATTERNS:
            for m in p.finditer(text):
                names.add(m.group(1).replace('\\"', '"'))
        for m in LOGIN_IDS.finditer(text):
            logins.update(int(x) for x in m.group(1).split(",") if x)
        for msg in record_messages(rec):
            if msg.opcode == OP_PLAYERS:
                for login, name in players_entries(msg.data):
                    names.add(name)
                    logins.add(login)
    names.discard("")
    return names, logins


# ── The per-match `.dat` game log ────────────────────────────────────────────────────────────────


def _read_7bit(data, off):
    """A .NET 7-bit encoded integer at `off`: (value, next offset)."""
    value = shift = 0
    while True:
        b = data[off]
        off += 1
        value |= (b & 0x7F) << shift
        shift += 7
        if not b & 0x80:
            return value, off


def read_dat(path):
    """A `Match_GameLog_<uuid>.dat` file: {"version", "match_token", "kind", "token", "entries":
    [(ticks, flag, text)]}. Layout: byte version, byte flag, length-prefixed uuid, byte kind,
    byte flag, length-prefixed uuid, then entries of an 8-byte .NET tick count (LE), one byte and
    a 7-bit-length-prefixed UTF-8 text."""
    data = open(path, "rb").read()
    off = 0
    version, _flag = data[0], data[1]
    off = 2
    n, off = _read_7bit(data, off)
    token1 = data[off:off + n].decode("ascii")
    off += n
    kind, _flag2 = data[off], data[off + 1]
    off += 2
    n, off = _read_7bit(data, off)
    token2 = data[off:off + n].decode("ascii")
    off += n
    entries = []
    while off + 9 <= len(data):
        ticks = struct.unpack_from("<q", data, off)[0]
        flag = data[off + 8]
        n, o2 = _read_7bit(data, off + 9)
        entries.append((ticks, flag, data[o2:o2 + n].decode("utf-8", errors="replace")))
        off = o2 + n
    return {"version": version, "match_token": token1, "kind": kind, "token": token2, "entries": entries,
            "trailing_bytes": len(data) - off}
