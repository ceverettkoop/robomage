"""Account names and login ids replaced by pseudonyms of the same byte length, and the check that
a finished game file holds none of the real ones.

The mapping is a function of the log alone (the names it mentions, in a fixed order), so the
same log gives the same pseudonyms; it is never written anywhere.
"""

import re
import struct

ALNUM = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def _b36(k):
    s = ""
    while True:
        s = ALNUM[k % 36] + s
        k //= 36
        if not k:
            return s


def _fit(base, k, n):
    """A pseudonym of exactly n ASCII characters from a base word and an index."""
    for s in (base + _b36(k), base[0] + _b36(k), _b36(k)):
        if len(s) <= n:
            return s + "x" * (n - len(s))
    return None


class Anonymizer:
    """`names`: every account name of the log; `players`: the games' players, in order of first
    appearance; `local`: the local user's names. The local user becomes "User…", the other game
    players "Opp<k>…", every other account "Anon<k>…", each padded with "x" (or shortened) to the
    real name's UTF-8 byte length. Login ids become numbers of the same digit count."""

    def __init__(self, names, players, local, logins):
        self.names = set(names) | set(players) | set(local)
        taken = {n.lower() for n in self.names}
        self.map = {}
        used = set()

        def assign(name, base, k):
            n = len(name.encode("utf-8"))
            while True:
                s = _fit(base, k, n)
                if s is None:
                    raise ValueError("no pseudonym fits a %d-byte name" % n)
                if s.lower() not in taken and s.lower() not in used:
                    used.add(s.lower())
                    self.map[name] = s
                    return k + 1
                k += 1

        for name in sorted(local):
            assign(name, "User", 0)
        k = 1
        for name in players:
            if name not in self.map:
                k = assign(name, "Opp", k)
        k = 1
        for name in sorted(self.names):
            if name not in self.map:
                k = assign(name, "Anon", k)
        self.players = set(players) | set(local)
        self.logins = {}
        for i, login in enumerate(sorted(logins), 1):
            digits = len(str(login))
            self.logins[login] = 10 ** (digits - 1) + i if digits > 1 else i % 10
        # The game players' names are replaced wherever they occur; any other account name only
        # as a whole word (a short name may be part of a card's name).
        own = sorted(self.players, key=len, reverse=True)
        other = sorted(self.names - self.players, key=len, reverse=True)
        self._own_rx = re.compile("|".join(re.escape(n) for n in own), re.I) if own else None
        self._other_rx = (re.compile(r"(?<![A-Za-z0-9_])(?:" + "|".join(re.escape(n) for n in other) +
                                     r")(?![A-Za-z0-9_])", re.I) if other else None)
        self._own_brx = re.compile(b"|".join(re.escape(n.encode("utf-8")) for n in own), re.I) if own else None
        self._lower = {n.lower(): self.map[n] for n in self.names}
        self._login_rx = (re.compile(r"(?<!\d)(?:" + "|".join(str(x) for x in sorted(self.logins, reverse=True)) +
                                     r")(?!\d)") if self.logins else None)

    def pseudonym(self, name):
        return self.map.get(name) or self._lower.get(name.lower())

    def text(self, s):
        """A string with every account name and login id replaced."""
        if self._own_rx:
            s = self._own_rx.sub(lambda m: self._lower[m.group(0).lower()], s)
        if self._other_rx:
            s = self._other_rx.sub(lambda m: self._lower[m.group(0).lower()], s)
        if self._login_rx:
            s = self._login_rx.sub(lambda m: str(self.logins[int(m.group(0))]), s)
        return s

    def data(self, b):
        """Raw message bytes with the game players' names (and any other account name, whole
        word) and the login ids (u32 LE) replaced in place: the length never changes."""
        if self._own_brx:
            b = self._own_brx.sub(lambda m: self._lower[m.group(0).decode("utf-8").lower()].encode(), b)
        if self._other_rx:
            # Decoded as Latin-1 so every byte is one character and offsets stay put.
            t = b.decode("latin-1")
            t2 = self._other_rx.sub(lambda m: self._lower[m.group(0).lower()]
                                    if m.group(0).lower() in self._lower else m.group(0), t)
            if t2 != t:
                b = t2.encode("latin-1")
        for real, fake in self.logins.items():
            if real < 2 ** 32:
                b = b.replace(struct.pack("<I", real), struct.pack("<I", fake))
        return b

    def walk(self, obj):
        """A JSON value with `text` applied to every string (keys included)."""
        if isinstance(obj, str):
            return self.text(obj)
        if isinstance(obj, list):
            return [self.walk(x) for x in obj]
        if isinstance(obj, dict):
            return {self.text(k): self.walk(v) for k, v in obj.items()}
        return obj


def find_leaks(strings, blobs, names, logins):
    """Every real account name (case-insensitive substring) or login id (decimal in a string,
    u32 LE in a blob) found: [(what, where)]. `strings` and `blobs` are [(where, value)];
    `names` is {real name: label} and `logins` {login id: label}: a hit is reported by its
    label, so the report itself names no account."""
    hits = []
    low_names = sorted({n.lower(): label for n, label in names.items() if n}.items())
    for where, s in strings:
        ls = s.lower()
        for n, label in low_names:
            if n in ls:
                hits.append(("account name of %s" % label, where))
        for login, label in logins.items():
            if re.search(r"(?<!\d)%d(?!\d)" % login, s):
                hits.append(("login id of %s" % label, where))
    for where, b in blobs:
        lb = b.lower()
        for n, label in low_names:
            if n.encode("utf-8") in lb:
                hits.append(("account name of %s" % label, where))
        for login, label in logins.items():
            if login < 2 ** 32 and struct.pack("<I", login) in b:
                hits.append(("login id of %s" % label, where))
    return hits
