"""MTGO catalog ids to card names, and the engine's vocab check.

A catalog id's name comes from the log's own text lines (`@[Name@:<catalog id>,<card id>:@]`),
else from Scryfall (`/cards/mtgo/<id>`), whose answers are kept in a JSON cache under
`.cache/mtgo/`. Only the catalog id is sent; offline, the cache and the log's names are used and
an unknown id keeps a null name.
"""

import json
import os
import re
import time
import unicodedata
import urllib.error
import urllib.request

REPO = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
VOCAB_H = os.path.join(REPO, "src", "card_vocab.h")
CACHE = os.path.join(REPO, ".cache", "mtgo", "scryfall_mtgo.json")
SCRYFALL = "https://api.scryfall.com/cards/mtgo/%d"
USER_AGENT = "robomage-mtgo-import/1.0"
REQUEST_GAP = 0.15  # seconds between Scryfall requests


def fold(name):
    """A card name compared case-, accent- and punctuation-insensitively."""
    s = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]", "", s)


class Vocab:
    """The implemented cards (`card_vocab_entries`) and the token band's display names
    (`token_vocab_entries`) of `src/card_vocab.h`, folded."""

    def __init__(self, path=VOCAB_H):
        text = open(path, encoding="utf-8").read()
        cards = text[text.index("card_vocab_entries[] = {"):text.index("CARD_VOCAB_SIZE =")]
        tokens = text[text.index("token_vocab_entries[] = {"):text.index("TOKEN_VOCAB_SIZE =")]
        self.names = {}  # folded → the vocab's spelling
        for n, _ in re.findall(r'\{"((?:[^"\\]|\\.)*)",\s*(\d+)\}', cards):
            n = n.replace('\\"', '"')
            self.names.setdefault(fold(n), n)
        self.cards = set(self.names)
        self.tokens = {fold(n) for _, n, _ in re.findall(r'\{"([a-z0-9_]+)",\s*"([^"]*)",\s*(\d+)\}', tokens)}

    def has_card(self, name):
        """Whether a card name (or either face of a `A // B` / `A/B` name) is in the vocab."""
        if fold(name) in self.cards:
            return True
        parts = [p for p in re.split(r"\s*//?\s*", name) if p]
        return len(parts) > 1 and any(fold(p) in self.cards for p in parts)

    def engine_name(self, name):
        """The vocab's spelling of a card name, the name a deck line gives the engine: the name
        itself, else the first face of a `A // B` / `A/B` name that is in the vocab; the name
        unchanged when neither is."""
        if fold(name) in self.names:
            return self.names[fold(name)]
        for p in re.split(r"\s*//?\s*", name):
            if p and fold(p) in self.names:
                return self.names[fold(p)]
        return name

    def status(self, name, layout=None):
        """"card" (in the vocab), "token", "missing", or None for an unknown name. A token is a
        name written `<Name> Token`, a Scryfall token layout, or a name of the token band that
        is no card of the vocab (the log writes some tokens without the suffix)."""
        if not name:
            return None
        if self.has_card(name):
            return "card"
        if name.endswith(" Token") or layout in ("token", "double_faced_token", "emblem"):
            return "token"
        if fold(name) in self.tokens:
            return "token"
        return "missing"


class ScryfallNames:
    """catalog id → {"name", "layout"} from Scryfall, cached. A 404 is cached as {"name": None}."""

    def __init__(self, path=CACHE, online=True, log=None):
        self.path, self.online, self.log = path, online, log
        self.cache = {}
        self._last = 0.0
        self._dirty = False
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                self.cache = json.load(f)

    def get(self, catalog_id):
        key = str(catalog_id)
        if key in self.cache:
            return self.cache[key]
        if not self.online:
            return None
        wait = REQUEST_GAP - (time.monotonic() - self._last)
        if wait > 0:
            time.sleep(wait)
        self._last = time.monotonic()
        req = urllib.request.Request(SCRYFALL % int(catalog_id),
                                     headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=20) as resp:
                card = json.load(resp)
            entry = {"name": card.get("name"), "layout": card.get("layout")}
        except urllib.error.HTTPError as e:
            if e.code != 404:
                if self.log:
                    self.log("scryfall: catalog id %s: HTTP %d" % (key, e.code))
                return None
            entry = {"name": None}
        except (urllib.error.URLError, OSError, ValueError) as e:
            if self.log:
                self.log("scryfall: offline (%s); names from the cache and the log only" % e)
            self.online = False
            return None
        self.cache[key] = entry
        self._dirty = True
        return entry

    def save(self):
        if not self._dirty:
            return
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self.cache, f, indent=1, sort_keys=True)
        os.replace(tmp, self.path)
        self._dirty = False
