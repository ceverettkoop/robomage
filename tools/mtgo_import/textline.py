"""The MTGO game log's text lines (opcode 0x1103) parsed into a kind, the acting player, the
card references, the targets and the ability text.

A line is written `@P<text>`: `@P` is a line prefix (two of them on "joined the game"), the
players are written by bare account name, and a card is `@[<name>@:<2 × catalog id>,<card id>:@]`.
The parse works on a skeleton of the line: each card reference replaced by `<Cn>`, each
player's name by `<Pn>` (n = the player's seat id) and the parenthesised ability text by `<Q>`;
the skeleton is matched against `LINE_KINDS`, in order. A line no row matches has kind
"unknown"; its cards, players and targets are still extracted.
"""

import re

CARD_REF = re.compile(r"@\[(.*?)@:(\d+),(\d+):@\]")

# Count words used by the log ("puts two cards", "mulligans to six cards").
NUMBER_WORDS = {"a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
                "eight": 8, "nine": 9, "ten": 10}

C = r"<C\d+>"
P = r"<P\d+>"
CARDS = r"(?:<C\d+>(?:, (?:and )?|,? and )?)+"
OBJ = r"(?:<C\d+>|<P\d+>|[^.]+?)"

# (kind, skeleton regex). Named groups: actor (a <Pn>), card, objects (a list), source,
# count, counter, number, cost, how, rest. Ordered: the first match wins.
LINE_KINDS = [
    ("turn", r"Turn (?P<number>\d+): (?P<actor>%s)" % P),
    ("roll", r"(?P<actor>%s) rolled a (?P<number>\d+)\." % P),
    ("joined", r"(?P<actor>%s) joined the game\." % P),
    ("left", r"(?P<actor>%s) has left the game\." % P),
    ("play_first", r"(?P<actor>%s) chooses to (?P<how>play|draw) first\." % P),
    ("opening_hand", r"(?P<actor>%s) begins the game with (?P<count>\w+) cards in hand\." % P),
    ("mulligan", r"(?P<actor>%s) mulligans to (?P<count>\w+) cards\." % P),
    ("mulligan_bottom", r"(?P<actor>%s) puts (?P<count>a|\w+) cards? on the bottom of their library and begins "
                        r"the game with (?P<number>\w+) cards in hand\." % P),
    ("skip_draw", r"(?P<actor>%s) skips their draw step\." % P),
    ("draw", r"(?P<actor>%s) draws (?P<count>a|\w+) cards?(?: with (?P<source>%s))?\." % (P, C)),
    ("play_land", r"(?P<actor>%s) plays (?P<card>%s)\." % (P, C)),
    ("cast", r"(?P<actor>%s) casts (?P<card>%s)(?P<rest>.*)" % (P, C)),
    ("activate", r"(?P<actor>%s) activates an ability of (?P<card>%s)(?P<rest>.*)" % (P, C)),
    ("trigger", r"(?P<actor>%s) puts a triggered ability from (?P<card>%s) onto the stack(?P<rest>.*)" % (P, C)),
    ("library_top", r"(?P<actor>%s) puts (?P<count>\w+) cards? on top of their library\." % P),
    ("to_graveyard", r"(?P<actor>%s) puts (?P<objects>%s) into their graveyard\." % (P, CARDS)),
    ("attacked", r"(?:(?P<actor>%s)|(?P<defender>%s)'s (?P<card>%s)) is being attacked by (?P<objects>%s)"
                 % (P, P, C, CARDS)),
    ("block", r"(?P<card>%s) blocks (?P<objects>%s)\." % (C, CARDS)),
    ("stop_blocking", r"(?:(?P<actor>%s)|(?P<card>%s)) stops blocking\." % (P, C)),
    ("counter_add", r"(?P<actor>%s) puts (?P<count>a|an|\w+) (?P<counter>.+?) counters? on (?P<objects>.+)\."
                    % P),
    ("counter_remove", r"(?P<actor>%s) removes (?P<count>a|an|\w+) (?P<counter>.+?) counters? from "
                       r"(?P<objects>.+)\." % P),
    ("use_ability", r"(?P<actor>%s) (?P<how>chooses|declines) to use (?P<card>%s)'s ability\." % (P, C)),
    ("mill", r"(?P<actor>%s) mills (?P<objects>%s)\." % (P, CARDS)),
    ("exile_self", r"(?P<actor>%s) exiles (?P<card>%s) with its own ability\." % (P, C)),
    ("exile", r"(?P<actor>%s) exiles (?P<objects>%s) with (?:with )?(?P<source>%s)\." % (P, CARDS, C)),
    ("replacement", r"(?P<actor>%s) applies replacement effect from (?P<card>%s)\." % (P, C)),
    ("counter_spell", r"(?P<actor>%s) counters (?P<object>%s) with (?P<source>%s)\." % (P, OBJ, C)),
    ("reveal", r"(?P<actor>%s) reveals (?:(?P<count>\w+) cards )?(?:(?P<objects>%s) )?with (?P<source>%s)"
               r"(?:: (?P<revealed>%s))?\." % (P, CARDS, C, CARDS)),
    ("bounce", r"(?P<actor>%s) returns (?P<card>%s) to its owner's hand with (?:with )?(?P<source>%s)"
               r"(?:'s ability)?\." % (P, C, C)),
    ("token", r"(?P<actor>%s)'s (?P<source>%s) creates (?:a|an) (?P<token>.+?)\." % (P, C)),
    ("investigate", r"(?P<actor>%s) investigates\." % P),
    ("draw_more", r"(?:(?P<actor>%s)|(?P<card>%s)) increases the number of cards drawn by (?P<player>%s) by "
                  r"(?P<count>\w+)\." % (P, C, P)),
    ("fizzle", r"(?:(?P<actor>%s)'s )?(?P<object>.+?) is removed from the stack because it has no legal "
               r"targets\." % P),
    ("prepare", r"(?P<card>%s) prepares (?P<rest>.+)" % C),
    ("transform", r"(?P<card>%s) transforms into (?P<into>%s)\." % (C, C)),
    ("shuffle", r"(?P<actor>%s) shuffles their library\." % P),
    ("discard", r"(?P<actor>%s) discards (?P<objects>%s)\." % (P, CARDS)),
    ("concede", r"(?P<actor>%s) has conceded from the game\." % P),
    ("win", r"(?P<actor>%s) wins the game\." % P),
]
_COMPILED = [(k, re.compile("^" + r + "$")) for k, r in LINE_KINDS]


def count_value(word):
    """A count word or numeral as an int, else None."""
    if word is None:
        return None
    if word.isdigit():
        return int(word)
    return NUMBER_WORDS.get(word.lower())


def _card(m):
    """A card reference: the line's number after `@:` is twice the catalog id the snapshots and
    the deck use (`text_id`; `catalog_id` is half of it, None if it is odd)."""
    text_id = int(m.group(2))
    return {"name": m.group(1), "catalog_id": text_id // 2 if text_id % 2 == 0 else None, "text_id": text_id,
            "card_id": int(m.group(3))}


def card_refs(text):
    """The card references of a text, in order: [{"name", "catalog_id", "text_id", "card_id"}]."""
    return [_card(m) for m in CARD_REF.finditer(text)]


def skeleton(text, players):
    """(skeleton, cards, prefixes, quote). `players` is {seat id: name}."""
    prefixes = 0
    while text.startswith("@P"):
        text = text[2:]
        prefixes += 1
    cards = []

    def sub_card(m):
        cards.append(_card(m))
        return "<C%d>" % (len(cards) - 1)

    sk = CARD_REF.sub(sub_card, text)
    for seat, name in sorted(players.items(), key=lambda kv: -len(kv[1])):
        if name:
            sk = re.sub(r"(?<![\w])" + re.escape(name) + r"(?![\w])", "<P%d>" % seat, sk)
    # The ability text: the parenthesised part (a trigger's or activation's text, a spell's
    # chosen X). It may hold parentheses itself, so it runs from the first "(" to the last ")"
    # that is followed only by an optional targeting clause and the full stop.
    # A spell's chosen X after its full stop, behind another parenthesised part and a targeting
    # clause ("casts X (with 2 colors) targeting Y.(X is 1.)"), joins that part's text.
    chosen_x = None
    mx = re.search(r"\.\((X is \d+\.?)\)$", sk)
    if mx and "(" in sk[:mx.start()]:
        chosen_x = mx.group(1)
        sk = sk[:mx.start()] + "."
    quote = None
    m = re.search(r"(\.?) ?\((.*)\)(?=(?: targeting [^()]*)?\.?$)", sk)
    if m:
        quote = m.group(2)
        sk = sk[:m.start()] + m.group(1) + " <Q>" + sk[m.end():]
    if chosen_x:
        quote = quote + "; " + chosen_x if quote else chosen_x
    return sk, cards, prefixes, quote


def _ref(token, cards):
    """A skeleton object (`<Cn>`, `<Pn>` or text) as a reference."""
    m = re.fullmatch(r"<C(\d+)>", token)
    if m:
        return {"card": cards[int(m.group(1))]}
    m = re.fullmatch(r"<P(\d+)>", token)
    if m:
        return {"player": int(m.group(1))}
    return {"text": token}


def _ref_list(text, cards):
    """A list `X, Y, and Z` / `X and Y` of skeleton objects as references."""
    parts = [p for p in re.split(r",? and |, ", text.strip()) if p]
    return [_ref(p.strip(), cards) for p in parts]


def _seat(token):
    m = re.fullmatch(r"<P(\d+)>", token or "")
    return int(m.group(1)) if m else None


def parse_line(text, players):
    """A text line's parse: {"kind", "actor" (seat id or None), "cards" (every reference, in
    order), "targets", "ability_text", and the kind's own fields}. `players` is {seat id: name}
    of the game's players, as written in the text."""
    sk, cards, prefixes, quote = skeleton(text, players)
    out = {"kind": "unknown", "actor": None, "cards": cards, "targets": [], "ability_text": quote}
    if prefixes != 1:
        out["prefixes"] = prefixes
    if prefixes == 0:
        # Without the `@P` prefix a line is a player's chat message, not a game event.
        out["kind"] = "chat"
        return out
    body = sk
    tm = re.search(r" targeting (.+?)\.?$", body)
    if tm:
        out["targets"] = _ref_list(tm.group(1), cards)
        body = body[:tm.start()] + ("." if body.endswith(".") else "")
    for kind, rx in _COMPILED:
        m = rx.match(body)
        if not m:
            continue
        g = {k: v for k, v in m.groupdict().items() if v is not None}
        out["kind"] = kind
        out["actor"] = _seat(g.pop("actor", None))
        for key in ("card", "source", "object", "into"):
            if key in g:
                out[key] = _ref(g.pop(key), cards)
        for key in ("revealed", "objects"):
            if key in g:
                out[key] = _ref_list(g.pop(key), cards)
        for key in ("defender", "player"):
            if key in g:
                out[key] = _seat(g.pop(key))
        for key in ("count", "number"):
            if key in g:
                out[key] = count_value(g.pop(key))
        if kind == "mulligan_bottom":
            out["hand_size"] = out.pop("number")
        rest = g.pop("rest", None)
        if kind == "cast" and rest is not None:
            out.update(_cast_rest(rest))
        elif kind == "prepare":
            out["prepared"] = rest
        out.update(g)
        break
    if out["kind"] == "unknown" and out["actor"] is None:
        m = re.match(r"^(<P\d+>)", sk)
        out["actor"] = _seat(m.group(1)) if m else None
    return out


def _cast_rest(rest):
    """A cast line's tail after the card: how it was cast."""
    rest = rest.strip()
    if rest in ("", ".", ". <Q>", "<Q>", "<Q>."):
        return {}
    m = re.fullmatch(r"by paying (.+?) with (\w+)\.?", rest)
    if m:
        return {"cost": m.group(1), "how": m.group(2)}
    m = re.fullmatch(r"by (.+?)(?: with (\w+))?\.?", rest)
    if m:
        out = {"cost": m.group(1)}
        if m.group(2):
            out["how"] = m.group(2)
        return out
    if rest.rstrip(".") == "without paying its mana cost":
        return {"how": "free"}
    return {"cast_rest": rest}
