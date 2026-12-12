"""What a card's Forge script (`bin/resources/cardsfolder/`) says an ability does to a library.

The reconstruction asks one question of a script: when this spell or ability resolves, does it
search a library, shuffle one, put cards from a hand or from the stack into one, look at its top
cards and put the rest on the bottom, or put a graveyard into it? `library_steps` walks the
ability's `SubAbility$` chain and answers with a list of steps, in the order the engine runs
them (`src/effects/effect_change_zone.cpp`, `effect_dig.cpp`, `effect_change_zone_all.cpp`,
`effect_shuffle.cpp`, `src/systems/stack_manager.cpp` for a spell shuffled into its library).
"""

import glob
import os
import re

import cards as cardmod

CARDSFOLDER = os.path.join(cardmod.REPO, "bin", "resources", "cardsfolder")


def name_to_uid(name):
    """The engine's `name_to_uid`: lowercase, space / `-` / `/` to `_`, other characters
    dropped, `__` collapsed."""
    s = re.sub(r"[ \-/]", "_", name.lower())
    s = re.sub(r"[^a-z0-9_]", "", s)
    while "__" in s:
        s = s.replace("__", "_")
    return s


def parse_params(body):
    """`SP$ Dig | DigNum$ 5 | …` as a dict; the leading `SP$`/`AB$`/`DB$` as `_type` and the
    category as `_api`."""
    out = {}
    for i, part in enumerate(body.split("|")):
        key, sep, value = part.strip().partition("$")
        if not sep:
            continue
        key, value = key.strip(), value.strip()
        if i == 0 and key in ("SP", "AB", "DB"):
            out["_type"], out["_api"] = key, value
        else:
            out[key] = value
    return out


class Script:
    """One card script: its `A:` and `T:` lines (in order), its SVars, its oracle text, its type
    line's words."""

    def __init__(self, text):
        self.abilities = []  # [(kind "A" | "T", params)]
        self.svars = {}
        self.oracle = ""
        self.types = []
        for line in text.splitlines():
            if line.startswith("Types:"):
                self.types = line[6:].split()
            elif line.startswith("A:"):
                self.abilities.append(("A", parse_params(line[2:])))
            elif line.startswith("T:"):
                self.abilities.append(("T", parse_params(line[2:])))
            elif line.startswith("SVar:"):
                name, _, body = line[5:].partition(":")
                if "$" in body:
                    self.svars[name] = parse_params(body)
            elif line.startswith("Oracle:"):
                self.oracle = line[7:].replace("\\n", "\n")


_cache = {}


def _faces(text):
    """A script file's faces: the text before an `ALTERNATE` line and after it."""
    faces, cur = [], []
    for line in text.splitlines():
        if line.strip() == "ALTERNATE":
            faces.append("\n".join(cur))
            cur = []
        else:
            cur.append(line)
    faces.append("\n".join(cur))
    return faces


def _face_name(face):
    for line in face.splitlines():
        if line.startswith("Name:"):
            return line[5:].strip()
    return None


def load_script(name):
    """The Script of a card name: its own file, or the combined `<front>_<back>.txt` file of a
    double-faced or prepare card either of whose faces it names (that face's part), or None."""
    if name in _cache:
        return _cache[name]
    script = None
    for part in [name] + [p for p in re.split(r"\s*//\s*", name) if p and p != name]:
        uid = name_to_uid(part)
        if not uid:
            continue
        paths = [os.path.join(CARDSFOLDER, uid[0], uid + ".txt")]
        paths += sorted(glob.glob(os.path.join(CARDSFOLDER, uid[0], uid + "_*.txt")))
        paths += sorted(glob.glob(os.path.join(CARDSFOLDER, "*", "*_" + uid + ".txt")))
        path = next((p for p in paths if os.path.exists(p)), None)
        if path:
            with open(path, encoding="utf-8") as f:
                faces = _faces(f.read())
            want = cardmod.fold(part)
            face = next((x for x in faces if cardmod.fold(_face_name(x) or "") == want), faces[0])
            script = Script(face)
            break
    _cache[name] = script
    return script


def _words(text):
    return set(re.findall(r"[a-z]+", (text or "").lower()))


def find_ability(script, kind, text, card_name):
    """The params of the ability a log line names: a cast is the script's first `SP$` line; an
    activation or a trigger is the `AB$` / `T:` line whose description shares the most words
    with the line's rules text (at least 30%)."""
    if script is None:
        return None
    best, score = None, 0.0
    for k, p in script.abilities:
        if kind == "cast":
            if k == "A" and p.get("_type") == "SP":
                return p
            continue
        if kind == "activate" and k == "A" and p.get("_type") == "AB":
            desc = p.get("SpellDescription", "")
        elif kind == "trigger" and k == "T":
            desc = p.get("TriggerDescription", "")
        else:
            continue
        w1, w2 = _words(desc.replace("CARDNAME", card_name)), _words(text)
        s = len(w1 & w2) / max(1, len(w1 | w2))
        if s > score:
            best, score = p, s
    return best if score >= 0.3 else None


def chain(script, ability):
    """An ability and its `SubAbility$` chain (a trigger starts at its `Execute$` SVar)."""
    p = ability
    if p is not None and "_api" not in p and "Execute" in p:
        p = script.svars.get(p["Execute"])
    seen = 0
    while p is not None and seen < 32:
        yield p
        seen += 1
        p = script.svars.get(p.get("SubAbility", ""))


def _int(value, default):
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def library_steps(script, ability):
    """The library steps of an ability, in order: dicts with `step` one of
    search (a hidden ChangeZone out of a library: `optional`, `nonmandatory`, `shuffle`,
    `player`, `destination`), self_to_library (the spell itself into its library; `shuffle`),
    hand_to_library (`num`, `bottom`), shuffle, dig (`num`, `rest_bottom`, `random`),
    all_to_library (`origin`, `bottom`, `random`, `shuffle`), rearrange (`may_shuffle`)."""
    steps = []
    if script is None or ability is None:
        return steps
    for p in chain(script, ability):
        api = p.get("_api", "")
        origin = [o.strip() for o in p.get("Origin", "").split(",") if o.strip()]
        dest = p.get("Destination", "")
        if api == "ChangeZone" and "Library" in origin and "Defined" not in p and "ValidTgts" not in p:
            steps.append({"step": "search", "optional": p.get("Optional") == "True",
                          "nonmandatory": p.get("ShuffleNonMandatory") == "True",
                          "shuffle": p.get("NoShuffle") != "True", "player": p.get("DefinedPlayer", "You"),
                          "destination": dest})
        elif api == "ChangeZone" and origin == ["Stack"] and dest == "Library":
            steps.append({"step": "self_to_library", "shuffle": p.get("Shuffle") == "True"})
        elif api == "ChangeZone" and origin == ["Hand"] and dest == "Library":
            steps.append({"step": "hand_to_library", "num": _int(p.get("ChangeNum"), 1),
                          "bottom": p.get("LibraryPosition") == "-1"})
        elif api == "Shuffle":
            steps.append({"step": "shuffle"})
        elif api == "Dig":
            steps.append({"step": "dig", "num": _int(p.get("DigNum"), 1),
                          "rest_bottom": p.get("LibraryPosition2", "-1") != "0"
                          and p.get("DestinationZone2", "Library") == "Library",
                          "random": p.get("RestRandomOrder") == "True" or p.get("RandomOrder") == "True"})
        elif api == "ChangeZoneAll" and dest == "Library":
            steps.append({"step": "all_to_library", "origin": origin, "bottom": p.get("LibraryPosition") == "-1",
                          "random": p.get("RandomOrder") == "True", "shuffle": p.get("Shuffle") == "True"})
        elif api == "RearrangeTopOfLibrary":
            steps.append({"step": "rearrange", "may_shuffle": p.get("MayShuffle") == "True"})
    return steps


def is_land(name):
    """Whether a card's front face is a land (its type line has `Land`); None without a script."""
    script = load_script(name)
    if script is None:
        return None
    return "Land" in script.types


def reveals_hand(name):
    """Whether a card's script has a player reveal their whole hand: a `RevealHand`, or a
    `Discard` whose `Mode$` reveals the hand first (Thoughtseize's `RevealYouChoose`)."""
    script = load_script(name)
    if script is None:
        return False
    for p in [p for _, p in script.abilities] + list(script.svars.values()):
        api = p.get("_api")
        if api == "RevealHand" or (api == "Discard" and p.get("Mode", "").startswith("Reveal")):
            return True
    return False
