"""Which menu rows, decisions and tokens an edit is about: card sets, scenario predicates and the selector that
combines them, over a labelled batch.

    b = label(x, sideboarding)                     # x: an expanded batch (numpy), as lab.decode reads it
    bolt = cards(["Lightning Bolt"])                # CardSet: per card id, per ability row
    flash = category("type:Creature+keyword:Flash") # terms joined by + (and), ! negates a term
    end = scenario("turn=opp,step=END_STEP,stack=empty")
    sel = Selector(cardset=flash, menu=["CAST_SPELL"], scenario=end)
    sel.decisions(b), sel.rows(b), sel.ref_rows(b)  # [B], [B, A], [B, A]
    sel.token_groups(b)                             # {group: (selected tokens, reference tokens, key tokens)}

**Card sets.** ``cards(names)`` by name (case, accents and punctuation ignored); ``category(spec)`` by
characteristics, a ``+``-joined list of terms, each optionally negated with ``!``:

- ``type:<T>``, ``supertype:<T>``, ``subtype:<T>``, ``keyword:<K>``, ``color:<C>`` (the card table's
  ``types:``, ``supertypes:``, ``card_subtype.subtype=``, ``card_keyword.kw=`` and ``colors:`` columns);
- ``card:<column>``: any card-table column, set (> 0);
- ``ability:<column>``: an ability-table column (``category=Draw``, ``ability_kind=ACTIVATED``,
  ``timing=INSTANT`` ...); a ``category=`` column also counts the ability's parts. Per ability row, and per
  card: any of the card's abilities;
- ``instant-speed`` (an Instant, or a card with Flash), ``permanent`` (Artifact, Creature, Enchantment,
  Planeswalker or Battle), ``non-mana-activated`` (an activated ability that is not a mana ability).

``card_spec(text)`` reads ``card:<name>`` or ``name:<name>`` as a card, anything else as a category.

**Scenarios.** ``scenario(spec)``: comma-separated predicates over the decision, all of which hold (``!``
before one negates it): ``turn=own|opp`` (whose turn), ``holder=self|opp`` (the priority holder),
``step=<STEP>[|<STEP>...]`` (the step enum's names), ``stack=empty|nonempty``, ``decision=priority``
(a pass row, a menu of two or more, not sideboarding), ``opp-stack=any|<card spec>`` / ``own-stack=...``
(that player controls a stack object, whose card or ability row is in the card spec),
``stack-kind=SPELL|ACTIVATED|TRIGGERED`` (restricts the stack predicates after it). ``menu=<CATEGORY>[|...]``
given as a scenario predicate is the selector's row filter.

**The selector.** A decision is selected when the scenario holds and, with a card set or a menu filter, it
offers a row that passes them; its rows are selected when they pass them (every row of a selected decision
without either). Reference rows are the other rows of the menu filter's categories (every other row without
one).
Token groups: ``rows`` (selected rows' menu tokens; reference: the reference rows' menu tokens), ``objects``
(object and stack tokens of a card in the set at selected decisions; reference: object and stack tokens of
cards not in it), ``turn`` (the
turn token at selected decisions; reference: at the others), ``stack`` (stack tokens the scenario's stack
predicates match; reference: the other stack tokens). Each group also names its key tokens, the tokens the
attention measurement reads mass on: the group's selected tokens for ``objects``, every turn token for ``turn``,
the matched stack tokens for ``stack``, none for ``rows`` (only where its tokens look is measured)."""
import re
import unicodedata

import numpy as np

import lab

ROW_CATEGORIES = lab.ENUMS["action_category"]
STEPS = lab.ENUMS["step"]
STACK_KINDS = lab.ENUMS["stack_kind"]
CAT_PASS = ROW_CATEGORIES.index("PASS_PRIORITY")
NONE_CARD = lab.N_CARDS - 1
N_ABILITIES = lab.tables.ability.shape[0]
PERMANENT_TYPES = ("Artifact", "Creature", "Enchantment", "Planeswalker", "Battle")


# ── labelled batches ─────────────────────────────────────────────────────────────────────────

class Batch:
    """An expanded batch and its labels: ``x`` (numpy, ``E.INPUTS`` plus the rest), ``ctx`` and ``rows``
    (``lab.decode``'s, plus ``ctx["priority_decision"]`` and ``ctx["sideboarding"]``), and per token ``tok``:
    ``type``, ``card`` (the first card slot, -1 none), ``ability`` (the first ability slot), ``mask``,
    ``controller`` and ``kind`` (a stack token's, -1 elsewhere)."""

    def __init__(self, x, sideboarding=None):
        self.x = x
        self.ctx, self.rows = lab.decode(x)
        m = self.rows["mask"]
        b = len(m)
        sb = np.zeros(b, bool) if sideboarding is None else np.asarray(sideboarding, bool)
        has_pass = ((self.rows["category"] == CAT_PASS) & m).any(1)
        self.ctx["sideboarding"] = sb
        self.ctx["priority_decision"] = has_pass & (m.sum(1) >= 2) & ~sb & (self.ctx["step"] >= 0)
        tt, tc = x["tok_type"], x["tok_cat"]
        stack = (tt == lab.T_STACK) & x["tok_mask"]
        ccol, coff = lab.catslot("stack", "controller_rel")
        kcol, koff = lab.catslot("stack", "kind")
        self.tok = {"type": tt, "mask": x["tok_mask"].astype(bool), "card": x["tok_card"][:, :, 0],
                    "ability": x["tok_ability"][:, :, 0],
                    "controller": np.where(stack, tc[:, :, ccol] - coff - 1, -1),
                    "kind": np.where(stack, tc[:, :, kcol] - koff - 1, -1)}

    def __len__(self):
        return len(self.rows["mask"])

    def row_tokens(self, rows):
        """[B, N] the menu tokens of the rows marked in `rows` [B, A]."""
        out = np.zeros(self.tok["mask"].shape, bool)
        bi, ai = np.nonzero(rows)
        out[bi, self.x["act_tok"][bi, ai]] = True
        return out


def label(x, sideboarding=None):
    return Batch(x, sideboarding)


# ── card sets ────────────────────────────────────────────────────────────────────────────────

def fold_name(name):
    """A card name compared loosely: accents, case and everything but letters and digits dropped."""
    s = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]", "", s.lower())


_FOLDED = {}


def card_id(name):
    """The vocab id of a card name (loosely matched; a unique prefix of the folded name also matches)."""
    if not _FOLDED:
        for i, n in lab.VOCAB.items():
            _FOLDED.setdefault(fold_name(n), i)
    if name in lab.CARD_ID:
        return lab.CARD_ID[name]
    f = fold_name(name)
    if f in _FOLDED:
        return _FOLDED[f]
    hits = sorted({i for k, i in _FOLDED.items() if k.startswith(f)})
    if len(hits) == 1:
        return hits[0]
    raise KeyError("no single card matches %r%s" % (name, (": " + ", ".join(lab.VOCAB[i] for i in hits[:8]))
                                                     if hits else ""))


class CardSet:
    """Per card id (``card`` [lab.N_CARDS], the none row never set) and per ability row (``ability``
    [N_ABILITIES]: the rows that make a card a member; for a card-level set every ability of a member card);
    ``columns``: the (table, column) pairs of the card and ability tables its terms read."""

    def __init__(self, card, ability=None, desc="", columns=()):
        self.card = np.asarray(card, bool).copy()
        self.card[NONE_CARD] = False
        self.ability = card_abilities(self.card) if ability is None else np.asarray(ability, bool)
        self.desc = desc
        self.columns = list(columns)

    def __and__(self, o):
        return CardSet(self.card & o.card, self.ability & o.ability, "(%s and %s)" % (self.desc, o.desc),
                       self.columns + o.columns)

    def __or__(self, o):
        return CardSet(self.card | o.card, self.ability | o.ability, "(%s or %s)" % (self.desc, o.desc),
                       self.columns + o.columns)

    def __invert__(self):
        return CardSet(~self.card, ~self.ability, "not " + self.desc, self.columns)

    def ids(self):
        return np.nonzero(self.card)[0]

    def names(self):
        return [lab.VOCAB[int(i)] for i in self.ids()]

    def of(self, card):
        """Per card id in `card` (any shape, -1 none): a member."""
        card = np.asarray(card, np.int64)
        return self.card[np.where(card >= 0, card, NONE_CARD)]

    def of_token(self, card, ability):
        """Per token: its ability row is a member row, or its card is a member."""
        card, ability = np.asarray(card, np.int64), np.asarray(ability, np.int64)
        ab = self.ability[np.clip(ability, 0, N_ABILITIES - 1)] & (ability >= 0)
        return ab | self.of(card)


def card_abilities(card_mask):
    """Per ability row: its card is in `card_mask`."""
    k = lab.ABILITIES_PER_CARD
    out = np.repeat(np.asarray(card_mask, bool), k)[:N_ABILITIES]
    return np.pad(out, (0, max(0, N_ABILITIES - len(out))))


def ability_cards(ability_mask):
    """Per card id: one of its ability rows is in `ability_mask`."""
    return lab.card_any(np.asarray(ability_mask, bool))


def cards(names):
    ids = [card_id(n) for n in names]
    m = np.zeros(lab.N_CARDS, bool)
    m[ids] = True
    return CardSet(m, desc=", ".join(lab.VOCAB[i] for i in ids))


def card_column(column):
    if column not in lab.CCOLS:
        raise KeyError("no card-table column %r" % column)
    return lab.tables.card[:, lab.CCOLS.index(column)] > 0


def ability_column(column):
    """Per ability row: the ability-table column is set; for a ``category=`` column, also when one of the
    ability's parts has it."""
    if column not in lab.ACOLS:
        raise KeyError("no ability-table column %r" % column)
    out = (lab.tables.ability[:, lab.ACOLS.index(column)] > 0).copy()
    if column.startswith("category=") and column in lab.PCOLS:
        for p in np.nonzero(lab.tables.part[:, lab.PCOLS.index(column)] > 0)[0]:
            a = int(lab.tables.part_ability[p])
            if 0 <= a < len(out):
                out[a] = True
    return out


_CARD_PREFIX = {"type": "types:", "supertype": "supertypes:", "subtype": "card_subtype.subtype=",
                "keyword": "card_keyword.kw=", "color": "colors:", "card": ""}


def _term(term):
    neg = term.startswith("!")
    t = term[1:] if neg else term
    if t == "instant-speed":
        cs = CardSet(card_column("types:Instant") | card_column("card_keyword.kw=Flash"), desc=t,
                     columns=[("card", "types:Instant"), ("card", "card_keyword.kw=Flash")])
    elif t == "permanent":
        m = np.zeros(lab.N_CARDS, bool)
        for ty in PERMANENT_TYPES:
            m |= card_column("types:" + ty)
        cs = CardSet(m, desc=t, columns=[("card", "types:" + ty) for ty in PERMANENT_TYPES])
    elif t == "non-mana-activated":
        cols = ("ability_kind=ACTIVATED", "category=AddMana", "category=ManaReflected")
        ab = ability_column(cols[0]) & ~ability_column(cols[1]) & ~ability_column(cols[2])
        cs = CardSet(ability_cards(ab), ab, desc=t, columns=[("ability", c) for c in cols])
    elif ":" in t and t.split(":", 1)[0] == "ability":
        col = t.split(":", 1)[1]
        ab = ability_column(col)
        cs = CardSet(ability_cards(ab), ab, desc=t, columns=[("ability", col)])
    elif ":" in t and t.split(":", 1)[0] in _CARD_PREFIX:
        kind, val = t.split(":", 1)
        col = _CARD_PREFIX[kind] + val
        cs = CardSet(card_column(col), desc=t, columns=[("card", col)])
    else:
        raise ValueError("unknown category term %r (type:, supertype:, subtype:, keyword:, color:, card:, ability:, "
                         "instant-speed, permanent, non-mana-activated)" % term)
    return ~cs if neg else cs


def category(spec):
    """A card set of a ``+``-joined list of terms (all of which hold)."""
    out = None
    for term in spec.split("+"):
        cs = _term(term.strip())
        out = cs if out is None else out & cs
    out.desc = spec
    return out


def card_spec(text):
    """``name:<name>`` a card (several with ``|``), as is ``card:<name>`` when the name is not a card-table
    column; anything else a category."""
    for p in ("name:", "card:"):
        rest = text[len(p):]
        if text.startswith(p) and not (p == "card:" and rest in lab.CCOLS):
            return cards([n.strip() for n in rest.split("|")])
    return category(text)


# ── scenario predicates ──────────────────────────────────────────────────────────────────────

class Pred:
    """A predicate over the decisions of a batch: ``pred(b)`` [B] bool."""
    desc = ""

    def __call__(self, b):
        raise NotImplementedError

    def __invert__(self):
        return Not(self)

    def __and__(self, o):
        return All([self, o])


class Not(Pred):
    def __init__(self, p):
        self.p = p
        self.desc = "!(%s)" % p.desc if isinstance(p, All) and len(p.preds) > 1 else "!" + p.desc

    def __call__(self, b):
        return ~self.p(b)


class All(Pred):
    def __init__(self, preds):
        self.preds = list(preds)
        self.desc = ",".join(p.desc for p in self.preds)

    def __call__(self, b):
        out = np.ones(len(b), bool)
        for p in self.preds:
            out &= p(b)
        return out


class Turn(Pred):
    def __init__(self, whose):
        self.rel = {"own": lab.SELF, "opp": lab.OPPONENT}[whose]
        self.desc = "turn=" + whose

    def __call__(self, b):
        return b.ctx["active"] == self.rel


class Holder(Pred):
    def __init__(self, who):
        self.rel = {"self": lab.SELF, "opp": lab.OPPONENT}[who]
        self.desc = "holder=" + who

    def __call__(self, b):
        return b.ctx["priority"] == self.rel


class Step(Pred):
    def __init__(self, names):
        names = [n.strip().upper() for n in names]
        bad = [n for n in names if n not in STEPS]
        if bad:
            raise ValueError("unknown steps %s (%s)" % (bad, ", ".join(STEPS)))
        self.idx = [STEPS.index(n) for n in names]
        self.desc = "step=" + "|".join(names)

    def __call__(self, b):
        return np.isin(b.ctx["step"], self.idx)


class Stack(Pred):
    def __init__(self, state):
        if state not in ("empty", "nonempty"):
            raise ValueError("stack=empty|nonempty")
        self.empty = state == "empty"
        self.desc = "stack=" + state

    def __call__(self, b):
        return (b.ctx["stack"] == 0) == self.empty


class PriorityDecision(Pred):
    desc = "decision=priority"

    def __call__(self, b):
        return b.ctx["priority_decision"]


class StackObject(Pred):
    """A stack object controlled by `who` ("opp" / "own"), in `cardset` (None: any), of `kinds` (None: any)."""

    def __init__(self, who, cardset=None, kinds=None):
        self.rel = {"own": lab.SELF, "opp": lab.OPPONENT}[who]
        self.cardset, self.kinds = cardset, kinds
        self.desc = "%s-stack=%s%s" % (who, cardset.desc if cardset else "any",
                                       "" if kinds is None else "[%s]" % "|".join(STACK_KINDS[k] for k in kinds))

    def tokens(self, b):
        """[B, N] the stack tokens matched."""
        t = b.tok
        m = (t["controller"] == self.rel) & t["mask"]
        if self.kinds is not None:
            m &= np.isin(t["kind"], self.kinds)
        if self.cardset is not None:
            m &= self.cardset.of_token(t["card"], t["ability"])
        return m

    def __call__(self, b):
        return self.tokens(b).any(1)


def scenario(spec):
    """(an ``All`` of the predicates of `spec`, the ``menu=`` categories or None)."""
    preds, menu, kinds = [], None, None
    for part in [p.strip() for p in spec.split(",") if p.strip()]:
        neg = part.startswith("!")
        key, _, val = (part[1:] if neg else part).partition("=")
        if key == "menu":
            if neg:
                raise ValueError("menu= cannot be negated")
            menu = menu_categories(val)
            continue
        if key == "stack-kind":
            kinds = [STACK_KINDS.index(k.strip().upper()) for k in val.split("|")]
            continue
        if key == "turn":
            p = Turn(val)
        elif key == "holder":
            p = Holder(val)
        elif key == "step":
            p = Step(val.split("|"))
        elif key == "stack":
            p = Stack(val)
        elif key == "decision":
            if val != "priority":
                raise ValueError("decision=priority")
            p = PriorityDecision()
        elif key in ("opp-stack", "own-stack"):
            p = StackObject(key.split("-")[0], None if val == "any" else card_spec(val), kinds)
        else:
            raise ValueError("unknown scenario predicate %r" % part)
        preds.append(~p if neg else p)
    return All(preds), menu


def menu_categories(text):
    names = [n.strip().upper() for n in text.split("|")]
    bad = [n for n in names if n not in ROW_CATEGORIES]
    if bad:
        raise ValueError("unknown row categories %s" % bad)
    return [ROW_CATEGORIES.index(n) for n in names]


def stack_preds(p):
    """The ``StackObject`` predicates in `p` that are not negated."""
    if isinstance(p, StackObject):
        return [p]
    if isinstance(p, All):
        return [s for q in p.preds for s in stack_preds(q)]
    return []


def has_turn_pred(p):
    if isinstance(p, (Turn, Holder, Step, Stack)):
        return True
    if isinstance(p, Not):
        return has_turn_pred(p.p)
    if isinstance(p, All):
        return any(has_turn_pred(q) for q in p.preds)
    return False


# ── the selector ─────────────────────────────────────────────────────────────────────────────

class Selector:
    """A card set, a menu filter (row category indices) and a scenario predicate; any may be None."""

    def __init__(self, cardset=None, menu=None, scenario=None, name=""):
        self.cardset = cardset
        self.menu = None if menu is None else list(menu)
        self.scenario = scenario
        self.name = name or self.describe()

    def describe(self):
        parts = []
        if self.cardset is not None:
            parts.append("cards: " + self.cardset.desc)
        if self.menu is not None:
            parts.append("rows: " + "|".join(ROW_CATEGORIES[c] for c in self.menu))
        if self.scenario is not None and self.scenario.desc:
            parts.append("scenario: " + self.scenario.desc)
        return "; ".join(parts) or "every row"

    def _row_filter(self, b):
        m = b.rows["mask"].astype(bool)
        if self.menu is not None:
            m = m & np.isin(b.rows["category"], self.menu)
        if self.cardset is not None:
            m = m & self.cardset.of(b.rows["card"])
        return m

    def scenario_mask(self, b):
        return np.ones(len(b), bool) if self.scenario is None else self.scenario(b)

    def decisions(self, b):
        d = self.scenario_mask(b)
        if self.cardset is not None or self.menu is not None:
            d = d & self._row_filter(b).any(1)
        return d

    def rows(self, b):
        return self._row_filter(b) & self.decisions(b)[:, None]

    def ref_rows(self, b):
        m = b.rows["mask"].astype(bool) & ~self.rows(b)
        return m if self.menu is None else m & np.isin(b.rows["category"], self.menu)

    def token_groups(self, b):
        """{group: (selected [B, N], reference [B, N], keys [B, N])} (see the module docstring)."""
        t = b.tok
        mask = t["mask"]
        sel_rows = self.rows(b)
        out = {"rows": (b.row_tokens(sel_rows), b.row_tokens(self.ref_rows(b)), np.zeros(mask.shape, bool))}
        dec = self.decisions(b)
        if self.cardset is not None:
            obj = mask & np.isin(t["type"], (lab.T_OBJ, lab.T_STACK)) & (t["card"] >= 0)
            member = self.cardset.of(t["card"])
            sel = obj & member & dec[:, None]
            out["objects"] = (sel, obj & ~member, sel)
        if self.scenario is not None and has_turn_pred(self.scenario):
            turn = mask & (t["type"] == lab.T_TURN)
            out["turn"] = (turn & dec[:, None], turn & ~dec[:, None], turn)
        sp = stack_preds(self.scenario) if self.scenario is not None else []
        if sp:
            st = np.zeros(mask.shape, bool)
            for p in sp:
                st |= p.tokens(b)
            sel = st & dec[:, None]
            out["stack"] = (sel, mask & (t["type"] == lab.T_STACK) & ~sel, st)
        return out


def from_specs(card_names=(), categories=(), scenario_spec=None, menu=None, name=""):
    """A selector from the command line's specs: the named cards and the categories (either side: or), the
    scenario and a menu filter ("CAST_SPELL|ACTIVATE_ABILITY")."""
    cs = None
    if card_names:
        cs = cards(card_names)
    for c in categories:
        cc = category(c)
        cs = cc if cs is None else cs | cc
    scen, scen_menu = scenario(scenario_spec) if scenario_spec else (None, None)
    m = menu_categories(menu) if menu else scen_menu
    return Selector(cs, m, scen, name)
