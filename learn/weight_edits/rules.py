"""The hold2 timing rules as code: the logit change ``hold2.json`` intends on every menu row of a decision.

Everything is read from ``hold2.json`` (``lab.EDIT``); no card is named here. The rules, per cast row of a
class card at a priority decision:

- release (``rules.release.logits``) at the opponent's end step with an empty stack;
- hold (``rules.hold.logits``) at every other priority decision;
- an exemption cancels the hold (target 0) on its cards' cast rows while its condition holds, on either
  player's turn: ``draw`` (the opponent controls a stack object whose ability row, or one of its parts,
  draws), ``activated`` (the opponent controls a permanent spell on the stack whose card has an activated
  ability that is not a mana ability), ``enters_uncast`` (the opponent controls one of the listed stack
  objects: ``spells`` as SPELL, ``triggers`` as TRIGGERED, ``activations`` as ACTIVATED), ``ambush`` (the
  opponent's declare-attackers step, any stack).

Every other row (a non-class card, a non-cast row, a decision that is not a priority decision) has target 0
and kind ``NONE``.

    ctx, rows = label_batch(x, sideboarding)   # x: an expanded batch (numpy), as lab.decode reads it
    rows["target"], rows["kind"]               # [B, A] float32 / int8
    ctx["moment"]                              # [B] index of MOMENTS
    delta, kind = rule(card, cast, priority, moment, draw, activated, enters_uncast)   # broadcasts
"""
import numpy as np

import lab

EDIT = lab.EDIT
RULES = EDIT["rules"]
EXEMPTIONS = RULES["exemptions"]

# What decided a row's target.
KINDS = ("none", "hold", "release", "draw", "activated", "enters_uncast", "ambush")
NONE, HOLD, RELEASE, EX_DRAW, EX_ACTIVATED, EX_ENTERS_UNCAST, EX_AMBUSH = range(len(KINDS))
EXEMPTION_KINDS = {"draw": EX_DRAW, "activated": EX_ACTIVATED, "enters_uncast": EX_ENTERS_UNCAST,
                   "ambush": EX_AMBUSH}
TARGET = np.zeros(len(KINDS), np.float32)
TARGET[HOLD] = RULES["hold"]["logits"]
TARGET[RELEASE] = RULES["release"]["logits"]

# Where a decision falls, relative to the deciding seat. The five partition every decision: the
# opponent's declare-attackers step (any stack) and end step (empty stack) are taken before the rest of
# the opponent's turn is split by the stack.
MOMENTS = ("own_turn", "opp_empty_before_end", "opp_stack", "opp_declare_attackers", "opp_end_empty")
OWN_TURN, OPP_EMPTY_BEFORE_END, OPP_STACK, OPP_DECLARE_ATTACKERS, OPP_END_EMPTY = range(len(MOMENTS))

STEP_DECLARE_ATTACKERS = lab.ENUMS["step"].index("DECLARE_ATTACKERS")
STEP_END = lab.ENUMS["step"].index("END_STEP")
CAT_PASS = lab.ENUMS["action_category"].index("PASS_PRIORITY")
CAT_CAST = lab.ENUMS["action_category"].index("CAST_SPELL")
KIND_SPELL, KIND_ACTIVATED, KIND_TRIGGERED = (lab.ENUMS["stack_kind"].index(k)
                                              for k in ("SPELL", "ACTIVATED", "TRIGGERED"))
PERMANENT_TYPES = ("Artifact", "Creature", "Enchantment", "Planeswalker", "Battle")
NONE_CARD = lab.N_CARDS - 1          # the card tables' none row: a slot holding -1 is read as this


def card_names(entry):
    """A card list of ``hold2.json``: a list of names, or the name of a top-level list."""
    return EDIT[entry] if isinstance(entry, str) else entry


def card_mask(names):
    """Per card id (``lab.N_CARDS``): the card is one of `names`."""
    m = np.zeros(lab.N_CARDS, bool)
    for n in names:
        m[lab.CARD_ID[n]] = True
    return m


def card_index(card):
    """Card ids as indices of the per-card masks: -1 maps to the none row."""
    card = np.asarray(card, np.int64)
    return np.where(card >= 0, card, NONE_CARD)


def non_mana_activated_cards():
    """Per card id: the card has an activated ability that is not a mana ability."""
    act = lab.ability_has("ability_kind=ACTIVATED") & ~lab.ability_has("category=AddMana") & \
        ~lab.ability_has("category=ManaReflected")
    return lab.card_any(act)


def permanent_cards():
    m = np.zeros(lab.N_CARDS, bool)
    for t in PERMANENT_TYPES:
        m |= lab.card_type(t)
    return m


CLASS = card_mask(EDIT["class"])
FLASH_CREATURES = card_mask(EDIT["flash_creatures"])
SHIFT = card_mask(EDIT["embedding_shift"])
EXEMPT_CARDS = {k: card_mask(card_names(EXEMPTIONS[k]["cards"])) for k in EXEMPTION_KINDS}
DRAW_ABILITY = lab.draw_abilities()
DRAWING_CARDS = lab.card_any(DRAW_ABILITY)
PERMANENT_WITH_ACTIVATED = permanent_cards() & non_mana_activated_cards()
UNCAST = {kind: card_mask(EXEMPTIONS["enters_uncast"][key])
          for kind, key in ((KIND_SPELL, "spells"), (KIND_TRIGGERED, "triggers"), (KIND_ACTIVATED, "activations"))}
INSTANT_SPEED = (lab.card_type("Instant") | (lab.tables.card[:, lab.CCOLS.index("card_keyword.kw=Flash")] > 0))
INSTANT_SPEED[NONE_CARD] = False


def moment(step, active, stack):
    """[B] index of MOMENTS from the turn token's step, the active player (player-rel) and the number of
    stack tokens."""
    step, active, stack = np.asarray(step), np.asarray(active), np.asarray(stack)
    opp = active == lab.OPPONENT
    m = np.full(step.shape, OWN_TURN, np.int8)
    m[opp & (stack > 0)] = OPP_STACK
    m[opp & (stack == 0)] = OPP_EMPTY_BEFORE_END
    m[opp & (step == STEP_END) & (stack == 0)] = OPP_END_EMPTY
    m[opp & (step == STEP_DECLARE_ATTACKERS)] = OPP_DECLARE_ATTACKERS
    return m


def rule(card, cast, priority, moment_, draw, activated, enters_uncast):
    """(target delta float32, kind int8) of rows; every argument broadcasts (scalars give 0-d arrays).

    `card` the row's card id (-1 none), `cast` the row is a cast row, `priority` its decision is a priority
    decision, `moment_` the decision's MOMENTS index, `draw` / `activated` / `enters_uncast` those
    exemptions' conditions at the decision."""
    c = card_index(card)
    moment_ = np.asarray(moment_)
    applies = np.asarray(priority) & np.asarray(cast) & CLASS[c]
    release = moment_ == OPP_END_EMPTY
    kind = np.where(applies, np.where(release, RELEASE, HOLD), NONE).astype(np.int8)
    conditions = (("draw", draw), ("activated", activated), ("enters_uncast", enters_uncast),
                  ("ambush", moment_ == OPP_DECLARE_ATTACKERS))
    for name, cond in conditions:
        hit = (kind == HOLD) & np.asarray(cond) & EXEMPT_CARDS[name][c]
        kind = np.where(hit, EXEMPTION_KINDS[name], kind).astype(np.int8)
    return TARGET[kind], kind


def stack_conditions(x):
    """Per decision of an expanded batch: (draw, activated, enters_uncast, draw_unread, opp_stack): the
    exemptions' stack conditions; ``draw_unread``, the opponent controls a SPELL stack token with no ability
    row whose card has a drawing ability (the draw condition reads the token's ability row, so such a spell
    does not count); ``opp_stack``, the opponent controls any stack object."""
    tt, tc, mask = x["tok_type"], x["tok_cat"], x["tok_mask"]
    col, off = lab.catslot("stack", "controller_rel")
    kcol, koff = lab.catslot("stack", "kind")
    opp = (tt == lab.T_STACK) & mask & (tc[:, :, col] - off - 1 == lab.OPPONENT)
    kind = tc[:, :, kcol] - koff - 1
    c = card_index(x["tok_card"][:, :, 0])
    a = x["tok_ability"][:, :, 0]
    has_ab = a >= 0
    draw = opp & has_ab & DRAW_ABILITY[np.clip(a, 0, len(DRAW_ABILITY) - 1)]
    activated = opp & (kind == KIND_SPELL) & PERMANENT_WITH_ACTIVATED[c]
    uncast = np.zeros_like(opp)
    for k, m in UNCAST.items():
        uncast |= (kind == k) & m[c]
    uncast &= opp
    unread = opp & ~has_ab & (kind == KIND_SPELL) & DRAWING_CARDS[c]
    return draw.any(1), activated.any(1), uncast.any(1), unread.any(1), opp.any(1)


def label_batch(x, sideboarding=None):
    """(ctx, rows) of an expanded batch: ``lab.decode``'s fields plus

    ctx: ``priority_decision`` (a PASS_PRIORITY row, not sideboarding, menu size >= 2), ``moment``,
    ``opp_stack`` (the opponent controls a stack object), the conditions ``draw``, ``activated``,
    ``enters_uncast``, ``ambush`` and the diagnostic ``draw_unread``;
    rows: ``cast`` (a CAST_SPELL row with a card), ``target`` and ``kind`` (the rule's)."""
    ctx, rows = lab.decode(x)
    m = rows["mask"]
    menu = m.sum(1)
    sb = np.zeros(len(menu), bool) if sideboarding is None else np.asarray(sideboarding, bool)
    has_pass = ((rows["category"] == CAT_PASS) & m).any(1)
    ctx["priority_decision"] = has_pass & (menu >= 2) & ~sb & (ctx["step"] >= 0)
    ctx["moment"] = moment(ctx["step"], ctx["active"], ctx["stack"])
    ctx["draw"], ctx["activated"], ctx["enters_uncast"], ctx["draw_unread"], ctx["opp_stack"] = stack_conditions(x)
    ctx["ambush"] = ctx["moment"] == OPP_DECLARE_ATTACKERS
    rows["cast"] = (rows["category"] == CAT_CAST) & m & (rows["card"] >= 0)
    per_row = {k: ctx[k][:, None] for k in ("priority_decision", "moment", "draw", "activated", "enters_uncast")}
    rows["target"], rows["kind"] = rule(rows["card"], rows["cast"], per_row["priority_decision"], per_row["moment"],
                                        per_row["draw"], per_row["activated"], per_row["enters_uncast"])
    return ctx, rows
