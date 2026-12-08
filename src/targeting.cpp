#include "targeting.h"

#include <algorithm>
#include <cctype>
#include <set>
#include <string>
#include <vector>

#include "classes/game.h"
#include "components/carddata.h"
#include "components/creature.h"
#include "components/entry_info.h"
#include "components/permanent.h"
#include "components/player.h"
#include "components/spell.h"
#include "ecs/coordinator.h"
#include "queries/affected.h"
#include "queries/battlefield.h"
#include "queries/characteristics.h"
#include "queries/entry.h"
#include "queries/filters.h"
#include "queries/keywords.h"
#include "queries/players.h"
#include "queries/spells.h"
#include "str_util.h"
#include "svar_eval.h"
#include "systems/orderer.h"
#include "target_gate.h"

extern Coordinator global_coordinator;
extern Game cur_game;

// ── Stack-object target matching (TargetType$) ──────────────────────────────
// TargetType$ is a comma-separated list of OR alternatives, each restricting the chosen
// target to a kind of object ON THE STACK: a "Spell[.quals]" alternative matches a spell
// (with optional color / type qualifiers), an "Activated"/"Triggered" alternative matches a
// standalone ability of that kind (CR 113.7). Consign to Memory's
// "Spell.Colorless,Triggered" is one such disjunction. Forward-declared per CLAUDE.md.
static bool stack_spell_alt_matches(const std::string &alt, Entity cand);
static bool stack_ability_alt_matches(const std::string &alt, Entity cand);
static bool single_target_alt_matches(const std::string &alt, Entity cand);
static bool target_type_matches_stack_object(const std::string &target_type, Entity cand);
static bool target_has_color_hexproof(Entity cand, Entity source, Zone::Ownership caster);
static bool player_has_protection_from_everything(Entity cand, Zone::Ownership caster);
static Zone::Ownership ability_perspective_player(const Ability &ability);
static bool targets_stack_objects(const AbilityDef &def);
static bool targets_graveyard_card(const AbilityDef &def);
static bool targets_spell_by_zone(const AbilityDef &def);
static void add_stack_targets(const Ability &ability, std::shared_ptr<Orderer> orderer,
                              Zone::Ownership priority_player, std::vector<Entity> &out);
static bool alternative_negates_type(const std::string &alt, const std::string &type);
static void add_permanent_alternative(const std::string &alt, TargetClasses &out);

// Does one "Spell[.quals]" TargetType alternative match a spell on the stack? Checks the
// stack-spell preconditions plus the alternative's own qualifiers: type negations
// (nonCreature / Instant|Sorcery-only), a positive color restriction (.Blue — Red Elemental
// Blast, CR 115.1), and Colorless (Consign to Memory: a spell with no color). `alt` is the
// single alternative (e.g. "Spell.Colorless"). Returns false for a candidate that is not a
// spell on the stack.
static bool stack_spell_alt_matches(const std::string &alt, Entity cand) {
    if (!global_coordinator.entity_has_component<Zone>(cand)) return false;
    if (global_coordinator.GetComponent<Zone>(cand).location != Zone::STACK) return false;
    if (!global_coordinator.entity_has_component<Spell>(cand)) return false;
    bool non_creature_only = alt.find("nonCreature") != std::string::npos;
    bool instant_sorcery_only =
        (alt.find("Instant") != std::string::npos || alt.find("Sorcery") != std::string::npos) &&
        alt.find("Creature") == std::string::npos;
    if ((non_creature_only || instant_sorcery_only) &&
        global_coordinator.entity_has_component<CardData>(cand)) {
        bool is_creature = false, is_instant = false, is_sorcery = false;
        for (auto &t : effective_types(cand)) {
            if (t.name == "Creature") is_creature = true;
            if (t.name == "Instant") is_instant = true;
            if (t.name == "Sorcery") is_sorcery = true;
        }
        if (non_creature_only && is_creature) return false;
        if (instant_sorcery_only && !is_instant && !is_sorcery) return false;
    }
    // Positive color restriction (.Blue — Red Elemental Blast, CR 115.1).
    if (global_coordinator.entity_has_component<CardData>(cand) &&
        !color_set_passes(alt, effective_colors(cand)))
        return false;
    // Colorless restriction (Consign to Memory): the spell must have NO color (CR 105.2c).
    if (alt.find("Colorless") != std::string::npos && !is_colorless(cand))
        return false;
    return true;
}

// Does one "Activated"/"Triggered" TargetType alternative match a standalone ability on the
// stack (Stifle, Consign to Memory)? Spells have a Spell component and are excluded.
static bool stack_ability_alt_matches(const std::string &alt, Entity cand) {
    if (!global_coordinator.entity_has_component<Zone>(cand)) return false;
    if (global_coordinator.GetComponent<Zone>(cand).location != Zone::STACK) return false;
    if (global_coordinator.entity_has_component<Spell>(cand)) return false;  // spells aren't abilities
    if (!global_coordinator.entity_has_component<Ability>(cand)) return false;
    auto &ab = global_coordinator.GetComponent<Ability>(cand);
    if (alt.find("Activated") != std::string::npos && ab.def->ability_type == AbilityDef::ACTIVATED)
        return true;
    if (alt.find("Triggered") != std::string::npos && ab.def->ability_type == AbilityDef::TRIGGERED)
        return true;
    return false;
}

// SpellAbility.singleTarget: a spell or ability with a single target (CR 115.9a): one chosen, however
// many are legal now.
static bool single_target_alt_matches(const std::string &, Entity cand) {
    if (!global_coordinator.entity_has_component<Zone>(cand)) return false;
    if (global_coordinator.GetComponent<Zone>(cand).location != Zone::STACK) return false;
    return chosen_target_count(cand) == 1;
}

// One kind of stack object TargetType$ names: an alternative containing `name`, the first such row.
struct StackAlternative {
    const char *name;
    bool (*matches)(const std::string &alt, Entity cand);
};
static const StackAlternative kStackAlternatives[] = {
    {"SpellAbility", single_target_alt_matches},
    {"Activated", stack_ability_alt_matches},
    {"Triggered", stack_ability_alt_matches},
    {"Spell", stack_spell_alt_matches},
};

// TargetType$ is an OR list of stack-object alternatives — split on commas and accept the
// candidate if ANY alternative matches it (CR 115.1 target restrictions are satisfied by any
// one named kind). Drives counterspells (Spell), Stifle (Activated,Triggered) and Consign to
// Memory (Spell.Colorless,Triggered) off one matcher.
static bool target_type_matches_stack_object(const std::string &target_type, Entity cand) {
    for (const std::string &alt : split(target_type, ',', /*skip_empty=*/true))
        for (const StackAlternative &row : kStackAlternatives)
            if (alt.find(row.name) != std::string::npos) {
                if (row.matches(alt, cand)) return true;
                break;
            }
    return false;
}

// "Hexproof from <color>" (CR 702.11e): a candidate protected by a turn-long
// cur_game.resolved_effects.hexproof_from_colors_this_turn grant can't be targeted by a spell/ability an OPPONENT
// of the protected player controls whose SOURCE is one of the granted colors. Covers both the
// protected player (the player object) and any permanent that player controls. `source` is the
// targeting object (a spell card on the stack, or an ability's source permanent) whose
// effective colors give the color of the spell/ability for the comparison; `caster` is its
// controller. Returns true when the candidate is protected (so the target is illegal).
static bool target_has_color_hexproof(Entity cand, Entity source, Zone::Ownership caster) {
    if (cur_game.resolved_effects.hexproof_from_colors_this_turn.empty()) return false;
    const std::set<Colors> src_colors = effective_colors(source);
    for (const auto &h : cur_game.resolved_effects.hexproof_from_colors_this_turn) {
        // Only protects against an opponent's spell/ability (two-player: caster != protected player).
        if (caster == h.player) continue;
        // The candidate must be the protected player, or a permanent that player controls.
        bool is_protected_player = (cand == get_player_entity(h.player));
        bool is_protected_perm = global_coordinator.entity_has_component<Permanent>(cand) &&
                                 is_battlefield_permanent(cand, h.player);
        if (!is_protected_player && !is_protected_perm) continue;
        // The source must be one of the granted colors.
        for (Colors c : h.colors)
            if (src_colors.count(c)) return true;
    }
    return false;
}

// "Protection from everything" for a player (CR 702.16; The One Ring). A player covered by a
// cur_game.resolved_effects.player_protection_from_everything grant can't be the target of a spell/ability an
// OPPONENT controls. `caster` is the targeting object's controller. Returns true when the
// candidate is the protected player and the targeting object belongs to their opponent.
static bool player_has_protection_from_everything(Entity cand, Zone::Ownership caster) {
    if (cur_game.resolved_effects.player_protection_from_everything.empty()) return false;
    for (const auto &p : cur_game.resolved_effects.player_protection_from_everything) {
        if (caster == p.player) continue;  // own spells/abilities can still target the player
        if (cand == get_player_entity(p.player)) return true;
    }
    return false;
}

// TargetType$ names one or more kinds of stack object — "Spell[.quals]", "Activated",
// "Triggered" — as an OR list (counterspells, Stifle, Consign to Memory).
static bool targets_stack_objects(const AbilityDef &def) {
    return !def.target_type.empty() && (def.target_type.find("Spell") != std::string::npos ||
                                           def.target_type.find("Activated") != std::string::npos ||
                                           def.target_type.find("Triggered") != std::string::npos);
}

// The target is a card in a graveyard: TgtZone$ Graveyard on any effect (Surgical Extraction's
// SP$ Pump vehicle), or a ChangeZone out of a graveyard (Life from the Loam, Lorehold Charm) that
// doesn't target the player whose graveyard it searches (The Stone Brain).
static bool targets_graveyard_card(const AbilityDef &def) {
    return def.targets_in(Zone::GRAVEYARD) || (def.kind == EffectKind::ChangeZone && def.origin == Zone::GRAVEYARD &&
                                          !target_spec_names_players(def.valid_tgts));
}

// TgtZone$ names the stack with no TargetType$ (Sink into Stupor): ValidTgts$ itself says which
// spells, written against the card on the stack.
static bool targets_spell_by_zone(const AbilityDef &def) {
    return def.targets_in(Zone::STACK) && def.target_type.empty();
}

// Whether one filter alternative carries a non<type> qualifier (Permanent.nonLand), in either of
// the casings Forge scripts use (nonLand, nonland).
static bool alternative_negates_type(const std::string &alt, const std::string &type) {
    std::string lower = type;
    for (char &c : lower) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return filter_names_token(alt, "non" + type) || filter_names_token(alt, "non" + lower);
}

// Classes one permanent alternative of a ValidTgts spec by its head (see target_classes).
static void add_permanent_alternative(const std::string &alt, TargetClasses &out) {
    const std::string head = alt.substr(0, alt.find_first_of(".+"));
    struct TypeClass {
            const char *type;
            bool TargetClasses::*bit;
    };
    static const TypeClass kTypes[] = {{"Creature", &TargetClasses::creature},
        {"Planeswalker", &TargetClasses::planeswalker}, {"Artifact", &TargetClasses::artifact},
        {"Enchantment", &TargetClasses::enchantment}, {"Land", &TargetClasses::land},
        {"Battle", &TargetClasses::battle}};
    const bool wildcard = head.empty() || head == "Card" || head == "Permanent" || head == "Self" || head == "Other";
    bool typed = false;
    for (const TypeClass &t : kTypes) {
        if (head == t.type) {
            out.*t.bit = true;
            typed = true;
        } else if (wildcard && !alternative_negates_type(alt, t.type)) {
            out.*t.bit = true;
        }
    }
    if (!typed && !wildcard) out.permanent_other = true;
}

TargetClasses target_classes(const AbilityDef &def) {
    TargetClasses out;
    const std::string &vt = def.valid_tgts;
    if (vt == "N_A" || vt.empty()) return out;
    if (targets_stack_objects(def)) {
        for (const std::string &alt : split(def.target_type, ',', /*skip_empty=*/true)) {
            if (alt.find("Activated") != std::string::npos || alt.find("Triggered") != std::string::npos ||
                alt.find("SpellAbility") != std::string::npos)
                out.ability = true;
            if (alt.find("Spell") != std::string::npos) out.spell = true;
        }
        return out;
    }
    if (targets_graveyard_card(def)) {
        out.card_graveyard = true;
        return out;
    }
    for (const std::string &comma_alt : split(vt, ',', /*skip_empty=*/true))
        for (const std::string &alt : split(comma_alt, ';', /*skip_empty=*/true)) {
            if (targets_spell_by_zone(def) && filter_names_token(alt, "inZoneStack")) {
                out.spell = true;
                continue;
            }
            if (alt == "Any") out.creature = out.planeswalker = out.battle = true;
            if (target_alternative_names_player(alt))
                out.player = true;
            else
                add_permanent_alternative(alt, out);
        }
    return out;
}

// Single source of truth for target legality (see header). build_valid_targets
// enumerates candidates and filters them through this; targets_still_legal re-runs the
// chosen target(s) through it at resolution. Keeping both on one predicate is what
// prevents the enumeration and re-verification rules from drifting apart.
bool is_legal_target(const Ability &ab, Entity cand, Zone::Ownership caster) {
    if (cand == 0) return false;

    // Hexproof from <color> (Veil of Summer) — applies to players and permanents alike, so it is
    // checked up front before the type-specific branches below.
    if (target_has_color_hexproof(cand, ab.source.lki_entity(), caster)) return false;

    // Protection from everything for a player (The One Ring) — the protected player can't be
    // targeted by an opponent's spell/ability (CR 702.16e). Checked up front like hexproof.
    if (player_has_protection_from_everything(cand, caster)) return false;

    // ValidTgts$ ...Other (e.g. Solitude/Flickerwisp "another"/"other" target): the source
    // of the ability cannot be chosen as its own target (CR 115.1; "other" is a target
    // restriction). Enforced uniformly here so it applies to every target type. Match
    // "Other" only as a complete dot/plus-delimited qualifier token (Creature.Other,
    // Permanent.Other+nonLand), never as a substring of a longer subtype/name (so a future
    // "Brotherhood"/"Otherworldly" token can't spuriously forbid self-targeting).
    if (cand == ab.source.get()) {
        const std::string &tgts = ab.def->valid_tgts.text();
        for (size_t p = tgts.find("Other"); p != std::string::npos; p = tgts.find("Other", p + 1)) {
            bool left_ok = (p > 0) && (tgts[p - 1] == '.' || tgts[p - 1] == '+');
            size_t end = p + 5;  // length of "Other"
            bool right_ok = (end == tgts.size()) || tgts[end] == '.' || tgts[end] == '+';
            if (left_ok && right_ok) return false;
        }
    }

    // NOTE: Pyroblast/Hydroblast (ValidTgts$ Card + ConditionPresent$ <type>.<Color>)
    // intentionally do NOT restrict target legality by color — they may target any
    // spell/permanent and their counter/destroy effect is conditional on the target's
    // color (enforced in effects::counter / effects::destroy via
    // target_color_condition_met). By contrast Red Elemental Blast (ValidTgts$ Card.Blue /
    // Permanent.Blue) bakes blue into the target restriction itself, enforced below through
    // the shared filter evaluator on both the stack-spell and battlefield-permanent paths
    // (CR 115.1: target restrictions are checked when chosen, against the candidate).

    const std::string &vt = ab.def->valid_tgts.text();

    // Stack-object targets (counterspells, Stifle, Consign to Memory).
    if (targets_stack_objects(*ab.def)) {
        if (!target_type_matches_stack_object(ab.def->target_type, cand)) return false;
        // A bare "TargetType$ Spell" carries its restriction in ValidTgts$, written against the
        // CARD on the stack — Red Elemental Blast "Card.Blue", Force of Negation
        // "Card.nonCreature", Flusterstorm "Instant,Sorcery" (CR 115.1: the restriction is part
        // of choosing the target, and re-checked at resolution via targets_still_legal). Match it
        // through the shared comma-OR card filter. A standalone ability entity on the stack (an
        // Activated/Triggered alternative the script names explicitly — Stifle, Consign to
        // Memory) is not a card, so a card-shaped ValidTgts ("Card,Emblem") never filters it.
        MatchCtx spell_ctx{caster, ab.source.lki_entity()};
        if (vt != "N_A" && !vt.empty() &&
            global_coordinator.entity_has_component<Spell>(cand) &&
            !card_matches_filter(cand, ab.def->valid_tgts, spell_ctx))
            return false;
        return true;
    }

    // Card in a non-battlefield zone (e.g. Faerie Macabre targeting graveyard cards)
    if (vt == "Card" && ab.def->kind == EffectKind::ChangeZone && ab.def->origin == Zone::GRAVEYARD) {
        return global_coordinator.entity_has_component<Zone>(cand) &&
               global_coordinator.GetComponent<Zone>(cand).location == Zone::GRAVEYARD;
    }

    // The ValidTgts spec in the shared matcher's grammar (players are handled in their own branch
    // below).
    const ResolveCtx resolve = ResolveCtx::of(ab);
    MatchCtx ctx;
    ctx.controller = caster;
    ctx.source = ab.source.lki_entity();
    ctx.resolve = &resolve;
    // The {X} of its cost, announced before its targets (CR 602.2b), is a cmc<OP>X qualifier's
    // bound (Lazotep Quarry's cmcEQX). Before the announcement the qualifier passes.
    if (ab.def->cost.has(CostPart::X_MANA) && (cur_game.pending.activation.active || cur_game.resolution.active))
        ctx.cmc_bound = ab.x_paid >= 0 ? ab.x_paid : current_x_paid();
    const FilterSpec spec = target_filter(ab.def->valid_tgts);

    // Card in a graveyard targeted by a ChangeZone with a type filter. Covers both
    // graveyard→non-battlefield moves (e.g. Life from the Loam: ValidTgts$ Land.YouCtrl,
    // Origin$ Graveyard, Destination$ Hand) and targeted reanimation graveyard→battlefield
    // (e.g. Lorehold Charm's "return target artifact or creature with mana value 2 or less
    // from your graveyard to the battlefield"). In every case the target is the card sitting
    // in the graveyard, matched there by its card characteristics regardless of destination; a
    // card's controller there is its owner (CR 108.4a), so YouCtrl/OppCtrl mean YouOwn/OppOwn.
    if (targets_graveyard_card(*ab.def)) {
        if (!global_coordinator.entity_has_component<Zone>(cand)) return false;
        if (global_coordinator.GetComponent<Zone>(cand).location != Zone::GRAVEYARD) return false;
        return card_matches_filter(cand, owner_relative_filter(spec), ctx);
    }

    // A spell of a zone-named target (CR 115.2): an object elsewhere on the stack is no spell.
    if (targets_spell_by_zone(*ab.def) && global_coordinator.entity_has_component<Zone>(cand) &&
        global_coordinator.GetComponent<Zone>(cand).location == Zone::STACK)
        return global_coordinator.entity_has_component<Spell>(cand) && card_matches_filter(cand, spec, ctx);

    // Player target
    if (global_coordinator.entity_has_component<Player>(cand))
        return player_matches_target_spec(vt, cand, caster);

    // Battlefield permanent target (phased-out permanents can't be targeted, 702.26b)
    if (!is_battlefield_permanent(cand)) return false;

    // Match the ValidTgts spec against the permanent through the shared filter evaluator
    // (queries/filters), with the normalized spec built above.
    if (!permanent_matches_filter(cand, spec, ctx)) return false;

    // Protection (CR 702.16e): a creature with protection from the source's color/quality can't
    // be targeted by it. The filter evaluator doesn't model protection, so check it separately.
    if (global_coordinator.entity_has_component<Creature>(cand)) {
        const Creature &cand_cr = global_coordinator.GetComponent<Creature>(cand);
        if (has_protection_from(cand_cr, ab.source.lki_entity())) return false;
        // Protection from colored spells (Emrakul: K:Protection:Spell.nonColorless, CR 702.16b/e):
        // a creature with this protection can't be the target of a SPELL that is one or more
        // colors. The "is a spell" half is known here from this Ability's type (a SPELL ability,
        // not an activated/triggered ability), and the "is colored" half from the source's
        // effective colors — so a colorless spell, or any ability, may still target it.
        if (ab.def->ability_type == AbilityDef::SPELL && has_protection_from_colored_spells(cand_cr) &&
            !is_colorless(ab.source.lki_entity()))
            return false;
    }

    // Shroud (CR 702.18e) and Hexproof (CR 702.11b): targeting restrictions read off the
    // candidate's EFFECTIVE keyword set (printed + granted via Pump/effects/keyword counter,
    // through permanent_has_keyword), so a creature granted Shroud (Sylvan Safekeeper) is
    // untargetable while the grant lasts.
    //   • Shroud: can't be the target of ANY spell or ability (yours OR opponents').
    //   • Hexproof: can't be the target of spells/abilities an OPPONENT controls — legal for
    //     the controller of the targeting spell/ability, illegal for the other player. `caster`
    //     is the controller of this ability/spell; the candidate's controller is its Permanent.
    if (permanent_has_keyword(cand, "Shroud")) return false;
    if (permanent_has_keyword(cand, "Hexproof") &&
        global_coordinator.entity_has_component<Permanent>(cand) &&
        global_coordinator.GetComponent<Permanent>(cand).controller != caster)
        return false;
    return true;
}

bool targets_still_legal(const Ability &ab) {
    // Optional targeting: no target chosen is valid
    if (ab.target.empty() && ab.targets.empty() && ab.target_min == 0) return true;

    // Multi-target abilities (target_max > 1) populate `targets`. CR 608.2b: the spell or
    // ability is countered on resolution only if ALL of its targets are illegal; with at
    // least one still-legal target it resolves, affecting only the legal ones (resolve_ability()
    // prunes the illegal targets before dispatching to the effect handler). A target that
    // changed zones since selection is a new object (CR 400.7) and is illegal even if a same-id
    // incarnation now looks legal: its ObjectRef no longer resolves.
    if (!ab.targets.empty()) {
        for (const ObjectRef &t : ab.targets)
            if (is_legal_target(ab, t.get(), ab.controller)) return true;
        return false;
    }

    return is_legal_target(ab, ab.target.get(), ab.controller);
}

std::vector<const Ability *> announced_instructions(const Ability &ab) {
    std::vector<const Ability *> out{&ab};
    for (const Ability *sub : ab.chained_subs()) out.push_back(sub);
    for (int idx : ab.charm_chosen) {
        if (idx < 0 || static_cast<size_t>(idx) >= ab.charm_choices.size()) continue;
        const Ability &mode = ab.charm_choices[static_cast<size_t>(idx)];
        out.push_back(&mode);
        for (const Ability *sub : mode.chained_subs()) out.push_back(sub);
    }
    return out;
}

std::vector<Ability *> announced_instructions(Ability &ab) {
    std::vector<Ability *> out;
    for (const Ability *part : announced_instructions(static_cast<const Ability &>(ab)))
        out.push_back(const_cast<Ability *>(part));
    return out;
}

int chosen_target_count(Entity stack_object) {
    int chosen = 0;
    if (global_coordinator.entity_has_component<Ability>(stack_object))
        for (const Ability *part : announced_instructions(global_coordinator.GetComponent<Ability>(stack_object))) {
            if (part->def->valid_tgts == "N_A") continue;
            chosen += part->targets.empty() ? !part->target.empty() : static_cast<int>(part->targets.size());
        }
    const EntryInfo *entry = find_entry_info(stack_object);
    return chosen + (entry && !entry->aura_target.empty() ? 1 : 0);
}

bool every_target_illegal(const Ability &ab) {
    bool chosen = false;
    for (const Ability *part : announced_instructions(ab)) {
        if (part->def->valid_tgts == "N_A") continue;
        const bool none_chosen = part->target.empty() && part->targets.empty();
        if (none_chosen && (part != &ab || part->target_min == 0)) continue;
        if (targets_still_legal(*part)) return false;
        chosen = true;
    }
    return chosen;
}

std::vector<Entity> build_valid_targets(const Ability &ability, std::shared_ptr<Orderer> orderer,
                                        Zone::Ownership priority_player) {
    std::vector<Entity> valid_targets;
    const std::string &vt = ability.def->valid_tgts;

    // Stack targets: spells (counterspells) or standalone abilities (Stifle)
    if (targets_stack_objects(*ability.def)) {
        add_stack_targets(ability, orderer, priority_player, valid_targets);
        return valid_targets;
    }

    Zone::Ownership opp = opponent_of(priority_player);

    // Target cards in a graveyard (e.g. Faerie Macabre targeting any graveyard card,
    // Life from the Loam targeting Land.YouCtrl, or targeted reanimation graveyard→
    // battlefield like Lorehold Charm): opponent's graveyard first, then own.
    // is_legal_target applies the type/owner/MV filter, so YouOwn effects only keep the
    // caster's own cards. The destination is irrelevant to where the candidate sits, so
    // a graveyard-origin ChangeZone enumerates the graveyard regardless of destination.
    // A graveyard target zone covers spells that target a graveyard card via a non-ChangeZone
    // vehicle (Surgical Extraction's SP$ Pump with TgtZone$ Graveyard).
    if (targets_graveyard_card(*ability.def)) {
        for (int pass = 0; pass < 2; pass++) {
            Zone::Ownership slot_owner = (pass == 0) ? opp : priority_player;
            for (auto e : orderer->mEntities) {
                if (!global_coordinator.entity_has_component<Zone>(e)) continue;
                if (global_coordinator.GetComponent<Zone>(e).owner != slot_owner) continue;
                if (is_legal_target(ability, e, priority_player)) valid_targets.push_back(e);
            }
        }
        return valid_targets;
    }

    // Players: opponent first, self second (is_legal_target applies the spec's player clause)
    if (target_spec_names_players(vt)) {
        for (Zone::Ownership seat : {opp, priority_player})
            if (is_legal_target(ability, get_player_entity(seat), priority_player))
                valid_targets.push_back(get_player_entity(seat));
    }

    // Permanents: two passes — opponent's first, then own (entity-ID order within each group)
    for (int pass = 0; pass < 2; pass++) {
        Zone::Ownership slot_owner = (pass == 0) ? opp : priority_player;
        for (auto entity : orderer->mEntities) {
            if (!global_coordinator.entity_has_component<Permanent>(entity)) continue;
            if (global_coordinator.GetComponent<Permanent>(entity).controller != slot_owner) continue;
            if (is_legal_target(ability, entity, priority_player)) valid_targets.push_back(entity);
        }
    }
    if (targets_spell_by_zone(*ability.def)) add_stack_targets(ability, orderer, priority_player, valid_targets);
    return valid_targets;
}

static void add_stack_targets(const Ability &ability, std::shared_ptr<Orderer> orderer,
                              Zone::Ownership priority_player, std::vector<Entity> &out) {
    for (auto e : orderer->get_stack()) {
        // A spell/ability can't target itself (CR 115.5) — a spell choosing its targets
        // as it is cast (CR 601.2a/c), a modal spell (Pyroblast/Hydroblast) that picks its
        // target at resolution, or an activated ability being activated (CR 602.2a).
        if (e == ability.source.get()) continue;
        if (cur_game.pending.activation.active && e == cur_game.pending.activation.stack_entity)
            continue;
        if (is_legal_target(ability, e, priority_player)) out.push_back(e);
    }
}

// Perspective player for an ability's target search. Ownership-restricted targets
// (.YouOwn/.YouCtrl/.OppOwn — e.g. Emry's "target artifact card in YOUR graveyard") are
// relative to the activating/controlling player, so the existence check must use that player
// rather than a hardcoded placeholder. Derive it from the ability's source: a battlefield
// permanent's controller, else its owning zone, else the ability's stored controller.
static Zone::Ownership ability_perspective_player(const Ability &ability) {
    Entity src = ability.source.get();
    if (src != 0) {
        if (global_coordinator.entity_has_component<Permanent>(src))
            return global_coordinator.GetComponent<Permanent>(src).controller;
        if (global_coordinator.entity_has_component<Zone>(src))
            return global_coordinator.GetComponent<Zone>(src).owner;
    }
    return ability.controller;
}

bool has_legal_targets(const Ability &ability, std::shared_ptr<Orderer> orderer) {
    if (is_modal(ability))
        return has_choosable_modes(ability, orderer, ability_perspective_player(ability), false);
    if (ability.def->valid_tgts == "N_A") return true;
    // Ordering doesn't affect existence for symmetric targets, but ownership-restricted
    // targets must be evaluated from the controlling player's perspective (see above), or a
    // ".YouOwn" ability could be offered with no legal target and crash on an empty target menu.
    Zone::Ownership perspective = ability_perspective_player(ability);
    // optional targeting always has "legal targets"
    if (effective_target_min(ability, perspective, orderer, /*x_announced=*/false) <= 0) return true;
    return !target_candidates(ability, orderer, perspective).empty();
}

std::vector<Entity> target_candidates(const Ability &ability, std::shared_ptr<Orderer> orderer,
                                      Zone::Ownership chooser) {
    std::vector<Entity> pool = build_valid_targets(ability, orderer, chooser);
    apply_target_gate(pool, TargetPick{ability, 0, nullptr, orderer, chooser});
    return pool;
}

int effective_target_min(const Ability &ab, Zone::Ownership perspective,
                         std::shared_ptr<Orderer> orderer, bool x_announced) {
    if (ab.def->target_min_from_xpaid) return x_announced ? current_x_paid() : 0;
    if (!ab.def->target_min_count_expr.empty())
        return static_cast<int>(evaluate_amount(ab.def->target_min_count_expr, perspective, ab.source.lki_entity()));
    return ab.target_min;
}

bool divides_among_targets(const AbilityDef &def) {
    const DamageParams *dp = std::get_if<DamageParams>(&def.params);
    return dp && dp->divided;
}

int division_total(const Ability &ab, Zone::Ownership controller) {
    const DamageParams &dp = std::get<DamageParams>(ab.def->params);
    if (dp.divided_expr.empty()) return dp.divided_total;
    return static_cast<int>(evaluate_amount(dp.divided_expr, controller, ab.source.lki_entity()));
}

bool is_modal(const Ability &ab) { return ab.def->kind == EffectKind::Charm; }

bool mode_choosable(const Ability &modal, size_t idx, std::shared_ptr<Orderer> orderer,
                    Zone::Ownership chooser, bool x_announced) {
    const Ability &mode = modal.charm_choices[idx];
    if (mode.def->valid_tgts == "N_A") return true;
    // Probed as the modal object's own: its source and controller decide protection and the
    // YouCtrl/OppCtrl perspective of the mode's targets.
    Ability probe = mode;
    probe.source = modal.source;
    probe.controller = chooser;
    if (effective_target_min(probe, chooser, orderer, x_announced) <= 0) return true;
    return !target_candidates(probe, orderer, chooser).empty();
}

int charm_max_picks(const Ability &modal, Zone::Ownership chooser) {
    const AbilityDef &def = *modal.def;
    const int most = def.charm_num_expr.empty() ? def.charm_num
                                                : evaluate_svar(def.charm_num_expr, chooser, modal.source.lki_entity());
    return most < 1 ? 1 : most;
}

int charm_min_picks(const Ability &modal, Zone::Ownership chooser) {
    const int most = charm_max_picks(modal, chooser);
    if (modal.def->charm_min_num < 0) return most;
    return std::max(1, std::min(modal.def->charm_min_num, most));
}

bool has_choosable_modes(const Ability &modal, std::shared_ptr<Orderer> orderer,
                         Zone::Ownership chooser, bool x_announced) {
    // Under CanRepeatModes$ (CR 700.2d) one choosable mode can fill every pick.
    const int needed = modal.def->charm_repeat_modes ? 1 : charm_min_picks(modal, chooser);
    int choosable = 0;
    for (size_t i = 0; i < modal.charm_printed_count(); i++)
        if (mode_choosable(modal, i, orderer, chooser, x_announced) && ++choosable >= needed)
            return true;
    return false;
}
