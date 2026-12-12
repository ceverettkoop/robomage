#include "effects.h"

#include <algorithm>
#include <string>
#include <vector>

#include "../classes/game.h"
#include "../cli_output.h"
#include "../components/ability.h"
#include "../components/carddata.h"
#include "../components/entry_info.h"
#include "../components/permanent.h"
#include "../components/player.h"
#include "../components/spell.h"
#include "../components/token.h"
#include "../components/zone.h"
#include "../ecs/coordinator.h"
#include "../ecs/events.h"
#include "../error.h"
#include "../classes/action.h"
#include "../action_processor.h"
#include "../queries/affected.h"
#include "../queries/battlefield.h"
#include "../queries/characteristics.h"
#include "../queries/delayed_triggers.h"
#include "../queries/entry.h"
#include "../queries/filters.h"
#include "../queries/players.h"
#include "../queries/types.h"
#include "../queries/visibility.h"
#include "../queries/zones.h"
#include "../resolution_memory.h"
#include "../mana_system.h"
#include "../state_format/events.h"
#include "../svar_eval.h"
#include "../systems/orderer.h"
#include "../zone_search.h"
#include "../targeting.h"

extern Coordinator global_coordinator;
extern Game cur_game;

namespace effects {

static bool search_reveals_card(const Ability &ab);
static bool aura_enters_choose_object(const std::shared_ptr<Orderer> &orderer, FrameCtx fctx,
                                      Entity e);
static Zone::ZoneValue change_zone_move(const std::shared_ptr<Orderer> &orderer, FrameCtx fctx,
                                        const Ability &ab, Entity e, Zone::ZoneValue dest,
                                        bool enters_transformed = false);
static void register_exile_until_host_leaves(Entity host, Entity card, Zone::ZoneValue origin);
static const char *destination_label(Zone::ZoneValue destination);
static bool in_declared_origin(const Ability &ab, Entity e);
static bool linked_exile_host_gone(const Ability &ab);
static HandlerResult each_player_put_from_hand(Ability &ab, std::shared_ptr<Orderer> orderer,
                                               FrameCtx &fctx);
// The one object `ab`'s Defined$ names, or 0 when it is gone (CR 400.7).
static Entity defined_object(const Ability &ab);
// The words a battlefield multi-select's menu and log use for moving a pick to `destination`.
struct PickVerb {
    const char *imperative;
    const char *bare;
    const char *third_person;
};
static PickVerb battlefield_pick_verb(Zone::ZoneValue destination);

// Name an object for a log line / action label without assuming it is a card: a token has a
// Permanent (and Token) but no CardData, so reading CardData on it crashes. Delegates to the
// shared resolver (queries/characteristics.h), which also names lingering tokens and ability entities.
static std::string object_display_name(Entity e) { return entity_name(e); }

// CR 303.4f/g: an Aura entering the battlefield WITHOUT being cast (any ChangeZone move to
// the battlefield — Show and Tell's put-from-hand, a reanimation, a blink return) has no
// cast-time enchant target, so the player it enters under chooses a legal object for it to
// enchant AS it enters (303.4f). The choice is seeded into EntryInfo::aura_target so the
// Permanent-creation SBA finalizes the attach link exactly like a resolved Aura spell — and a
// graveyard-card choice (Animate Dead's "enchant creature card in a graveyard") stays pending
// there so the aura's ETB trigger reanimates-and-attaches through the existing machinery.
// With NO legal object the Aura never enters at all: it stays in its current zone (303.4g;
// the stack-origin special case — graveyard instead — never reaches here, because a resolving
// Aura SPELL goes through the cast path with its target already in EntryInfo::aura_target).
// Returns true when the battlefield move may proceed. Driven purely by the card's Enchant
// spec (CardData::enchant_filter), reusing the cast path's target legality machinery, so the
// two paths can never disagree about what the aura may enchant.
// The pick is asked through `fctx` on the chooser's seat, so under a suspendable context it
// parks like any resolution prompt: false is returned with decision_suspended() set, and the
// resumed handler re-reaches this pick (the single-target selection re-derives its menu and
// bounds, so it needs no persisted state of its own).
static bool aura_enters_choose_object(const std::shared_ptr<Orderer> &orderer, FrameCtx fctx,
                                      Entity e) {
    if (!global_coordinator.entity_has_component<CardData>(e)) return true;
    const auto &cd = global_coordinator.GetComponent<CardData>(e);
    if (cd.enchant_filter.empty()) return true;              // not an Aura
    const EntryInfo *entry = find_entry_info(e);
    if (entry && !entry->aura_target.empty()) return true;  // enchant object already chosen
    // It enters under its owner's control for every ChangeZone put (CR 110.2a), so the owner
    // chooses what it will enchant (CR 303.4f).
    Zone::Ownership ctrl = global_coordinator.GetComponent<Zone>(e).owner;
    Ability enchant_ab = enchant_target_ability(e, cd, ctrl);
    if (!has_legal_targets(enchant_ab, orderer)) {
        game_log("%s stays in its current zone (no legal object for it to enchant, CR 303.4g)\n",
                 cd.name.c_str());
        return false;
    }
    TargetSelectRT tsel;
    ResolutionTargetAsker asker(fctx, ctrl);
    if (run_target_select(enchant_ab, tsel, asker, orderer, ctrl) == TargetStatus::SUSPENDED)
        return false;
    if (enchant_ab.target.empty()) return false;  // defensive: target_min=1 never offers "No target"
    entry_info(e).aura_target = enchant_ab.target;
    return true;
}

// Move a card for a ChangeZone effect and report the zone it actually landed in. A
// replacement effect can divert the move during add_to_zone — Containment Priest redirects an
// uncast creature to exile (614.1a), Grafdigger's Cage prevents the entry so the card stays in
// its origin zone (614.13) — so the result may differ from `dest`. Callers gate their
// battlefield-only bookkeeping (controller / enters-tapped / enters-transformed) and their
// "moved to <dest>" log on the returned zone; when it differs from `dest` the replacement
// dispatcher has already logged the reason for the divert, so no generic line is emitted.
// `fctx` carries an Aura's enchant pick (aura_enters_choose_object). A caller passing a
// suspendable context must re-reach this same move on resume without repeating earlier work,
// and returns SUSPENDED when decision_suspended() is set after the call; any other caller passes
// FrameCtx::blocking(). A move into exile by an ExileFaceDown$ True ability (`ab`) exiles the
// card face down (CR 406.3): add_to_zone stamps Zone::is_face_down.
static Zone::ZoneValue change_zone_move(const std::shared_ptr<Orderer> &orderer, FrameCtx fctx,
                                        const Ability &ab, Entity e, Zone::ZoneValue dest,
                                        bool enters_transformed) {
    // CR 110.4a / 712.10: only permanents exist on the battlefield. An effect that would put a
    // non-permanent card onto the battlefield can't — the card stays in its current zone. The
    // case that reaches here is a double-faced card returning from exile via a flicker (e.g.
    // Flickerwisp/Phelia on a modal DFC like Fell the Profane // Fell Mire): a DFC returns with
    // its FRONT face up (the card already shows its front face once off the battlefield), so the
    // entity's current CardData decides. If that front face is an instant/sorcery it can't enter,
    // and the card remains exiled. Permanent-faced cards and tokens (always permanents) are
    // unaffected; like a Grafdigger's Cage divert, the caller's battlefield bookkeeping/log is
    // gated on the returned zone, so nothing is logged as having entered.
    if (dest == Zone::BATTLEFIELD &&
        global_coordinator.entity_has_component<CardData>(e) &&
        !is_permanent_card(global_coordinator.GetComponent<CardData>(e))) {
        return global_coordinator.GetComponent<Zone>(e).location;
    }
    // CR 111.8: a token that has left the battlefield can't change zones; it stays where it is
    // until the state-based action removes it (CR 704.5d). An exile-then-return in one resolution
    // (Displacer Kitten, Eldrazi Confluence) returns nothing.
    if (global_coordinator.entity_has_component<Token>(e) &&
        global_coordinator.GetComponent<Zone>(e).location != Zone::BATTLEFIELD) {
        return global_coordinator.GetComponent<Zone>(e).location;
    }
    // CR 303.4f/g: an Aura put onto the battlefield without being cast must choose a legal
    // object to enchant as it enters — and with none available it doesn't enter at all.
    if (dest == Zone::BATTLEFIELD && !aura_enters_choose_object(orderer, fctx, e)) {
        return global_coordinator.GetComponent<Zone>(e).location;
    }
    // A card put onto the battlefield transformed (CR 712.14a) is marked before the move, so
    // the entry's replacement effects see the face it will have on the battlefield (CR 614.12:
    // Containment Priest judges a returning Ajani by his planeswalker back face). The mark is
    // consumed when its Permanent is built, or dropped if the move is replaced elsewhere.
    if (dest == Zone::BATTLEFIELD && enters_transformed) entry_info(e).enters_transformed = true;
    const bool exile_face_down = ab.def->exile_face_down && dest == Zone::EXILE;
    orderer->add_to_zone(false, e, dest, exile_face_down);
    return global_coordinator.GetComponent<Zone>(e).location;
}

void return_until_exiled(const std::shared_ptr<Orderer> &orderer, Entity card, Zone::ZoneValue to) {
    static const Ability no_move_params;
    const std::string name = object_display_name(card);
    const Zone::ZoneValue landed = change_zone_move(orderer, FrameCtx::blocking(), no_move_params, card, to);
    if (landed == Zone::BATTLEFIELD) {
        Zone &zone = global_coordinator.GetComponent<Zone>(card);
        zone.controller = zone.owner;  // CR 610.3c
    }
    if (landed == to) game_log("%s is moved to %s\n", name.c_str(), destination_label(to));
}

Zone::ZoneValue put_onto_battlefield(const std::shared_ptr<Orderer> &orderer, FrameCtx fctx, Entity e) {
    static const Ability no_move_params;
    return change_zone_move(orderer, fctx, no_move_params, e, Zone::BATTLEFIELD);
}

// CR 610.3 linked exile-and-return ("exile ... until [host] leaves the battlefield"). Records that
// `host` exiled `card` from `origin` under a Duration$ UntilHostLeavesPlay, and waits for the host's
// leaving, when Orderer::move_object returns the card (effects::return_until_exiled). The return goes
// back to `origin`: a HAND card to its owner's hand, a BATTLEFIELD permanent onto the battlefield
// under its owner's control (a fresh object: re-entry triggers fire normally). Reused by Cloak and
// Dagger (a revealed hand card or the chosen creature) and by the single-target-permanent exilers
// Sheltered by Ghosts / Static Prison (origin BATTLEFIELD). One wait is registered per exiled card,
// so each card carries its own origin even when a host exiles several.
static void register_exile_until_host_leaves(Entity host, Entity card, Zone::ZoneValue origin) {
    if (host == 0 || card == 0) return;
    // Only a card that is now in exile is linked: a token that left the battlefield ceases to
    // exist (CR 111.7, 704.5d) and can't return (111.8), and a move a replacement diverted exiled
    // nothing.
    if (global_coordinator.entity_has_component<Token>(card) ||
        !global_coordinator.entity_has_component<Zone>(card) ||
        global_coordinator.GetComponent<Zone>(card).location != Zone::EXILE)
        return;
    // Track the exiled card on the host's Permanent (snapshotted into last-known info when the
    // host leaves; also the channel Keen-Eyed Curator-style "cards exiled with this" effects read).
    if (global_coordinator.entity_has_component<Permanent>(host))
        global_coordinator.GetComponent<Permanent>(host).exiled_with.push_back(ObjectRef::of(card));

    // The wait's ability names what the return does: this one card, from exile to its origin zone.
    // It is never put on the stack (CR 610.3): frames report it as a waiting delayed trigger, and
    // returnable_exiled_card reads it as the card's way back.
    Ability fire_ab(keyed_ability_def(
        "return_from_exile:" + std::to_string(static_cast<int>(origin)), [origin] {
            AbilityDef d;
            d.ability_type = AbilityDef::TRIGGERED;
            d.category = "ChangeZone";
            d.defined = ObjectSpec(ObjectSpec::REMEMBERED);
            d.origin = Zone::EXILE;
            d.origins = {Zone::EXILE};
            d.destination = origin;
            return d;
        }));
    fire_ab.restore_remembered_exiled_with = {ObjectRef::of(card)};
    fire_ab.source = ObjectRef::of(card);

    DelayedTrigger dt;
    dt.ability = fire_ab;
    dt.fire_on = Events::CARD_CHANGED_ZONE;
    dt.owner_entity = get_player_entity(source_controller(host));
    dt.fire_on_turn = cur_game.turn_state.turn;
    dt.watched = ObjectRef::of(host);
    dt.fire_on_leave_battlefield = true;
    dt.one_shot_return = true;
    register_delayed_trigger(dt, dt.watched);
}

// How a move's log line names where the card went.
static const char *destination_label(Zone::ZoneValue destination) {
    return destination == Zone::BATTLEFIELD ? "the battlefield"
           : destination == Zone::LIBRARY   ? "top of library"
           : destination == Zone::GRAVEYARD ? "graveyard"
           : destination == Zone::HAND      ? "hand"
                                            : "exile";
}

// True if `e` sits in one of the ability's declared Origin$ zones, or the ability declares none
// (or Origin$ All/Any). A Defined$ mover acts only on an object still where the effect says it
// comes from.
static bool in_declared_origin(const Ability &ab, Entity e) {
    if (ab.def->origin_any || ab.def->origins.empty()) return true;
    Zone::ZoneValue loc = global_coordinator.GetComponent<Zone>(e).location;
    return std::find(ab.def->origins.begin(), ab.def->origins.end(), loc) != ab.def->origins.end();
}

// CR 610.3a/b: an "exile ... until [host] leaves the battlefield" whose host already left after
// the ability was put on the stack (or after it triggered) exiles nothing — the object doesn't
// move. The host counts as gone once it is off the battlefield or has become a new object there
// since the ability went on the stack (left and returned, CR 400.7). Phasing out is not leaving
// (CR 702.26d), so the Zone is read, not the phased-in battlefield accessor.
static bool linked_exile_host_gone(const Ability &ab) {
    if (!ab.def->duration_until_host_leaves || ab.def->destination != Zone::EXILE) return false;
    const Entity host = ab.source.get();
    return host == 0 || !on_battlefield(host);
}

// A library search reveals the chosen card when it must satisfy a restriction
// more specific than "any card" — the searcher proves the card qualifies (e.g.
// Personal Tutor: "search for a sorcery card, reveal it"). An unrestricted
// "Card" search (Vampiric/Demonic Tutor, Doomsday) reveals nothing. The
// sideboard ("outside the game") is likewise hidden, and wish effects say
// "reveal it" (Karn, the Great Creator -2), so it reveals the same way.
// Searches of other zones are public already.
static bool search_reveals_card(const Ability &ab) {
    bool from_hidden = (ab.def->origin == Zone::LIBRARY || ab.def->origin == Zone::SIDEBOARD);
    for (auto z : ab.def->origins) {
        if (z == Zone::LIBRARY || z == Zone::SIDEBOARD) from_hidden = true;
    }
    bool specific_type = !ab.def->change_type.empty() && ab.def->change_type != "Card";
    return from_hidden && specific_type;
}

// See forward declaration at top of file.
static PickVerb battlefield_pick_verb(Zone::ZoneValue destination) {
    if (destination == Zone::HAND) return {"Return", "return", "returns"};
    if (destination == Zone::EXILE) return {"Exile", "exile", "exiles"};
    return {"Move", "move", "moves"};
}

// See forward declaration at top of file.
static Entity defined_object(const Ability &ab) {
    const std::vector<Entity> objects = resolve_objects(ab.def->defined, ResolveCtx::of(ab));
    return objects.empty() ? 0 : objects.front();
}

// Show and Tell family: DefinedPlayer$ Player — EACH player may put one matching card from THEIR
// OWN hand onto the battlefield, in APNAP order (CR 101.4 / 405.6: active player first). It is a
// "may" per player (each may decline), and each player chooses privately from their own hand. A
// card put this way enters under its owner's control (CR 110.2a; no mana is paid — big creatures
// like Griselbrand simply enter, they are not cast), and its ETB fires via the normal SBA pass.
// Suspend-safe: the player index and a chosen card awaiting its Aura enchant pick persist
// (EachPlayerPutRt); each player's candidate menu is re-derived from their live hand every pass
// (a card already put has left the hand).
static HandlerResult each_player_put_from_hand(Ability &ab, std::shared_ptr<Orderer> orderer,
                                               FrameCtx &fctx) {
    Zone::Ownership active = active_seat();
    Zone::Ownership nonactive = opponent_of(active);
    Zone::Ownership order[2] = {active, nonactive};

    EachPlayerPutRt local_rt;
    EachPlayerPutRt &rt = fctx.can_suspend() ? fctx.rt<EachPlayerPutRt>() : local_rt;

    MatchCtx mctx;
    for (; rt.player_idx < 2; rt.player_idx++) {
        Zone::Ownership p = order[rt.player_idx];
        // A resume parked on the chosen card's enchant pick (an Aura, CR 303.4f) re-enters with
        // the card already chosen; the card pick is not asked again.
        if (rt.chosen == 0) {
            mctx.controller = p;
            // Candidates: this player's own hand cards matching the ChangeType filter
            // (Creature,Artifact,Enchantment,Land). Re-derived every pass so a resume rebuilds the
            // identical menu (and a card already put no longer appears).
            std::vector<Entity> cands;
            for (auto e : orderer->get_hand(p)) {
                if (!global_coordinator.entity_has_component<CardData>(e)) continue;
                // A hand card is matched by its PRINTED characteristics (card_matches_filter), not the
                // battlefield-permanent matcher — the card is not on the battlefield yet.
                if (card_matches_filter(e, ab.def->change_type, mctx)) cands.push_back(e);
            }
            if (cands.empty()) continue;  // no eligible card — this player puts nothing

            std::vector<LegalAction> picks;
            for (auto e : cands) {
                auto &cd = global_coordinator.GetComponent<CardData>(e);
                LegalAction la(CHOICE, e, std::string("Put ") + cd.name + " onto the battlefield");
                la.category = ActionCategory::CHOOSE_CARD;
                picks.push_back(la);
            }
            LegalAction none(CHOICE, std::string("Put nothing"));
            none.category = ActionCategory::CHOOSE_CARD;
            picks.push_back(none);

            int choice = fctx.ask(std::move(picks), p, ab.source.lki_entity());
            if (choice < 0 && decision_suspended()) return HandlerResult::SUSPENDED;
            if (choice < 0 || choice >= static_cast<int>(cands.size())) continue;  // declined
            rt.chosen = cands[static_cast<size_t>(choice)];
        }
        Entity chosen = rt.chosen;
        std::string cname = global_coordinator.GetComponent<CardData>(chosen).name;
        Zone::ZoneValue landed = change_zone_move(orderer, fctx, ab, chosen, Zone::BATTLEFIELD);
        if (decision_suspended()) return HandlerResult::SUSPENDED;
        rt.chosen = 0;
        if (landed == Zone::BATTLEFIELD) {
            global_coordinator.GetComponent<Zone>(chosen).controller = p;  // owner's control (110.2a)
            game_log("%s puts %s onto the battlefield\n", player_name(p).c_str(), cname.c_str());
        }
    }
    return HandlerResult::DONE_RUN_SUBS;
}

HandlerResult change_zone(Ability &ab, std::shared_ptr<Orderer> orderer, FrameCtx &fctx) {
    PendingDecisionScope pending_scope(ab.source.lki_entity());
    if (linked_exile_host_gone(ab)) {
        game_log("%s has already left the battlefield: nothing is exiled (CR 610.3)\n",
                 entity_name(ab.source.lki_entity()).c_str());
        return HandlerResult::DONE_RUN_SUBS;
    }
    // Same-name search/move (Surgical Extraction, Infernal Tutor, Secret Salvage, Pack
    // Hunt, ...): ChangeType$ Remembered.sameName / Targeted.sameName.
    if (ab.def->change_type.text().find("sameName") != std::string::npos)
        return change_zone_same_name(ab, orderer, /*force_all=*/false)
                   ? HandlerResult::DONE_RUN_SUBS
                   : HandlerResult::DONE_NO_SUBS;

    // The searching player for this ChangeZone: "you" = the ability's controller (CR 109.5),
    // captured when it went on the stack and stable after the source changes control or leaves
    // play. The DefinedPlayer$ forms below redirect it.
    Zone::Ownership owner = ab.controller;

    // DefinedPlayer$ TargetedController (Erode / White Orchid Phantom's DBSearch: "Its
    // controller may search their library for a basic land card, put it onto the battlefield
    // tapped, then shuffle."): the searching/owning player for a search-based ChangeZone is
    // the targeted card's controller, not the spell's caster (CR 109.5). The target may
    // already have left the battlefield (the parent Destroy ran first), but Zone.controller
    // persists through the move to the graveyard, so it still names the last controller. This
    // only redirects the search path; the targeted-move branch below is skipped because such
    // a sub-ability carries no target of its own (ValidTgts$ N_A).
    //
    // The defined player is derived FROM the parent's chosen target, so with no target the
    // definition names no one and the effect does nothing (White Orchid Phantom's "up to one
    // target" trigger with zero targets picked: no land was destroyed, so nobody searches —
    // the search must not fall back to the caster's own library).
    if (ab.def->defined.is(ObjectSpec::TARGETED_CONTROLLER)) {
        const std::vector<Zone::Ownership> tc = resolve_players(ab.def->defined, ResolveCtx::of(ab));  // CR 608.2g/h, robust to post-move reads
        if (tc.empty()) return HandlerResult::DONE_RUN_SUBS;  // no targeted object → no defined player; still chain subs
        owner = tc.front();
    }

    // DefinedPlayer$ Targeted — the searched/owning zone belongs to the chain's targeted PLAYER,
    // so a Hand search picks from THEIR hand. Usually that player is this sub-ability's own bound
    // target (Thought-Knot Seer: bind_sub_target inherited the opponent the parent RevealHand
    // targeted). When an intervening sub retargeted a CARD instead (Cloak and Dagger, Entwined:
    // DBPump chose the opponent's creature, so this sub inherited that creature), the player is
    // read from targeted_player — the nearest player target up the chain, propagated by
    // bind_sub_target the same way Forge walks ancestors. The targeted-move branch below is
    // skipped in both cases because this sub-ability carries no target of its own (ValidTgts$
    // N_A); the bound target/targeted_player only name the searched player here.
    if (ab.def->defined.is(ObjectSpec::TARGETED))
        for (Zone::Ownership who : resolve_players(ab.def->defined, ResolveCtx::of(ab))) owner = who;

    // DefinedPlayer$ Player — EACH player may put a matching card from THEIR OWN hand onto the
    // battlefield (Show and Tell), in APNAP order. Not a search (no filter reveal / library
    // shuffle) and not a caster-only put: it is a per-player "may". Routed here before the generic
    // caster-scoped search path below, which would otherwise put only the caster's card.
    if (ab.def->defined.is(ObjectSpec::EACH_PLAYER) && ab.def->origin == Zone::HAND &&
        ab.def->destination == Zone::BATTLEFIELD && ab.def->valid_tgts == "N_A")
        return each_player_put_from_hand(ab, orderer, fctx);

    const char *dest_str = destination_label(ab.def->destination);

    // Targeted ChangeZone (e.g. Swords to Plowshares, Faerie Macabre, Life from the
    // Loam): move target(s) directly. A targeted ability with no chosen targets (e.g.
    // "up to three" with zero picked) does nothing rather than searching. A target that is the
    // player whose zone is searched (The Stone Brain: ValidTgts$ Opponent, DefinedPlayer$
    // Targeted) is no object to move: the search below runs. Defined$ Valid moves the same way,
    // every permanent it matches (overloaded, CR 702.96).
    const bool searches_target_player =
        ab.def->defined.is(ObjectSpec::TARGETED) && target_spec_names_players(ab.def->valid_tgts);
    const bool moves_each = ab.def->defined.is(ObjectSpec::VALID);
    if ((ab.def->valid_tgts != "N_A" && !searches_target_player) || moves_each) {
        std::vector<Entity> to_move;
        if (moves_each) {
            to_move = resolve_objects(ab.def->defined, ResolveCtx::of(ab));
        } else if (!ab.targets.empty()) {
            to_move = live_entities(ab.targets);
        } else if (Entity t = ab.target.get()) {
            to_move.push_back(t);
        }
        // ConditionDefined$ Targeted with a dynamic mana-value bound (Prismatic Ending: exile the
        // target only if its mana value <= Converge, the number of colors of mana spent — cmcLEY,
        // Y = Count$Converge). CR 702.90 / 608.2b: the gate is enforced HERE at resolution (cast
        // legality does not gate on condition_on_target), so a target whose MV exceeds the bound is
        // simply not moved (the spell does nothing to it). General to any targeted ChangeZone whose
        // ConditionPresent carries a cmcLE<svar> threshold resolved into dynamic_amount_expr.
        int cmc_threshold = -1;
        if (ab.def->condition_on_target && !ab.def->dynamic_amount_expr.empty() &&
            ab.def->condition_present.text().find("cmcLE") != std::string::npos)
            cmc_threshold = static_cast<int>(
                evaluate_amount(ab.def->dynamic_amount_expr, ResolveCtx::of(ab)));

        for (auto tgt : to_move) {
            if (!global_coordinator.entity_has_component<Zone>(tgt)) continue;
            if (cmc_threshold >= 0 && global_coordinator.entity_has_component<CardData>(tgt)) {
                int tgt_cmc = card_mana_value(global_coordinator.GetComponent<CardData>(tgt));
                if (tgt_cmc > cmc_threshold) {
                    game_log("%s has mana value %d (Converge %d) — not exiled\n",
                             entity_name(tgt).c_str(), tgt_cmc, cmc_threshold);
                    continue;
                }
            }
            // Pre-move origin zone — captured before the move for a Duration$ UntilHostLeavesPlay
            // exile so the return knows where the card came from (Sheltered by Ghosts / Static
            // Prison target a battlefield permanent: origin BATTLEFIELD).
            Zone::ZoneValue tgt_origin = global_coordinator.GetComponent<Zone>(tgt).location;
            std::string tname = entity_name(tgt);
            // A target that is a spell/ability on the stack (Mindbreak Trap: "exile any
            // number of target spells") leaves the stack without resolving, through the same
            // removal a counter uses: a copy of a spell or an ability ceases to exist.
            Zone::ZoneValue landed;
            if (tgt_origin == Zone::STACK) {
                if (!orderer->remove_from_stack(tgt, ab.def->destination)) {
                    game_log("%s leaves the stack and ceases to exist\n", tname.c_str());
                    continue;
                }
                landed = global_coordinator.GetComponent<Zone>(tgt).location;
                if (landed != ab.def->destination)
                    game_log("%s is moved to %s\n", tname.c_str(), destination_label(landed));
            } else {
                // Targeted reanimation (Lorehold Charm: graveyard→battlefield). A permanent
                // entering this way comes under the controller's control (CR 608.2; the spell's
                // controller is the one returning it from their own graveyard). enters_tapped/
                // enters_transformed honour the same flags the search/defined paths use.
                bool transformed_entry = ab.def->destination == Zone::BATTLEFIELD &&
                                         ab.def->origin != Zone::BATTLEFIELD && ab.def->enters_transformed;
                if (ab.def->destination == Zone::BATTLEFIELD && ab.def->origin != Zone::BATTLEFIELD &&
                    ab.def->enters_tapped)
                    entry_info(tgt).enters_tapped = true;
                landed = change_zone_move(orderer, FrameCtx::blocking(), ab, tgt, ab.def->destination,
                                          transformed_entry);
                if (landed == Zone::BATTLEFIELD && ab.def->origin != Zone::BATTLEFIELD)
                    global_coordinator.GetComponent<Zone>(tgt).controller = ab.controller;
            }
            const Entity host = ab.source.get();
            if (ab.def->destination == Zone::EXILE && host != 0 &&
                global_coordinator.entity_has_component<Permanent>(host)) {
                // Duration$ UntilHostLeavesPlay: register the linked return (which also records
                // exiled_with). Otherwise just record the exile for "cards exiled with this"
                // readers (Skyclave Apparition / Keen-Eyed Curator).
                if (ab.def->duration_until_host_leaves)
                    register_exile_until_host_leaves(host, tgt, tgt_origin);
                else
                    global_coordinator.GetComponent<Permanent>(host).exiled_with.push_back(ObjectRef::of(tgt));
            }
            // RememberChanged$ True (Skyclave Apparition's TrigExile): stash the moved card in
            // the remembered set so a later SVar (Remembered$CardManaCost) and a paired
            // leaves-the-battlefield ability (TrigToken sizing/owning the Illusion) can read it.
            report_object(ab, EffectObjects::MOVED | EffectObjects::MOVED_LKI, tgt);
            if (landed == ab.def->destination)
                game_log("%s is moved to %s\n", tname.c_str(), dest_str);
        }
        return HandlerResult::DONE_RUN_SUBS;
    }

    // Defined$ Enchanted — move the object this Aura enchants (CR 303.4 / 608.2c). Animate Dead's
    // ETB reanimation: the aura was cast "enchanting" a creature card in a graveyard (recorded at
    // cast in EntryInfo::aura_target since the card had no Permanent to attach to), and this trigger
    // returns THAT card to the battlefield under the aura controller's control (GainControl$) and
    // remembers it (RememberChanged$) so the chained DB$ Attach re-attaches the aura to it. For a
    // normal already-attached aura reading "enchanted", fall back to its live attachment link.
    if (ab.def->defined.is(ObjectSpec::ENCHANTED) && !ab.source.empty()) {
        const Entity enchanted = defined_object(ab);
        // Origin$ (Animate Dead: Graveyard) names where the enchanted card is returned from; a
        // card no longer there is not moved.
        if (enchanted != 0 && global_coordinator.entity_has_component<Zone>(enchanted) &&
            in_declared_origin(ab, enchanted)) {
            std::string ename = entity_name(enchanted);
            if (ab.def->enters_tapped && ab.def->destination == Zone::BATTLEFIELD)
                entry_info(enchanted).enters_tapped = true;
            Zone::ZoneValue landed = change_zone_move(orderer, fctx, ab, enchanted, ab.def->destination);
            if (decision_suspended()) return HandlerResult::SUSPENDED;
            if (landed == Zone::BATTLEFIELD)
                // GainControl$ True: the card enters under the aura controller's control (CR 110.2a
                // / 608.2). Without the gain-control flag it would enter under its owner's control.
                global_coordinator.GetComponent<Zone>(enchanted).controller =
                    ab.def->gain_control ? ab.controller
                                    : global_coordinator.GetComponent<Zone>(enchanted).owner;
            report_object(ab, EffectObjects::MOVED | EffectObjects::MOVED_LKI, enchanted);
            if (landed == ab.def->destination)
                game_log("%s is moved to %s\n", ename.c_str(), dest_str);
        }
        // The reanimation is done; drop the pending marker so the "unattached aura" state-based
        // action resumes governing this aura (the immediately following apply_permanent_components
        // pass finalizes the DB$ Attach that this chain queues, before that SBA runs).
        if (EntryInfo *aura_entry = find_entry_info(ab.source.lki_entity())) {
            aura_entry->aura_target = ObjectRef{};
            drop_entry_info_if_consumed(ab.source.lki_entity());
        }
        return HandlerResult::DONE_RUN_SUBS;
    }

    // Defined$ Self — move the source card directly (e.g. Talon Gates putting itself onto battlefield from hand)
    // A source that has become a new object since the ability was put on the stack is not
    // "this" card any more (CR 400.7): it isn't moved.
    if (ab.def->defined.is(ObjectSpec::SELF) && !ab.source.empty()) {
        const Entity self = defined_object(ab);
        if (self == 0) return HandlerResult::DONE_RUN_SUBS;
        std::string sname = entity_name(self);
        if (ab.def->enters_tapped && ab.def->destination == Zone::BATTLEFIELD)
            entry_info(self).enters_tapped = true;
        Zone::ZoneValue landed = change_zone_move(orderer, fctx, ab, self, ab.def->destination);
        if (decision_suspended()) return HandlerResult::SUSPENDED;
        // RememberChanged$ True — record the moved card so a later chained sub-ability can act on
        // it via Card.IsRemembered / Count$RememberedSize (Triumph of Saint Katherine's self-exile
        // head of its recursion pile, counted by the GE7 shuffle-back condition).
        report_object(ab, EffectObjects::MOVED, self);
        if (landed == Zone::BATTLEFIELD) {
            // Forge's ChangeZone-to-battlefield default: under the card's owner's control.
            auto &szone = global_coordinator.GetComponent<Zone>(self);
            szone.controller = szone.owner;
            // Unearth (CR 702.84): flag the returning permanent so its Permanent is created
            // unearthed (haste + delayed end-step exile + leaves-the-battlefield exile).
            if (ab.def->is_unearth) entry_info(self).unearthed = true;
        }
        if (landed == ab.def->destination)
            game_log("%s is moved to %s\n", sname.c_str(), dest_str);
        return HandlerResult::DONE_RUN_SUBS;
    }

    // Defined$ ExiledWith — move the card the source Saga chapter I exiled face down (The Creation
    // of Avacyn chapter III: "You may put the exiled card onto the battlefield if it's a creature
    // card. If you don't, put it into its owner's hand."). The card is tracked in the Saga source's
    // Permanent::exiled_with. This runs as a two-leg chain: DBReturn (Optional$, Destination$
    // Battlefield, gated on ConditionPresent$ Creature) then DBChangeZone (Destination$ Hand). Each
    // leg acts only while the card is still in its Origin$ (Exile) zone, so once one leg moves it the
    // other naturally no-ops — declining the battlefield put (or a noncreature skipping the gated
    // first leg) leaves it in exile for the hand leg.
    if (ab.def->defined.is(ObjectSpec::EXILED_WITH)) {
        Entity card = defined_object(ab);
        if (card == 0 || !global_coordinator.entity_has_component<Zone>(card))
            return HandlerResult::DONE_RUN_SUBS;
        Zone::ZoneValue loc = global_coordinator.GetComponent<Zone>(card).location;
        bool in_origin = ab.def->origin_any || (ab.def->origins.empty() && loc == ab.def->origin);
        for (auto z : ab.def->origins) if (z == loc) in_origin = true;
        if (!in_origin) return HandlerResult::DONE_RUN_SUBS;  // already moved by the other leg

        std::string cname = entity_name(card);
        if (ab.def->optional_choice) {
            int yc = fctx.ask(yesno_menu("Leave " + cname + " in exile",
                                         "Put " + cname + " onto the battlefield"),
                              ab.controller, ab.source.lki_entity());
            if (yc < 0 && decision_suspended()) return HandlerResult::SUSPENDED;
            if (yc == 0) return HandlerResult::DONE_RUN_SUBS;  // declined — stays in exile for the hand leg
        }
        if (ab.def->enters_tapped && ab.def->destination == Zone::BATTLEFIELD)
            entry_info(card).enters_tapped = true;
        Zone::ZoneValue landed = change_zone_move(orderer, FrameCtx::blocking(), ab, card, ab.def->destination);
        if (landed == Zone::BATTLEFIELD)
            // The exiled card enters under its OWNER's control (CR 110.2a).
            global_coordinator.GetComponent<Zone>(card).controller =
                global_coordinator.GetComponent<Zone>(card).owner;
        if (landed == ab.def->destination)
            game_log("%s is moved to %s\n", cname.c_str(), dest_str);
        return HandlerResult::DONE_RUN_SUBS;
    }

    // Defined$ Remembered with a bounded/optional selection (Cloak and Dagger's DBChangeZone:
    // "you MAY exile up to one of the remembered candidates"). Unlike the blanket Defined$ Remembered
    // move below (Ajani, which moves EVERY remembered object), this PRESENTS A CHOICE of which
    // remembered object(s) to move: ChangeNum$ N caps the count and Optional$ True permits
    // declining. Candidates are the remembered objects currently in an eligible Origin zone (Hand
    // or Battlefield); nonland-only, honoring the oracle "exile a nonland card from their hand or
    // the chosen creature" (the creature is itself nonland). Only reached with an explicit
    // count/optionality, so the Ajani blanket path is unaffected.
    if (ab.def->defined.is_remembered() && (ab.def->optional_choice || ab.def->change_num >= 0)) {
        int cap = (ab.def->change_num >= 0) ? ab.def->change_num
                                       : (ab.def->amount > 0 ? static_cast<int>(ab.def->amount) : 1);
        bool optional = ab.def->optional_choice;
        // Live-menu loop (Shape C): only the pick counter persists — the
        // candidate pool, and hence the menu, is rebuilt from the remembered
        // set's current zones at every arm AND at every consume (that rebuild
        // is what maps the latched answer back to an entity; ask's size assert
        // guards drift). The asks are seated on the controller through
        // fctx.ask, replacing the old manual seat swap around the whole loop.
        ChangeZonePicksRt local_rt;
        ChangeZonePicksRt &rt = fctx.can_suspend() ? fctx.rt<ChangeZonePicksRt>() : local_rt;
        for (; rt.picked < cap; rt.picked++) {
            // Rebuild the candidate list each pick (a card already moved leaves the eligible zones).
            std::vector<Entity> cands;
            for (Entity e : resolve_objects(ab.def->defined, ResolveCtx::of(ab))) {
                if (!global_coordinator.entity_has_component<CardData>(e)) continue;
                Zone::ZoneValue loc = global_coordinator.GetComponent<Zone>(e).location;
                bool zone_ok = ab.def->origin_any;
                for (auto z : ab.def->origins) if (z == loc) zone_ok = true;
                if (!zone_ok) continue;
                if (is_land_card(global_coordinator.GetComponent<CardData>(e))) continue;  // nonland (oracle)
                cands.push_back(e);
            }
            if (cands.empty()) break;
            std::vector<LegalAction> picks;
            for (auto e : cands) {
                auto &cd = global_coordinator.GetComponent<CardData>(e);
                Zone::ZoneValue loc = global_coordinator.GetComponent<Zone>(e).location;
                const char *where = (loc == Zone::BATTLEFIELD) ? " (the chosen creature)" : " (from hand)";
                LegalAction la(CHOICE, e, std::string("Exile ") + cd.name + where);
                la.category = ActionCategory::CHOOSE_CARD;
                la.card_is_public = true;
                picks.push_back(la);
            }
            if (optional) {
                LegalAction none(CHOICE, std::string("Exile nothing"));
                none.category = ActionCategory::CHOOSE_CARD;
                picks.push_back(none);
            }
            // Arm-only pre-ask log: a resume re-enters this same pick with the
            // announcement already printed at arm time.
            if (!fctx.resuming())
                game_log("%s may exile a card until %s leaves the battlefield:\n",
                    player_name(ab.controller).c_str(),
                    global_coordinator.entity_has_component<CardData>(ab.source.lki_entity())
                        ? global_coordinator.GetComponent<CardData>(ab.source.lki_entity()).name.c_str()
                        : "the source");
            int choice = fctx.ask(std::move(picks), ab.controller, ab.source.lki_entity());
            if (choice < 0 && decision_suspended()) return HandlerResult::SUSPENDED;
            if (choice < 0 || choice >= static_cast<int>(cands.size())) break;  // declined
            Entity chosen = cands[static_cast<size_t>(choice)];
            Zone::ZoneValue card_origin = global_coordinator.GetComponent<Zone>(chosen).location;
            std::string cname = global_coordinator.GetComponent<CardData>(chosen).name;
            change_zone_move(orderer, FrameCtx::blocking(), ab, chosen, ab.def->destination);
            game_log("%s exiles %s\n", player_name(ab.controller).c_str(), cname.c_str());
            if (ab.def->duration_until_host_leaves)
                register_exile_until_host_leaves(ab.source.get(), chosen, card_origin);
        }
        return HandlerResult::DONE_RUN_SUBS;
    }

    // Defined$ Remembered — move the remembered card(s) directly. Ajani's exile-and-
    // return chain uses this: TrigExile remembers the exiled permanent, DBReturn brings
    // that same card back to the battlefield (transformed) under its owner's control. Defined$
    // Imprinted moves the same way (Goblin Welder's return).
    if (ab.def->defined.is_remembered() || ab.def->defined.is(ObjectSpec::IMPRINTED)) {
        // An Aura among the returned cards picks what it enchants as it enters (CR 303.4f). That
        // pick may suspend only when a declared Origin$ lets the resumed loop skip the cards it
        // already moved; otherwise it is asked inline.
        FrameCtx remembered_ctx = ab.def->origins.empty() ? FrameCtx::blocking() : fctx;
        for (Entity e : resolve_objects(ab.def->defined, ResolveCtx::of(ab))) {
            // Only move a card that is still the remembered object (one that left exile is a new
            // object, CR 400.7) and is in the ability's declared Origin$ zone. A delayed return
            // (Phelia/Flickerwisp's TrigBounce, Origin$ Exile) must not "return" a card that
            // already left exile, since the phantom move would emit a false entered-the-
            // battlefield event (falsely firing ETB watchers like Guide of Souls).
            if (!in_declared_origin(ab, e)) continue;
            std::string nm = entity_name(e);
            Zone::ZoneValue landed = change_zone_move(orderer, remembered_ctx, ab, e, ab.def->destination,
                                                      ab.def->enters_transformed);
            if (decision_suspended()) return HandlerResult::SUSPENDED;
            report_object(ab, EffectObjects::MOVED, e);
            if (landed == Zone::BATTLEFIELD) {
                // Forge default for ChangeZone Destination$ Battlefield: the card enters
                // under its OWNER's control unless GainControl$ True (CR 110.2a). The
                // delayed exile-returns that use this branch (Phelia, Flickerwisp, Hide on
                // the Ceiling, Yorion, Ajani) all return the card to its owner — assigning
                // the ability controller here let an attacker steal an opponent's permanent.
                auto &ezone = global_coordinator.GetComponent<Zone>(e);
                ezone.controller = ezone.owner;
                if (ab.def->enters_tapped) entry_info(e).enters_tapped = true;
            }
            if (landed == ab.def->destination)
                game_log("%s is moved to %s\n", nm.c_str(), dest_str);
        }
        return HandlerResult::DONE_RUN_SUBS;
    }

    // Origin$ Stack with no target, no filter and no Defined$ (Burning Wish's "Exile Burning
    // Wish"): the resolving spell moves itself. A spell is on the stack until its resolution ends
    // (CR 608.2n), so this names where it then goes; a copy still ceases to exist (CR 707.10a).
    if (ab.def->origin == Zone::STACK && ab.def->change_type.empty() &&
        ab.def->defined.is(ObjectSpec::DEFAULT)) {
        const Entity spell = ab.source.get();
        if (spell != 0 && global_coordinator.entity_has_component<Spell>(spell))
            global_coordinator.GetComponent<Spell>(spell).resolves_to = ab.def->destination;
        return HandlerResult::DONE_RUN_SUBS;
    }

    // A ChangeZone leaving the battlefield with no target and no search filter operates
    // on the ability's own source (Forge's Defined$ Self default; e.g. Ajani's TrigExile
    // exiles himself). With no filter there is nothing to search the battlefield for, so a
    // self-move is the only sensible reading of a battlefield origin here.
    if (ab.def->origin == Zone::BATTLEFIELD && ab.def->change_type.empty() && !ab.source.empty()) {
        const Entity self = ab.source.get();
        if (self == 0) return HandlerResult::DONE_RUN_SUBS;  // a new object now (CR 400.7)
        std::string nm = entity_name(self);
        Zone::ZoneValue landed = change_zone_move(orderer, fctx, ab, self, ab.def->destination,
                                                  ab.def->enters_transformed);
        if (decision_suspended()) return HandlerResult::SUSPENDED;
        report_object(ab, EffectObjects::MOVED, self);
        if (landed == Zone::BATTLEFIELD) {
            // Forge's ChangeZone-to-battlefield default: under the card's owner's control.
            auto &szone = global_coordinator.GetComponent<Zone>(self);
            szone.controller = szone.owner;
        }
        if (landed == ab.def->destination)
            game_log("%s is moved to %s\n", nm.c_str(), dest_str);
        return HandlerResult::DONE_RUN_SUBS;
    }

    // Non-targeted player-driven battlefield multi-select (Yorion, Sky Nomad's blink: "exile any
    // number of OTHER nonland permanents you own and control"; Temur Sabertooth: "you may return
    // another creature you control"). The ability has no ValidTgts$ (selection is not targeting,
    // CR 701.x) — it filters the battlefield by ChangeType$ and lets the controller pick how many
    // to move. A numeric ChangeNum$ caps the picks; a count-SVar ChangeNum$ X is just Count$ of the
    // matching set ("any number"), so the cap is effectively "all matching": re-derive candidates
    // after each pick and offer a "done" to stop early. RememberChanged$ records the moved cards
    // for a later instruction (Yorion's DelTrig → return at the next end step, Sabertooth's "if you
    // do"). Distinct from the empty-filter self-move branch above and from ChangeZoneAll (which
    // moves the whole set with no choice).
    if (ab.def->origin == Zone::BATTLEFIELD && !ab.def->change_type.empty()) {
        MatchCtx ctx;
        ctx.controller = owner;
        ctx.source = ab.source.lki_entity();
        // Live-menu loop (Shape C): only the pick counter persists. The
        // candidate pool is the live battlefield filtered by ChangeType$, so
        // every pass — arm, consume, and post-pick re-arm alike — re-derives it
        // from components (each move removes its pick; the loop runs until
        // the cap, "done" or the pool empties). The consume-side rebuild maps
        // the latched answer back to an entity; ask's size assert guards drift.
        // Asks are seated on `owner` (the selecting player) through fctx.ask,
        // replacing the old manual seat swap around the whole loop.
        const PickVerb verb = battlefield_pick_verb(ab.def->destination);
        ChangeZonePicksRt local_rt;
        ChangeZonePicksRt &rt = fctx.can_suspend() ? fctx.rt<ChangeZonePicksRt>() : local_rt;
        for (; ab.def->change_num < 0 || rt.picked < ab.def->change_num; rt.picked++) {
            std::vector<Entity> cands;
            for (auto e : battlefield_permanents(orderer->mEntities)) {
                if (permanent_matches_filter(e, ab.def->change_type, ctx)) cands.push_back(e);
            }
            if (cands.empty()) break;
            std::vector<LegalAction> picks;
            for (auto e : cands) {
                // A token among the candidates (e.g. an Orc Army you control when Yorion blinks)
                // has no CardData — name it from its Permanent instead of crashing.
                LegalAction la(CHOICE, e, std::string(verb.imperative) + " " + object_display_name(e));
                la.category = ActionCategory::CHOOSE_CARD;
                la.card_is_public = true;
                picks.push_back(la);
            }
            LegalAction done(CHOICE, std::string("Done (") + verb.bare + " no more)");
            done.category = ActionCategory::CHOOSE_CARD;
            picks.push_back(done);
            int choice = fctx.ask(std::move(picks), owner, ab.source.lki_entity());
            if (choice < 0 && decision_suspended()) return HandlerResult::SUSPENDED;
            if (choice < 0 || choice >= static_cast<int>(cands.size())) break;  // declined / done
            Entity chosen = cands[static_cast<size_t>(choice)];
            std::string cname = object_display_name(chosen);
            change_zone_move(orderer, FrameCtx::blocking(), ab, chosen, ab.def->destination);
            report_object(ab, EffectObjects::MOVED, chosen);
            game_log("%s %s %s\n", player_name(owner).c_str(), verb.third_person, cname.c_str());
        }
        return HandlerResult::DONE_RUN_SUBS;
    }

    // Search-based ChangeZone (e.g. fetch lands, Green Sun's Zenith). The number to move is
    // normally a fixed numeric ChangeNum$. A dynamic count-SVar ChangeNum (Ugin, Eye of the
    // Storms' -11: "Search ... for any number of colorless nonland cards", ChangeNum$ X, X =
    // Count of those cards you own) means "any number up to all": resolve the cap from the
    // count expression and let a fail-to-find stop the search early (CR 701.19, a "search for
    // any number" lets the player choose fewer). dynamic_amount_expr is only set when ChangeNum$
    // itself is a count-SVar, so fixed-count fetches (and Green Sun's Zenith, whose X bounds the
    // filter, not the count) are unaffected.
    bool multi_zone = ab.def->origins.size() > 1;
    bool reveal = search_reveals_card(ab);

    // The resolved pick count and dynamic filter bound persist in the frame rt:
    // earlier picks mutate the state they were counted from (cards moved —
    // Doomsday's ChangeNum$ 5 over a shrinking pool), so
    // a resume must NOT re-evaluate them. The loop index persists likewise so a
    // resume re-enters the suspended pick.
    ChangeZoneSearchRt local_rt;
    ChangeZoneSearchRt &rt = fctx.can_suspend() ? fctx.rt<ChangeZoneSearchRt>() : local_rt;
    if (!rt.init) {
        if (!ab.def->dynamic_amount_expr.empty())
            rt.num_to_move = evaluate_amount(ab.def->dynamic_amount_expr, owner);
        else
            rt.num_to_move = (ab.def->amount > 0) ? ab.def->amount : 1;
        // Dynamic mana-value bound on the search filter (Aether Vial: "Creature.cmcEQX",
        // X = charge counters on this Aether Vial). Resolve against the ability's source so
        // the hand search only offers creatures of the matching mana value (CR 122.1).
        rt.cmc_bound = -1;
        if (!ab.def->change_type_cmc_expr.empty())
            rt.cmc_bound = evaluate_svar(ab.def->change_type_cmc_expr, owner, ab.source.lki_entity());
        rt.prev_priority = cur_game.priority.player_a_has_priority;
        rt.init = true;
    }

    // Seat the search/pick prompt on the player who actually makes the choice. By default that
    // is the searched zone's owner — normally also the ability's controller, but a DefinedPlayer$
    // TargetedController search (White Orchid Phantom / Erode: the destroyed land's controller
    // may search THEIR library) belongs to that player, not the caster whose trigger is resolving
    // (the resolve seat is the controller's, set in stack_manager). The deciding seat follows
    // cur_game.priority.player_a_has_priority, so set it here and restore rt.prev_priority after the loop
    // (the set is idempotent on resume: a suspension persisted priority at this same seat).
    //
    // Chooser$ You overrides: the ability's CONTROLLER makes the selection from `owner`'s zone
    // (Thought-Knot Seer: you pick a nonland card from the targeted opponent's revealed hand to
    // exile). The searched cards are public knowledge there (the hand was revealed by the parent
    // RevealHand), so the picks carry card_is_public — flag reveal so the chosen card's identity
    // is shown even into a hidden destination.
    const Zone::Ownership chooser = ab.def->chooser_is_controller ? ab.controller : owner;
    cur_game.priority.player_a_has_priority = (chooser == Zone::PLAYER_A);
    if (ab.def->chooser_is_controller) reveal = true;

    // The chain's targeted CARD, for a ChangeType `targetedBy` filter alternative (Cloak and
    // Dagger, Entwined: the DBPump-chosen creature). A player-entity target names the searched
    // player above; no card matches it.
    const ResolveCtx resolve = ResolveCtx::of(ab);

    ZoneSearch search;
    search.owner = owner;
    search.zones = multi_zone ? ab.def->origins : std::vector<Zone::ZoneValue>{ab.def->origin};
    search.change_type = ab.def->change_type;
    search.mandatory = ab.def->mandatory;
    search.destination = ab.def->destination;
    search.reveal = reveal;
    search.cmc_bound = rt.cmc_bound;
    search.resolve = &resolve;
    // A multi-zone search picks its cards one at a time from pools the picks don't leave
    // (Doomsday), so a card already chosen is not offered again.
    search.exclude_remembered = multi_zone;
    search.picking = &ab;
    // Optional$ True on a library search is a "may search" (Ghost Quarter: "its controller may search
    // their library ..."): the chooser first chooses whether to search. Declining is no search, so no
    // shuffle (CR 608.2d); a search that finds nothing still shuffles (CR 701.23).
    if (ab.def->optional_choice && ab.def->origin == Zone::LIBRARY && !multi_zone && !rt.searching) {
        int yc = fctx.ask(yesno_menu("Don't search", "Search your library"), chooser, ab.source.lki_entity());
        if (yc < 0 && decision_suspended()) return HandlerResult::SUSPENDED;
        if (yc != 1) {
            game_log("%s doesn't search\n", player_name(chooser).c_str());
            cur_game.priority.player_a_has_priority = rt.prev_priority;
            return HandlerResult::DONE_RUN_SUBS;
        }
        rt.searching = true;
    }
    for (; rt.iter < rt.num_to_move; rt.iter++) {
        bool suspended = false;
        Entity chosen = search_zones(orderer, search, fctx, ab.source.lki_entity(), suspended);
        // Suspended: the seat stays persisted at the chooser (the parked query
        // holds it); rt.prev_priority is restored by the completion epilogue.
        if (suspended) return HandlerResult::SUSPENDED;

        // after we have chosen but before we place it where it goes, if we messed with library shuffle it.
        // ShuffleNonMandatory$ True is a "may search ..., then shuffle". Without Optional$ (the "may" is
        // the trigger's, OptionalDecider$) finding nothing there is taken as declining to search, and
        // with no search there is no shuffle (CR 608.2d); an Optional$ search the chooser chose to make
        // shuffles even when it finds nothing. NoShuffle$ True leaves the shuffle to a later
        // instruction of the same effect (Gamble's DB$ Shuffle).
        if (ab.def->origin == Zone::LIBRARY && !ab.def->no_shuffle &&
            !(chosen == 0 && ab.def->shuffle_non_mandatory && !rt.searching)) {
            // The found card is still in the library as it is shuffled; it is about to leave it.
            std::vector<Entity> leaving;
            if (chosen != 0) leaving.push_back(chosen);
            orderer->shuffle_library(owner, leaving);
            game_log("%s shuffles their library\n", player_name(owner).c_str());
        }

        if (chosen != 0) {
            // The found card stays known to the chooser up to its move, although the shuffle above
            // ended the search's look at it; a card the search reveals is shown to all players
            // before it goes to a hidden zone (CR 701.20a, 701.23e).
            look_at_found_card(chosen, chooser);
            if (reveal && !is_public_zone(ab.def->destination)) reveal_card(chosen);
            // Named before the move, through entity_name: a battlefield pick may be a token,
            // which has no CardData.
            std::string chosen_name = entity_name(chosen);
            auto &chosen_zone = global_coordinator.GetComponent<Zone>(chosen);
            // Pre-move origin, for a Duration$ UntilHostLeavesPlay exile's linked return.
            Zone::ZoneValue chosen_origin = chosen_zone.location;
            Zone::ZoneValue landed = change_zone_move(orderer, FrameCtx::blocking(), ab, chosen,
                                                      ab.def->destination, ab.def->enters_transformed);
            if (landed == Zone::BATTLEFIELD) {
                chosen_zone.controller = owner;
                if (ab.def->enters_tapped) entry_info(chosen).enters_tapped = true;
            }
            // Duration$ UntilHostLeavesPlay on a search-based exile (Cloak and Dagger,
            // Entwined): register the linked return (which also records exiled_with), like the
            // targeted branch above. Otherwise record the exiled card against the source's
            // Permanent (the "cards exiled with this" association a Saga reads for its later
            // chapters — The Creation of Avacyn's Defined$ ExiledWith).
            const Entity host = ab.source.get();
            if (ab.def->duration_until_host_leaves && landed == Zone::EXILE)
                register_exile_until_host_leaves(host, chosen, chosen_origin);
            else if (landed == Zone::EXILE && host != 0 &&
                     global_coordinator.entity_has_component<Permanent>(host))
                global_coordinator.GetComponent<Permanent>(host).exiled_with.push_back(ObjectRef::of(chosen));
            // The move above (via change_zone_move → add_to_zone's exile_face_down param) already
            // stamped Zone::is_face_down for a face-down exile; this just mirrors the condition for
            // the private-vs-public logging below.
            bool face_down = (ab.def->exile_face_down && landed == Zone::EXILE);
            report_object(ab, EffectObjects::MOVED, chosen);
            bool dest_public =
                (ab.def->destination == Zone::BATTLEFIELD || ab.def->destination == Zone::GRAVEYARD || ab.def->destination == Zone::EXILE);
            if (landed != ab.def->destination) {
                // A replacement effect diverted the move (Containment Priest → exile,
                // Grafdigger's Cage → prevented) and already logged its reason; emit nothing.
            } else if (face_down) {
                // A face-down exile (CR 708.4): the chooser knows the card; the opponent sees only
                // that a card was exiled face down. Report it privately, not as public knowledge.
                game_log_private(chooser, "%s exiles %s face down\n", player_name(chooser).c_str(),
                                 chosen_name.c_str());
                game_log_redacted(chooser, "%s exiles a card face down\n", player_name(chooser).c_str());
            } else if (dest_public) {
                game_log("%s puts %s to %s\n", player_name(chooser).c_str(), chosen_name.c_str(), dest_str);
            } else if (reveal) {
                // Hidden destination, but the card was revealed — it's public knowledge.
                game_log("%s reveals %s and puts it to %s\n", player_name(chooser).c_str(), chosen_name.c_str(),
                    dest_str);
            } else {
                game_log_private(
                    chooser, "%s puts %s to %s\n", player_name(chooser).c_str(), chosen_name.c_str(), dest_str);
                game_log_redacted(chooser, "%s puts a card to %s\n", player_name(chooser).c_str(), dest_str);
            }
        } else {
            game_log("%s fails to find\n", player_name(chooser).c_str());
            break;
        }
    }
    // A search with no card left to find (The Stone Brain's four found already, Ugin's ChangeNum$ X
    // of nothing) is still a search, and its library is still shuffled (CR 701.23).
    if (rt.num_to_move == 0 && ab.def->origin == Zone::LIBRARY && !ab.def->no_shuffle &&
        (!ab.def->shuffle_non_mandatory || rt.searching)) {
        orderer->shuffle_library(owner);
        game_log("%s shuffles their library\n", player_name(owner).c_str());
    }
    cur_game.priority.player_a_has_priority = rt.prev_priority;
    return HandlerResult::DONE_RUN_SUBS;
}

// Owns the zone-movement param keys shared by the ChangeZone family (ChangeZone
// and ChangeZoneAll both consume origin/destination/etc. at resolve).
bool parse_change_zone(AbilityDef &ab, const std::string &key, const std::string &value) {
    if (key == "ChangeType") {
        ab.change_type = value;
        return true;
    } else if (key == "Origin") {
        // Comma-separated origins (e.g. "Graveyard,Library"). "All"/"Any" means the mover acts
        // on its object wherever it is (Mox Diamond's Defined$ ReplacedCard move): no origin
        // zone restriction, recorded as origin_any with an empty origin list.
        ab.origins.clear();
        ab.origin_any = false;
        size_t zp = 0;
        while (zp <= value.size()) {
            size_t comma = value.find(',', zp);
            std::string name = value.substr(zp, comma == std::string::npos ? std::string::npos : comma - zp);
            Zone::ZoneValue z;
            if (name == "All" || name == "Any") ab.origin_any = true;
            else if (Zone::from_script_name(name, z)) ab.origins.push_back(z);
            else warning("parse_change_zone: unknown Origin$ zone '" + name + "'");
            if (comma == std::string::npos) break;
            zp = comma + 1;
        }
        if (ab.origin_any) ab.origins.clear();
        if (!ab.origins.empty()) ab.origin = ab.origins[0];
        return true;
    } else if (key == "Destination") {
        Zone::ZoneValue z;
        if (Zone::from_script_name(value, z)) ab.destination = z;
        else warning("parse_change_zone: unknown Destination$ zone '" + value + "'");
        return true;
    } else if (key == "MayShuffle") {
        ab.may_shuffle = (value == "True");
        return true;
    } else if (key == "ShuffleNonMandatory") {
        ab.shuffle_non_mandatory = (value == "True");
        return true;
    } else if (key == "NoShuffle") {
        ab.no_shuffle = (value == "True");
        return true;
    } else if (key == "Tapped") {
        ab.enters_tapped = (value == "True");
        return true;
    } else if (key == "WithCountersType" && ab.category == "ChangeZoneAll") {
        ab.with_counter_type = value;
        return true;
    } else if (key == "Transformed") {
        ab.enters_transformed = (value == "True");
        return true;
    } else if (key == "ExileFaceDown") {
        // ExileFaceDown$ True — the card moved to exile is exiled face down (CR 708). The
        // face-down flag is stamped on its Zone after the move (The Creation of Avacyn I).
        ab.exile_face_down = (value == "True");
        return true;
    }
    return false;
}

// Shared handler for ChangeType$ Remembered.sameName / Targeted.sameName (Surgical
// Extraction, Extirpate, Infernal Tutor, Secret Salvage, Pack Hunt, ...). Builds the set
// of cards sharing a name with the referenced card across the ability's Origin zone(s),
// belonging to the caster (default) or the targeted card's owner (DefinedPlayer$ /
// Defined$ TargetedController), and moves up to the allowed number to the Destination.
//
// Quantity follows the agreed simplification: an "up to N" / count-SVar / ChangeZoneAll
// quantity moves the maximum available (force_all; a numeric cap or a counted one, Surgical
// Extraction's cards in that zone, moves min(cap, found)). Searching an opponent's hand/library
// reveals those zones to the searcher (CR 701.23a).
bool change_zone_same_name(Ability &ab, std::shared_ptr<Orderer> orderer, bool force_all) {
    // The reference card whose name we match: the target (Targeted.sameName) or the
    // remembered object (Remembered.sameName, set by RememberTargets/RememberObjects).
    Entity ref = 0;
    if (ab.def->change_type.text().find("Targeted") != std::string::npos)
        ref = !ab.targets.empty() ? ab.targets[0].get() : ab.target.get();
    else
        ref = !cur_game.resolution.memory.remembered.empty() ? cur_game.resolution.memory.remembered[0].lki_entity()
              : (!ab.targets.empty() ? ab.targets[0].get() : ab.target.get());
    if (ref == 0 || !global_coordinator.entity_has_component<CardData>(ref)) return true;
    std::string name = global_coordinator.GetComponent<CardData>(ref).name;

    // Whose zones to search: the caster by default, or the owner of the referenced card
    // (DefinedPlayer$/Defined$ TargetedController). Derive from `ref` (the remembered/
    // targeted card) rather than ab.target, which a Pump vehicle may have overwritten.
    Zone::Ownership caster = ab.controller;
    Zone::Ownership searched = caster;
    if (ab.def->defined.is(ObjectSpec::TARGETED_CONTROLLER) && global_coordinator.entity_has_component<Zone>(ref))
        searched = global_coordinator.GetComponent<Zone>(ref).owner;

    std::vector<Zone::ZoneValue> zones =
        ab.def->origins.size() > 1 ? ab.def->origins : std::vector<Zone::ZoneValue>{ ab.def->origin };

    bool searched_library = false;
    std::vector<Entity> matches;
    auto collect = [&](const std::vector<Entity> &cards) {
        for (auto e : cards) {
            if (!global_coordinator.entity_has_component<CardData>(e)) continue;
            if (global_coordinator.GetComponent<CardData>(e).name == name) matches.push_back(e);
        }
    };
    // CR 701.23a: the searcher looks at every card in the searched hidden zones.
    for (auto z : zones) {
        if (z == Zone::LIBRARY) look_at_cards(orderer->get_library_contents(searched), caster);
        if (z == Zone::HAND) look_at_cards(orderer->get_hand(searched), caster);
    }
    for (auto z : zones) {
        if (z == Zone::LIBRARY)        { searched_library = true; collect(orderer->get_library_contents(searched)); }
        else if (z == Zone::HAND)      collect(orderer->get_hand(searched));
        else if (z == Zone::GRAVEYARD) collect(orderer->get_graveyard(searched));
    }

    // Cap: ChangeZoneAll / unset → all matches; a numeric or counted ChangeNum → min(N, found).
    size_t cap = matches.size();
    if (!force_all && !ab.def->dynamic_amount_expr.empty())
        cap = std::min(evaluate_amount(ab.def->dynamic_amount_expr, ResolveCtx::of(ab)), matches.size());
    else if (!force_all && ab.def->amount_svar.empty() && ab.def->amount > 0)
        cap = std::min(static_cast<size_t>(ab.def->amount), matches.size());
    for (auto z : zones) {
        if (z != Zone::LIBRARY && z != Zone::HAND) continue;
        if (z == Zone::HAND && searched == caster) continue;
        size_t found_here = 0;
        for (size_t i = 0; i < cap; i++)
            if (global_coordinator.GetComponent<Zone>(matches[i]).location == z) ++found_here;
        obs_search(caster, z, searched, static_cast<int>(found_here));
    }

    const char *dest_str = ab.def->destination == Zone::EXILE       ? "exile"
                           : ab.def->destination == Zone::GRAVEYARD ? "graveyard"
                           : ab.def->destination == Zone::HAND      ? "hand"
                           : ab.def->destination == Zone::BATTLEFIELD ? "the battlefield"
                                                                 : "library";
    for (size_t i = 0; i < cap; i++) {
        Zone::ZoneValue landed = change_zone_move(orderer, FrameCtx::blocking(), ab, matches[i], ab.def->destination);
        if (landed == Zone::BATTLEFIELD)
            global_coordinator.GetComponent<Zone>(matches[i]).controller = caster;
    }
    game_log("%s moves %zu card(s) named %s from %s's %s to %s\n", player_name(caster).c_str(),
        cap, name.c_str(), player_name(searched).c_str(),
        zones.size() > 1 ? "zones" : "zone", dest_str);

    if (searched_library) {
        orderer->shuffle_library(searched);
        game_log("%s shuffles their library\n", player_name(searched).c_str());
    }
    return true;
}

}  // namespace effects
