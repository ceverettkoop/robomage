#ifndef STATIC_ABILITY_H
#define STATIC_ABILITY_H
#include <cstdint>
#include <string>
#include "filter_spec.h"
#include "object_spec.h"
#include "zone.h"

struct StaticAbility {
    std::string category  = "";  // "Continuous", "MustAttack"
    uint32_t script_line = 0;     // its S: line in the script-line store (script_line_text); 0 = none
    // Its place among the modes of its S: line: a line naming several (Light of Day's "Mode$
    // CantAttack,CantBlock") is one static per mode, each read with the line's params; 0 for the
    // first, the one the state format writes as the line's ability.
    uint8_t line_mode_index = 0;
    std::string condition = "";  // "Delirium", etc.; empty = always active
    // Continuous mode fields:
    int add_power     = 0;
    int add_toughness = 0;
    std::string add_power_svar = "";      // e.g. "Count$TypeInYourYard.Land" — evaluated at SBE time
    std::string add_toughness_svar = "";
    std::string add_keyword = "";
    // AddAbility$ <SVar> (Petrified Hamlet): a continuous static that GRANTS a full
    // activated ability (the SVar's resolved AB$ body) to every permanent the Affected$
    // filter designates — layer 6 (CR 613.1f). add_ability holds the resolved ability
    // line (e.g. "AB$ Mana | Cost$ T | Produced$ C"); the layer-6 grant pass parses it to
    // an Ability and attaches it to each affected permanent's ability list, de-duped per
    // source static so SBA repeats don't stack copies. Empty = no granted ability.
    std::string add_ability = "";
    // AddTrigger$ <SVar> + AddSVar$ <SVar> (The Tabernacle at Pendrell Vale): a continuous static
    // that GRANTS a whole TRIGGERED ability to every permanent the Affected$ filter designates —
    // layer 6 (CR 613.1f / 603). add_trigger holds the resolved trigger line (e.g. "Mode$ Phase |
    // Phase$ Upkeep | ValidPlayer$ You | Execute$ TabernacleDestroy"); add_trigger_svar_name /
    // add_trigger_svar hold the Execute$ SVar it references (its name and resolved body, e.g.
    // "DB$ Destroy | Defined$ Self | UnlessPayer$ You | UnlessCost$ 1"), needed to reparse the
    // trigger's Execute at grant time. The layer-6 grant pass parses these to a TRIGGERED Ability
    // (parse_granted_trigger) and attaches a copy to each affected permanent's ability list,
    // deduped per source static. Empty = no granted trigger.
    std::string add_trigger = "";
    std::string add_trigger_svar_name = "";
    std::string add_trigger_svar = "";
    // GainsAbilitiesOf$ <filter> (Agatha's Soul Cauldron): every permanent Affected$ designates has
    // the activated abilities of the cards matching it in the GainsAbilitiesOfZones$ zones, layer 6
    // (CR 613.1f). Each ability is the definition the card's script gave it, with that script's SVars.
    FilterSpec gains_abilities_of;
    Zone::ZoneValue gains_abilities_zone = Zone::BATTLEFIELD;
    FilterSpec affected;        // Affected$: the filter over what this static affects
    // AffectedDefined$: the one object this static affects (Self, or what its source is attached
    // to), which `affected` restricts further ("Card" when the script gives no Affected$).
    // ObjectSpec::DEFAULT when the static names none: `affected` alone decides.
    ObjectSpec affected_defined;
    // ETB counter fields (category = "EtbCounter"):
    std::string counter_type = "";    // "P1P1" for +1/+1 counters, "CHARGE" for charge counters
    int counter_count = 0;            // literal count (etbCounter:M1M1:6 → 6); 0 when dynamic
    bool counter_count_from_delve = false;  // counter count = delve exiles matching the filter below
    // Count$ValidExile printed-characteristics filter for the delve counter count (Murktide
    // Regent: "Instant,Sorcery" — the ExiledWithSource qualifier is stripped at parse time,
    // it being implied by the card's cost having exiled it). Empty = count every exile.
    FilterSpec counter_count_delve_filter;
    bool counter_count_from_sunburst = false;  // counter count = colors of mana spent to cast it (CR 702.44a)
    bool counter_count_from_xpaid = false;  // counter count = X paid at cast (Chalice of the Void: Count$xPaid)
    // RaiseCost fields (category = "RaiseCost"):
    int raise_cost = 0;               // generic mana added to cost of matching spells
    std::string raise_cost_filter = ""; // "nonCreature" = apply to non-creature spells
    // Damping Sphere: "Each spell a player casts costs {1} more for each other spell that player
    // has cast this turn." A RELATIVE surcharge (Amount$ X | Relative$ True, X =
    // Count$ThisTurnCast_Card.YouCtrl) — the added generic is the spell's caster's count of
    // spells already cast this turn (the "other" spells), so it is computed per-cast against the
    // caster rather than as a fixed raise_cost.
    bool raise_cost_per_spell_cast = false;
    // ReduceCost fields (category = "ReduceCost"): the mirror of RaiseCost — a continuous
    // static that reduces the generic portion of matching spells' cost by reduce_cost
    // (CR 118.7 / 601.2f). reduce_cost_filter is the ValidCard$ spec (e.g. "Eldrazi.Colorless").
    // cost_activator (below) gates it to some casters.
    int reduce_cost = 0;
    FilterSpec reduce_cost_filter;
    // Activator$ on a RaiseCost or ReduceCost: whose spells the static applies to.
    enum class CostActivator : uint8_t {
        ANYONE,      // Player
        CONTROLLER,  // You (Eye of Ugin)
        NOT_ACTIVE,  // Player.!Active (Defense Grid: "except during its controller's turn")
    };
    CostActivator cost_activator = CostActivator::ANYONE;
    // ValidCard$ Card.Self (Mystical Dispute: "This spell costs {2} less to cast if ..."): the
    // static reduces only its own card's cost, as that card is cast. It functions on the stack
    // (CR 113.6d) — read off the card's CardData by the cost computation, never gathered from
    // the battlefield.
    bool reduce_cost_self = false;
    // ValidTarget$ <filter> (Mystical Dispute: Spell.Blue): the reduction applies only to a spell
    // that targets an object matching the filter, so it is known once the targets are chosen
    // (CR 601.2c before 601.2f). Empty = no target condition.
    FilterSpec reduce_cost_valid_target;
    // EffectZone$ (the zones the static functions from, CR 113.6b): "All" or a zone list; empty =
    // the battlefield (Forge's default).
    std::string effect_zone = "";
    // Does this Card.Self ReduceCost static function as its card is cast? It functions on the
    // stack (CR 113.6d), so from an EffectZone$ of All or one naming the stack, and when it names
    // none.
    bool self_reduction_functions() const {
        return category == "ReduceCost" && reduce_cost_self &&
               (effect_zone.empty() || effect_zone == "All" || effect_zone.find("Stack") != std::string::npos);
    }
    // SetCost / cost-floor fields (category = "SetCost"; Trinisphere): a continuous static that
    // sets a MINIMUM total mana value on matching spells (RaiseTo$ True). When a spell's
    // effective total mana value — after every other increase/reduction is applied (CR 601.2f) —
    // is below set_cost_min, generic pips are added to bring the total up to set_cost_min.
    // set_cost_filter is the ValidCard$ spec the floor applies to ("Card"/empty = every spell).
    // Gated like any static through the IsPresent$ present-count condition (Trinisphere is active
    // only while its source is untapped). set_cost_raise_to distinguishes the floor form (the only
    // one implemented) from a hypothetical "set the cost to exactly N" form.
    int set_cost_min = 0;
    bool set_cost_raise_to = false;
    FilterSpec set_cost_filter;
    // CantAttack fields (category = "CantAttack"; Ensnaring Bridge): a continuous combat
    // restriction — creatures matching cant_attack_filter can't be declared as attackers
    // (CR 509.1a). cant_attack_filter is the ValidCard$ spec (e.g. "Creature.powerGTX"); it is
    // populated only for the blanket "can't attack" form (no Target$ player restriction), so a
    // Target$-scoped "can't attack you" variant leaves it empty and is skipped. cant_attack_x_svar
    // holds the resolved SVar expression for a dynamic X referenced by a powerGTX/-style qualifier
    // (Ensnaring Bridge: "Count$ValidHand Card.YouOwn"), evaluated against the static SOURCE's
    // controller at declare-attackers time ("your hand" = the source controller's hand, applied to
    // every creature). Empty x_svar = the filter has no dynamic X.
    FilterSpec cant_attack_filter;
    std::string cant_attack_x_svar = "";
    // AddHiddenKeyword$ CARDNAME can't block.: what it reaches can't be declared as a blocker.
    bool cant_block = false;
    // CantBlock (Light of Day, CR 509.1b): a creature matching cant_block_filter (ValidCard$) can't
    // be declared as a blocker.
    FilterSpec cant_block_filter;
    // CantBlockBy fields (category = "CantBlockBy"; Brazen Borrower): a combat restriction, CR
    // 509.1b: a creature matching cant_block_blocker (ValidBlocker$; empty: any creature) can't be
    // declared as a blocker of an attacker matching cant_block_attacker (ValidAttacker$).
    FilterSpec cant_block_attacker;
    FilterSpec cant_block_blocker;
    // CantPreventDamage (Frenzied Baloth, CR 615.12): IsCombat$ True says only combat damage can't be
    // prevented; with none, no damage can.
    bool cant_prevent_combat_only = false;
    // CantPreventDamage ValidSource$ (Questing Beast: "Creature.YouCtrl"): only damage from a source
    // matching it, read with the static's controller as "you"; empty: damage from any source.
    FilterSpec cant_prevent_source;
    // CantBeActivated fields (category = "CantBeActivated"):
    FilterSpec cant_activate_card_filter;  // "Artifact" — card type whose activated abilities are suppressed
    // NamedCard fields (RaiseCost / CantBeActivated with ValidCard$ Card.NamedCard, e.g. Disruptor Flute):
    // when true the static applies only to cards whose name equals the source permanent's chosen_name.
    bool match_named_card = false;
    // Icetill Explorer statics (category = "Continuous"):
    int adjust_land_plays = 0;            // AdjustLandPlays$ N — additional land plays per turn
    // MayPlay$ True over Land cards with AffectedZone$ Graveyard ("you may play lands from your
    // graveyard": Icetill Explorer, Mole Man, Crucible of Worlds).
    bool may_play_from_graveyard = false;
    // MayPlay$ True over every card of yours with AffectedZone$ Graveyard (Gaea's Will): spells too.
    bool may_cast_from_graveyard = false;
    // MayPlay$ True over Card.Self with AffectedZone$ and EffectZone$ Graveyard (Hogaak: "You may cast
    // CARDNAME from your graveyard"): read off the card itself as a Permission.
    bool may_cast_self_from_graveyard = false;
    // MayPlay$ True over the top card of a library (Mystic Forge: "You may cast artifact spells and
    // colorless spells from the top of your library"): the cards Affected$ designates, read as the
    // spell each would be, may be cast from there by the static's controller, their owner.
    bool may_play_from_library = false;
    // MayLookAt$ You over the top card of a library (Mystic Forge: "You may look at the top card of
    // your library any time"): the static's controller sees what Affected$ designates for as long
    // as the static applies (visibility.h: sync_standing_looks). A card in a library has no
    // controller, so `affected` says "you own".
    bool may_look_at = false;
    // S:Mode$ ManaRestriction (Hogaak: "You can't spend mana to cast this spell"): the objects whose
    // mana may be spent to cast the spell that has it, ValidSource$; with InvertValidSource$, those
    // whose mana may not. EffectZone$ All: it functions as the spell is cast (CR 113.6d).
    FilterSpec mana_valid_source;
    bool mana_invert_valid_source = false;
    // MayPlay$ True with MayPlayWithoutManaCost$ True (Omniscience: "You may cast spells from your
    // hand without paying their mana costs"; Aluren): the cards Affected$ designates in its
    // AffectedZone$ zones may be cast for the alternative cost "without paying its mana cost"
    // (CR 118.9) by the players may_play_player names; with MayPlayWithFlash$ True that cast may
    // be made as though the spell had flash (CR 601.3c). The static grants no permission to cast
    // from a zone other than the hand, so it applies only to a card in one of those zones some
    // other rule or effect lets the player cast (MayPlayDontGrantZonePermissions$ True says so;
    // parse_one_static_ability reports a free-cast static over another zone without it).
    // Read by rules_mod::free_cast_grant.
    enum class MayPlayPlayer : uint8_t {
        YOU,
        OPPONENT,
        ANY
    };
    bool may_play_without_mana_cost = false;
    bool may_play_with_flash = false;
    MayPlayPlayer may_play_player = MayPlayPlayer::YOU;  // MayPlayPlayer$ (default the controller)
    // SVar-based condition (Keen-Eyed Curator)
    std::string check_svar_expr = "";   // resolved CheckSVar$ expression (e.g. "Count$ValidExile Card.ExiledWithSource$CardTypes")
    std::string svar_compare = "";      // SVarCompare$ value (e.g. "GE4")

    // Present-count condition (CR 604.3 / 611 continuous static gated on a zone count) —
    // the general IsPresent$/PresentZone$/PresentCompare$ gate (Elvish Reclaimer's +2/+2 when
    // there are 3+ land cards in your graveyard). When present_filter is non-empty the static is
    // active only while the count of cards/permanents matching present_filter in present_zone
    // satisfies present_compare. Re-evaluated every SBA pass so the static turns on/off as the
    // zone count changes. present_zone defaults to "Battlefield" (Forge convention) when the
    // script omits PresentZone$. present_compare defaults to "GE1" when omitted.
    FilterSpec present_filter;   // IsPresent$ filter (e.g. "Land.YouOwn")
    std::string present_zone    = "";   // PresentZone$ (Battlefield/Graveyard/Hand/Exile/Library)
    std::string present_compare = "";   // PresentCompare$ (e.g. "GE3", "EQ0", "LT2")

    // CantBeCast fields (category = "CantBeCast"):
    FilterSpec cant_cast_filter;      // "Card.nonCreature" — card type filter
    int cant_cast_limit_per_turn = 0;       // NumLimitEachTurn$ N — limit per player per turn
    bool cant_cast_by_opponent = false;     // Caster$ Opponent — restricts the controller's opponents
                                            // (Voice of Victory: "your opponents can't cast spells
                                            // during your turn", gated by Condition$ PlayerTurn).
    // OnlySorcerySpeed$ True (Teferi, Time Raveler: "Each opponent can cast spells only any time
    // they could cast a sorcery"). NOT a blanket prohibition — a TIMING restriction. When set on
    // a Caster$ Opponent CantBeCast static it forces the source controller's opponents to cast
    // spells only at sorcery speed (their turn, a main phase, empty stack), regardless of the
    // spell's own instant/flash type (CR 601.3a). cast_prohibited ignores this static (it is not
    // a "can't cast at all"); the cast-speed gate enforces it via
    // rules_mod::opponent_sorcery_speed_locked. Reusable by any future opponent sorcery-speed lock
    // (e.g. Lavinia) alongside the same Caster$ Opponent CantBeCast path.
    bool only_sorcery_speed = false;
    // Origin$ Graveyard,Library (Grafdigger's Cage): the restriction applies only to spells cast
    // from these zones (e.g. flashback). Both false = the restriction is zone-agnostic.
    bool cant_cast_from_graveyard = false;
    bool cant_cast_from_library = false;
    // cmcGT$ Land (Lavinia, Azorius Renegade: "can't cast noncreature spells with mana value
    // greater than the number of lands that player controls"). A DYNAMIC mana-value bound: the
    // spell is prohibited when its mana value exceeds the number of lands the CASTER controls,
    // computed at cast-legality time (not a static numeric bound). Combined with the ValidCard$
    // filter (Card.nonCreature+nonLand) and Caster$ Opponent on the same static.
    bool cant_cast_cmc_gt_land = false;

    // Type-changing fields (category = "Continuous", layer 4):
    std::string add_type = "";              // AddType$ Mountain — land subtype to set
    bool remove_land_types = false;         // RemoveLandTypes$ True — strip existing land subtypes first

    // Color-changing fields (category = "Continuous", layer 5; CR 613.1e / 612). SetColor$ names
    // the color(s) the affected objects become — "Colorless" (CR 105.2c) or a White/Blue/Black/
    // Red/Green list. affected_zone is AffectedZone$ ("All" = every zone; otherwise a specific
    // zone). General: Mycosynth Lattice ("All cards ... are colorless", Affected$ Card |
    // SetColor$ Colorless | AffectedZone$ All) is the global-colorless case; an explicit color
    // list reuses the same field. AddColor$ adds to what the object has instead: a color list, or
    // ChosenColor, the color the source chose (Painter's Servant). Consumed by apply_color_statics
    // (state_manager_statics.cpp).
    std::string set_color = "";             // SetColor$ Colorless | White | "White Blue" | ...
    std::string add_color = "";             // AddColor$ ChosenColor | White | ...
    std::string affected_zone = "";         // AffectedZone$ All | Battlefield | Graveyard | ...
    std::string exclude_zone = "";          // ExcludeZone$: zones taken out of what the static reaches

    // Mana-spending conversion (category = "ManaConvert"; CR 609.4 / 106.6). ManaConversion$
    // AnyType->AnyColor (Mycosynth Lattice's "Players may spend mana as though it were mana of
    // any color.") lets any mana pay any colored pip. Consumed by any_mana_as_any_color_active.
    std::string mana_conversion = "";       // ManaConversion$ AnyType->AnyColor
    // Who and what a conversion reaches (Agatha's Soul Cauldron: "to activate abilities of creatures
    // you control"): ValidPlayer$ You, the payer is the static's controller; ValidCard$, the object
    // paid for; ValidSA$ Activated, what is paid for is an activation. With none, every payment.
    bool mana_convert_you = false;
    FilterSpec mana_convert_card;
    bool mana_convert_activated = false;

    // Self card-type animate static (Kaito, Bane of Nightmares' "During your turn ... he's a 3/4
    // Ninja creature with hexproof that's still a planeswalker"). When Affected$ references the
    // source itself (Permanent.Self) and add_type holds CARD types (e.g. "Creature & Ninja"), this
    // is a conditionally-active layer-4 effect that ADDS those types to the source while the
    // static's condition holds (CR 613 layer 4). If "Creature" is among them the source becomes a
    // creature: a Creature/Damage component is bootstrapped, its base P/T set by the 7b SetPower/
    // SetToughness setter, and any AddKeyword$ granted in layer 6 — all gated on condition_met.
    // remove_card_types mirrors RemoveCardTypes$ True: the original printed CARD types are dropped
    // EXCEPT Planeswalker (the Oracle's "that's still a planeswalker" — a planeswalker becoming a
    // creature keeps being a planeswalker, CR 306). self_counter_compare/self_counter_type carry the
    // per-source counter gate parsed off the Affected$ filter (counters_GE1_LOYALTY → "GE1"/"LOYALTY")
    // and AND into condition_met so the static is active only while the source has that many counters.
    bool remove_card_types = false;         // RemoveCardTypes$ True
    std::string self_counter_compare = "";  // e.g. "GE1" from Affected$ ...+counters_GE1_LOYALTY
    std::string self_counter_type    = "";  // e.g. "LOYALTY"

    // Ability-removal field (category = "Continuous", layer 6; Humility):
    bool remove_all_abilities = false;      // RemoveAllAbilities$ True — affected objects lose all abilities

    // Maximum-hand-size field (category = "Continuous"; CR 402.2 / 614 hand-size modifier). The
    // Tamiyo, Seasoned Scholar ultimate emblem grants "You have no maximum hand size."
    // (SetMaxHandSize$ Unlimited). 0 = the static does not touch max hand size; -1 = no maximum
    // (Unlimited); a positive N sets the maximum to N. Affected$ You scopes it to the static's
    // controller; read by the cleanup-step discard check (state_manager.cpp).
    int set_max_hand_size = 0;

    // DisableTriggers fields (category = "DisableTriggers"):
    std::string disable_triggers_cause = "";  // ValidCause$ Creature,Artifact

    // Characteristic-defining ability (Barrowgoyf): sets base P/T rather than additive
    bool characteristic_defining = false;
    std::string set_power_svar = "";      // SetPower$ X — SVar expression for base power
    std::string set_toughness_svar = "";  // SetToughness$ Y — SVar expression for base toughness

    // State tracking — lives in the Permanent's copy, not in CardData template:
    bool applied = false;             // true when the condition was met on the last SBE pass
    uint32_t last_applied_entity = 0; // for EquippedBy: entity that last received the buff
};

#endif /* STATIC_ABILITY_H */
