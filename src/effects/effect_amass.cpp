#include "effects.h"

#include <algorithm>
#include <cctype>

#include "../classes/game.h"
#include "../cli_output.h"
#include "../components/creature.h"
#include "../components/permanent.h"
#include "../components/token.h"
#include "../components/types.h"
#include "../components/zone.h"
#include "../ecs/coordinator.h"
#include "../parse.h"
#include "../queries/battlefield.h"
#include "../queries/counters.h"
#include "../queries/types.h"
#include "../systems/orderer.h"

extern Coordinator global_coordinator;
extern Game cur_game;

namespace effects {

// "Amass <subtype> N" (rule 701.46): if you control an Army, put N +1/+1 counters
// on it and it becomes the amassed creature type in addition to its other types.
// If you control no Army, first create a 0/0 black Army creature token of the
// amassed type, then put the counters on it.
HandlerResult amass(Ability &ab, std::shared_ptr<Orderer> orderer, FrameCtx &ctx) {
    int n = static_cast<int>(ab.def->amount);
    std::string subtype = amass_subtype(*ab.def);

    Zone::Ownership ctrl = ab.controller;  // "you amass" = the ability's controller (CR 109.5)

    // Find an Army the controller already controls.
    Entity army = 0;
    for (auto e : orderer->mEntities) {
        if (!is_battlefield_permanent(e, ctrl)) continue;
        auto &perm = global_coordinator.GetComponent<Permanent>(e);
        if (permanent_has_type(perm, "Army")) { army = e; break; }
    }

    if (army == 0) {
        // No Army: create a 0/0 black <subtype> Army token (token script named
        // "b_0_0_<subtype>_army", matching the existing orc/zombie/sliver scripts).
        Token tok = parse_token_script(amass_army_token_script(subtype));
        if (tok.name.empty()) {
            game_log("Amass: no token script for '%s' army.\n", subtype.c_str());
            return HandlerResult::DONE_RUN_SUBS;
        }
        army = global_coordinator.CreateEntity();
        global_coordinator.AddComponent(army, Zone(Zone::HAND, ctrl, ctrl));
        global_coordinator.AddComponent(army, tok);
        orderer->add_to_zone(false, army, Zone::BATTLEFIELD);
        bootstrap_token_components(army, tok, ctrl, cur_game.timestamp);
    } else {
        // Existing Army becomes the amassed creature type in addition to its other types
        // (CR 701.47a) for the rest of the game — recorded like a rest-of-game Animate so the
        // layer-4 rebuild re-adds it each pass (CR 613.1d, timestamp 613.7b).
        auto &perm = global_coordinator.GetComponent<Permanent>(army);
        if (!permanent_has_type(perm, subtype)) {
            Type t{SUBTYPE, subtype};
            perm.types.insert(t);
            perm.animate_added_types.push_back(t);
            perm.animate_timestamp = cur_game.timestamp++;
        }
    }

    if (n > 0 && global_coordinator.entity_has_component<Creature>(army)) {
        add_counters(army, "P1P1", n);
        auto &cr = global_coordinator.GetComponent<Creature>(army);
        game_log("Amass %s %d: %s Army is now %u/%u.\n", subtype.c_str(), n,
                 player_name(ctrl).c_str(), cr.power, cr.toughness);
    }
    return HandlerResult::DONE_RUN_SUBS;
}

bool parse_amass(AbilityDef &ab, const std::string &key, const std::string &value) {
    if (ab.category != "Amass") return false;
    if (key == "Type") { effect_params<AmassParams>(ab).subtype = value; return true; }
    if (key == "Num") {
        int n = 0;
        if (script_int(value, n, key)) ab.amount = static_cast<size_t>(n);
        return true;
    }
    return false;
}

std::string amass_army_token_script(const std::string &subtype) {
    std::string lc = subtype;
    std::transform(lc.begin(), lc.end(), lc.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return "b_0_0_" + lc + "_army";
}

std::string amass_subtype(const AbilityDef &def) {
    const AmassParams *ap = std::get_if<AmassParams>(&def.params);
    return (ap && !ap->subtype.empty()) ? ap->subtype : "Orc";
}

}  // namespace effects
