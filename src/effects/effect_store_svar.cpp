#include "effects.h"

#include <string>

#include "../components/permanent.h"
#include "../ecs/coordinator.h"
#include "../parse.h"

extern Coordinator global_coordinator;

namespace effects {

// DB$ StoreSVar | SVar$ <name> | Type$ Number | Expression$ <int>
//
// Latch a named integer onto the SOURCE permanent's per-permanent scratch store
// (Permanent::stored_svars), where a CheckSVar$ <name> | SVarCompare$ ... trigger gate reads it
// back (see Ability::stored_svar_gate_name and stored_svar_gate_passes) — e.g. a once-per-turn
// latch: the gated (EQ0) trigger's effect stores 1, and a Static$ True reset stores 0 to re-arm it.
//
// No-op when the source is not a battlefield permanent — e.g. a ChangesZone Battlefield→Any
// reset, whose Permanent has already been destroyed by the time it would resolve (the store
// resets naturally because a fresh Permanent on re-entry starts with an empty stored_svars map).
HandlerResult store_svar(Ability &ab, std::shared_ptr<Orderer> /*orderer*/, FrameCtx &ctx) {
    if (ab.def->stored_svar_set_name.empty()) return HandlerResult::DONE_RUN_SUBS;
    const Entity self = ab.source.get();
    if (self != 0 && global_coordinator.entity_has_component<Permanent>(self)) {
        auto &perm = global_coordinator.GetComponent<Permanent>(self);
        perm.stored_svars[ab.def->stored_svar_set_name] = ab.def->stored_svar_set_value;
    }
    return HandlerResult::DONE_RUN_SUBS;
}

bool parse_store_svar(AbilityDef &ab, const std::string &key, const std::string &value) {
    if (ab.category != "StoreSVar") return false;
    if (key == "SVar") {
        ab.stored_svar_set_name = value;
        return true;
    }
    if (key == "Expression") {
        // The value to latch. Forge only ever stores a plain integer literal here for the
        // scratch-int idiom (Expression$ 0 / 1); any other expression is a finding and leaves 0.
        ab.stored_svar_set_value = 0;
        script_int(value, ab.stored_svar_set_value, key);
        return true;
    }
    if (key == "Type") {
        // Type$ Number — the only supported scratch-SVar kind; consumed (no extra state needed).
        return true;
    }
    return false;
}

}  // namespace effects
