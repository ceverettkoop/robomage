#include "plan.h"

#include <algorithm>
#include <map>

using Row = std::vector<rmstate::Value>;

static const rmstate::DecodedTable *table_of(const rmstate::DecodedFrame &state, uint16_t id);
static size_t rows_in(const rmstate::DecodedFrame &state, uint16_t id);
static uint64_t cell(const Row &row, int col);
static const Row *self_player(const featurize::PlanInput &p, const rmstate::DecodedFrame &state);
static const Row *object_row(const featurize::PlanInput &p, const rmstate::DecodedFrame &state, uint64_t handle);
static bool in_own_hand(const featurize::PlanInput &p, const Row &object);
static bool has_type(const featurize::PlanInput &p, const Row &object, uint64_t bit);
static bool has_flash(const featurize::PlanInput &p, const rmstate::DecodedFrame &state, uint64_t handle);
static void collect_links(
    const featurize::PlanInput &p, const rmstate::DecodedFrame &state, std::map<uint64_t, uint64_t> *links);
static uint64_t follow_links(uint64_t handle, const std::map<uint64_t, uint64_t> &links);
static bool has_game_start(const featurize::PlanInput &p, const rmstate::DecodedFrame &state);
static bool main_phase_priority(const featurize::PlanInput &p, const rmstate::DecodedFrame &state);
static uint32_t row_mana(const featurize::PlanInput &p, const featurize::CardTables &tables,
    const rmstate::DecodedFrame &state, const Row &menu_row);

static const rmstate::DecodedTable *table_of(const rmstate::DecodedFrame &state, uint16_t id) {
    return state.table(id);
}

static size_t rows_in(const rmstate::DecodedFrame &state, uint16_t id) {
    const rmstate::DecodedTable *t = table_of(state, id);
    return t ? t->rows.size() : 0;
}

static uint64_t cell(const Row &row, int col) {
    return row[static_cast<size_t>(col)].bits;
}

// The seat's own player row (player_rel self), or nullptr.
static const Row *self_player(const featurize::PlanInput &p, const rmstate::DecodedFrame &state) {
    const rmstate::DecodedTable *t = table_of(state, p.player_table);
    if (t)
        for (const Row &r : t->rows)
            if (cell(r, p.player_rel) == 1) return &r;
    return nullptr;
}

// The object row holding `handle`, or nullptr.
static const Row *object_row(const featurize::PlanInput &p, const rmstate::DecodedFrame &state, uint64_t handle) {
    const rmstate::DecodedTable *t = table_of(state, p.object_table);
    if (t && handle != 0)
        for (const Row &r : t->rows)
            if (cell(r, p.obj_handle) == handle) return &r;
    return nullptr;
}

static bool in_own_hand(const featurize::PlanInput &p, const Row &object) {
    return cell(object, p.obj_zone) == p.zone_hand && cell(object, p.obj_owner_rel) == 1;
}

static bool has_type(const featurize::PlanInput &p, const Row &object, uint64_t bit) {
    return (cell(object, p.obj_types) >> bit) & 1u;
}

static bool has_flash(const featurize::PlanInput &p, const rmstate::DecodedFrame &state, uint64_t handle) {
    const rmstate::DecodedTable *t = table_of(state, p.keyword_table);
    if (t)
        for (const Row &r : t->rows)
            if (cell(r, p.kw_obj) == handle && cell(r, p.kw_kw) == p.kw_flash) return true;
    return false;
}

// The frame's event_card old → new links into `links`.
static void collect_links(
    const featurize::PlanInput &p, const rmstate::DecodedFrame &state, std::map<uint64_t, uint64_t> *links) {
    const rmstate::DecodedTable *t = table_of(state, p.card_table);
    if (!t) return;
    for (const Row &r : t->rows) {
        const uint64_t before = cell(r, p.card_before), after = cell(r, p.card_after);
        if (before != 0 && before != after) (*links)[before] = after;
    }
}

// The handle `handle` became through the old → new links (0: retired).
static uint64_t follow_links(uint64_t handle, const std::map<uint64_t, uint64_t> &links) {
    for (size_t steps = 0; handle != 0 && steps <= links.size(); ++steps) {
        const auto it = links.find(handle);
        if (it == links.end()) break;
        handle = it->second;
    }
    return handle;
}

static bool has_game_start(const featurize::PlanInput &p, const rmstate::DecodedFrame &state) {
    const rmstate::DecodedTable *t = table_of(state, p.event_table);
    if (t)
        for (const Row &r : t->rows)
            if (cell(r, p.event_kind) == p.game_start_kind) return true;
    return false;
}

// The frame is a priority decision of the seat's own precombat main phase with an empty stack.
static bool main_phase_priority(const featurize::PlanInput &p, const rmstate::DecodedFrame &state) {
    const rmstate::DecodedTable *turn = table_of(state, p.turn_table), *menu = table_of(state, p.menu_table);
    if (!turn || turn->rows.empty() || !menu || menu->rows.empty()) return false;
    const Row &t = turn->rows[0];
    if (cell(t, p.turn_step) != p.step_first_main || cell(t, p.turn_active_rel) != 1 ||
        cell(t, p.turn_priority_rel) != 1 || cell(t, p.turn_window) == 0)
        return false;
    if (rows_in(state, p.pending_table) != 0 || rows_in(state, p.stack_table) != 0) return false;
    for (const Row &r : menu->rows)
        if (cell(r, p.menu_category) == p.cat_pass) return true;
    return false;
}

// The mana menu row `menu_row` would spend (header comment of plan.h).
static uint32_t row_mana(const featurize::PlanInput &p, const featurize::CardTables &tables,
    const rmstate::DecodedFrame &state, const Row &menu_row) {
    const uint64_t category = cell(menu_row, p.menu_category);
    if (category == p.cat_cast) {
        const Row *o = object_row(p, state, cell(menu_row, p.menu_source));
        return o ? static_cast<uint32_t>(cell(*o, p.obj_mana_value)) : 0;
    }
    if (category != p.cat_activate) return 0;
    const rmstate::Value &card = menu_row[static_cast<size_t>(p.menu_ab_card)];
    const rmstate::Value &index = menu_row[static_cast<size_t>(p.menu_ab_index)];
    if (rmstate::value_is_all_ones(card, p.ab_card_storage) || rmstate::value_is_all_ones(index, p.ab_index_storage))
        return 0;
    const int64_t r = tables.ability_row(card.bits, index.bits);
    if (r < 0 || static_cast<size_t>(r) >= tables.ability_mana.size()) return 0;
    return static_cast<uint32_t>(std::max(tables.ability_mana[static_cast<size_t>(r)], 0));
}

namespace featurize {

const char *plan_end_name(PlanEnd e) {
    switch (e) {
        case PlanEnd::NONE:
            return "none";
        case PlanEnd::LEFT_HAND:
            return "left_hand";
        case PlanEnd::NEXT_MAIN:
            return "next_main";
        case PlanEnd::GAME_BOUNDARY:
            return "game_boundary";
    }
    return "?";
}

const char *plan_outcome_name(PlanOutcome o) {
    switch (o) {
        case PlanOutcome::NONE:
            return "none";
        case PlanOutcome::CAST_END_STEP:
            return "cast_end_step";
        case PlanOutcome::CAST_RESPONSE:
            return "cast_response";
        case PlanOutcome::CAST_OWN_TURN:
            return "cast_own_turn";
        case PlanOutcome::LEFT_HAND:
            return "left_hand";
        case PlanOutcome::DROPPED:
            return "dropped";
    }
    return "?";
}

DecisionKey decision_key(const FeatureSpec &spec, const rmstate::DecodedFrame &state) {
    DecisionKey k;
    const rmstate::DecodedTable *h =
        spec.header_type >= 0 ? state.table(spec.types[static_cast<size_t>(spec.header_type)].table) : nullptr;
    if (!h || h->rows.empty()) return k;
    const Row &row = h->rows[0];
    k.game = static_cast<int64_t>(cell(row, spec.header_game));
    k.decision = static_cast<int64_t>(cell(row, spec.header_decision));
    k.sideboarding = cell(row, spec.header_sideboarding) != 0;
    return k;
}

uint32_t seat_mana(const FeatureSpec &spec, const rmstate::DecodedFrame &state, bool land_drop) {
    const PlanInput &p = spec.plan;
    const Row *self = self_player(p, state);
    if (!self) return 0;
    uint32_t mana = static_cast<uint32_t>(cell(*self, p.player_potential));
    if (!land_drop || cell(*self, p.player_land_drops) == 0) return mana;
    const rmstate::DecodedTable *objects = table_of(state, p.object_table);
    if (objects)
        for (const Row &o : objects->rows)
            if (in_own_hand(p, o) && has_type(p, o, p.land_bit)) return mana + 1;
    return mana;
}

void plan_candidates(const FeatureSpec &spec, const rmstate::DecodedFrame &state, std::vector<PlanCandidate> *out) {
    out->clear();
    const PlanInput &p = spec.plan;
    const rmstate::DecodedTable *objects = table_of(state, p.object_table);
    if (!p.on() || !objects) return;
    const uint32_t mana = seat_mana(spec, state, true);
    for (const Row &o : objects->rows) {
        if (!in_own_hand(p, o) || rmstate::value_is_all_ones(o[static_cast<size_t>(p.obj_card)], p.obj_card_storage))
            continue;
        const uint64_t handle = cell(o, p.obj_handle);
        if (!has_type(p, o, p.instant_bit) && !has_flash(p, state, handle)) continue;
        const uint32_t mv = static_cast<uint32_t>(cell(o, p.obj_mana_value));
        if (mv > mana) continue;
        out->push_back({handle, static_cast<int64_t>(cell(o, p.obj_card)), mv});
    }
    std::sort(out->begin(), out->end(), [](const PlanCandidate &a, const PlanCandidate &b) {
        return a.card != b.card ? a.card < b.card : a.handle < b.handle;
    });
    out->erase(std::unique(out->begin(), out->end(),
                   [](const PlanCandidate &a, const PlanCandidate &b) { return a.card == b.card; }),
        out->end());
}

std::vector<uint32_t> menu_row_mana(
    const FeatureSpec &spec, const CardTables &tables, const rmstate::DecodedFrame &state) {
    const PlanInput &p = spec.plan;
    const rmstate::DecodedTable *menu = p.on() ? table_of(state, p.menu_table) : nullptr;
    std::vector<uint32_t> out(menu ? menu->rows.size() : 0, 0);
    for (size_t i = 0; i < out.size(); ++i) out[i] = row_mana(p, tables, state, menu->rows[i]);
    return out;
}

std::vector<int32_t> reserve_margins(
    const FeatureSpec &spec, const CardTables &tables, const rmstate::DecodedFrame &state, const PlanState &plan) {
    const PlanInput &p = spec.plan;
    const rmstate::DecodedTable *menu = p.on() ? table_of(state, p.menu_table) : nullptr;
    std::vector<int32_t> out(menu ? menu->rows.size() : 0, 0);
    if (!menu || !plan.in_force()) return out;
    const Row *reserved = object_row(p, state, plan.handle());
    const int64_t reserved_mv = reserved ? static_cast<int64_t>(cell(*reserved, p.obj_mana_value)) : plan.mana_value();
    const int64_t mana = seat_mana(spec, state, false);
    for (size_t i = 0; i < menu->rows.size(); ++i) {
        const uint32_t spend = row_mana(p, tables, state, menu->rows[i]);
        if (spend == 0) continue;
        const int64_t m = mana - static_cast<int64_t>(spend) - reserved_mv;
        out[i] =
            static_cast<int32_t>(std::max<int64_t>(-RESERVE_MARGIN_CLIP, std::min<int64_t>(RESERVE_MARGIN_CLIP, m)));
    }
    return out;
}

void PlanState::observe(const FeatureSpec &spec, const rmstate::DecodedFrame &state) {
    const PlanInput &p = spec.plan;
    if (!p.on()) return;
    observed_ = decision_key(spec, state);
    const rmstate::DecodedTable *turn = table_of(state, p.turn_table);
    const bool has_turn = turn && !turn->rows.empty();
    observed_turn_ = has_turn ? cell(turn->rows[0], p.turn_turn) : 0;
    ended_ = PlanEnd::NONE;
    outcome_ = PlanOutcome::NONE;
    point_ = chosen_ = false;
    candidates_.clear();
    const bool game_start = carried_game_start_ || has_game_start(p, state);
    std::map<uint64_t, uint64_t> links;
    links.swap(carried_links_);
    carried_game_start_ = false;
    if (game_start) considered_ = false;
    if (in_force()) {
        if (observed_.game != made_.game || observed_.sideboarding || game_start) {
            ended_ = PlanEnd::GAME_BOUNDARY;
        } else {
            collect_links(p, state, &links);
            handle_ = follow_links(handle_, links);
            const Row *o = object_row(p, state, handle_);
            if (!o || !in_own_hand(p, *o)) {
                ended_ = PlanEnd::LEFT_HAND;
            } else if (has_turn && observed_turn_ != made_turn_ && cell(turn->rows[0], p.turn_active_rel) == 1 &&
                       cell(turn->rows[0], p.turn_step) >= p.step_first_main) {
                ended_ = PlanEnd::NEXT_MAIN;
            }
        }
        if (ended_ != PlanEnd::NONE) {
            outcome_ = ended_ != PlanEnd::LEFT_HAND ? PlanOutcome::DROPPED
                       : cast_ != PlanOutcome::NONE ? cast_
                                                    : PlanOutcome::LEFT_HAND;
            drop_plan();
        }
    }
    if (observed_.sideboarding || !main_phase_priority(p, state)) return;
    if (considered_ && considered_game_ == observed_.game && considered_turn_ == observed_turn_) return;
    considered_ = true;
    considered_game_ = observed_.game;
    considered_turn_ = observed_turn_;
    plan_candidates(spec, state, &candidates_);
    point_ = !candidates_.empty();
}

void PlanState::skip(const FeatureSpec &spec, const rmstate::DecodedFrame &state) {
    const PlanInput &p = spec.plan;
    if (!p.on()) return;
    if (has_game_start(p, state)) carried_game_start_ = true;
    if (in_force()) collect_links(p, state, &carried_links_);
}

bool PlanState::set_plan(size_t row, std::string *err) {
    if (!point_) {
        *err = "set_plan: the last observed frame is not a plan point";
        return false;
    }
    if (chosen_) {
        *err = "set_plan: the plan point's row was already chosen";
        return false;
    }
    if (row > candidates_.size()) {
        *err = "set_plan: row " + std::to_string(row) + " of a plan step with " +
               std::to_string(candidates_.size() + 1) + " rows";
        return false;
    }
    chosen_ = true;
    if (row == 0) return true;
    const PlanCandidate &c = candidates_[row - 1];
    handle_ = c.handle;
    card_ = c.card;
    mana_value_ = c.mana_value;
    made_ = observed_;
    made_turn_ = observed_turn_;
    cast_ = PlanOutcome::NONE;
    return true;
}

void PlanState::note_reply(const FeatureSpec &spec, const rmstate::DecodedFrame &state, int64_t reply) {
    const PlanInput &p = spec.plan;
    if (!p.on() || !in_force() || reply < 0 || cast_ != PlanOutcome::NONE) return;
    const rmstate::DecodedTable *menu = table_of(state, p.menu_table), *turn = table_of(state, p.turn_table);
    if (!menu || static_cast<size_t>(reply) >= menu->rows.size() || !turn || turn->rows.empty()) return;
    const Row &row = menu->rows[static_cast<size_t>(reply)];
    if (cell(row, p.menu_category) != p.cat_cast || cell(row, p.menu_source) != handle_) return;
    const Row &t = turn->rows[0];
    if (cell(t, p.turn_active_rel) == 1)
        cast_ = PlanOutcome::CAST_OWN_TURN;
    else if (cell(t, p.turn_step) == p.step_end && rows_in(state, p.stack_table) == 0)
        cast_ = PlanOutcome::CAST_END_STEP;
    else
        cast_ = PlanOutcome::CAST_RESPONSE;
}

PlanOutcome PlanState::end_game() {
    if (!in_force()) return PlanOutcome::NONE;
    drop_plan();
    return PlanOutcome::DROPPED;
}

void PlanState::drop_plan() {
    handle_ = 0;
    card_ = -1;
    mana_value_ = 0;
    cast_ = PlanOutcome::NONE;
}

}  // namespace featurize
