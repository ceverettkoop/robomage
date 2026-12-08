#include "featurizer.h"

#include <algorithm>
#include <cmath>
#include <utility>

#include "folds.h"
#include "history.h"
#include "plan.h"

static bool check_frame(const featurize::FeatureSpec &spec, const rmstate::DecodedFrame &state, std::string *err);
static int64_t row_token(
    const featurize::FeatureSpec &spec, const featurize::FoldedRows &folded, size_t type, uint64_t row);
static void fill_row(const featurize::FeatureSpec &spec, const featurize::CardTables &tables,
    const featurize::TokenType &type, const std::vector<rmstate::Value> &row, int64_t tok,
    const std::vector<std::pair<uint64_t, int64_t>> &owners, const std::vector<int64_t> &base,
    const featurize::FoldedRows &folded, featurize::Tensors *out);
static void fill_synthetic(const featurize::FeatureSpec &spec, size_t type, const featurize::FoldedRows &folded,
    int64_t base, featurize::Tensors *out);
static int64_t owner_of(const std::vector<std::pair<uint64_t, int64_t>> &owners, uint64_t handle);
static int64_t card_value(const featurize::CardTables &tables, const rmstate::Value &v, rmstate::Storage storage);
static int64_t ability_value(
    const featurize::CardTables &tables, const featurize::ColumnOp &op, const std::vector<rmstate::Value> &row);
static void take_history(const featurize::FeatureSpec &spec, const featurize::HistorySelection &hist, bool want_sources,
    featurize::FoldedRows *folded);
static void fill_history_slots(
    const featurize::FeatureSpec &spec, const featurize::HistorySelection &hist, int64_t base, featurize::Tensors *out);
static void take_plan(const featurize::FeatureSpec &spec, const featurize::PlanState *plan, bool plan_step,
    bool want_sources, featurize::FoldedRows *folded);
static void fill_plan(const featurize::FeatureSpec &spec, const rmstate::DecodedFrame &state, size_t type,
    const featurize::PlanState &plan, int64_t base, const std::vector<std::pair<uint64_t, int64_t>> &owners,
    featurize::Tensors *out);
static void fill_margins(const featurize::FeatureSpec &spec, const featurize::CardTables &tables,
    const rmstate::DecodedFrame &state, const featurize::PlanState &plan, int64_t base, featurize::Tensors *out);
static bool featurize_frame(const featurize::FeatureSpec &spec, const featurize::CardTables &tables,
    const rmstate::DecodedFrame &state, const featurize::EventHistory *history, const featurize::PlanState *plan,
    bool plan_step, featurize::Tensors *out, std::vector<featurize::TokenSource> *sources, std::string *err);
static bool seat_frame(const featurize::FeatureSpec &spec, const rmstate::DecodedFrame &state,
    const featurize::EventHistory *history, const featurize::PlanState *plan, std::string *err);
static void read_decision(
    const featurize::FeatureSpec &spec, const rmstate::DecodedTable *header, featurize::Tensors *out);
template <typename T>
static void append_ragged(featurize::RmtbFile *file, const char *name, featurize::Dtype dtype, uint64_t width,
    const std::vector<featurize::Tensors> &list, const std::vector<T> featurize::Tensors::*member,
    size_t (featurize::Tensors::*rows)() const);

static bool check_frame(const featurize::FeatureSpec &spec, const rmstate::DecodedFrame &state, std::string *err) {
    if (state.header.kind != static_cast<uint8_t>(rmstate::FrameKind::STATE)) {
        *err = "the frame is not a STATE frame";
        return false;
    }
    if (state.header.schema_hash != spec.schema_hash) {
        *err = "the frame's schema hash " + featurize::hex16(state.header.schema_hash) + " is not the spec's " +
               featurize::hex16(spec.schema_hash);
        return false;
    }
    return true;
}

// The token owning `handle` (owners sorted by handle), or -1.
static int64_t owner_of(const std::vector<std::pair<uint64_t, int64_t>> &owners, uint64_t handle) {
    auto it = std::lower_bound(owners.begin(), owners.end(), std::make_pair(handle, static_cast<int64_t>(-1)));
    return it != owners.end() && it->first == handle ? it->second : -1;
}

// A card cell as a card-table row: -1 at none or past the table's cards.
static int64_t card_value(const featurize::CardTables &tables, const rmstate::Value &v, rmstate::Storage storage) {
    if (rmstate::value_is_all_ones(v, storage) || v.bits + 1 >= tables.card_rows) return -1;
    return static_cast<int64_t>(v.bits);
}

// An ability reference's ability row: (ab_card, ab_index), else ab_key, else -1.
static int64_t ability_value(
    const featurize::CardTables &tables, const featurize::ColumnOp &op, const std::vector<rmstate::Value> &row) {
    const rmstate::Value &card = row[op.col], &index = row[op.aux1];
    int64_t r = -1;
    if (!rmstate::value_is_all_ones(card, op.storage) && !rmstate::value_is_all_ones(index, op.aux1_storage))
        r = tables.ability_row(card.bits, index.bits);
    const std::string &key = row[op.aux2].text;
    if (r < 0 && !key.empty()) r = tables.key_row(key);
    return r;
}

// The token row of row `row` of type `type`'s table (a FILTERED type's remapped), or -1.
static int64_t row_token(
    const featurize::FeatureSpec &spec, const featurize::FoldedRows &folded, size_t type, uint64_t row) {
    const featurize::TypeKind kind = spec.types[type].kind;
    if (kind != featurize::TypeKind::TABLE && kind != featurize::TypeKind::FILTERED &&
        kind != featurize::TypeKind::HISTORY)
        return -1;
    const std::vector<int64_t> &remap = folded.remap[type];
    if (!remap.empty()) return row < remap.size() ? remap[static_cast<size_t>(row)] : -1;
    return row < folded.count[type] ? static_cast<int64_t>(row) : -1;
}

static void fill_row(const featurize::FeatureSpec &spec, const featurize::CardTables &tables,
    const featurize::TokenType &type, const std::vector<rmstate::Value> &row, int64_t tok,
    const std::vector<std::pair<uint64_t, int64_t>> &owners, const std::vector<int64_t> &base,
    const featurize::FoldedRows &folded, featurize::Tensors *out) {
    const size_t t = static_cast<size_t>(tok);
    float *num = &out->tok_num[t * spec.F];
    int64_t *cat = spec.C ? &out->tok_cat[t * spec.C] : nullptr;
    int64_t *card = spec.K ? &out->tok_card[t * spec.K] : nullptr;
    int64_t *ab = spec.Q ? &out->tok_ability[t * spec.Q] : nullptr;
    for (const featurize::ColumnOp &op : type.ops) {
        const rmstate::Value &v = row[op.col];
        switch (op.kind) {
            case featurize::OpKind::NUMERIC:
                num[op.slot] = featurize::cell_value(op.transform, 0, v, op.storage);
                break;
            case featurize::OpKind::INDEX:
                num[op.slot] = featurize::cell_value(featurize::Transform::INDEX, 0, v, op.storage);
                num[op.flag] = featurize::cell_value(featurize::Transform::NONE_FLAG, 0, v, op.storage);
                break;
            case featurize::OpKind::MASK: {
                const std::vector<int32_t> &map = spec.enum_maps[static_cast<size_t>(op.enum_map)];
                for (uint32_t b = 0; b < op.width && b < 64; ++b)
                    if ((v.bits >> b) & 1u && map[b] >= 0) num[op.slot + static_cast<uint32_t>(map[b])] = 1.0f;
                break;
            }
            case featurize::OpKind::CATEGORICAL: {
                int64_t index = v.bits < op.width ? static_cast<int64_t>(v.bits) : -1;
                if (op.enum_map >= 0 && index >= 0)
                    index = spec.enum_maps[static_cast<size_t>(op.enum_map)][static_cast<size_t>(index)];
                cat[op.slot] = op.offset + (index >= 0 ? index + 1 : 0);
                break;
            }
            case featurize::OpKind::HASHED:
                cat[op.slot] =
                    op.offset + (v.text.empty()
                                        ? 0
                                        : 1 + static_cast<int64_t>(
                                                  rmstate::fnv1a64(v.text.data(), v.text.size()) % spec.hash_buckets));
                break;
            case featurize::OpKind::CARD: {
                const int64_t c = card_value(tables, v, op.storage);
                card[op.slot] = c;
                num[op.flag] = rmstate::value_is_all_ones(v, op.storage) ? 1.0f : 0.0f;
                if (op.face_slot >= 0)
                    card[op.face_slot] =
                        c >= 0 && row[op.aux1].bits != 0 ? tables.back_face[static_cast<size_t>(c)] : c;
                break;
            }
            case featurize::OpKind::ABILITY:
                ab[op.slot] = ability_value(tables, op, row);
                break;
            case featurize::OpKind::HANDLE: {
                if (v.bits == 0) break;
                const int64_t dst = owner_of(owners, v.bits);
                if (dst >= 0 && dst != tok) out->rel.insert(out->rel.end(), {tok, dst, op.relation});
                break;
            }
            case featurize::OpKind::ROW: {
                const size_t tt = static_cast<size_t>(op.target);
                const int64_t dst =
                    rmstate::value_is_all_ones(v, op.storage) ? -1 : row_token(spec, folded, tt, v.bits);
                if (dst >= 0) out->rel.insert(out->rel.end(), {tok, base[tt] + dst, op.relation});
                break;
            }
        }
    }
}

// A synthetic type's tokens: their numeric slots (the folds' values in slot order, each at its
// column), player_rel and (the ledger) card.
static void fill_synthetic(const featurize::FeatureSpec &spec, size_t type, const featurize::FoldedRows &folded,
    int64_t base, featurize::Tensors *out) {
    const featurize::TokenType &t = spec.types[type];
    const size_t width = t.numeric.size();
    for (size_t k = 0; k < folded.count[type]; ++k) {
        const size_t tok = static_cast<size_t>(base) + k;
        float *num = &out->tok_num[tok * spec.F];
        for (size_t s = 0; s < width; ++s) num[t.numeric[s].at] = folded.num[type][k * width + s];
        const uint64_t rel = folded.rel[type][k];
        out->tok_cat[tok * spec.C + t.rel_col] =
            t.rel_offset + (rel < t.rel_values ? static_cast<int64_t>(rel) + 1 : 0);
        if (!t.cards.empty()) out->tok_card[tok * spec.K + t.card_col] = folded.card[type][k];
    }
}

static void read_decision(
    const featurize::FeatureSpec &spec, const rmstate::DecodedTable *header, featurize::Tensors *out) {
    out->game = out->decision = 0;
    out->sideboarding = false;
    if (!header || header->rows.empty()) return;
    const std::vector<rmstate::Value> &row = header->rows[0];
    out->game = static_cast<int64_t>(row[static_cast<size_t>(spec.header_game)].bits);
    out->decision = static_cast<int64_t>(row[static_cast<size_t>(spec.header_decision)].bits);
    out->sideboarding = row[static_cast<size_t>(spec.header_sideboarding)].bits != 0;
}

// The history types' rows (the selection's copies) as the folds' rows of those types.
static void take_history(const featurize::FeatureSpec &spec, const featurize::HistorySelection &hist, bool want_sources,
    featurize::FoldedRows *folded) {
    const size_t types[2] = {static_cast<size_t>(spec.history.event_type), static_cast<size_t>(spec.history.card_type)};
    const std::vector<const std::vector<rmstate::Value> *> *rows[2] = {&hist.events, &hist.cards};
    for (int i = 0; i < 2; ++i) {
        const size_t t = types[i];
        folded->rows[t] = *rows[i];
        folded->count[t] = rows[i]->size();
        if (want_sources)
            for (size_t k = 0; k < rows[i]->size(); ++k)
                folded->sources[t].push_back({static_cast<int32_t>(t), -1, static_cast<int64_t>(k), 0});
    }
}

// The event tokens' turn offset, age (newest-first rank) and cards past the cap.
static void fill_history_slots(const featurize::FeatureSpec &spec, const featurize::HistorySelection &hist,
    int64_t base, featurize::Tensors *out) {
    const featurize::HistoryPlan &h = spec.history;
    for (size_t k = 0; k < hist.events.size(); ++k) {
        float *num = &out->tok_num[(static_cast<size_t>(base) + k) * spec.F];
        num[h.offset_slot] = hist.prev_turn[k] ? 1.0f : 0.0f;
        num[h.age_slot] = static_cast<float>(std::log1p(static_cast<double>(k)));
        num[h.more_slot] = static_cast<float>(std::log1p(static_cast<double>(hist.more_cards[k])));
    }
}

// The plan types' token counts: the plan token while a plan is in force (not at a plan step); at
// a plan step the plan_option rows (none, then the candidates) in place of the menu's.
static void take_plan(const featurize::FeatureSpec &spec, const featurize::PlanState *plan, bool plan_step,
    bool want_sources, featurize::FoldedRows *folded) {
    const featurize::PlanInput &p = spec.plan;
    const size_t pt = static_cast<size_t>(p.plan_type), ot = static_cast<size_t>(p.option_type);
    folded->count[pt] = !plan_step && plan->in_force() ? 1 : 0;
    folded->count[ot] = plan_step ? plan->candidates().size() + 1 : 0;
    if (plan_step) {
        const size_t m = static_cast<size_t>(spec.menu_type);
        folded->rows[m].clear();
        folded->count[m] = 0;
        folded->sources[m].clear();
    }
    if (want_sources)
        for (const size_t t : {pt, ot})
            for (size_t k = 0; k < folded->count[t]; ++k)
                folded->sources[t].push_back({static_cast<int32_t>(t), -1, static_cast<int64_t>(k), 0});
}

// A plan type's tokens: the plan's age, own turn, kind and relation to the reserved card's object;
// the plan step's rows' kinds (none for row 0, RESERVE for a candidate) and relations to the
// candidates' objects.
static void fill_plan(const featurize::FeatureSpec &spec, const rmstate::DecodedFrame &state, size_t type,
    const featurize::PlanState &plan, int64_t base, const std::vector<std::pair<uint64_t, int64_t>> &owners,
    featurize::Tensors *out) {
    const featurize::PlanInput &p = spec.plan;
    const int64_t reserve = 1 + p.reserve_index;
    if (static_cast<int32_t>(type) == p.plan_type) {
        if (!plan.in_force()) return;
        const size_t tok = static_cast<size_t>(base);
        float *num = &out->tok_num[tok * spec.F];
        const featurize::DecisionKey now = featurize::decision_key(spec, state);
        const int64_t age = std::max<int64_t>(now.decision - plan.made_at().decision, 0);
        num[p.age_slot] = static_cast<float>(std::log1p(static_cast<double>(age)));
        const rmstate::DecodedTable *turn = state.table(p.turn_table);
        num[p.own_turn_slot] =
            turn && !turn->rows.empty() && turn->rows[0][static_cast<size_t>(p.turn_active_rel)].bits == 1 ? 1.0f
                                                                                                           : 0.0f;
        out->tok_cat[tok * spec.C + p.kind_col] = p.kind_offset + reserve;
        const int64_t dst = owner_of(owners, plan.handle());
        if (dst >= 0) out->rel.insert(out->rel.end(), {base, dst, p.card_relation});
        return;
    }
    const std::vector<featurize::PlanCandidate> &cands = plan.candidates();
    out->tok_cat[static_cast<size_t>(base) * spec.C + p.option_kind_col] = p.option_kind_offset;
    for (size_t k = 0; k < cands.size(); ++k) {
        const int64_t tok = base + 1 + static_cast<int64_t>(k);
        out->tok_cat[static_cast<size_t>(tok) * spec.C + p.option_kind_col] = p.option_kind_offset + reserve;
        const int64_t dst = owner_of(owners, cands[k].handle);
        if (dst >= 0) out->rel.insert(out->rel.end(), {tok, dst, p.option_relation});
    }
}

// The menu tokens' reserve_margin (sign·log1p of the clipped margin) under a plan in force.
static void fill_margins(const featurize::FeatureSpec &spec, const featurize::CardTables &tables,
    const rmstate::DecodedFrame &state, const featurize::PlanState &plan, int64_t base, featurize::Tensors *out) {
    const std::vector<int32_t> margins = featurize::reserve_margins(spec, tables, state, plan);
    for (size_t i = 0; i < margins.size(); ++i) {
        const double m = static_cast<double>(margins[i]);
        out->tok_num[(static_cast<size_t>(base) + i) * spec.F + spec.plan.margin_slot] =
            static_cast<float>(m < 0 ? -std::log1p(-m) : std::log1p(m));
    }
}

static bool featurize_frame(const featurize::FeatureSpec &spec, const featurize::CardTables &tables,
    const rmstate::DecodedFrame &state, const featurize::EventHistory *history, const featurize::PlanState *plan,
    bool plan_step, featurize::Tensors *out, std::vector<featurize::TokenSource> *sources, std::string *err) {
    if (!check_frame(spec, state, err)) return false;
    const size_t n_types = spec.types.size();
    std::vector<const rmstate::DecodedTable *> tabs(n_types, nullptr);
    for (const rmstate::DecodedTable &t : state.tables) {
        const int32_t ty = spec.type_of_table[t.id];
        if (ty >= 0) tabs[static_cast<size_t>(ty)] = &t;
    }
    featurize::FoldedRows folded;
    featurize::fold_rows(spec, tables, state, tabs, sources != nullptr, &folded);
    featurize::HistorySelection hist;
    if (spec.history.on() && history) {
        featurize::select_history(spec, *history, state, &hist);
        take_history(spec, hist, sources != nullptr, &folded);
    }
    const bool planned = spec.plan.on() && plan;
    if (planned) take_plan(spec, plan, plan_step, sources != nullptr, &folded);
    std::vector<int64_t> base(n_types + 1, 0);
    for (size_t i = 0; i < n_types; ++i) base[i + 1] = base[i] + static_cast<int64_t>(folded.count[i]);
    const size_t n = static_cast<size_t>(base[n_types]);
    out->viewer = state.header.viewer;
    read_decision(spec, tabs[static_cast<size_t>(spec.header_type)], out);
    out->tok_type.resize(n);
    out->tok_num.assign(n * spec.F, 0.0f);
    out->tok_cat.assign(n * spec.C, 0);
    out->tok_card.assign(n * spec.K, -1);
    out->tok_ability.assign(n * spec.Q, -1);
    out->tok_mask.assign(n, 1);
    out->rel.clear();
    // Handle owners in type order, so the lowest table id wins a handle two tables own.
    std::vector<std::pair<uint64_t, int64_t>> owners;
    for (size_t i = 0; i < n_types; ++i) {
        if (!spec.types[i].owns_handles || !tabs[i]) continue;
        for (size_t r = 0; r < tabs[i]->rows.size(); ++r)
            owners.emplace_back(tabs[i]->rows[r][spec.types[i].handle_col].bits, base[i] + static_cast<int64_t>(r));
    }
    std::stable_sort(owners.begin(), owners.end(),
        [](const std::pair<uint64_t, int64_t> &a, const std::pair<uint64_t, int64_t> &b) { return a.first < b.first; });
    owners.erase(std::unique(owners.begin(), owners.end(),
                     [](const std::pair<uint64_t, int64_t> &a, const std::pair<uint64_t, int64_t> &b) {
                         return a.first == b.first;
                     }),
        owners.end());
    for (size_t i = 0; i < n_types; ++i) {
        const featurize::TokenType &type = spec.types[i];
        for (size_t k = 0; k < folded.count[i]; ++k)
            out->tok_type[static_cast<size_t>(base[i]) + k] = static_cast<int64_t>(i);
        if (type.kind == featurize::TypeKind::PLAN) {
            if (planned && folded.count[i] > 0) fill_plan(spec, state, i, *plan, base[i], owners, out);
            continue;
        }
        if (type.synthetic()) {
            fill_synthetic(spec, i, folded, base[i], out);
            continue;
        }
        for (size_t r = 0; r < folded.rows[i].size(); ++r) {
            const int64_t tok = base[i] + static_cast<int64_t>(r);
            fill_row(spec, tables, type, *folded.rows[i][r], tok, owners, base, folded, out);
            if (type.removed_slot >= 0 && folded.removed[i][r])
                out->tok_num[static_cast<size_t>(tok) * spec.F + static_cast<size_t>(type.removed_slot)] = 1.0f;
        }
    }
    if (spec.history.on()) fill_history_slots(spec, hist, base[static_cast<size_t>(spec.history.event_type)], out);
    if (planned && !plan_step && plan->in_force())
        fill_margins(spec, tables, state, *plan, base[static_cast<size_t>(spec.menu_type)], out);
    if (sources) {
        sources->clear();
        for (size_t i = 0; i < n_types; ++i)
            sources->insert(sources->end(), folded.sources[i].begin(), folded.sources[i].end());
    }
    const size_t m = static_cast<size_t>(planned && plan_step ? spec.plan.option_type : spec.menu_type);
    const size_t a = folded.count[m];
    out->act_tok.resize(a);
    for (size_t i = 0; i < a; ++i) out->act_tok[i] = base[m] + static_cast<int64_t>(i);
    out->act_mask.assign(a, 1);
    return true;
}

// The actor entry point's refusals: another viewer's frame, a history or plan spec without the
// seat's state.
static bool seat_frame(const featurize::FeatureSpec &spec, const rmstate::DecodedFrame &state,
    const featurize::EventHistory *history, const featurize::PlanState *plan, std::string *err) {
    if (state.header.viewer != static_cast<uint8_t>(rmstate::Viewer::A) &&
        state.header.viewer != static_cast<uint8_t>(rmstate::Viewer::B)) {
        *err = "the actor entry point takes a seat's frame, not viewer " + std::to_string(state.header.viewer);
        return false;
    }
    if (spec.history.on() && !history) {
        *err = "the spec has recent-event history tokens: featurize_seat needs the seat's event history";
        return false;
    }
    if (spec.plan.on() && !plan) {
        *err = "the spec has the plan input: featurize_seat needs the seat's plan state";
        return false;
    }
    return true;
}

// One tensor of every decision: the values concatenated (`width` per row, 0 for a tensor of rank
// 1; `rows` per decision) and the row offsets.
template <typename T>
static void append_ragged(featurize::RmtbFile *file, const char *name, featurize::Dtype dtype, uint64_t width,
    const std::vector<featurize::Tensors> &list, const std::vector<T> featurize::Tensors::*member,
    size_t (featurize::Tensors::*rows)() const) {
    std::vector<T> values;
    std::vector<int64_t> offsets = {0};
    for (const featurize::Tensors &t : list) {
        const std::vector<T> &v = t.*member;
        values.insert(values.end(), v.begin(), v.end());
        offsets.push_back(offsets.back() + static_cast<int64_t>((t.*rows)()));
    }
    std::vector<uint64_t> shape = {static_cast<uint64_t>(offsets.back())};
    if (width) shape.push_back(width);
    if (dtype == featurize::Dtype::F32) {
        file->arrays.push_back(
            featurize::rmtb_floats(name, dtype, shape, std::vector<float>(values.begin(), values.end())));
    } else {
        file->arrays.push_back(
            featurize::rmtb_ints(name, dtype, shape, std::vector<int64_t>(values.begin(), values.end())));
    }
    file->arrays.push_back(featurize::rmtb_ints(
        std::string(name) + "_offsets", featurize::Dtype::I64, {static_cast<uint64_t>(offsets.size())}, offsets));
}

namespace featurize {

bool featurize_seat(const FeatureSpec &spec, const CardTables &tables, const rmstate::DecodedFrame &state, Tensors *out,
    std::string *err) {
    return featurize_seat(spec, tables, state, nullptr, nullptr, out, err);
}

bool featurize_seat(const FeatureSpec &spec, const CardTables &tables, const rmstate::DecodedFrame &state,
    const EventHistory *history, Tensors *out, std::string *err) {
    return featurize_seat(spec, tables, state, history, nullptr, out, err);
}

bool featurize_seat(const FeatureSpec &spec, const CardTables &tables, const rmstate::DecodedFrame &state,
    const EventHistory *history, const PlanState *plan, Tensors *out, std::string *err) {
    if (!seat_frame(spec, state, history, plan, err)) return false;
    return featurize_frame(spec, tables, state, history, plan, false, out, nullptr, err);
}

bool featurize_plan_step(const FeatureSpec &spec, const CardTables &tables, const rmstate::DecodedFrame &state,
    const EventHistory *history, const PlanState &plan, Tensors *out, std::string *err) {
    if (!spec.plan.on()) {
        *err = "a plan step needs a spec with the plan input";
        return false;
    }
    if (!seat_frame(spec, state, history, &plan, err)) return false;
    if (!plan.plan_point() || plan.observed() != decision_key(spec, state)) {
        *err = "the frame is not the plan state's plan point (observe it first)";
        return false;
    }
    return featurize_frame(spec, tables, state, history, &plan, true, out, nullptr, err);
}

bool featurize_viewer(const FeatureSpec &spec, const CardTables &tables, const rmstate::DecodedFrame &state,
    Tensors *out, std::string *err) {
    return featurize_frame(spec, tables, state, nullptr, nullptr, false, out, nullptr, err);
}

bool featurize_viewer(const FeatureSpec &spec, const CardTables &tables, const rmstate::DecodedFrame &state,
    const EventHistory *history, Tensors *out, std::string *err) {
    return featurize_frame(spec, tables, state, history, nullptr, false, out, nullptr, err);
}

bool featurize_viewer(const FeatureSpec &spec, const CardTables &tables, const rmstate::DecodedFrame &state,
    const EventHistory *history, const PlanState *plan, Tensors *out, std::string *err) {
    return featurize_frame(spec, tables, state, history, plan, false, out, nullptr, err);
}

bool featurize_traced(const FeatureSpec &spec, const CardTables &tables, const rmstate::DecodedFrame &state,
    const EventHistory *history, Tensors *out, std::vector<TokenSource> *sources, std::string *err) {
    return featurize_frame(spec, tables, state, history, nullptr, false, out, sources, err);
}

bool featurize_traced(const FeatureSpec &spec, const CardTables &tables, const rmstate::DecodedFrame &state,
    const EventHistory *history, const PlanState *plan, bool plan_step, Tensors *out, std::vector<TokenSource> *sources,
    std::string *err) {
    if (plan_step && (!spec.plan.on() || !plan)) {
        *err = "a plan step needs a spec with the plan input and the seat's plan state";
        return false;
    }
    return featurize_frame(spec, tables, state, history, plan, plan_step, out, sources, err);
}

bool same_tensors(const Tensors &a, const Tensors &b) {
    return a.viewer == b.viewer && a.game == b.game && a.decision == b.decision && a.sideboarding == b.sideboarding &&
           a.tok_type == b.tok_type && a.tok_num == b.tok_num && a.tok_cat == b.tok_cat && a.tok_card == b.tok_card &&
           a.tok_ability == b.tok_ability && a.tok_mask == b.tok_mask && a.rel == b.rel && a.act_tok == b.act_tok &&
           a.act_mask == b.act_mask;
}

RmtbFile tensors_file(const FeatureSpec &spec, const std::vector<Tensors> &list) {
    RmtbFile f;
    f.kind = "tensors";
    f.has_vocab_hash = f.has_spec_hash = true;
    f.vocab_hash = spec.vocab_hash;
    f.spec_hash = spec.hash;
    std::vector<int64_t> viewer, game, decision, sideboarding;
    for (const Tensors &t : list) {
        viewer.push_back(t.viewer);
        game.push_back(t.game);
        decision.push_back(t.decision);
        sideboarding.push_back(t.sideboarding ? 1 : 0);
    }
    const uint64_t d = list.size();
    f.arrays.push_back(rmtb_ints("viewer", Dtype::I64, {d}, viewer));
    f.arrays.push_back(rmtb_ints("game", Dtype::I64, {d}, game));
    f.arrays.push_back(rmtb_ints("decision", Dtype::I64, {d}, decision));
    f.arrays.push_back(rmtb_ints("sideboarding", Dtype::I64, {d}, sideboarding));
    append_ragged(&f, "tok_type", Dtype::I64, 0, list, &Tensors::tok_type, &Tensors::n);
    append_ragged(&f, "tok_num", Dtype::F32, spec.F, list, &Tensors::tok_num, &Tensors::n);
    append_ragged(&f, "tok_cat", Dtype::I64, spec.C, list, &Tensors::tok_cat, &Tensors::n);
    append_ragged(&f, "tok_card", Dtype::I64, spec.K, list, &Tensors::tok_card, &Tensors::n);
    append_ragged(&f, "tok_ability", Dtype::I64, spec.Q, list, &Tensors::tok_ability, &Tensors::n);
    append_ragged(&f, "tok_mask", Dtype::U8, 0, list, &Tensors::tok_mask, &Tensors::n);
    append_ragged(&f, "rel", Dtype::I64, 3, list, &Tensors::rel, &Tensors::r);
    append_ragged(&f, "act_tok", Dtype::I64, 0, list, &Tensors::act_tok, &Tensors::a);
    append_ragged(&f, "act_mask", Dtype::U8, 0, list, &Tensors::act_mask, &Tensors::a);
    return f;
}

}  // namespace featurize
