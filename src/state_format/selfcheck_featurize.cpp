#include "selfcheck_featurize.h"

#include <cstdio>
#include <utility>

#include "../card_vocab.h"
#include "../featurize/featurizer.h"
#include "../featurize/history.h"
#include "../featurize/plan.h"
#include "cards_file.h"
#include "decode.h"
#include "schema.h"
#include "selfcheck.h"

namespace {

// One seat's featurizer inputs, from its own match frames.
struct SeatInputs {
        bool ready = false;
        rmstate::Schema schema;
        featurize::CardTables tables;
        featurize::FeatureSpec spec;
        featurize::EventHistory history;  // under --feature-history: the seat's frames so far
        featurize::PlanState plan;        // under --feature-plan: the first candidate reserved at each plan point
};

struct Counts {
        size_t decisions = 0, compared = 0, refused = 0, errors = 0;
        size_t history = 0;  // history tokens in the compared tensors (--feature-history)
        size_t plans = 0;    // plan points, each with its plan step compared too (--feature-plan)
};

}  // namespace

bool selfcheck_featurize = false;

static SeatInputs seats[2];
static Counts counts;

static int seat_index(Zone::Ownership viewer);
static void fail(const char *check, Zone::Ownership viewer, const std::string &detail);
static bool seat_tensors(
    const SeatInputs &in, const std::string &payload, bool plan_step, featurize::Tensors *out, std::string *err);
static size_t history_tokens(const featurize::FeatureSpec &spec, const featurize::Tensors &t);
static std::string first_difference(
    const featurize::FeatureSpec &spec, const featurize::Tensors &a, const featurize::Tensors &b);

static int seat_index(Zone::Ownership viewer) {
    return viewer == Zone::PLAYER_A ? 0 : viewer == Zone::PLAYER_B ? 1 : -1;
}

static void fail(const char *check, Zone::Ownership viewer, const std::string &detail) {
    ++counts.errors;
    selfcheck_state_mismatch("featurize", viewer, std::string(check) + ": " + detail);
}

// A seat frame's tensors from the actor entry point (`plan_step`: its plan step's).
static bool seat_tensors(
    const SeatInputs &in, const std::string &payload, bool plan_step, featurize::Tensors *out, std::string *err) {
    rmstate::DecodedFrame frame;
    const rmstate::DecodeResult res = rmstate::decode_frame(payload, in.schema, &frame);
    if (!res.ok()) {
        *err = "the frame does not decode: " + res.message;
        return false;
    }
    if (plan_step) return featurize::featurize_plan_step(in.spec, in.tables, frame, &in.history, in.plan, out, err);
    return featurize::featurize_seat(in.spec, in.tables, frame, &in.history, &in.plan, out, err);
}

// The tensors' history tokens (0 for a spec without history).
static size_t history_tokens(const featurize::FeatureSpec &spec, const featurize::Tensors &t) {
    if (!spec.history.on()) return 0;
    size_t n = 0;
    for (const int64_t ty : t.tok_type) n += ty == spec.history.event_type || ty == spec.history.card_type;
    return n;
}

// The first tensor whose bytes differ.
static std::string first_difference(
    const featurize::FeatureSpec &spec, const featurize::Tensors &a, const featurize::Tensors &b) {
    const featurize::RmtbFile fa = featurize::tensors_file(spec, {a}), fb = featurize::tensors_file(spec, {b});
    for (size_t i = 0; i < fa.arrays.size(); ++i)
        if (fa.arrays[i].data != fb.arrays[i].data || fa.arrays[i].shape != fb.arrays[i].shape)
            return fa.arrays[i].name + " differs";
    return "";
}

void selfcheck_featurize_match_frames(Zone::Ownership viewer, const std::vector<std::string> &payloads) {
    const int s = seat_index(viewer);
    if (!selfcheck_featurize || s < 0 || payloads.empty()) return;
    SeatInputs &in = seats[s];
    in = SeatInputs();
    rmstate::DecodedFrame cards;
    rmstate::DecodeResult res = rmstate::decode_schema_frame(payloads[0], &in.schema);
    for (size_t i = 1; i < payloads.size() && res.ok(); ++i) {
        rmstate::DecodedFrame f;
        res = rmstate::decode_frame(payloads[i], in.schema, &f);
        if (f.header.kind == static_cast<uint8_t>(rmstate::FrameKind::CARDS)) cards = std::move(f);
    }
    std::string err;
    if (!res.ok()) {
        fail("inputs", viewer, "a match frame does not decode: " + res.message);
        return;
    }
    if (!featurize::build_card_tables(in.schema, cards, static_cast<uint64_t>(N_CARD_TYPES) + 1, 0, &in.tables, &err) ||
        !featurize::build_spec(in.schema, in.tables, engine_feature_options(), &in.spec, &err)) {
        fail("inputs", viewer, err);
        return;
    }
    in.ready = true;
}

void selfcheck_featurize_seat_frame(Zone::Ownership viewer, const std::string &frame, bool own_decision) {
    const int s = seat_index(viewer);
    if (!selfcheck_featurize || s < 0 || !seats[s].ready) return;
    SeatInputs &in = seats[s];
    if (!in.spec.history.on() && !in.spec.plan.on()) return;
    rmstate::DecodedFrame f;
    const rmstate::DecodeResult res = rmstate::decode_frame(frame, in.schema, &f);
    if (!res.ok()) {
        fail("history", viewer, "the frame does not decode: " + res.message);
        return;
    }
    in.history.observe(in.spec, f);
    if (!own_decision) {
        in.plan.skip(in.spec, f);
        return;
    }
    in.plan.observe(in.spec, f);
    std::string err;
    if (in.plan.plan_point() && !in.plan.set_plan(1, &err)) fail("plan", viewer, err);
}

void selfcheck_featurize_compare(
    const char *check, Zone::Ownership viewer, const std::string &frame, const std::string &other) {
    const int s = seat_index(viewer);
    if (!selfcheck_featurize || s < 0 || !seats[s].ready) return;
    const SeatInputs &in = seats[s];
    std::string head, tail, with_tail = other, err;
    uint32_t n_tail = 0;
    rmstate::DecodeResult res =
        rmstate::split_frame_blocks(frame, static_cast<uint16_t>(rmstate::TableId::K_META), &head, &tail, &n_tail);
    if (res.ok()) res = rmstate::append_frame_blocks(&with_tail, tail, n_tail);
    if (!res.ok()) {
        fail(check, viewer, "the k_* tables do not carry over: " + res.message);
        return;
    }
    rmstate::DecodedFrame f;
    const bool plan_step = in.spec.plan.on() && in.plan.plan_point() &&
                           rmstate::decode_frame(frame, in.schema, &f).ok() &&
                           in.plan.observed() == featurize::decision_key(in.spec, f);
    for (int step = 0; step < (plan_step ? 2 : 1); ++step) {
        featurize::Tensors a, b;
        if (!seat_tensors(in, frame, step == 1, &a, &err) || !seat_tensors(in, with_tail, step == 1, &b, &err)) {
            fail(check, viewer, err);
            return;
        }
        ++counts.compared;
        counts.history += history_tokens(in.spec, a);
        if (step == 1) ++counts.plans;
        const std::string diff = first_difference(in.spec, a, b);
        if (!diff.empty())
            fail(check, viewer, std::string(step ? "the plan step's" : "the") + " tensors differ: " + diff);
    }
}

void selfcheck_featurize_omniscient(const std::string &frame) {
    if (!selfcheck_featurize || !seats[0].ready) return;
    ++counts.decisions;
    rmstate::DecodedFrame f;
    const rmstate::DecodeResult res = rmstate::decode_frame(frame, seats[0].schema, &f);
    featurize::Tensors t;
    std::string err;
    if (!res.ok()) {
        fail("isolation", Zone::UNKNOWN, "the omniscient frame does not decode: " + res.message);
        return;
    }
    if (featurize::featurize_seat(seats[0].spec, seats[0].tables, f, &t, &err)) {
        fail("isolation", Zone::UNKNOWN, "the actor entry point featurized the omniscient frame");
        return;
    }
    if (!featurize::featurize_viewer(seats[0].spec, seats[0].tables, f, &t, &err)) {
        fail("isolation", Zone::UNKNOWN, "the learner entry point refused the omniscient frame: " + err);
        return;
    }
    ++counts.refused;
}

void selfcheck_featurize_match_over() {
    if (!selfcheck_featurize) return;
    std::fflush(stdout);
    std::string history =
        seats[0].spec.history.on() ? " history_tokens=" + std::to_string(counts.history) : std::string();
    if (seats[0].spec.plan.on()) history += " plan_steps=" + std::to_string(counts.plans);
    std::fprintf(stderr, "SELFCHECK-FEATURIZE: decisions=%zu compared=%zu refused=%zu%s errors=%zu\n", counts.decisions,
        counts.compared, counts.refused, history.c_str(), counts.errors);
    std::fflush(stderr);
    counts = Counts();
    seats[0] = SeatInputs();
    seats[1] = SeatInputs();
}
