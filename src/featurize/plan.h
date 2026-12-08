#ifndef FEATURIZE_PLAN_H
#define FEATURIZE_PLAN_H

#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include "../state_format/decode.h"
#include "card_tables.h"
#include "feature_spec.h"

// ── The plan input: one seat's reserve plan across its frames (docs/featurizer.md §3.8) ─────────
//
// Standard library and the decoder only. A plan holds one instant-speed card of the seat's hand in
// reserve; it is the deciding agent's, not the engine's, so a spec with the plan types
// (FeatureOptions::plan) is fed by a PlanState the caller keeps per seat and match: observe() each
// frame of the seat's own decisions, in order, before featurizing it, and skip() every other frame
// of the seat a caller holds (a dump's frames at the other seat's decisions), so the plan is the one
// the seat's own frames (the RMSTATE stream, the in-process feed) give. The frame reads are the
// seat's own (player_rel / owner_rel / active_rel self).
//
// A plan in force ends, at the first observed frame that shows it (with the frames skipped before
// it):
//   GAME_BOUNDARY  the frame is of another game than the plan's, of a sideboarding phase, or carries
//                  a game_start event;
//   LEFT_HAND      the reserved card (its handle followed through the frame's event_card old → new
//                  links) is not an object of the seat's hand;
//   NEXT_MAIN      the frame is of a later turn of the seat's own, at or after its precombat main
//                  phase (step ≥ FIRST_MAIN).
//
// A **plan point** is the seat's first priority decision of its own precombat main phase with an
// empty stack (a frame with a menu holding a PASS_PRIORITY row, the turn's priority window open and
// the priority the seat's, no pending row, no stack row, step FIRST_MAIN of the seat's turn), when it
// has at least one candidate. Only the turn's first such decision is considered: a later one of the
// same turn is never a plan point.
//
// The **candidates** are the cards in the seat's hand that are an Instant (object.types) or have
// Flash (an object_keyword row) and whose mana value (object.mana_value) is at most the seat's mana
// count: its potential_total (untapped mana sources plus the floating pool), plus 1 when a land is
// in its hand and it has a land drop left (player.land_drops_left). One candidate per distinct card
// (the lowest handle of identical copies), ordered by (card id, handle), so the order follows no
// frame row order.
//
// The **reserve margin** of a menu row that spends mana, while a plan is in force: the seat's
// potential_total less the row's mana, less the reserved card's mana value, clipped to
// [-RESERVE_MARGIN_CLIP, RESERVE_MARGIN_CLIP]; 0 for a row that spends none and without a plan. A
// row's mana: a CAST_SPELL row its source object's mana_value; an ACTIVATE_ABILITY row the mana its
// ability's card_ability cost names (CardTables::ability_mana; 0 for an ability with no card row);
// any other row none. Colour, cost changes, alternative and additional costs and X are not read.
//
// **How a plan ended** (PlanOutcome, for the logs and tallies): the seat's reply at a frame with a
// plan in force (note_reply) that is a CAST_SPELL row whose source is the reserved card marks the
// plan cast there: CAST_END_STEP in the opponent's turn at its END_STEP with an empty stack,
// CAST_RESPONSE in the opponent's turn otherwise, CAST_OWN_TURN in the seat's own turn. A plan that
// ends LEFT_HAND after such a reply ended so; LEFT_HAND without one ended LEFT_HAND (discarded,
// exiled, …); NEXT_MAIN, GAME_BOUNDARY and end_game() end it DROPPED.

namespace featurize {

// Why a plan ended at the frame last observed (header comment).
enum class PlanEnd : uint8_t {
    NONE,
    LEFT_HAND,
    NEXT_MAIN,
    GAME_BOUNDARY
};

const char *plan_end_name(PlanEnd e);

// How a plan ended (header comment).
enum class PlanOutcome : uint8_t {
    NONE,
    CAST_END_STEP,
    CAST_RESPONSE,
    CAST_OWN_TURN,
    LEFT_HAND,
    DROPPED
};
const int PLAN_OUTCOMES = 6;

// "cast_end_step", "cast_response", "cast_own_turn", "left_hand", "dropped" ("none").
const char *plan_outcome_name(PlanOutcome o);

// (game, sideboarding, decision): the state format's decision key of a STATE frame.
struct DecisionKey {
        int64_t game = -1, decision = -1;
        bool sideboarding = false;
        bool operator==(const DecisionKey &o) const {
            return game == o.game && decision == o.decision && sideboarding == o.sideboarding;
        }
        bool operator!=(const DecisionKey &o) const { return !(*this == o); }
};

DecisionKey decision_key(const FeatureSpec &spec, const rmstate::DecodedFrame &state);

struct PlanCandidate {
        uint64_t handle = 0;  // the card's object in the seat's hand
        int64_t card = -1;    // its vocab id
        uint32_t mana_value = 0;
};

class PlanState {
    public:
        // Reads a frame of the seat's own decision: ends a plan in force (ended()), follows the
        // reserved card's handle, and decides whether the frame is a plan point and its candidates (a
        // no-op for a spec without the plan input).
        void observe(const FeatureSpec &spec, const rmstate::DecodedFrame &state);
        // A frame of the seat at a decision not its own: ends nothing and is no plan point; its
        // event_card links and game_start are kept for the next observe(), which reads them as the
        // seat's own frame would (its events since the seat's previous frame).
        void skip(const FeatureSpec &spec, const rmstate::DecodedFrame &state);
        // Forgets everything (a new match).
        void clear() { *this = PlanState(); }

        bool in_force() const { return handle_ != 0; }
        uint64_t handle() const { return handle_; }  // the reserved card's handle now (0: no plan)
        int64_t card() const { return card_; }
        uint32_t mana_value() const { return mana_value_; }
        const DecisionKey &made_at() const { return made_; }
        uint64_t made_turn() const { return made_turn_; }

        // The last observed frame: its key, whether it is a plan point, its candidates, and why a
        // plan ended there (NONE: none did).
        const DecisionKey &observed() const { return observed_; }
        bool plan_point() const { return point_; }
        const std::vector<PlanCandidate> &candidates() const { return candidates_; }
        PlanEnd ended() const { return ended_; }

        // The plan step's chosen row at the last observed frame, a plan point: 0 no plan, k the k-th
        // candidate (1-based), which is then the plan in force, made at that frame's key. False with
        // `err` when the frame is not a plan point, the row is past the candidates or a row was
        // already chosen there.
        bool set_plan(size_t row, std::string *err);

        // The seat's reply (a menu row of the last observed frame, `state`) at that frame: marks the
        // plan in force cast there when the row casts the reserved card (header comment).
        void note_reply(const FeatureSpec &spec, const rmstate::DecodedFrame &state, int64_t reply);
        // How the plan that ended at the last observed frame ended (NONE when none did).
        PlanOutcome outcome() const { return outcome_; }
        // Ends the plan in force at the end of a game, before any frame shows it: DROPPED, or NONE
        // when no plan is in force. The next frame then ends nothing.
        PlanOutcome end_game();

    private:
        void drop_plan();

        uint64_t handle_ = 0;
        int64_t card_ = -1;
        uint32_t mana_value_ = 0;
        DecisionKey made_;
        uint64_t made_turn_ = 0;
        DecisionKey observed_;
        uint64_t observed_turn_ = 0;
        bool point_ = false, chosen_ = false;
        std::vector<PlanCandidate> candidates_;
        PlanEnd ended_ = PlanEnd::NONE;
        PlanOutcome cast_ = PlanOutcome::NONE;  // the plan in force was cast (a CAST_* outcome)
        PlanOutcome outcome_ = PlanOutcome::NONE;
        // From the frames skipped since the last observe(): their old → new handle links (while a
        // plan is in force) and whether one carried a game_start event.
        std::map<uint64_t, uint64_t> carried_links_;
        bool carried_game_start_ = false;
        // The (game, turn) whose first empty-stack main-phase priority decision was seen.
        bool considered_ = false;
        int64_t considered_game_ = -1;
        uint64_t considered_turn_ = 0;
};

// The seat's mana count in its frame: potential_total, plus 1 with `land_drop` when a land is in
// its hand and it has a land drop left.
uint32_t seat_mana(const FeatureSpec &spec, const rmstate::DecodedFrame &state, bool land_drop);

// The frame's candidates (header comment), whether or not it is a plan point.
void plan_candidates(const FeatureSpec &spec, const rmstate::DecodedFrame &state, std::vector<PlanCandidate> *out);

// Per menu row of the frame the mana it would spend (header comment; 0 for a row that spends none).
std::vector<uint32_t> menu_row_mana(
    const FeatureSpec &spec, const CardTables &tables, const rmstate::DecodedFrame &state);

// Per menu row of the frame its reserve margin under `plan` (header comment), clipped; all 0
// without a plan in force.
std::vector<int32_t> reserve_margins(
    const FeatureSpec &spec, const CardTables &tables, const rmstate::DecodedFrame &state, const PlanState &plan);

}  // namespace featurize

#endif /* FEATURIZE_PLAN_H */
