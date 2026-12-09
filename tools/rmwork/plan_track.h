#ifndef RMWORK_PLAN_TRACK_H
#define RMWORK_PLAN_TRACK_H

#include <array>
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "../../src/featurize/feature_spec.h"
#include "../../src/featurize/plan.h"
#include "../../src/state_format/decode.h"

// ── A seat's plan state at each of its decisions of a match (ImGui-free, Match-free) ─────────────
//
// What featurizing a recorded decision on the plan input's spec needs (docs/featurizer.md §3.8): the
// seat's featurize::PlanState as the engine's nn: agent held it there. A PlanTrack walks one match's
// seat frames in decision order as the featurizer's contract says (the frame of a decision of the
// seat's own observed, its frame at the other seat's decision skipped, a decision with no frame of
// the seat left out: Play's live match holds one seat's own decisions only) and applies the plans the
// match recorded (PlanRows: per seat the plan step's row at its decision), so the state is the one
// `rmfeat --plan --plan-policy log:` rebuilds. A recorded row that does not fit its frame (no plan
// point there, a row past its candidates) sets no plan, as build_match_plans (plans.h) reports it.
//
// The walk is lazy and kept: at() walks the seat's frames up to the decision asked and keeps both
// states of every decision of the seat's own on the way, the one before its plan step (what
// featurize_plan_step reads: the frame observed, no row chosen) and the one after it (what
// featurize_seat reads). The Replay evaluator's thread holds one over the dump it reads
// (replay_evaluator.h), the UI one over the Match (Attribution's units, the Tokens tool).

namespace rmwork {

// Per seat the recorded plan steps: the match's decision index → the row chosen (0 no plan).
using PlanRows = std::array<std::map<size_t, int64_t>, 2>;

// A match's seat frames as a PlanTrack reads them.
class PlanFrames {
    public:
        virtual ~PlanFrames() = default;
        virtual size_t decisions() const = 0;
        // The deciding seat of decision `i` (0 A, 1 B).
        virtual int decider(size_t i) const = 0;
        // Whether the match holds `seat`'s frame at decision `i`.
        virtual bool has(size_t i, int seat) const = 0;
        // That frame decoded; nullptr with `err`.
        virtual std::shared_ptr<const rmstate::DecodedFrame> frame(size_t i, int seat, std::string *err) = 0;
};

class PlanTrack {
    public:
        // Forgets the walk and takes the recorded plans.
        void reset(const PlanRows &rows);
        const PlanRows &rows() const { return rows_; }
        // Seat `seat`'s plan state at its own decision `decision`: before its plan step (`before`) or
        // after it. nullptr with `err` when the decision is not the seat's own, has no frame or a
        // frame on the way does not decode.
        const featurize::PlanState *at(const featurize::FeatureSpec &spec, PlanFrames *frames, size_t decision,
            int seat, bool before, std::string *err);
        // Frames read by the walks so far.
        size_t walked() const { return walked_; }

    private:
        struct Snap {
                featurize::PlanState before, after;
        };
        struct Seat {
                size_t next = 0;  // the first decision not walked
                featurize::PlanState state;
                std::map<size_t, Snap> snaps;  // per decision of the seat's own
        };
        PlanRows rows_;
        std::array<Seat, 2> seats_;
        size_t walked_ = 0;
};

}  // namespace rmwork

#endif /* RMWORK_PLAN_TRACK_H */
