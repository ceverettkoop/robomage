#include "plan_track.h"

namespace rmwork {

void PlanTrack::reset(const PlanRows &rows) {
    rows_ = rows;
    seats_ = {};
    walked_ = 0;
}

const featurize::PlanState *PlanTrack::at(
    const featurize::FeatureSpec &spec, PlanFrames *frames, size_t decision, int seat, bool before, std::string *err) {
    if (seat < 0 || seat > 1 || decision >= frames->decisions() || frames->decider(decision) != seat ||
        !frames->has(decision, seat)) {
        *err = "decision " + std::to_string(decision + 1) + " is no decision of " + (seat == 1 ? "seat B" : "seat A") +
               " with a frame";
        return nullptr;
    }
    Seat &s = seats_[static_cast<size_t>(seat)];
    for (; s.next <= decision; ++s.next) {
        const size_t i = s.next;
        if (!frames->has(i, seat)) continue;
        const std::shared_ptr<const rmstate::DecodedFrame> frame = frames->frame(i, seat, err);
        if (!frame) {
            *err = "the plan state: decision " + std::to_string(i + 1) + ": " + *err;
            return nullptr;
        }
        ++walked_;
        if (frames->decider(i) != seat) {
            s.state.skip(spec, *frame);
            continue;
        }
        s.state.observe(spec, *frame);
        Snap snap;
        snap.before = s.state;
        const auto row = rows_[static_cast<size_t>(seat)].find(i);
        if (row != rows_[static_cast<size_t>(seat)].end() && row->second >= 0 && s.state.plan_point()) {
            featurize::PlanState chosen = s.state;
            std::string why;
            if (chosen.set_plan(static_cast<size_t>(row->second), &why)) s.state = chosen;
        }
        snap.after = s.state;
        s.snaps[i] = std::move(snap);
    }
    const auto it = s.snaps.find(decision);
    if (it == s.snaps.end()) {
        *err = "decision " + std::to_string(decision + 1) + " has no plan state";
        return nullptr;
    }
    return before ? &it->second.before : &it->second.after;
}

}  // namespace rmwork
