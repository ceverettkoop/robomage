#ifndef RMWORK_PLANS_H
#define RMWORK_PLANS_H

#include <array>
#include <string>
#include <vector>

#include "../../src/featurize/setup.h"
#include "match.h"
#include "plan_track.h"
#include "table_model.h"

// ── The plan input's plans in a recorded match (docs/featurizer.md §3.8, docs/workbench.md §9) ───────
//
// An nn: seat whose model has the plan input takes a plan step before the decision at each of its
// plan points; the decision log records it as a PLAN annotation (rmlog.h) and its episode as a step
// of its own (plan_step 1, kept in MatchPlans::episode_steps by join_episode). Neither says which
// plan was in force at a later decision or how it ended, so build_match_plans derives them from the
// frames with the featurizer's own plan state (featurize::PlanState, the one the engine and the nn:
// agent keep): per seat, the seat's frames at its own decisions observed and its other frames skipped
// (PlanState::skip), in decision order, as the engine's own frames give it; at the seat's decision
// with a plan step (the log's annotation, else the episode's) its row set as the plan in force,
// checked against the plan point and its candidates; the seat's reply noted (a cast of the reserved
// card). An annotation and an episode's plan step of the same key that disagree, or one at no plan
// point of the seat, is a problem (MatchPlans::problems) and sets no plan.
//
// Per decision (DecisionPlans): the plan step before it, each seat's plan in force, the reserved card's
// handle in each viewer that sees that seat's hand (the seat's own frame; the omniscient frame through
// map_handles, attribution.h; never the opponent's), and the deciding seat's menu rows' reserve margins
// under its plan (featurize::reserve_margins: the featurizer's numbers, before signed_log1p).
//
// The logs: the omniscient log is the engine's narrative, which under --feature-plan (the replay's
// argument for a log with annotations, replay_arguments in replay_cache.h) holds the engine's plan lines; they are
// marked LogLine::Kind::PLAN. Each seat's own log gets its own plans' lines, worded as the engine's,
// at the plan step's decision and at the decision whose frame showed the end (a plan the game's end
// dropped, at the game's last decision). When the narrative holds none (a match whose plan steps come
// from episodes alone) the omniscient log gets the derived lines too.

namespace rmwork {

// The featurizer's inputs with the plan input (the engine's cards file and the oracle-text table,
// eval_connection.h), loaded for build_match_plans; `cards_path` is where the cards file goes.
bool load_plan_features(const std::string &engine, const std::string &workdir, const std::string &cards_path,
    featurize::Featurization *out, std::string *err);

// Builds m->plans (MatchPlans::steps, plans, at) from the log's annotations, the joined episodes'
// plan steps and every seat frame, with `f` (its spec on the plan input, built from the schema of the
// engine that wrote the dump), and adds the plan lines to the logs. False with `err` (also
// MatchPlans::error) when `f` has no plan input, its schema is not the dump's or a frame does not decode.
bool build_match_plans(Match *m, const featurize::Featurization &f, std::string *err);

// The plans the match recorded, as a plan track applies them (plan_track.h): per seat the row of each
// plan step that was set on the seat's plan state (PlanStepInfo::applied). A match whose plans were not
// built (MatchPlans::error) gives the log's annotations and the episodes' plan steps by their decision keys.
PlanRows recorded_plan_rows(const Match &m);

// A Match's seat frames for a plan track (Match::frame).
class MatchPlanFrames : public PlanFrames {
    public:
        explicit MatchPlanFrames(const Match &m) : m_(m) {}
        size_t decisions() const override { return m_.decisions.size(); }
        int decider(size_t i) const override { return m_.decisions[i].decider; }
        bool has(size_t i, int seat) const override {
            return m_.decisions[i].frames[static_cast<size_t>(seat)].valid();
        }
        std::shared_ptr<const rmstate::DecodedFrame> frame(size_t i, int seat, std::string *err) override {
            return m_.frame(i, seat, err);
        }

    private:
        const Match &m_;
};

// How a plan ended, worded as the engine's narrative: "cast at the opponent's end step", "dropped at
// the next main phase", …; "" while it is in force.
std::string plan_outcome_text(const PlanInfo &p);
// "Player A plans to keep mana for Brainstorm." / "Player A's plan for Brainstorm ends: <how>."
std::string plan_made_line(const Match &m, const PlanInfo &p);
std::string plan_ended_line(const Match &m, const PlanInfo &p);
// The card's name as seat `seat`'s CARDS frame gives it ("#<id>" when it gives none).
std::string plan_card_name(const Match &m, int seat, int64_t card);
// The decision index the plan's end line belongs to (its game's last decision for a plan the game's
// end dropped; the match's last for one in force at the end), -1 while in force at a live match's end.
long plan_end_decision(const Match &m, const PlanInfo &p);

// "Plan in force: Brainstorm, since decision 12 (turn 5)" for seat `seat` at decision `index`, ""
// without one.
std::string plan_in_force_text(const Match &m, size_t index, int seat);
// The plan step's row text: "No plan", "Reserve Brainstorm".
std::string plan_row_text(const Match &m, const PlanStepInfo &s, size_t row);
// The same for a plan point's rows by its candidates.
std::string plan_row_text(
    const Match &m, int seat, const std::vector<featurize::PlanCandidate> &candidates, size_t row);

// The plan rows of decision `index` (no plan, then the candidates) when it has a recorded plan step or
// an evaluated plan point of its deciding seat; nullptr otherwise.
const std::vector<featurize::PlanCandidate> *plan_point_candidates(const Match &m, size_t index);
// Every evaluation of decision `index`'s plan step over its rows: the episode's recorded ones, then
// those that came after the match was built (MatchPlans::points). Empty when it has none.
std::vector<const featurize::PolicyEvalRecord *> plan_step_records(const Match &m, size_t index);
// The plan step's recorded row (the plan the seat made), -1 when none was recorded there.
int64_t plan_step_chosen(const Match &m, size_t index);
// Sets policy `id`'s record at the plan point of decision `index` (seat `seat`, its candidates),
// replacing the policy's record there. Bumps Match::evaluations_changed.
void merge_plan_evaluation(Match *m, size_t index, int seat, const std::vector<featurize::PlanCandidate> &candidates,
    int64_t id, const featurize::PolicyEvalRecord &record);

// What viewer `view` sees of decision `index`'s plans. A plan is its seat's own: a seat view sees
// only its own seat's plans, the omniscient view both seats'; the plan step (its candidates are hand
// cards) and a plan point's later evaluations are seen by the viewers that see the decision (the
// deciding seat, the omniscient viewer).
struct DecisionPlanView {
        const PlanStepInfo *step = nullptr;            // the plan step before the decision, when seen
        const EpisodePlanStep *episode = nullptr;      // its episode's step (μ, evaluations), when joined
        // The plan point's evaluations made after the match was built (a re-evaluation's, Model's Read's),
        // when seen; with no `step` the decision is a plan point at which no plan step was recorded.
        const PlanPointEvals *point = nullptr;
        int seat = -1;                                 // the plan step's or plan point's seat
        std::vector<std::string> step_rows;            // its rows' texts (plan_row_text)
        // Every evaluation over those rows, the recorded ones first (plan_step_records).
        std::vector<const featurize::PolicyEvalRecord *> records;
        std::array<std::string, 2> in_force;           // per seat seen: plan_in_force_text, "" none
        // The deciding seat's reserve margins per menu row and the mana each would spend (empty unless
        // a plan of the decider's is in force and the viewer sees the decision).
        std::vector<int32_t> margins;
        std::vector<uint32_t> spend;
        // Whether row `r` spends mana and leaves less than the reserved card needs.
        bool breaks(size_t r) const { return r < margins.size() && r < spend.size() && spend[r] > 0 && margins[r] < 0; }
        bool any() const { return step || point || !in_force[0].empty() || !in_force[1].empty(); }
};
DecisionPlanView decision_plan_view(const Match &m, size_t index, int view);
// Marks on `model` (viewer `view`'s Table at decision `index`): the reserved cards the viewer sees
// (TableObject::reserved; DecisionPlans::reserved, so never in the opponent's view) and the objects of
// the menu rows that break the decider's plan (TableObject::breaks_plan; the rows' links, when the
// viewer sees the decision).
void mark_table_plans(const Match &m, size_t index, int view, TableModel *model);
// " −2" style text of a margin ("+1", "0", "−3").
std::string margin_text(int32_t margin);

}  // namespace rmwork

#endif /* RMWORK_PLANS_H */
