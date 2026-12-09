#ifndef RMWORK_REEVALUATION_H
#define RMWORK_REEVALUATION_H

#include <array>
#include <cstdint>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "eval_cache.h"
#include "evaluations.h"
#include "match.h"
#include "replay_evaluator.h"
#include "settings.h"

// ── Re-evaluation: a recorded match's decisions evaluated again with the served policies ─────────
//
// Each chosen served policy evaluates each chosen seat's decisions in that seat's own frame (the
// deciding seat's frame, which carries the menu; sideboarding decisions too) through the Replay
// evaluator (replay_evaluator.h). Per (policy, seat) the result is merged into the match's
// evaluations (merge_evaluations: the decisions' episode steps, a step of its own where a decision
// has none) under the policy's re-evaluated id (evaluations.h: "re p0"), beside the recorded ones,
// so the Value Graph, Swings and seat disagreement, the Inspector, Choices, the Model's Read and the
// status bar read it as they read an episode's. What a viewer sees is unchanged: a seat view the
// evaluations of its own decisions, the omniscient view both seats'.
//
// The spec (docs/featurizer.md §3.8). A served policy whose export is on the plan input's spec
// (ServedPolicy::plan, model_spec.h) is evaluated on that spec, with the plans the match recorded (the
// log's PLAN annotations, the episodes' plan steps): the evaluator walks each seat's plan state as the
// engine's nn: agent held it, so the same model served again returns the recorded evaluations. Such a
// policy is also evaluated at every plan point of the seat, over the plan rows, before the recorded
// row is applied; those are merged as the plan points' evaluations (merge_plan_evaluation, plans.h:
// MatchPlans::points), read where the plan step is shown. A match with no recorded plan is evaluated
// with no plan ever in force, at each of the seat's plan points too (the policy's plan there, though
// none was made). A plain policy is evaluated as before whatever the log records. Policies of the two
// specs go in jobs of their own (a connection serves one spec).
//
// The cache (eval_cache.h) is read first: an entry that fits the match is merged at once, with no
// server needed. What is missing is evaluated, one evaluator job per seat and spec with that seat's
// missing policies. When entries came from the cache and the server is to be asked, a job of no items
// per spec (a handshake, ahead of the others) compares the versions the server serves with the
// entries', and a stale entry is evaluated again.
// A seat job's results are written to the cache and merged when the whole job has returned, so a
// cancelled or failed re-evaluation leaves neither a partial entry nor a partial series.
//
// A series is removed with remove_reevaluation: the policy's records at every decision and plan point,
// and the cache entries it was read from or written to (Match::reeval_entries).

namespace rmwork {

// A served policy: its id on the server (rmserve's --policy ID=MODEL) and the model it serves.
struct ServedPolicy {
        uint32_t id = 0;
        std::string model;  // as Settings → Models names it (a file, or `<archive>.zip!<member>`)
        bool plan = false;  // its export is on the plan input's spec (model_spec.h)
};

// Settings → Models' policies with a numeric id (the ones rmserve serves), in their order.
std::vector<ServedPolicy> served_policies(const ModelSettings &m);

// Sets policy `id`'s record at each listed decision (its index, the record; the record's id is set
// to `id`), replacing the policy's record there; a decision with no episode step gets one (seat its
// deciding seat, file REEVAL_STEP_FILE, evaluations.h). Bumps Match::evaluations_changed.
void merge_evaluations(
    Match *m, int64_t id, const std::vector<std::pair<size_t, featurize::PolicyEvalRecord>> &records);

// The re-evaluated policy ids the match holds a record of (decisions or plan points), ascending.
std::vector<int64_t> reevaluated_series(const Match &m);
// Removes re-evaluated policy `id`'s series: its records at every decision and plan point (an episode
// step made for re-evaluations alone and left with none is detached from its decision) and the cache
// entries it came from; the number of entries deleted. Bumps Match::evaluations_changed.
size_t remove_reevaluation(Match *m, int64_t id);

// How a match's re-evaluated series compare with its recorded ones (`rmwork --reeval-report`): per
// re-evaluated policy and recorded policy, per seat, the decisions both evaluated over the same rows and
// the largest absolute difference of their V and of their log π (rows both below e^-30 left out), then the
// same over the plan steps both evaluated; a line per pair, and "REEVAL-MAX <largest difference>" last.
// The same model served again reproduces its recorded evaluations: every difference is float noise.
std::string reevaluation_report(const Match &m);

struct ReevalRequest {
        std::vector<ServedPolicy> policies;
        std::array<bool, 2> seats{{true, true}};
        std::string cache_root;  // eval_cache_root() unless a check names another
        // The engine whose cards file gives the evaluator's inputs (ReplayEvaluator::Config::engine): part
        // of the cache key. "": the engine that replayed the match.
        std::string engine;
        // False: the cache alone (no server is there): what it lacks stays missing.
        bool use_server = true;
        int priority = 0;  // the evaluator jobs'
};

class Reevaluation {
    public:
        enum class State {
            IDLE,
            RUNNING,
            DONE,       // everything asked for is merged
            CANCELLED,  // nothing more was merged after the cache
            FAILED      // error(): a job failed (no_server(): no socket at the configured path)
        };
        Reevaluation() = default;
        Reevaluation(const Reevaluation &) = delete;
        Reevaluation &operator=(const Reevaluation &) = delete;
        ~Reevaluation();

        // Starts on `m` (a running re-evaluation cancelled first): the cache's fitting entries merged
        // now, the rest submitted to `ev`. `m` must not be Play's live match.
        void start(Match *m, ReplayEvaluator *ev, const ReevalRequest &r);
        // Takes what the jobs returned; a finished seat job's records written to the cache and merged
        // into `m`. A match other than the one started on cancels it. Call it every frame.
        void poll(Match *m);
        void cancel();
        State state() const { return state_; }
        bool running() const { return state_ == State::RUNNING; }
        const std::string &error() const { return error_; }
        bool no_server() const { return no_server_; }
        // Decisions evaluated of those to evaluate, over the seat jobs (-1 while only verifying).
        double fraction() const;
        // "Re-evaluating: 120 of 549 decisions", "Re-evaluation: checking the cached versions".
        std::string phase() const;
        // What it did: "Re-evaluated with re p0 v12, re p1 v3 (A, B): 2 from the cache, 2 evaluated".
        std::string summary() const;
        // Per (policy, seat) whether it came from the cache (true) or the server (false), once merged.
        const std::map<std::pair<uint32_t, int>, bool> &merged() const { return merged_; }

    private:
        struct PointRecord {
                size_t index = 0;
                std::vector<featurize::PlanCandidate> candidates;
                featurize::PolicyEvalRecord record;
        };
        struct SeatJob {
                int seat = 0;
                bool plan = false;
                uint64_t id = 0;
                std::vector<ServedPolicy> policies;
                std::vector<std::vector<std::pair<size_t, featurize::PolicyEvalRecord>>> records;  // per policy
                std::vector<std::vector<PointRecord>> points;                                      // per policy
                size_t total = 0;  // the seat's decisions
                size_t items = 0;  // the job's items (a plan job's: a plan point item per decision too)
        };
        struct Verify {
                uint64_t id = 0;
                std::vector<ServedPolicy> policies;  // in the job's order
        };
        void submit_seat(int seat, bool plan, const std::vector<ServedPolicy> &policies);
        void finish_seat(Match *m, SeatJob *j);
        void finish_verify(Verify *v);
        void merge_entry(Match *m, const ServedPolicy &p, const CachedEvals &c, const std::string &path);
        size_t decisions_done(const SeatJob &j) const;
        bool verifying() const;
        void end(State s);

        ReplayEvaluator *ev_ = nullptr;
        const Match *match_ = nullptr;
        std::string dump_;
        std::shared_ptr<const EvalSource> source_;
        ReevalRequest req_;
        State state_ = State::IDLE;
        std::string error_;
        bool no_server_ = false;
        std::vector<SeatJob> jobs_;
        std::string engine_;          // engine_identity_text of the request's engine
        uint64_t plans_hash_ = 0;     // plan_rows_hash of the source's recorded plans
        std::vector<Verify> verify_;  // the version checks' jobs (one per spec), id 0 once returned
        // What the cache gave, per (policy, seat): its version, to compare with the server's.
        std::map<std::pair<uint32_t, int>, uint64_t> cached_;
        std::map<std::pair<uint32_t, int>, bool> merged_;
        std::map<uint32_t, uint64_t> versions_;  // per policy the version merged
        std::vector<std::string> notes_;         // cache entries not written
};

}  // namespace rmwork

#endif /* RMWORK_REEVALUATION_H */
