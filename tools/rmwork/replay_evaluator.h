#ifndef RMWORK_REPLAY_EVALUATOR_H
#define RMWORK_REPLAY_EVALUATOR_H

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "../../src/featurize/episode.h"
#include "../../src/featurize/featurizer.h"
#include "../../src/featurize/setup.h"
#include "match.h"
#include "plan_track.h"

// ── The Replay evaluator: a recorded match's seat frames evaluated through the inference server ──
//
// One thread, shared by every client in Replay: re-evaluation (reevaluation.h) and Attribution
// (docs/workbench.md §8.1). A client submits a job: a match's frames (EvalSource, copied from
// the Match so the thread never touches the Match the UI holds), the served policies to evaluate
// with (rmserve's numeric --policy ids, in order), a priority, and its items: (decision, seat)
// pairs, each with an optional change to the decision's tensors (Attribution's perturbations).
//
// For each item the thread reads that seat's own STATE frame at the decision from the dump and
// featurizes it with featurize_seat (the actor entry point, which refuses the omniscient frame: the
// omniscient viewer's frames are never read), applies the item's change to a copy of the tensors,
// and evaluates it. Items go to the server in requests no larger than the server's batch (its
// WELCOME's max_batch, at most Config::batch_cap) whose tensors fit the request area. Between
// requests the thread takes the queued job of the highest priority (equal priorities in the order
// submitted), so a higher-priority job overtakes a long one at its next request. Results are
// handed back per request (take()), so a client can show them as they arrive.
//
// The spec (docs/featurizer.md §3.8): a job says whether its policies are on the plan input's spec
// (EvalJob::plan; a model's spec is its export's tables', model_spec.h). A plain job featurizes as
// above. A plan job featurizes with the seat's plan state at the decision (plan_track.h: the seat's
// frames observed and skipped in order, with the plans the match recorded, EvalSource::plan_rows), so a
// decision's tensors are those the engine's nn: agent saw; in a match with no recorded plan no plan is
// ever in force. A plan job's item may also be a plan step (EvalWhat): the decision's frame featurized
// with featurize_plan_step (the plan_option rows in place of the menu), evaluated before the recorded
// row is applied; the result carries the plan point's candidates. A PLAN_POINT item is the plan step
// when the decision is a plan point of the seat and is skipped (no request, a result marked `skipped`)
// when it is not, so a client need not know the plan points beforehand.
//
// The featurizer's inputs (eval_connection.h: the engine's cards file and the oracle-text table) are
// loaded once per engine binary (its path and modification time) and working directory, per spec when a
// job first needs it (the cards file written once, the plan spec's inputs read from it); a job of
// `load_only` loads its spec's inputs and asks nothing of a server (the Tokens tool with no server).
// One connection is kept, to one spec's policies (a handshake names one spec hash, docs/inference_protocol.md
// §3): it is made again when a job asks for other policies or the other spec, the configuration changed,
// or a request on a kept connection fails (the server was restarted: the request is sent once more on
// the new one). A job of no items always makes a fresh handshake, so its versions are those the server
// serves now. The last few decisions' featurized tensors are kept (an LRU keyed by decision, seat, spec
// and plan step), so a client changing one decision many ways featurizes it once. A source of the same
// dump and recorded plans as the one open (a later copy of a live match's, grown) keeps the open dump,
// the LRU and the plan walk.
//
// Failures fail the job they happen in, never the evaluator: no socket at the configured path
// (`no_server`), the inputs not loading, a refused handshake (a policy not served, a spec hash or
// tables mismatch: a policy served on the other spec than the job's is refused by its spec hash, and the
// error says which spec the job featurized for), the server going away or a failing request (the
// connection is dropped and the next job connects again), a frame that does not decode or featurize, a
// PLAN_STEP item at no plan point. Cancelling a job drops its items not yet sent; a request in flight
// finishes and its results are still handed back.

namespace rmwork {

// A match's frames as the evaluator's thread reads them.
struct EvalSource {
        std::string dump_path;
        uint64_t log_hash = 0;
        std::array<std::vector<FrameRef>, 2> match_frames;  // per seat its once-per-match frames, in dump order
        std::vector<std::array<FrameRef, 2>> frames;        // per decision the seats' STATE frames
        std::vector<int8_t> deciders;                       // per decision its deciding seat (0 A, 1 B)
        PlanRows plan_rows;                                 // the recorded plan steps (recorded_plan_rows, plans.h)
};
// `m`'s source: of Play's live match only the human seat's frames so far (its stream file, which
// grows; the other seat's decisions have no frame and an item naming one fails its job).
std::shared_ptr<const EvalSource> eval_source(const Match &m);

// What of a decision an item evaluates (the header comment).
enum class EvalWhat : uint8_t {
    DECISION,   // the decision over its menu rows
    PLAN_STEP,  // its plan step over the plan rows (a plan job; the decision must be a plan point)
    PLAN_POINT  // the plan step when the decision is a plan point, else skipped
};

struct EvalItem {
        size_t decision = 0;  // the match's decision index
        int seat = 0;         // whose frame: 0 A, 1 B
        // A change to the featurized decision before it is evaluated (run on the evaluator's thread,
        // on a copy); empty for the decision as featurized. False with `err` fails the job.
        std::function<bool(featurize::Tensors *, std::string *)> change;
        EvalWhat what = EvalWhat::DECISION;
};

struct EvalJob {
        std::shared_ptr<const EvalSource> source;
        std::vector<uint32_t> policies;  // served ids, in order (non-empty)
        int priority = 0;                // higher first
        bool plan = false;               // the policies are on the plan input's spec
        // Only loads the inputs of the job's spec (features()): no source, policies or server needed.
        bool load_only = false;
        // Evaluated in this order; none: the job only connects (its status then names the versions).
        std::vector<EvalItem> items;
};

struct EvalResult {
        size_t item = 0;  // the job's item
        size_t decision = 0;
        int seat = 0;
        EvalWhat what = EvalWhat::DECISION;                 // PLAN_STEP for a PLAN_POINT item's too
        bool skipped = false;                               // a PLAN_POINT item at no plan point: no policies
        std::vector<featurize::PlanCandidate> candidates;   // a plan step's (its rows: no plan, then these)
        std::vector<featurize::PolicyEvalRecord> policies;  // per job policy in order, `id` the served id
};

struct EvalJobStatus {
        enum class State {
            QUEUED,
            RUNNING,
            DONE,
            CANCELLED,
            FAILED,
            UNKNOWN  // no such job (never submitted, or forgotten)
        };
        State state = State::UNKNOWN;
        size_t done = 0, total = 0;      // items evaluated (or dropped by a cancel: not counted), items
        std::string error;               // FAILED: why
        bool no_server = false;          // FAILED because no socket is at the configured path
        std::vector<uint64_t> versions;  // per job policy the version the server named, once connected
        bool finished() const { return state == State::DONE || state == State::CANCELLED || state == State::FAILED; }
};

class ReplayEvaluator {
    public:
        struct Config {
                std::string socket;      // the inference server's
                std::string engine;      // writes the cards file
                std::string workdir;     // the engine's working directory (its resources/)
                std::string cards_path;  // where the cards file goes
                double timeout_s = 60;   // the longest wait for the handshake or a request
                size_t batch_cap = 64;   // the largest request (also when the server names no max_batch)
                std::string client = "rmwork Replay evaluator";
        };
        struct Stats {
                size_t requests = 0;    // requests answered
                size_t decisions = 0;   // decisions in them
                size_t largest = 0;     // the largest request's decisions
                size_t featurized = 0;  // frames featurized (an LRU hit is not one)
                size_t max_batch = 0;   // the connected server's
        };

        ReplayEvaluator();
        ReplayEvaluator(const ReplayEvaluator &) = delete;
        ReplayEvaluator &operator=(const ReplayEvaluator &) = delete;
        ~ReplayEvaluator();

        // The server and the featurizer's inputs for jobs from now on (the connection is made again at
        // the next job when they changed).
        void configure(const Config &c);
        // Queues `job` (starting the thread); its id (> 0).
        uint64_t submit(EvalJob job);
        // Drops the job's items not yet sent; CANCELLED once a request in flight returns.
        void cancel(uint64_t job);
        EvalJobStatus status(uint64_t job) const;
        // The job's results not taken before, in the order evaluated.
        std::vector<EvalResult> take(uint64_t job);
        // Forgets a job (cancelling it first): its status becomes UNKNOWN.
        void forget(uint64_t job);
        // A job is queued or running.
        bool busy() const;
        Stats stats() const;
        // Stops the thread (a request in flight is waited for) and drops the connection.
        void stop();
        // The featurizer's inputs of the plain spec or the plan input's that the thread loaded (nullptr
        // before a job loaded them): what a client featurizes a frame with to read the same tensors the
        // thread evaluates (Attribution's units, the Tokens tool).
        std::shared_ptr<const featurize::Featurization> features(bool plan = false) const;
        // Queues a load_only job for the spec unless its inputs are loaded or one is queued; its id (0 none).
        uint64_t load_features(bool plan);

    private:
        struct JobState;
        struct Thread;
        void run();
        std::shared_ptr<JobState> next_job();
        // One request of `j`'s next items (or only its connection, for a job of none); the job ends
        // when its last item returns, it fails or it was cancelled.
        void step(const std::shared_ptr<JobState> &j);
        void fail(const std::shared_ptr<JobState> &j, const std::string &why, bool no_server);

        mutable std::mutex mu_;
        std::condition_variable cv_;
        std::thread thread_;
        std::atomic<bool> stop_{false};
        Config config_;
        unsigned config_gen_ = 0;
        uint64_t next_id_ = 1;
        std::map<uint64_t, std::shared_ptr<JobState>> jobs_;
        Stats stats_;
        std::array<std::shared_ptr<const featurize::Featurization>, 2> features_;  // the thread's, per spec
        std::array<uint64_t, 2> load_jobs_{{0, 0}};                                // load_features' jobs
        std::unique_ptr<Thread> t_;                                 // what the thread owns
};

}  // namespace rmwork

#endif /* RMWORK_REPLAY_EVALUATOR_H */
