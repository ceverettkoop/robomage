#ifndef ACTOR_NN_AGENT_H
#define ACTOR_NN_AGENT_H

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "../agents/agent.h"
#include "../featurize/featurizer.h"
#include "../featurize/setup.h"
#include "evaluator.h"

// ── The nn: agent: featurize the seat's frame, evaluate, choose a menu row ──────────────────
//
// docs/featurizer.md §6. Specs (agents/agent.h; registered by the actor binary,
// bin/<config>/robomage_nn, with register_nn_agent):
//
//   nn:<model>[:<key>=<value>…]            evaluate in process
//   nn:remote:<endpoint>[:<key>=<value>…]  evaluate on an inference server at the Unix socket
//                                          <endpoint> (remote_evaluator.h,
//                                          docs/inference_protocol.md: rmserve, or a
//                                          training run's GPU server)
//
//   <model>      a TorchScript (.ts.pt) or AOTInductor (.pt2) export of the network contract
//                (evaluator.h), relative to the engine's working directory (bin/)
//   temp=<t>     sampling temperature, t > 0 (default 1): row a with probability
//                softmax(logits / t)[a], drawn with the agents' shared generator (agents/agent.h:
//                random.choices on the probabilities), so a game replays from its seed
//   thresh=<p>   DeepNash's thresholding, 0 <= p < 1 (default 0, off): the rows whose probability
//                (after temperature) is below p are dropped and the rest renormalised; when every
//                row is below p none is dropped (agents/policy_projection.h threshold_policy)
//   disc=<n>     DeepNash's discretisation, n >= 0 (default 0, off): the probabilities (after
//                temperature and thresh=) rounded to multiples of 1/n that sum to 1, the most
//                probable row keeping the largest share (policy_projection.h discretize_policy)
//   argmax       take the row of the largest logit, no draw; rows within 1e-5 (absolute plus
//                relative) of it tie and the first is taken, so the float drift between two
//                exports of one model does not reorder rows that are equal in exact arithmetic;
//                thresh= and disc= leave its one-hot distribution as it is
//   dump=<file>  write every decision this agent featurized, at process exit, as one RMTB tensors
//                file (featurizer.h tensors_file): rmfeat --featurize over a --rmstate-dump of a
//                --replay of the game's decision log writes the same bytes for this seat
//   evals=<file> write every evaluation this agent received, at process exit, as one RMTB file of
//                kind `evaluations` (policy [P] ids, version [D, P], value [D, P], logits and
//                log_pi [ΣA, P] over each decision's menu rows, menu_offsets [D + 1]), with the
//                behaviour distribution it chose from (mu [ΣA], f32) and the row it took (chosen [D])
//   stats        at process exit, an NN-STATS: line (decisions, seconds featurizing and
//                evaluating, the model, the hot reloads; remote: requests, the server's compute
//                time attributed to them and the mean server batch; under --feature-plan the plan
//                steps, the plans made and how they ended: plan_steps= plans= and one
//                plans_<outcome>= per featurize::PlanOutcome, a plan still in force at the end
//                counted dropped) on stdout
//
// and for nn:remote: only
//
//   policies=<id>[,<id>…]  the server's policies to evaluate on every decision (default 0); the
//                agent samples from the first, the others' logits and log π come with it
//   timeout=<s>  the longest wait for the server's answer, seconds (default 60)
//   shm=<MiB>    the shared region's request area (default 32)
//
// An unknown key or a bad value fails loudly. The featurizer's inputs come from the engine in
// process (the whole-vocab CARDS frame and the committed text table:
// state_format/cards_file.h load_engine_featurization, the same bytes robomage --cards-frame
// writes and rmfeat reads), once, before the match; an in-process model is refused unless its
// spec_hash, vocab_hash and text_model are theirs (check_model), a server refuses the handshake
// unless every requested policy's are. At each decision (a sideboarding one like any other) the
// agent reads nothing but the seat's decoded STATE frames (under --feature-history every frame of
// its seat feeds its event history, observe()): featurize_seat on the decision's frame, one
// evaluation (a batch of one), the distribution over the menu rows (softmax(logits / temp), then thresh=, then
// disc=; or argmax's one-hot), a row drawn from it. It keeps that exact distribution over every
// menu row, the sampled policy's version, every policy's evaluation and the tensors it featurized
// (last_behaviour, for the trajectory writer). A menu of one row is taken with no
// draw.
//
// The plan input (docs/featurizer.md §3.8): the agent's featurizer takes the engine's feature
// options, so --feature-plan on the engine's command line turns it on, and a model is then refused
// unless its export was built over tables exported with the plan input (the spec_hash differs:
// check_model, or the server's handshake), as --feature-history is. Under it the agent keeps a
// featurize::PlanState for its seat and match, fed every frame its event history is (observe()).
// At a plan point of a decision it decides (plan(), called by the driver after observe and before
// decide, never under a --play / --actions script) it first takes the plan step: featurize_plan_step,
// one evaluation, a row drawn from the plan step's distribution exactly as an action's (temp=,
// thresh=, disc=, argmax, the shared generator), set_plan; then the decision is featurized with
// that plan in force. Its reply is noted to the plan state (how the plan ends, for stats). The plan
// steps are not in dump= or evals= (the episodes hold them); without the option nothing of this
// runs and no draw is added.
//
// Any featurizer or evaluator failure (for nn:remote:, the server refusing, erring, going
// away or not answering) ends the run as a fatal error naming the model or endpoint, never a
// default action.
//
// Hot reload (an actor's matches, agents/actor.h): before each match the agent plays
// (begin_match), an in-process model whose file changed since it was loaded (its modification
// time, size, inode or device) is loaded again and checked like the first time; a file that does
// not load is a fatal error. The new model's policy_version is what the match's decisions record.
// A remote policy is versioned by its server, response by response.

namespace actor {

// What identifies a model file's contents for the hot reload: its stat fields.
struct ModelStamp {
        bool ok = false;  // the file could be stat'ed
        int64_t mtime_ns = 0, size = 0;
        uint64_t ino = 0, dev = 0;
        bool operator==(const ModelStamp &o) const {
            return ok == o.ok && mtime_ns == o.mtime_ns && size == o.size && ino == o.ino && dev == o.dev;
        }
};

// The stamp of the file at `path` (ok false when it cannot be stat'ed).
ModelStamp model_stamp(const std::string &path);

struct NnOptions {
        std::string model;   // in process
        std::string remote;  // nn:remote:'s endpoint ("" in process)
        double temp = 1.0;
        double thresh = 0;  // thresh=; 0 is off
        int disc = 0;       // disc=; 0 is off
        bool argmax = false;
        std::string dump, evals;
        bool stats = false;
        std::vector<uint32_t> policies{0};
        double timeout = 60;
        size_t shm_mib = 32;
};

class NnAgent : public agents::Agent {
    public:
        // `stamp`: the model file's, taken before it was loaded (in process).
        NnAgent(NnOptions opt, agents::PyRandom *rng, std::unique_ptr<featurize::Featurization> f,
            std::unique_ptr<Evaluator> evaluator, ModelStamp stamp = ModelStamp());
        int decide(const agents::Decision &d) override;
        // Under --feature-history / --feature-plan: the seat's frame into its event history and
        // plan state (cleared each match).
        void observe(const agents::Decision &d) override;
        // Under --feature-plan at a plan point: the plan step (header comment).
        const agents::PlanChoice *plan(const agents::Decision &d) override;
        // The hot reload (above).
        bool begin_match(std::string *err) override;
        std::string label() const override { return "nn"; }
        const agents::Behaviour *last_behaviour() const override { return have_behaviour_ ? &behaviour_ : nullptr; }
        const NnOptions &options() const { return opt_; }
        // The dump file and the stats line (at process exit).
        void finish();
        // Parses the spec's arguments (after "nn:"); false with `err`.
        static bool parse_options(const std::string &args, NnOptions *out, std::string *err);

    private:
        // The distribution over the menu rows the choice is drawn from (temperature, thresh=,
        // disc=; argmax's one-hot), into `mu`.
        void distribution(const std::vector<float> &logits, std::vector<double> *mu) const;
        int choose(const std::vector<double> &mu);
        // `b`'s version and every policy's evaluation from evals_[0].
        void record_evaluation(agents::Behaviour *b) const;
        // A plan that ended (its outcome) into the stats tally.
        void tally_plan_end(featurize::PlanOutcome o);
        // The evals= file of evaluated_.
        featurize::RmtbFile evaluations_file() const;
        // The options after the model or endpoint (parts[first …]).
        static bool parse_keys(const std::vector<std::string> &parts, size_t first, NnOptions *out, std::string *err);

        NnOptions opt_;
        agents::PyRandom *rng_;
        std::unique_ptr<featurize::Featurization> featurization_;
        std::unique_ptr<Evaluator> evaluator_;
        featurize::Tensors tensors_;
        featurize::EventHistory history_;
        featurize::PlanState plan_;
        featurize::Tensors plan_tensors_;
        agents::PlanChoice plan_choice_;
        size_t plan_steps_ = 0, plans_ = 0;
        size_t plan_outcomes_[featurize::PLAN_OUTCOMES] = {};
        std::vector<Evaluation> evals_;
        agents::Behaviour behaviour_;
        bool have_behaviour_ = false;
        std::vector<featurize::Tensors> dumped_;
        std::vector<Evaluation> evaluated_;
        std::vector<double> evaluated_mu_;     // evals=: each decision's behaviour_.mu, in order
        std::vector<int64_t> evaluated_rows_;  // evals=: each decision's row
        ModelStamp stamp_;
        size_t reloads_ = 0;
        int seat_ = -1;
        size_t decisions_ = 0;
        double featurize_s_ = 0, evaluate_s_ = 0;
};

// Adds the nn: kind to make_agent (agents/agent.h).
void register_nn_agent();

}  // namespace actor

#endif /* ACTOR_NN_AGENT_H */
