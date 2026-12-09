#ifndef RMWORK_POLICY_COMPARE_H
#define RMWORK_POLICY_COMPARE_H

#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include "evaluations.h"
#include "match.h"

// ── Policy Compare's data: several policies' π and V against a reference (ImGui-free) ───────────
//
// docs/workbench.md §8.2. The policies are a match's evaluation series (evaluations.h: the
// episodes' recorded ones and the re-evaluated ones, reevaluation.h). Every evaluation of a decision
// is its deciding seat's, over that decision's menu rows, so the policies' π at a decision are over the
// same rows. What a viewer sees follows docs/workbench.md §1: a seat view the decisions its own seat decided, the
// omniscient view every decision.
//
// A plan step (the plan input, docs/workbench.md §9) is compared the same way over its plan rows ("no
// plan", then the candidates): the policies are those that evaluated it (the episode's recorded ones, a
// re-evaluation's with a policy on the plan input's spec, plans.h: plan_step_records), each with its π
// over the plan rows, its V, argmax plan and KL / TV against the reference. The plan steps the viewer
// sees are compared beside the decisions, never mixed into the decisions' agreement: a policy's plan
// agreement counts the plan steps both it and the reference evaluated and those where their argmax plans
// are one row; the ranked disagreements hold both, a plan step marked as one.
//
// At a decision each compared policy has its value (the deciding seat's scale), its π, its argmax
// (the first row of the largest π) and, against the reference, KL(ref‖p) = Σ π_ref (log π_ref − log π_p)
// in nats and TV = ½ Σ |π_ref − π_p|. Agreement counts the decisions both the reference and the policy
// evaluated, and those where their argmax rows are one row.

namespace rmwork {

enum class CompareMetric {
    KL,
    TV
};
// "KL", "TV".
const char *compare_metric_name(CompareMetric m);

// KL(p‖q) in nats over distributions given as log π of the same rows (a row of q's below e^-30 counts
// as e^-30, so a row p reaches and q all but excludes stays finite).
double kl_divergence(const std::vector<float> &log_p, const std::vector<float> &log_q);
// ½ Σ |p − q|.
double total_variation(const std::vector<float> &log_p, const std::vector<float> &log_q);
// Rows whose log π is within this (absolute, and relative to the largest) of the largest are tied: the
// nn: agent's argmax rule (src/actor/nn_agent.cpp), so two rows a policy weighs the same (two ways of
// casting one card) are one preference whatever the float drift between two evaluations.
inline constexpr double ARGMAX_TIE = 1e-5;
// The first row tied for the largest log π, -1 for none.
int argmax_row(const std::vector<float> &log_p);

// The policies viewer `view` can compare: those with a series of a seat it sees, ascending by id.
std::vector<int64_t> comparable_policies(const MatchValues &v, int view);
// The default reference: the last of `policies` (the highest id: a re-evaluated policy served last),
// -1 when there is none.
int64_t default_reference(const std::vector<int64_t> &policies);

// One policy at one decision.
struct PolicyAt {
        int64_t policy = 0;
        uint64_t version = 0;
        bool has = false;  // it evaluated the decision over its menu
        double value = 0;  // the deciding seat's scale
        std::vector<double> pi;
        int argmax = -1;
        // Against the reference (the reference itself: 0, 0, true); meaningful when `has`.
        double kl = 0, tv = 0;
        bool agrees = true;
};

struct DecisionCompare {
        size_t index = 0;  // the decision
        int seat = -1;     // its deciding seat
        int game = 0;
        bool sideboarding = false;
        int turn = 0;
        int chosen = -1;                // the decision log's reply when a row, else -1
        size_t rows = 0;                // the menu's rows
        std::vector<PolicyAt> at;       // per compared policy, in the comparison's order
        int ref = -1;                   // the reference's index in `at`
        double max_kl = 0, max_tv = 0;  // the largest of the other policies'
        bool differs = false;           // some other policy's argmax is not the reference's
        bool plan_step = false;         // the plan step before the decision: the rows are its plan rows
};

// The policies `policies` at decision `index` of `m` against `ref`; false when the decision has no
// episode step or the reference did not evaluate it over its menu.
bool compare_decision(
    const Match &m, size_t index, const std::vector<int64_t> &policies, int64_t ref, DecisionCompare *out);

// The same at the plan step before decision `index` (its plan rows, `chosen` the recorded plan's row);
// false when the decision has no evaluated plan step or the reference did not evaluate it.
bool compare_plan_step(
    const Match &m, size_t index, const std::vector<int64_t> &policies, int64_t ref, DecisionCompare *out);

struct Agreement {
        size_t n = 0, agree = 0;
        double kl = 0, tv = 0;  // sums over the n decisions
        double rate() const { return n ? static_cast<double>(agree) / static_cast<double>(n) : 0; }
        double mean_kl() const { return n ? kl / static_cast<double>(n) : 0; }
        double mean_tv() const { return n ? tv / static_cast<double>(n) : 0; }
        void add(const PolicyAt &p);
};

// A policy against the reference over the decisions the viewer sees.
struct PolicyAgreement {
        int64_t policy = 0;
        Agreement all;
        std::array<Agreement, 2> seat;
        std::vector<Agreement> bands;  // per MatchComparison::bands entry
        Agreement plan;                // over the plan steps (n − agree: where the argmax plan differs)
};

struct MatchComparison {
        const Match *match = nullptr;
        int view = VIEW_OMNI;
        std::vector<int64_t> policies;  // compared, in order (the reference among them)
        int64_t ref = -1;
        std::vector<DecisionCompare> decisions;  // the viewer's decisions the reference evaluated, in order
        std::vector<PolicyAgreement> agreement;  // per compared policy but the reference, in order
        std::vector<DecisionCompare> plan_steps;  // the viewer's plan steps the reference evaluated, in order
        std::vector<TurnBand> bands;             // the match's turn bands (evaluations.h)
        // The decision `index`'s entry, nullptr when it has none.
        const DecisionCompare *find(size_t index) const;
        // The plan step before decision `index`, nullptr when none is compared.
        const DecisionCompare *find_plan(size_t index) const;
        // The index of `policy` in `policies`, -1 when it is not compared.
        int position(int64_t policy) const;
        bool ready() const { return ref >= 0 && policies.size() >= 2; }
};

// `policies` (two or more, `ref` among them) compared over the decisions of `m` that `view` sees.
MatchComparison compare_match(const Match &m, int view, const std::vector<int64_t> &policies, int64_t ref);

struct RankedDecision {
        size_t index = 0;        // the decision
        bool plan_step = false;  // its plan step, not the decision
        int64_t policy = 0;      // the policy that diverges most there (among those ranked)
        double score = 0;    // its KL or TV
        double kl = 0, tv = 0;
        bool differs = false;  // its argmax is not the reference's
        int ref_argmax = -1, argmax = -1;
        double shift = 0;  // π_p(its argmax) − π_ref(that row)
};

// The decisions where `policy` (-1: every compared policy but the reference, each decision ranked by
// the one that diverges most) diverges most from the reference by `metric`, largest first (ties in
// decision order), only those where its argmax differs when `argmax_only`; at most `n`. The plan steps are
// ranked among the decisions (a plan step before its decision on a tie).
std::vector<RankedDecision> rank_disagreements(
    const MatchComparison &c, int64_t policy, CompareMetric metric, bool argmax_only, size_t n);

// "0.031" (KL and TV, three decimals; "<0.001" for a positive value below it).
std::string metric_text(double v);
// "87% (41/47)", "—" for none.
std::string agreement_text(const Agreement &a);

}  // namespace rmwork

#endif /* RMWORK_POLICY_COMPARE_H */
