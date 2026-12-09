#ifndef RMWORK_SELFTEST_PLAN_EVAL_H
#define RMWORK_SELFTEST_PLAN_EVAL_H

#include <string>

#include "app.h"
#include "selftest_plans.h"
#include "selftest_reevaluation.h"
#include "selftest_table.h"

// ── The evaluations' tools on the plan input's spec (docs/workbench.md §5, §8, §9) ──────────────
//
// --selftest-data, on the matches check_plans_data made (selftest_plans.h: an explore game, and the
// same game with PLAN annotations and its episodes' plan steps), with the stand-in RMIP server
// (selftest_fake_server.h: a policy's value and logits a function of the decision's tensors) serving
// two policies whose tables have the plan input and one whose tables have not:
//   - the Tokens tool with no server and no served policy: the annotated match read on the plan input's
//     spec (its plan token at a decision with a plan in force), nothing asked of a server;
//   - the re-evaluation: a connection per spec; every decision's value by a plan policy the stand-in's of
//     the seat's frame featurized with the seat's plan state as the recorded plans leave it (an
//     independent walk of the frames), by the plain policy that of the plain featurization, the two
//     differing where a plan is in force; every recorded plan step evaluated, its value that of the plan
//     step's tensors, π over its plan rows;
//   - the cache: an entry per policy and seat named by the featurization, the match reopened from it with
//     nothing evaluated, the plan steps' evaluations too;
//   - the plan view: the plan step's evaluations for the deciding seat and the omniscient viewer, none in
//     the opponent's view;
//   - Policy Compare: the plan steps compared beside the decisions (their KL and argmax against the
//     records), the plan agreement's counts, the ranked list's plan steps, a seat view only its own;
//   - Attribution: the plan token a unit of its own at a decision with a plan in force, the plan step
//     attributed over its plan rows (the unchanged evaluation the re-evaluation's);
//   - a series removed: its records, plan steps' evaluations and cache entries gone, the others kept,
//     through the Re-evaluate dialog too;
//   - the report (`--reeval-report`) of the match;
//   - the explore game (no plan recorded) by a plan policy: every plan point of each seat evaluated with
//     no plan in force, shown as a plan point with no row chosen.

//
// --selftest-evals with --plan-model (the reference policy over tables with the plan input), on the App's
// open match (an nn: self-play match of that model under --feature-plan, its episodes recording every
// decision's and plan step's evaluation): re-evaluated through rmserve serving the model, every decision's
// and every plan step's V and log π within 1e-5 of the episode's, for both seats; Policy Compare's plan
// agreement of the recorded and the re-evaluated policy complete; a plan step attributed through rmserve,
// its unchanged evaluation the re-evaluation's; reopening re-evaluates nothing.

namespace rmwork {

void check_plan_evaluation_real(
    const CheckFn &check, App &app, const ReevalHooks &h, const std::string &log, const std::string &model);

void check_plan_evaluation_data(const CheckFn &check, App &app, const ReevalHooks &h, const PlanTestLogs &logs);

}  // namespace rmwork

#endif /* RMWORK_SELFTEST_PLAN_EVAL_H */
