#ifndef RMWORK_SELFTEST_PLANS_H
#define RMWORK_SELFTEST_PLANS_H

#include <functional>
#include <string>
#include <vector>

#include "app.h"
#include "selftest_table.h"

// ── The plan input's checks in Replay (plans.h, plan_view.h; docs/workbench.md §9) ──────────────
//
// --selftest-data, on a match made for the test: the engine plays an explore game of two decks with
// instants (no plans: explore makes none), the test finds each seat's plan points in its frames with
// the featurizer's plan state and writes the log again with a PLAN annotation at each (reserving the
// first candidate at every other one, no plan at the rest). The engine replays that log under
// --feature-plan with --trajectory-out, which refuses an annotation at no plan point or of another
// card, and so checks the annotations, and records the plan steps as episodes. Replay opens the log
// with them:
//   - the plan steps from the log's annotations and from the episodes agree (rows, one each), no
//     problem; the plans made are the annotations' reserves; the replay ran with --feature-plan and
//     is cached under another key than a plain replay of the same log;
//   - the plan in force per decision: each plan from its plan step's decision until the decision its
//     end is shown at, no other; the ends' outcomes those of the engine's narrative lines (the same
//     text), a PLAN line each in the omniscient log; each seat's log only its own plans' lines;
//   - the Table: in each view at the decisions with a plan in force, the reserved card badged exactly
//     where the view sees that seat's hand (its own view; the omniscient view for the bottom seat),
//     never in the opponent's view; a card whose row breaks the plan marked only where the viewer sees
//     the decision;
//   - the Inspector and Choices: the plan step at its decision for the deciding seat and the
//     omniscient viewer, nothing of it in the opponent's view; the plan in force field; the margins
//     the plan's numbers;
//   - the Game Log draws the plan lines; a --plan-step load target lands on the plan step's decision;
//   - a match without plans (`plain_log`) has none: no plan data, no PLAN line, no replay argument.

// --selftest, units: the spec an export is on from its tables (model_spec.h; runs/latest/ by its run);
// Play's and Simulate's engines given --feature-plan exactly when a model is on the plan input,
// Simulate refusing a plan-input model against a plain one with the migration named; the Models
// tool's verdict on a plan-input export "compatible (--feature-plan)".

namespace rmwork {

void check_plan_spec_units(const CheckFn &check, const std::string &tmp);

struct PlanTestEnv {
        std::string engine;   // robomage
        std::string workdir;  // its working directory (bin/)
        std::string tmp;      // a directory for the test's files
};

// The matches check_plans_data made, for the checks that evaluate them (selftest_plan_eval.h).
struct PlanTestLogs {
        std::string explore;                // the explore game's log: no plan
        std::string planned;                // the same game with the PLAN annotations
        std::vector<std::string> episodes;  // the annotated log's episodes (its plan steps)
};

void check_plans_data(const CheckFn &check, App &app, const std::function<void(int)> &frames, const PlanTestEnv &env,
    const std::string &plain_log, PlanTestLogs *logs = nullptr);

}  // namespace rmwork

#endif /* RMWORK_SELFTEST_PLANS_H */
