#ifndef RMWORK_PLAN_VIEW_H
#define RMWORK_PLAN_VIEW_H

#include "plans.h"

// ── The plans in the Decision Inspector and Choices (plans.h; docs/workbench.md §9) ────────────
//
// A plan step is shown as a part of its decision, above the decision's menu: "Plan step · Player A"
// and its rows (No plan, Reserve <card> per candidate), ► on the row chosen, π of each evaluation over
// the plan step's rows (the episode's recorded ones, then a re-evaluation's, reevaluation.h) and μ. A
// plan point at which no plan step was taken but which was evaluated since (a re-evaluation with a policy
// on the plan input's spec; in Play the Model's Read at the human's plan points) is shown the same way
// as "Plan point · Player A", with no row chosen. Under it each seen seat's "Plan in force: …"
// line. The menu's reserve margins are a column of the caller's grid (margin_text, coloured: the
// negative colour on a row that breaks the plan).

namespace rmwork {

// The plan step's (or evaluated plan point's) rows as a grid (`id` its ImGui id); nothing without one.
void draw_plan_step(const DecisionPlanView &v, const char *id);
// The "Plan in force" lines of the seats the viewer sees.
void draw_plan_in_force(const DecisionPlanView &v);
// A menu row's reserve margin as a grid cell: "—" for a row that spends no mana.
void draw_margin_cell(const DecisionPlanView &v, size_t row);

}  // namespace rmwork

#endif /* RMWORK_PLAN_VIEW_H */
