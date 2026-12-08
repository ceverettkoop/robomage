#ifndef RMWORK_PLAN_VIEW_H
#define RMWORK_PLAN_VIEW_H

#include "plans.h"

// ── The plans in the Decision Inspector and Choices (plans.h; docs/workbench_plan.md §2.6) ──────
//
// A plan step is shown as a part of its decision, above the decision's menu: "Plan step · Player A"
// and its rows (No plan, Reserve <card> per candidate), ► on the row chosen, π of each evaluation the
// episode recorded over the plan step's rows and μ. Under it each seen seat's "Plan in force: …"
// line. The menu's reserve margins are a column of the caller's grid (margin_text, coloured: the
// negative colour on a row that breaks the plan).

namespace rmwork {

// The plan step's rows as a grid (`id` its ImGui id); nothing without a plan step.
void draw_plan_step(const DecisionPlanView &v, const char *id);
// The "Plan in force" lines of the seats the viewer sees.
void draw_plan_in_force(const DecisionPlanView &v);
// A menu row's reserve margin as a grid cell: "—" for a row that spends no mana.
void draw_margin_cell(const DecisionPlanView &v, size_t row);

}  // namespace rmwork

#endif /* RMWORK_PLAN_VIEW_H */
