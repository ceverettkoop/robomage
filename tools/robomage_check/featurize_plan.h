#ifndef ROBOMAGE_CHECK_FEATURIZE_PLAN_H
#define ROBOMAGE_CHECK_FEATURIZE_PLAN_H

#include <string>

#include "../../src/featurize/featurizer.h"
#include "../../src/featurize/plan.h"
#include "../../src/featurize/setup.h"
#include "gate.h"

// ── robomage_check: the plan input (docs/featurizer.md §3.8) ───────────────────────────────────
//
// Part of the featurize tier. `off` is the featurizer built from the cards file `cards` without
// options; the part builds it again with the plan input on and checks:
//   - the spec: off has no plan key, plan type, reserve_margin slot or override; on has them, the
//     off spec's types first, another hash; rmfeat --spec --plan writes the same document;
//   - one corpus game replayed with a dump and --trajectory-out --feature-plan: every seat decision
//     featurized with plan states that make no plan is the off tensors; with plan states reserving
//     the first candidate at each plan point (the stand-in policy rmfeat's --plan-policy first
//     shares): deterministic, within the spec's shapes and indices, the plan token present exactly
//     while a plan is in force with its one plan.card relation to the reserved card's object, the
//     off tensors less the plan token and the margins, every plan step well formed, the row-order
//     check (tier_featurize's check_permuted) on sampled decisions and plan steps; the episodes the
//     engine wrote (no plan made) and rmfeat --featurize --plan --plan-policy first the same;
//   - two sculpted games: the candidates of a known hand (unaffordable and sorcery-speed cards left
//     out), the reserve margins of its menu, the plan ending at the next precombat main phase and
//     when the reserved card is cast, and on rewritten frames the handle followed through an
//     old → new link, the end at a game boundary and the margin's clip; the refusals without the
//     plan state and off a plan point; --selfcheck-featurize --feature-plan clean with plan steps.

namespace rmcheck {

void featurize_plan_part(
    const Options &opt, Report &rep, const featurize::Featurization &off, const std::string &cards);

// tier_featurize's row-order check (with the seat's plan state, of its plan step with `plan_step`).
std::string check_permuted(const featurize::Featurization &f, const rmstate::Schema &schema,
    const rmstate::DecodedFrame &state, const featurize::Tensors &t, uint32_t seed, const featurize::PlanState *plan,
    bool plan_step);

}  // namespace rmcheck

#endif /* ROBOMAGE_CHECK_FEATURIZE_PLAN_H */
