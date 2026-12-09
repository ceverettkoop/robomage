#ifndef RMWORK_TOKENS_VIEW_H
#define RMWORK_TOKENS_VIEW_H

#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "../../src/featurize/perturb.h"
#include "../../src/featurize/setup.h"
#include "attribution.h"
#include "tool_data.h"

// ── The Tokens tool: the decision's tokens by slots, labelled by the spec (docs/workbench.md §8.1)
//
// One seat's frame featurized (featurize_traced with the inputs the Replay evaluator loaded: the seat
// view's own frame, or in the omniscient view the decider's), shown one token type at a time: a row per
// token (named by its frame row, perturb.h's state label), a column per slot of the type (named by its
// source column, the spec's position in the tooltip) holding the slot's values. With an attribution of
// the same frame (attribution.h) the cells it evaluated are its heat layer, coloured by the current
// target, and the tokens with heat come first. A footer counts the tokens, relations and menu rows.
//
// The inputs need no server: with none loaded yet the evaluator loads them from the engine alone
// (ReplayEvaluator::load_features), and the tool says so meanwhile. On a spec with the plan input
// (docs/featurizer.md §3.8) the frame is featurized with the seat's plan state at the decision, so a
// plan in force shows as the `plan` type's token; with the Plan step tick at a plan point of the seat the
// plan step is shown instead: the `plan_option` rows in place of the menu's.

namespace rmwork {

struct TokensContext {
        // The Replay evaluator's inputs of the spec the decision is read on; null while they load
        // (`loading`) or when they did not (`load_error`).
        std::shared_ptr<const featurize::Featurization> features;
        bool loading = false;
        std::string load_error;
        // Under a spec with the plan input: the seat's plan state at the decision, before its plan step or
        // after it (App::plan_state_at); and whether to show the plan step at a plan point.
        std::function<bool(const featurize::FeatureSpec &, bool, featurize::PlanState *, std::string *)> plan_state;
        bool plan_step = false;
        ToolData *data = nullptr;
        int seat = -1;                     // the seat whose frame is featurized
        const Attribution *att = nullptr;  // the attribution, when it is of this decision and seat
        const AttrTints *tints = nullptr;
};

class TokensView {
    public:
        void draw(const TokensContext &c);
        // The token type shown (-1: the one with the most tokens), and the tokens and their slots as last
        // drawn (the checks read them).
        int type() const { return type_; }
        void set_type(int t) { type_ = t; }
        // Screenshots: show the token type named `name` once it is present ("" off).
        void force_type(const std::string &name) { force_type_ = name; }
        const featurize::Tensors &tensors() const { return tensors_; }
        const featurize::UnitList &units() const { return list_; }
        // The cells drawn with a heat value at the last draw.
        size_t heat_cells() const { return heat_cells_; }
        // The last draw showed a plan step (the plan rows in place of the menu).
        bool shows_plan_step() const { return plan_step_shown_; }
        // Why the last draw showed no tokens ("" when it did).
        const std::string &problem() const { return problem_; }

    private:
        bool refresh(const TokensContext &c, std::string *why);
        std::string cell_text(const featurize::SlotDef &s, size_t tok) const;

        int type_ = -1;
        std::string force_type_;
        std::string key_;  // what was featurized: decision, seat, the inputs, the attribution's tensors
        featurize::Tensors tensors_;
        featurize::UnitList list_;
        std::vector<std::vector<featurize::SlotDef>> slots_;
        std::shared_ptr<const featurize::Featurization> features_;
        size_t heat_cells_ = 0;
        bool plan_step_shown_ = false;
        std::string problem_;
};

}  // namespace rmwork

#endif /* RMWORK_TOKENS_VIEW_H */
