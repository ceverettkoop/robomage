#ifndef RMWORK_MODEL_SPEC_H
#define RMWORK_MODEL_SPEC_H

#include <string>

// ── Which feature spec a model export was built on: with the plan input or not (ImGui-free) ─────
//
// One engine process featurizes with one spec, and an export runs only on its own (docs/featurizer.md
// §3.8, §6.2): an nn: agent whose model is on the plan input's spec needs the engine's --feature-plan,
// one without it the engine without. Reading the export's own metadata needs torch, so the spec is
// read from the tables the export was built on: their spec.json has a "plan" key exactly when the
// spec has the plan input. The tables are the nearest `<dir>/tables/spec.json` up from the export's
// directory (at most three levels: runs/<run>/tables beside runs/<run>/ckpt/…, runs/plan-input/tables
// beside runs/plan-input/base-widened.ts.pt), or for runs/latest/ its latest.json's run_dir's tables.
// A zipped export (`<archive>.zip!<member>`, or a bare archive's one export) takes the archive's own
// nearest `<dir>/tables/spec.json` member the same way. An export with no tables found is UNKNOWN, run
// as the plain spec.

namespace rmwork {

enum class ModelSpec {
    UNKNOWN,
    PLAIN,  // no plan input
    PLAN    // the plan input: the engine runs it with --feature-plan
};

// The tables directory the export at `model` was built on, "" when none is found (or it is zipped).
std::string model_tables_dir(const std::string &model);
// The export's spec as its tables' spec.json says.
ModelSpec model_spec(const std::string &model);
// The migration that puts a checkpoint on the plan input's spec, for messages.
inline const char *plan_input_migration() {
    return "python -m rmlearn.migrate SRC --plan-input \xE2\x80\xA6 (docs/rmtrain.md \xC2\xA7"
           "1.3), then export it";
}

}  // namespace rmwork

#endif /* RMWORK_MODEL_SPEC_H */
