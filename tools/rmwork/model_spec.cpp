#include "model_spec.h"

#include "../../src/featurize/json.h"
#include "files.h"

static bool tables_at(const std::string &dir);
static std::string latest_tables(const std::string &dir);

// `dir` holds a tables directory's spec.json.
static bool tables_at(const std::string &dir) {
    return rmwork::path_kind(dir + "/tables/spec.json") == rmwork::PathKind::FILE;
}

// runs/latest/: the tables of the run its latest.json names (run_dir), "" when none.
static std::string latest_tables(const std::string &dir) {
    std::string text, err;
    featurize::Json doc;
    if (!rmwork::read_file(dir + "/latest.json", &text) || !featurize::Json::parse(text, &doc, &err) ||
        !doc.is_object())
        return "";
    const featurize::Json *run = doc.get("run_dir");
    if (!run || !run->is_string()) return "";
    const std::string r = run->as_string();
    return tables_at(r) ? r + "/tables" : "";
}

namespace rmwork {

std::string model_tables_dir(const std::string &model) {
    if (model.empty() || model.find(".zip!") != std::string::npos) return "";
    std::string dir = parent_dir(absolute_path(model));
    const std::string latest = latest_tables(dir);
    if (!latest.empty()) return latest;
    for (int up = 0; up < 3 && !dir.empty() && dir != "/"; ++up) {
        if (tables_at(dir)) return dir + "/tables";
        dir = parent_dir(dir);
    }
    return "";
}

ModelSpec model_spec(const std::string &model) {
    const std::string tables = model_tables_dir(model);
    if (tables.empty()) return ModelSpec::UNKNOWN;
    std::string text, err;
    featurize::Json doc;
    if (!read_file(tables + "/spec.json", &text) || !featurize::Json::parse(text, &doc, &err) || !doc.is_object())
        return ModelSpec::UNKNOWN;
    const featurize::Json *plan = doc.get("plan");
    return plan && plan->is_object() ? ModelSpec::PLAN : ModelSpec::PLAIN;
}

}  // namespace rmwork
