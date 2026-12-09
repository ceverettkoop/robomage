#include "model_spec.h"

#include "../../src/featurize/json.h"
#include "files.h"
#include "model_zip.h"

static bool tables_at(const std::string &dir);
static std::string latest_tables(const std::string &dir);
static bool zipped_spec_text(const std::string &model, std::string *text);
static bool spec_text(const std::string &model, std::string *text);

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

// A zipped export's spec.json: the archive's nearest `<dir>/tables/spec.json` up from the member's
// directory (at most three levels). A bare archive names its one export.
static bool zipped_spec_text(const std::string &model, std::string *text) {
    std::string zip, member, why;
    if (!rmwork::split_zip_model(model, &zip, &member)) return false;
    if (member.empty()) {
        const std::vector<rmwork::ZipEntry> models = rmwork::zip_model_entries(zip, &why);
        if (models.size() != 1) return false;
        member = models[0].name;
    }
    std::vector<rmwork::ZipEntry> all;
    if (!rmwork::zip_entries(zip, &all, &why)) return false;
    std::string dir = member;
    for (int up = 0; up < 3; ++up) {
        const size_t slash = dir.rfind('/');
        dir = slash == std::string::npos ? "" : dir.substr(0, slash);
        const std::string want = (dir.empty() ? "" : dir + "/") + "tables/spec.json";
        for (const rmwork::ZipEntry &e : all)
            if (e.name == want) return rmwork::zip_read(zip, e, text, &why);
        if (dir.empty()) break;
    }
    return false;
}

// The spec.json of the tables `model` was built on.
static bool spec_text(const std::string &model, std::string *text) {
    if (model.find(".zip") != std::string::npos && zipped_spec_text(model, text)) return true;
    const std::string tables = rmwork::model_tables_dir(model);
    return !tables.empty() && rmwork::read_file(tables + "/spec.json", text);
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
    std::string text, err;
    featurize::Json doc;
    if (!spec_text(model, &text) || !featurize::Json::parse(text, &doc, &err) || !doc.is_object())
        return ModelSpec::UNKNOWN;
    const featurize::Json *plan = doc.get("plan");
    return plan && plan->is_object() ? ModelSpec::PLAN : ModelSpec::PLAIN;
}

}  // namespace rmwork
