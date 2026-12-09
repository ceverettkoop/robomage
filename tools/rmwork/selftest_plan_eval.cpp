#include "selftest_plan_eval.h"

#include <dirent.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <map>
#include <set>
#include <thread>

#include "../../src/featurize/featurizer.h"
#include "../../src/featurize/plan.h"
#include "../../src/file_util.h"
#include "eval_cache.h"
#include "eval_connection.h"
#include "inference_server.h"
#include "model_spec.h"
#include "paths.h"
#include "plans.h"
#include "policy_compare.h"
#include "selftest_fake_server.h"

namespace {

const double WAIT_S = 300;

// What an independent walk of a match's frames expects of the stand-in at each decision.
struct Expected {
        // Per decision: the deciding seat's tensors on the plan spec and on the plain one.
        std::vector<featurize::Tensors> plan, plain;
        // Per plan point of its deciding seat: the plan step's tensors and its candidates.
        std::map<size_t, featurize::Tensors> steps;
        std::map<size_t, size_t> candidates;
        size_t in_force = 0;  // decisions featurized with a plan in force
};

}  // namespace

static bool write_run(const std::string &run, bool plan, const std::string &content);
static rmwork::ModelSettings models_of(
    const std::string &socket, const std::vector<std::pair<std::string, std::string>> &policies);
static bool wait_until(const rmwork::ReevalHooks &h, const std::function<bool()> &done);
static bool open_wait(
    rmwork::App &app, const rmwork::ReevalHooks &h, const std::string &log, const std::vector<std::string> &episodes);
static bool expect(const rmwork::Match &m, const featurize::Featurization &plan, const featurize::Featurization &plain,
    bool recorded, Expected *out, std::string *err);
static const featurize::PolicyEvalRecord *decision_record(const rmwork::Match &m, size_t index, int64_t id);
static const featurize::PolicyEvalRecord *step_record(const rmwork::Match &m, size_t index, int64_t id);
static bool is_pi(const featurize::PolicyEvalRecord &r, size_t rows);
static std::set<std::string> entries_in(const std::string &root);
static size_t count_with(const std::set<std::string> &names, const std::string &part);

// A run directory whose tables' spec has the plan input or not, and an export in it.
static bool write_run(const std::string &run, bool plan, const std::string &content) {
    std::string err;
    const std::string spec =
        std::string("{\"format\": \"feature_spec\"") + (plan ? ", \"plan\": {\"kinds\": [\"RESERVE\"]}" : "") + "}";
    return rmwork::make_dirs(run + "/tables") && rmwork::make_dirs(run + "/ckpt") &&
           rmwork::write_file_atomic(run + "/tables/spec.json", spec, &err) &&
           rmwork::write_file_atomic(run + "/ckpt/final.ts.pt", content, &err);
}

static rmwork::ModelSettings models_of(
    const std::string &socket, const std::vector<std::pair<std::string, std::string>> &policies) {
    rmwork::ModelSettings m;
    m.socket = socket;
    for (const auto &p : policies) m.policies.push_back({p.first, p.second});
    m.reevaluate_on_open = false;
    return m;
}

// Frames until `done`; false past the timeout.
static bool wait_until(const rmwork::ReevalHooks &h, const std::function<bool()> &done) {
    const auto start = std::chrono::steady_clock::now();
    while (!done()) {
        h.frames(1);
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
        if (std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() > WAIT_S) return false;
    }
    h.frames(2);
    return true;
}

static bool open_wait(
    rmwork::App &app, const rmwork::ReevalHooks &h, const std::string &log, const std::vector<std::string> &episodes) {
    if (!app.open_replay(log, episodes)) return false;
    if (!wait_until(h, [&app] { return !app.loading(); })) return false;
    return app.replay().loaded() && app.replay().match()->log_path == rmwork::absolute_path(log);
}

// The walk the featurizer's contract asks for (docs/featurizer.md §3.8), made here on its own: each seat's
// plan state observes the seat's decisions and skips its other frames; at a plan point the plan step is
// featurized, then the recorded plan set (`recorded`: the match's plan steps; else none); then the decision.
static bool expect(const rmwork::Match &m, const featurize::Featurization &plan, const featurize::Featurization &plain,
    bool recorded, Expected *out, std::string *err) {
    std::map<size_t, int64_t> rows;
    if (recorded)
        for (const rmwork::PlanStepInfo &s : m.plans.steps) rows[s.decision] = s.row;
    std::array<featurize::PlanState, 2> state;
    out->plan.resize(m.decisions.size());
    out->plain.resize(m.decisions.size());
    for (size_t i = 0; i < m.decisions.size(); ++i) {
        const rmwork::DecisionInfo &d = m.decisions[i];
        for (int s = 0; s < 2; ++s) {
            const auto frame = m.frame(i, s, err);
            if (!frame) return false;
            featurize::PlanState &ps = state[static_cast<size_t>(s)];
            if (s != d.decider) {
                ps.skip(plan.spec, *frame);
                continue;
            }
            ps.observe(plan.spec, *frame);
            if (ps.plan_point()) {
                if (!featurize::featurize_plan_step(plan.spec, plan.tables, *frame, nullptr, ps, &out->steps[i], err))
                    return false;
                out->candidates[i] = ps.candidates().size();
                const auto it = rows.find(i);
                if (it != rows.end() && !ps.set_plan(static_cast<size_t>(it->second), err)) return false;
            }
            if (ps.in_force()) ++out->in_force;
            if (!featurize::featurize_seat(plan.spec, plan.tables, *frame, nullptr, &ps, &out->plan[i], err) ||
                !featurize::featurize_seat(plain.spec, plain.tables, *frame, &out->plain[i], err))
                return false;
        }
    }
    return true;
}

static const featurize::PolicyEvalRecord *decision_record(const rmwork::Match &m, size_t index, int64_t id) {
    const int s = m.decisions[index].episode_step;
    if (s < 0) return nullptr;
    for (const featurize::PolicyEvalRecord &r : m.episode_steps[static_cast<size_t>(s)].policies)
        if (r.id == id) return &r;
    return nullptr;
}

static const featurize::PolicyEvalRecord *step_record(const rmwork::Match &m, size_t index, int64_t id) {
    for (const featurize::PolicyEvalRecord *r : rmwork::plan_step_records(m, index))
        if (r->id == id) return r;
    return nullptr;
}

static bool is_pi(const featurize::PolicyEvalRecord &r, size_t rows) {
    double sum = 0;
    for (float l : r.log_pi) sum += std::exp(static_cast<double>(l));
    return r.log_pi.size() == rows && std::fabs(sum - 1) < 1e-4;
}

static std::set<std::string> entries_in(const std::string &root) {
    std::set<std::string> out;
    DIR *d = opendir(root.c_str());
    if (!d) return out;
    while (dirent *e = readdir(d)) {
        const std::string n = e->d_name;
        if (n.size() > 5 && n.compare(n.size() - 5, 5, ".rmev") == 0) out.insert(n);
    }
    closedir(d);
    return out;
}

static size_t count_with(const std::set<std::string> &names, const std::string &part) {
    size_t n = 0;
    for (const std::string &s : names) n += s.find(part) != std::string::npos;
    return n;
}

namespace rmwork {

void check_plan_evaluation_real(
    const CheckFn &check, App &app, const ReevalHooks &h, const std::string &log, const std::string &model) {
    check(model_spec(model) == ModelSpec::PLAN, "Plan evaluation: " + model + " is not read as a plan-input export");
    ServerConfig sc;
    sc.binary = parent_dir(h.engine) + "/rmserve";
    sc.socket = h.tmp + "/rmserve_plan.sock";
    sc.cwd = repo_root();
    sc.log_dir = h.tmp + "/rmserve_plan";
    sc.policies = {{"0", model}};
    InferenceServer server;
    server.start(sc);
    const auto s0 = std::chrono::steady_clock::now();
    while (server.state() == InferenceServer::State::STARTING &&
           std::chrono::duration<double>(std::chrono::steady_clock::now() - s0).count() < 300) {
        server.poll();
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    if (server.state() != InferenceServer::State::RUNNING) {
        check(false, "Plan evaluation: rmserve does not start: " + server.message() + "\n" + server.detail());
        return;
    }
    const ModelSettings saved = app.settings().models;
    app.set_models(models_of(sc.socket, {{"0", model}}));
    ReplaySession &s = app.replay();
    const Match *m = s.match();
    check(m->plans.built && !m->plans.steps.empty(),
        "Plan evaluation: the nn: match has no plan step (" + m->plans.error + ")");
    ReevalRequest r;
    r.policies = served_policies(app.settings().models);
    app.reevaluate(r, true);
    check(wait_until(h, [&app] { return !app.reevaluation().running(); }) &&
              app.reevaluation().state() == Reevaluation::State::DONE,
        "Plan evaluation: through rmserve it does not finish (" + app.reevaluation().summary() + " " +
            app.reevaluation().error() + ")");
    m = s.match();
    const int64_t re0 = reevaluated_id(0);
    const auto diff = [](const featurize::PolicyEvalRecord &a, const featurize::PolicyEvalRecord &b) {
        double d = std::fabs(static_cast<double>(a.value) - b.value);
        for (size_t k = 0; k < a.log_pi.size(); ++k)
            if (a.log_pi[k] > -30 || b.log_pi[k] > -30)
                d = std::max(d, std::fabs(static_cast<double>(a.log_pi[k]) - b.log_pi[k]));
        return d;
    };
    size_t missing = 0, steps = 0, step_missing = 0, made = 0;
    std::array<size_t, 2> seat_steps{{0, 0}};
    double worst = 0, step_worst = 0;
    for (size_t i = 0; i < m->decisions.size(); ++i) {
        const featurize::PolicyEvalRecord *rec = decision_record(*m, i, 0), *re = decision_record(*m, i, re0);
        if (!rec || !re || rec->log_pi.size() != re->log_pi.size())
            ++missing;
        else
            worst = std::max(worst, diff(*rec, *re));
    }
    for (const PlanStepInfo &ps : m->plans.steps) {
        const featurize::PolicyEvalRecord *rec = step_record(*m, ps.decision, 0),
                                          *re = step_record(*m, ps.decision, re0);
        if (!rec || !re || rec->log_pi.size() != re->log_pi.size()) {
            ++step_missing;
            continue;
        }
        ++steps;
        ++seat_steps[static_cast<size_t>(ps.seat)];
        made += ps.row > 0;
        step_worst = std::max(step_worst, diff(*rec, *re));
    }
    check(missing == 0 && worst <= 1e-5, "Plan evaluation: " + std::to_string(missing) +
                                             " decisions without both evaluations; the largest difference " +
                                             std::to_string(worst));
    check(step_missing == 0 && steps == m->plans.steps.size() && step_worst <= 1e-5,
        "Plan evaluation: " + std::to_string(step_missing) +
            " plan steps without both evaluations; the largest difference " + std::to_string(step_worst));
    check(m->plans.points.size() == m->plans.steps.size(),
        "Plan evaluation: " + std::to_string(m->plans.points.size()) + " plan points evaluated for " +
            std::to_string(m->plans.steps.size()) + " recorded plan steps");
    std::printf(
        "Plan evaluation: %zu decisions and %zu plan steps (A %zu, B %zu; %zu made a plan) through rmserve, "
        "largest difference from the episodes %.3g and %.3g\n",
        m->decisions.size(), steps, seat_steps[0], seat_steps[1], made, worst, step_worst);
    {
        const MatchComparison c = compare_match(*m, VIEW_OMNI, {0, re0}, 0);
        check(c.plan_steps.size() == steps && c.agreement.size() == 1 && c.agreement[0].plan.n == steps &&
                  c.agreement[0].plan.agree == steps && c.agreement[0].all.agree == c.agreement[0].all.n,
            "Policy Compare: the recorded policy and its re-evaluation do not agree at every decision and plan step");
    }
    if (!m->plans.steps.empty()) {
        const size_t at = m->plans.steps[m->plans.steps.size() / 2].decision;
        ToolFlags was{};
        for (int t = 0; t < TOOL_COUNT; ++t)
            was[static_cast<size_t>(t)] = app.tool_open(Mode::REPLAY, static_cast<Tool>(t));
        app.set_attribution_cache_root(h.tmp + "/plan_attr_cache");
        app.set_tool_open(Mode::REPLAY, Tool::ATTRIBUTION, true);
        app.focus_tool(Tool::ATTRIBUTION);
        app.attribution_view().set_plan_step(true);
        s.set_view(VIEW_OMNI);
        s.go_to(at);
        h.frames(2);
        const bool done = wait_until(h, [&app] { return !app.attribution().running() && !app.attribution().busy(); });
        const featurize::PolicyEvalRecord *re = step_record(*m, at, re0);
        const AttrEval *base = app.attribution().base();
        double d = 1;
        if (base && re && base->log_pi.size() == re->log_pi.size()) {
            d = std::fabs(static_cast<double>(base->value) - re->value);
            for (size_t k = 0; k < re->log_pi.size(); ++k)
                d = std::max(d, std::fabs(static_cast<double>(base->log_pi[k]) - re->log_pi[k]));
        }
        check(done && app.attribution().state() == Attribution::State::DONE && app.attribution().key().plan_step &&
                  d <= 1e-5,
            "Attribution of a plan step through rmserve: not done, or not the plan step's evaluation (" +
                app.attribution().error() + ", difference " + std::to_string(d) + ")");
        app.attribution_view().set_plan_step(false);
        app.attribution().clear();
        for (int t = 0; t < TOOL_COUNT; ++t)
            app.set_tool_open(Mode::REPLAY, static_cast<Tool>(t), was[static_cast<size_t>(t)]);
        app.set_attribution_cache_root("");
        h.frames(2);
    }
    // Reopened: from the cache, nothing evaluated.
    const ReplayEvaluator::Stats before = app.evaluator().stats();
    ModelSettings on = models_of(sc.socket, {{"0", model}});
    on.reevaluate_on_open = true;
    app.set_models(on);
    check(h.open(log) && wait_until(h, [&app] { return !app.reevaluation().running(); }),
        "Plan evaluation: the nn: match does not reopen");
    bool cached = app.reevaluation().merged().size() == 2;
    for (const auto &kv : app.reevaluation().merged()) cached = cached && kv.second;
    check(cached && app.evaluator().stats().decisions == before.decisions &&
              s.match()->plans.points.size() == s.match()->plans.steps.size(),
        "Plan evaluation: reopening the nn: match evaluates again (" + app.reevaluation().summary() + ")");
    app.set_models(saved);
    server.stop();
}

void check_plan_evaluation_data(const CheckFn &check, App &app, const ReevalHooks &h, const PlanTestLogs &logs) {
    if (logs.planned.empty()) {
        check(false, "Plan evaluation: no annotated match to evaluate");
        return;
    }
    const std::string dir = h.tmp + "/plan_eval";
    const std::string plan_a = dir + "/run_a/ckpt/final.ts.pt", plan_b = dir + "/run_b/ckpt/final.ts.pt",
                      plain_c = dir + "/run_c/ckpt/final.ts.pt";
    check(write_run(dir + "/run_a", true, "plan a") && write_run(dir + "/run_b", true, "plan b") &&
              write_run(dir + "/run_c", false, "plain c"),
        "Plan evaluation: the runs' directories");
    const ModelSettings saved = app.settings().models;
    ToolFlags was{};
    for (int t = 0; t < TOOL_COUNT; ++t)
        was[static_cast<size_t>(t)] = app.tool_open(Mode::REPLAY, static_cast<Tool>(t));
    const std::string attr_root = dir + "/attr_cache";
    app.set_attribution_cache_root(attr_root);
    const auto restore = [&] {
        app.attribution().clear();
        app.attribution_view().set_plan_step(false);
        for (int t = 0; t < TOOL_COUNT; ++t)
            app.set_tool_open(Mode::REPLAY, static_cast<Tool>(t), was[static_cast<size_t>(t)]);
        app.focus_tool(Tool::TABLE);
        h.frames(3);
        app.set_models(saved);
        app.set_attribution_cache_root("");
    };
    const std::vector<std::pair<std::string, std::string>> three = {{"0", plan_a}, {"1", plan_b}, {"2", plain_c}};
    const int64_t re0 = reevaluated_id(0), re1 = reevaluated_id(1), re2 = reevaluated_id(2);
    std::string err;
    featurize::Featurization fplan, fplain;
    if (!load_plan_features(h.engine, h.workdir, dir + "/cards_plan.rmst", &fplan, &err) ||
        !load_engine_features(h.engine, h.workdir, dir + "/cards.rmst", nullptr, &fplain, &err)) {
        check(false, "Plan evaluation: the checks' featurizer inputs: " + err);
        restore();
        return;
    }

    // ── The Tokens tool with no server and no served policy ──
    app.set_models(models_of(dir + "/none.sock", {}));
    if (!open_wait(app, h, logs.planned, logs.episodes)) {
        check(false, "Plan evaluation: the annotated match does not open: " + app.error_message());
        restore();
        return;
    }
    ReplaySession &s = app.replay();
    const Match *m = s.match();
    check(m->plans.built && !m->plans.steps.empty(), "Plan evaluation: the annotated match has no plans built");
    Expected want;
    if (!expect(*m, fplan, fplain, true, &want, &err)) {
        check(false, "Plan evaluation: the independent walk: " + err);
        restore();
        return;
    }
    check(want.steps.size() == m->plans.steps.size() && want.in_force > 0,
        "Plan evaluation: the walk finds " + std::to_string(want.steps.size()) + " plan points for " +
            std::to_string(m->plans.steps.size()) + " recorded plan steps, " + std::to_string(want.in_force) +
            " decisions with a plan in force");
    // A decision its seat decides with a plan in force, and a plan step that made a plan.
    long forced = -1, stepped = -1;
    for (size_t i = 0; i < m->decisions.size() && forced < 0; ++i)
        if (want.plan[i].n() != want.plain[i].n() && !want.steps.count(i)) forced = static_cast<long>(i);
    for (const PlanStepInfo &ps : m->plans.steps)
        if (stepped < 0 && ps.row > 0) stepped = static_cast<long>(ps.decision);
    check(forced >= 0 && stepped >= 0, "Plan evaluation: no decision with a plan in force or no plan made");
    if (forced < 0 || stepped < 0) {
        restore();
        return;
    }
    app.set_tool_open(Mode::REPLAY, Tool::TOKENS, true);
    app.focus_tool(Tool::TOKENS);
    s.set_view(m->decisions[static_cast<size_t>(forced)].decider);
    s.go_to(static_cast<size_t>(forced));
    h.frames(2);
    wait_until(h, [&app] { return !app.working() && app.tokens_view().problem().empty(); });
    h.frames(3);
    {
        const TokensView &tv = app.tokens_view();
        bool plan_unit = false;
        for (const featurize::Unit &u : tv.units().units)
            plan_unit = plan_unit || u.label.rfind("plan: reserve", 0) == 0;
        check(tv.problem().empty() && tv.tensors().n() == want.plan[static_cast<size_t>(forced)].n(),
            "Tokens with no server: the decision's tokens are not the plan spec's (" + tv.problem() + ")");
        check(plan_unit, "Tokens with no server: no plan token at a decision with a plan in force");
        app.attribution_view().set_plan_step(true);
        s.set_view(m->decisions[static_cast<size_t>(stepped)].decider);
        s.go_to(static_cast<size_t>(stepped));
        h.frames(4);
        check(tv.problem().empty() && tv.shows_plan_step() &&
                  tv.tensors().a() == want.candidates[static_cast<size_t>(stepped)] + 1,
            "Tokens with no server: the plan step's rows are not its plan rows (" + tv.problem() + ")");
        app.attribution_view().set_plan_step(false);
    }
    app.set_tool_open(Mode::REPLAY, Tool::TOKENS, false);
    h.frames(2);

    // ── The re-evaluation on both specs ──
    FakeServer fake;
    FakeServer::Options o;
    o.versions = {{0, 4}, {1, 6}, {2, 8}};
    const std::string sock = h.tmp + "/pe.sock";
    if (!fake.start(sock, o)) {
        check(false, "Plan evaluation: the stand-in server does not listen at " + sock);
        restore();
        return;
    }
    app.set_models(models_of(sock, three));
    const std::vector<ServedPolicy> served = served_policies(app.settings().models);
    check(served.size() == 3 && served[0].plan && served[1].plan && !served[2].plan,
        "Plan evaluation: the served policies' specs are not read from their tables");
    const std::string root = eval_cache_root();
    const std::set<std::string> entries0 = entries_in(root);
    ReevalRequest all;
    all.policies = served;
    app.reevaluate(all, true);
    check(wait_until(h, [&app] { return !app.reevaluation().running(); }) &&
              app.reevaluation().state() == Reevaluation::State::DONE && app.reevaluation().merged().size() == 6,
        "Plan evaluation: the re-evaluation does not finish (" + app.reevaluation().summary() + " " +
            app.reevaluation().error() + ")");
    m = s.match();
    check(fake.counts().specs.size() == 2,
        "Plan evaluation: the server met " + std::to_string(fake.counts().specs.size()) + " specs, not two");
    size_t wrong = 0, missing = 0, not_pi = 0, differ = 0, step_wrong = 0, step_missing = 0;
    for (size_t i = 0; i < m->decisions.size(); ++i) {
        const DecisionInfo &d = m->decisions[i];
        const featurize::Tensors &tp = want.plan[i], &tn = want.plain[i];
        for (uint32_t p : {0u, 1u, 2u}) {
            const featurize::PolicyEvalRecord *r = decision_record(*m, i, reevaluated_id(p));
            if (!r) {
                ++missing;
                continue;
            }
            if (std::fabs(r->value - FakeServer::value_of(p == 2 ? tn : tp, p)) > 1e-6f) ++wrong;
            if (!is_pi(*r, static_cast<size_t>(d.menu_rows))) ++not_pi;
        }
        if (FakeServer::value_of(tp, 0) != FakeServer::value_of(tn, 0)) ++differ;
        const auto st = want.steps.find(i);
        if (st == want.steps.end()) {
            if (!plan_step_records(*m, i).empty()) ++step_wrong;
            continue;
        }
        for (uint32_t p : {0u, 1u}) {
            const featurize::PolicyEvalRecord *r = step_record(*m, i, reevaluated_id(p));
            if (!r) {
                ++step_missing;
                continue;
            }
            if (std::fabs(r->value - FakeServer::value_of(st->second, p)) > 1e-6f || !is_pi(*r, want.candidates[i] + 1))
                ++step_wrong;
        }
        if (step_record(*m, i, re2)) ++step_wrong;
    }
    check(missing == 0 && not_pi == 0, "Plan evaluation: " + std::to_string(missing) + " records missing, " +
                                           std::to_string(not_pi) + " \xCF\x80 not a distribution over the menu");
    check(wrong == 0, "Plan evaluation: " + std::to_string(wrong) +
                          " values are not those of the seat's frame on the policy's spec with the recorded plans");
    check(differ >= want.in_force && differ > 0, "Plan evaluation: the two specs' tensors differ at " +
                                                     std::to_string(differ) + " decisions, a plan in force at " +
                                                     std::to_string(want.in_force));
    check(step_missing == 0 && step_wrong == 0,
        "Plan evaluation: " + std::to_string(step_missing) + " plan steps not evaluated, " +
            std::to_string(step_wrong) +
            " not the plan step's tensors' (or evaluated by the plain policy, or at no plan point)");
    std::printf(
        "Plan evaluation: %zu decisions, %zu plan steps, a plan in force at %zu, by two plan policies and a "
        "plain one\n",
        m->decisions.size(), want.steps.size(), want.in_force);

    // ── The cache: an entry per policy and seat, named by the featurization ──
    std::set<std::string> made;
    for (const std::string &n : entries_in(root))
        if (!entries0.count(n)) made.insert(n);
    check(made.size() == 6 && count_with(made, "-plan-") == 4 && count_with(made, "-plain-") == 2,
        "Plan evaluation: the cache has " + std::to_string(made.size()) + " new entries, " +
            std::to_string(count_with(made, "-plan-")) + " of the plan spec");
    const std::string report = reevaluation_report(*m);
    check(report.find("REEVAL-MAX") != std::string::npos &&
              report.find("plan points evaluated " + std::to_string(want.steps.size())) != std::string::npos,
        "Plan evaluation: the report does not count the plan points:\n" + report);

    // ── The plan view: the deciding seat and the omniscient viewer, never the opponent ──
    {
        const size_t i = static_cast<size_t>(stepped);
        const int seat = m->decisions[i].decider;
        const DecisionPlanView own = decision_plan_view(*m, i, seat), omni = decision_plan_view(*m, i, VIEW_OMNI),
                               opp = decision_plan_view(*m, i, 1 - seat);
        check(own.step && own.records.size() == 2 && omni.records.size() == 2 &&
                  own.step_rows.size() == want.candidates[i] + 1,
            "Plan evaluation: the plan step's view has " + std::to_string(own.records.size()) + " evaluations");
        check(!opp.step && !opp.point && opp.records.empty(),
            "Plan evaluation: the opponent's view sees the plan step's evaluations");
        check(!plan_hint(*m, i, seat, re0).empty() && plan_hint(*m, i, 1 - seat, re0).empty(),
            "Plan evaluation: Model's Read's plan line is not the deciding seat's alone");
    }

    // ── Policy Compare on the plan steps ──
    {
        const std::vector<int64_t> pols = {re0, re1, re2};
        const MatchComparison c = compare_match(*m, VIEW_OMNI, pols, re0);
        check(c.plan_steps.size() == want.steps.size(), "Policy Compare: " + std::to_string(c.plan_steps.size()) +
                                                            " plan steps compared of " +
                                                            std::to_string(want.steps.size()));
        size_t differs = 0, bad = 0;
        for (const DecisionCompare &d : c.plan_steps) {
            const featurize::PolicyEvalRecord *a = step_record(*m, d.index, re0), *b = step_record(*m, d.index, re1);
            if (!a || !b || !d.plan_step || d.at.size() != 3 || !d.at[1].has || d.at[2].has ||
                d.rows != want.candidates[d.index] + 1 ||
                std::fabs(d.at[1].kl - kl_divergence(a->log_pi, b->log_pi)) > 1e-12 ||
                d.chosen != static_cast<int>(plan_step_chosen(*m, d.index))) {
                ++bad;
                continue;
            }
            if (argmax_row(a->log_pi) != argmax_row(b->log_pi)) ++differs;
        }
        check(bad == 0, "Policy Compare: " + std::to_string(bad) + " plan steps' comparisons are not their records'");
        const PolicyAgreement *g1 = nullptr, *g2 = nullptr;
        for (const PolicyAgreement &a : c.agreement) (a.policy == re1 ? g1 : g2) = &a;
        check(g1 && g2 && g1->plan.n == want.steps.size() && g1->plan.n - g1->plan.agree == differs && g2->plan.n == 0,
            "Policy Compare: the plan agreement does not count the plan steps where the argmax plan differs");
        check(g1 && g1->all.n == m->decisions.size(), "Policy Compare: the plan steps are counted among the decisions");
        const std::vector<RankedDecision> ranked = rank_disagreements(c, re1, CompareMetric::KL, false, 100000);
        size_t ranked_steps = 0;
        bool order = true;
        for (size_t k = 0; k < ranked.size(); ++k) {
            ranked_steps += ranked[k].plan_step;
            if (k && ranked[k].score > ranked[k - 1].score) order = false;
        }
        check(ranked_steps == want.steps.size() && ranked.size() == m->decisions.size() + want.steps.size() && order,
            "Policy Compare: the ranked list holds " + std::to_string(ranked_steps) + " plan steps");
        size_t ranked_differ = 0;
        for (const RankedDecision &r : rank_disagreements(c, re1, CompareMetric::KL, true, 100000))
            ranked_differ += r.plan_step;
        check(ranked_differ == differs, "Policy Compare: argmax-only ranks " + std::to_string(ranked_differ) +
                                            " plan steps, the argmax plan differs at " + std::to_string(differs));
        for (int v = 0; v < 2; ++v) {
            const MatchComparison cv = compare_match(*m, v, pols, re0);
            size_t own = 0;
            for (const auto &kv : want.steps) own += m->decisions[kv.first].decider == v;
            bool only = true;
            for (const DecisionCompare &d : cv.plan_steps) only = only && d.seat == v;
            check(only && cv.plan_steps.size() == own,
                std::string("Policy Compare: ") + (v ? "B" : "A") + "'s view compares another seat's plan steps");
        }
        app.set_tool_open(Mode::REPLAY, Tool::COMPARE, true);
        app.focus_tool(Tool::COMPARE);
        app.compare_view().set_reference(re0);
        s.set_view(VIEW_OMNI);
        s.go_to(static_cast<size_t>(stepped));
        h.frames(4);
        check(app.compare_view().state() == PolicyCompareView::State::READY && app.compare_view().current_plan() &&
                  app.compare_view().current_plan()->index == static_cast<size_t>(stepped),
            "Policy Compare: the tool does not show the plan step at its decision");
        const std::string text =
            app.compare_view().report(s, app.tools().data(), served_policies(app.settings().models), 1000);
        check(text.find("plan steps compared: " + std::to_string(want.steps.size())) != std::string::npos &&
                  text.find(" plan step ") != std::string::npos,
            "Policy Compare: the report does not hold the plan steps:\n" + text.substr(0, 600));
        s.go_to(static_cast<size_t>(forced));
        h.frames(3);
        check(!app.compare_view().current_plan(), "Policy Compare: a plan step shown at a decision with none");
        app.compare_view().set_reference(-1);
        app.set_tool_open(Mode::REPLAY, Tool::COMPARE, false);
    }

    // ── Attribution: the plan token's unit, the plan step attributed ──
    {
        app.set_tool_open(Mode::REPLAY, Tool::ATTRIBUTION, true);
        app.focus_tool(Tool::ATTRIBUTION);
        app.attribution_view().set_plan_step(false);
        s.set_view(VIEW_OMNI);
        s.go_to(static_cast<size_t>(forced));
        const auto attr_done = [&app] { return !app.attribution().running() && !app.attribution().busy(); };
        h.frames(2);
        check(wait_until(h, attr_done) && app.attribution().state() == Attribution::State::DONE,
            "Attribution on the plan spec: it does not finish: " + app.attribution().error());
        const featurize::PolicyEvalRecord *re = decision_record(*m, static_cast<size_t>(forced), re0);
        const AttrEval *base = app.attribution().base();
        check(
            base && re && base->value == re->value && base->log_pi == re->log_pi && !app.attribution().key().plan_step,
            "Attribution on the plan spec: the unchanged evaluation is not the re-evaluation's with the plan in force");
        size_t plan_units = 0, evaluated = 0;
        if (const featurize::UnitList *ul = app.attribution().units())
            for (const featurize::Unit &u : ul->units)
                if (u.kind == featurize::UnitKind::TOKEN && u.label.rfind("plan: reserve", 0) == 0) {
                    ++plan_units;
                    evaluated += u.coarse && u.tokens.size() == 1;
                }
        check(plan_units == 1 && evaluated == 1, "Attribution on the plan spec: " + std::to_string(plan_units) +
                                                     " plan token units at a decision with a plan");
        bool row = false;
        for (const AttrRow &r : app.attribution().rows()) {
            const featurize::Unit *u = app.attribution().unit(r);
            row = row || (u && u->label.rfind("plan: reserve", 0) == 0 && r.m.valid);
        }
        check(row, "Attribution on the plan spec: the plan token's unit is not evaluated");
        // The plan step.
        app.attribution_view().set_plan_step(true);
        s.go_to(static_cast<size_t>(stepped));
        h.frames(2);
        check(wait_until(h, attr_done) && app.attribution().state() == Attribution::State::DONE,
            "Attribution of a plan step: it does not finish: " + app.attribution().error());
        const featurize::PolicyEvalRecord *rs = step_record(*m, static_cast<size_t>(stepped), re0);
        base = app.attribution().base();
        check(app.attribution().key().plan_step && base && rs && base->value == rs->value && base->log_pi == rs->log_pi,
            "Attribution of a plan step: the unchanged evaluation is not the plan step's re-evaluation");
        size_t option_rows = 0;
        if (const featurize::UnitList *ul = app.attribution().units())
            for (const featurize::TokenInfo &ti : ul->tokens)
                option_rows += ti.menu && ti.label.rfind("plan row ", 0) == 0;
        check(option_rows == want.candidates[static_cast<size_t>(stepped)] + 1,
            "Attribution of a plan step: " + std::to_string(option_rows) + " plan rows among the units");
        app.attribution_view().set_plan_step(false);
        app.attribution().clear();
        app.set_tool_open(Mode::REPLAY, Tool::ATTRIBUTION, false);
        h.frames(2);
    }

    // ── Reopened: everything from the cache, the plan steps' evaluations too ──
    {
        ModelSettings on = models_of(sock, three);
        on.reevaluate_on_open = true;
        app.set_models(on);
        const ReplayEvaluator::Stats before = app.evaluator().stats();
        check(open_wait(app, h, logs.planned, logs.episodes) &&
                  wait_until(h, [&app] { return !app.reevaluation().running(); }),
            "Plan evaluation: the match does not reopen");
        m = s.match();
        bool cached = app.reevaluation().merged().size() == 6;
        for (const auto &kv : app.reevaluation().merged()) cached = cached && kv.second;
        size_t steps_back = 0, same = 0;
        for (const auto &kv : want.steps) {
            const featurize::PolicyEvalRecord *r = step_record(*m, kv.first, re1);
            steps_back += r != nullptr;
            same += r && std::fabs(r->value - FakeServer::value_of(kv.second, 1)) <= 1e-6f;
        }
        check(cached && app.evaluator().stats().decisions == before.decisions,
            "Plan evaluation: reopening evaluates again (" + app.reevaluation().summary() + ")");
        check(steps_back == want.steps.size() && same == steps_back,
            "Plan evaluation: the cache gives back " + std::to_string(steps_back) + " plan steps' evaluations");
        app.set_models(models_of(sock, three));
    }

    // ── A series removed ──
    {
        check(reevaluated_series(*m) == std::vector<int64_t>({re0, re1, re2}),
            "Plan evaluation: the match's re-evaluated series are not the three policies'");
        check(app.remove_reevaluated(re1) && !app.remove_reevaluated(re1),
            "Plan evaluation: a series is not removed once");
        h.frames(2);
        size_t left = 0, kept = 0;
        for (size_t i = 0; i < m->decisions.size(); ++i) {
            left += decision_record(*m, i, re1) != nullptr;
            left += step_record(*m, i, re1) != nullptr;
            kept += decision_record(*m, i, re0) && decision_record(*m, i, re2);
        }
        std::set<std::string> now;
        for (const std::string &n : entries_in(root))
            if (!entries0.count(n)) now.insert(n);
        check(left == 0 && kept == m->decisions.size() && reevaluated_series(*m) == std::vector<int64_t>({re0, re2}),
            "Plan evaluation: the removed series leaves " + std::to_string(left) + " records");
        check(now.size() == 4 && count_with(now, "-plan-") == 2,
            "Plan evaluation: the removed series leaves " + std::to_string(now.size()) + " cache entries, not four");
        // The dialog's Remove.
        check(app.open_reevaluate(), "Plan evaluation: the dialog does not open");
        h.frames(2);
        app.reevaluate_dialog().force_remove(re2);
        h.frames(3);
        check(reevaluated_series(*m) == std::vector<int64_t>({re0}) && app.reevaluate_dialog().is_open(),
            "Plan evaluation: the dialog's Remove does not remove the series (or closes the dialog)");
        h.escape();
        now.clear();
        for (const std::string &n : entries_in(root))
            if (!entries0.count(n)) now.insert(n);
        check(now.size() == 2 && count_with(now, "-plain-") == 0,
            "Plan evaluation: the dialog's Remove leaves the series' cache entries");
        // Reopened with the setting on: the removed series are evaluated again, not read back.
        const ReplayEvaluator::Stats before = app.evaluator().stats();
        ModelSettings on = models_of(sock, three);
        on.reevaluate_on_open = true;
        app.set_models(on);
        check(open_wait(app, h, logs.planned, logs.episodes) &&
                  wait_until(h, [&app] { return !app.reevaluation().running(); }),
            "Plan evaluation: the match does not reopen after the removal");
        m = s.match();
        size_t from_cache = 0;
        for (const auto &kv : app.reevaluation().merged()) from_cache += kv.second;
        check(from_cache == 2 && app.evaluator().stats().decisions > before.decisions,
            "Plan evaluation: after the removal " + std::to_string(from_cache) +
                " series come from the cache, not two");
        app.set_models(models_of(sock, three));
    }

    // ── The explore game: no plan recorded, a plan policy evaluates every plan point ──
    if (open_wait(app, h, logs.explore, {})) {
        m = s.match();
        Expected none;
        check(expect(*m, fplan, fplain, false, &none, &err), "Plan evaluation: the explore game's walk: " + err);
        check(!m->plans.present && !none.steps.empty() && none.in_force == 0,
            "Plan evaluation: the explore game has plans or no plan point");
        ReevalRequest one;
        one.policies = {served[0], served[2]};
        app.reevaluate(one, true);
        check(wait_until(h, [&app] { return !app.reevaluation().running(); }) &&
                  app.reevaluation().state() == Reevaluation::State::DONE,
            "Plan evaluation: the explore game's re-evaluation does not finish (" + app.reevaluation().summary() + ")");
        size_t off = 0, points = 0;
        for (size_t i = 0; i < m->decisions.size(); ++i) {
            const featurize::PolicyEvalRecord *r = decision_record(*m, i, re0), *n = decision_record(*m, i, re2);
            if (!r || !n || std::fabs(r->value - FakeServer::value_of(none.plan[i], 0)) > 1e-6f ||
                std::fabs(n->value - FakeServer::value_of(none.plain[i], 2)) > 1e-6f)
                ++off;
            const featurize::PolicyEvalRecord *st = step_record(*m, i, re0);
            const auto it = none.steps.find(i);
            if ((it == none.steps.end()) != (st == nullptr)) ++off;
            if (!st || it == none.steps.end()) continue;
            ++points;
            if (std::fabs(st->value - FakeServer::value_of(it->second, 0)) > 1e-6f ||
                !is_pi(*st, none.candidates[i] + 1))
                ++off;
            const int seat = m->decisions[i].decider;
            const DecisionPlanView v = decision_plan_view(*m, i, seat), opp = decision_plan_view(*m, i, 1 - seat);
            if (v.step || !v.point || v.records.size() != 1 || v.step_rows.size() != none.candidates[i] + 1 ||
                opp.any() || plan_step_chosen(*m, i) != -1)
                ++off;
        }
        check(off == 0 && points == none.steps.size() && m->plans.points.size() == points,
            "Plan evaluation: with no plan recorded " + std::to_string(points) + " of " +
                std::to_string(none.steps.size()) + " plan points evaluated, " + std::to_string(off) + " wrong");
        std::printf("Plan evaluation: no plan recorded: %zu plan points evaluated with no plan in force\n", points);
        // The series removed: the plan points go with it.
        app.remove_reevaluated(re0);
        app.remove_reevaluated(re2);
        check(m->plans.points.empty() && reevaluated_series(*m).empty(),
            "Plan evaluation: removing the series leaves plan points");
    } else {
        check(false, "Plan evaluation: the explore game does not open");
    }
    fake.stop();
    restore();
}

}  // namespace rmwork
