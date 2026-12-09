#include "selftest_plans.h"

#include <dirent.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <map>
#include <set>
#include <thread>

#include "files.h"
#include "inspector_view.h"
#include "model_manager.h"
#include "model_spec.h"
#include "play_session.h"
#include "plans.h"
#include "replay_cache.h"
#include "simulation.h"
#include "subprocess.h"

namespace {

const double OPEN_TIMEOUT_S = 600;
const char *const DECK = "league/ur_tempo";
const int SEED = 3;

// An annotation the test writes before decision `decision`'s reply.
struct Annotation {
        size_t decision = 0;
        rmwork::RmlogPlan plan;
};

}  // namespace

static bool write_tables(const std::string &run, bool plan);
static bool has_flag(const std::vector<std::string> &args, const std::string &flag, int times);
static bool run_engine(
    const rmwork::PlanTestEnv &env, const std::vector<std::string> &args, const std::string &out, std::string *err);
static bool open_wait(rmwork::App &app, const std::function<void(int)> &frames, const std::string &log,
    const std::vector<std::string> &episodes);
static bool find_plan_points(const rmwork::Match &m, const featurize::Featurization &f, std::vector<Annotation> *out,
    std::string *err);
static bool write_annotated(
    const std::string &from, const std::string &to, const std::vector<Annotation> &notes, std::string *err);
static std::vector<std::string> episodes_in(const std::string &dir);
static void check_steps(const rmwork::CheckFn &check, const rmwork::Match &m, const std::vector<Annotation> &notes);
static void check_in_force(const rmwork::CheckFn &check, const rmwork::Match &m);
static void check_logs(const rmwork::CheckFn &check, const rmwork::Match &m);
static void check_table(const rmwork::CheckFn &check, rmwork::App &app, const std::function<void(int)> &frames);
static void check_tools(const rmwork::CheckFn &check, rmwork::App &app);
static void check_plain(const rmwork::CheckFn &check, rmwork::App &app, const std::function<void(int)> &frames,
    const std::string &plain_log);

static bool run_engine(
    const rmwork::PlanTestEnv &env, const std::vector<std::string> &args, const std::string &out, std::string *err) {
    std::vector<std::string> argv = {env.engine};
    argv.insert(argv.end(), args.begin(), args.end());
    rmwork::ChildProcess child;
    if (!child.start(argv, env.workdir, out, out + ".err", err)) return false;
    while (child.poll()) std::this_thread::sleep_for(std::chrono::milliseconds(10));
    if (!child.ok()) *err = child.status_text() + " (see " + out + ".err)";
    return child.ok();
}

// Opens `log` with `episodes` in Replay and runs frames until it is loaded; false when it does not load.
static bool open_wait(rmwork::App &app, const std::function<void(int)> &frames, const std::string &log,
    const std::vector<std::string> &episodes) {
    if (!app.open_replay(log, episodes)) return false;
    const auto start = std::chrono::steady_clock::now();
    while (app.loading()) {
        frames(1);
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
        if (std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() > OPEN_TIMEOUT_S)
            return false;
    }
    frames(2);
    return app.replay().loaded() && app.replay().match()->log_path == rmwork::absolute_path(log);
}

// Each seat's plan points in `m` (its frames fed to the featurizer's plan state in decision order, as
// build_match_plans feeds them: observed at the seat's decisions, else skipped), each answered: the
// first candidate at every other plan point, else no plan.
static bool find_plan_points(const rmwork::Match &m, const featurize::Featurization &f, std::vector<Annotation> *out,
    std::string *err) {
    std::array<featurize::PlanState, 2> state;
    size_t points = 0;
    for (size_t i = 0; i < m.decisions.size(); ++i) {
        const rmwork::DecisionInfo &d = m.decisions[i];
        for (int s = 0; s < 2; ++s) {
            const auto frame = m.frame(i, s, err);
            if (!frame) return false;
            featurize::PlanState &ps = state[static_cast<size_t>(s)];
            if (s != d.decider) {
                ps.skip(f.spec, *frame);
                continue;
            }
            ps.observe(f.spec, *frame);
            if (ps.plan_point()) {
                Annotation a;
                a.decision = i;
                a.plan.seat = s;
                a.plan.game = d.game;
                a.plan.sideboarding = d.sideboarding;
                a.plan.decision = d.decision;
                a.plan.row = points++ % 2 == 0 ? 1 : 0;
                a.plan.card = a.plan.row ? ps.candidates()[0].card : -1;
                if (!ps.set_plan(static_cast<size_t>(a.plan.row), err)) return false;
                out->push_back(a);
            }
            if (d.reply >= 0) ps.note_reply(f.spec, *frame, d.reply);
        }
    }
    return true;
}

// The log at `from` with a PLAN line before the reply of each annotation's decision.
static bool write_annotated(
    const std::string &from, const std::string &to, const std::vector<Annotation> &notes, std::string *err) {
    std::string text;
    if (!rmwork::read_file(from, &text)) {
        *err = "cannot read " + from;
        return false;
    }
    std::map<size_t, const rmwork::RmlogPlan *> at;
    for (const Annotation &a : notes) at[a.decision] = &a.plan;
    std::string out;
    bool decisions = false;
    size_t reply = 0;
    size_t start = 0;
    while (start < text.size()) {
        size_t nl = text.find('\n', start);
        if (nl == std::string::npos) nl = text.size();
        const std::string line = text.substr(start, nl - start);
        start = nl + 1;
        if (decisions && !line.empty() && line != "QUIT") {
            const auto it = at.find(reply++);
            if (it != at.end()) {
                const rmwork::RmlogPlan &p = *it->second;
                out += "PLAN " + std::string(p.seat ? "B" : "A") + " " + std::to_string(p.game) + " " +
                       (p.sideboarding ? "1" : "0") + " " + std::to_string(p.decision) + " " + std::to_string(p.row) +
                       " " + std::to_string(p.card) + "\n";
            }
        }
        if (line == "DECISIONS") decisions = true;
        out += line + "\n";
    }
    return rmwork::write_file_atomic(to, out, err);
}

static std::vector<std::string> episodes_in(const std::string &dir) {
    std::vector<std::string> out;
    DIR *d = opendir(dir.c_str());
    if (!d) return out;
    while (const dirent *e = readdir(d)) {
        const std::string n = e->d_name;
        if (n.size() > 7 && n.compare(n.size() - 7, 7, ".rmtraj") == 0) out.push_back(dir + "/" + n);
    }
    closedir(d);
    std::sort(out.begin(), out.end());
    return out;
}

// The plan steps: one per annotation, at its decision, from the log and the episodes alike.
static void check_steps(const rmwork::CheckFn &check, const rmwork::Match &m, const std::vector<Annotation> &notes) {
    using namespace rmwork;
    const MatchPlans &P = m.plans;
    check(P.present && P.built, "plans: not built: " + P.error);
    check(P.problems.empty(), "plans: problems: " + (P.problems.empty() ? std::string() : P.problems[0]));
    check(m.log.plans.size() == notes.size(), "plans: the log's annotations are not the test's");
    check(P.episode_steps.size() == notes.size(),
        "plans: " + std::to_string(P.episode_steps.size()) + " episode plan steps for " +
            std::to_string(notes.size()) + " annotations");
    check(P.steps.size() == notes.size(),
        "plans: " + std::to_string(P.steps.size()) + " plan steps for " + std::to_string(notes.size()) + " annotations");
    size_t reserves = 0;
    for (size_t k = 0; k < P.steps.size() && k < notes.size(); ++k) {
        const PlanStepInfo &s = P.steps[k];
        const Annotation &a = notes[k];
        const std::string at = "plans: plan step " + std::to_string(k + 1) + ": ";
        check(s.decision == a.decision && s.seat == a.plan.seat && s.row == a.plan.row && s.card == a.plan.card,
            at + "not the annotation's decision, seat, row or card");
        check(s.from_log && s.episode_step >= 0, at + "not both from the log and an episode");
        if (s.episode_step >= 0)
            check(P.episode_steps[static_cast<size_t>(s.episode_step)].chosen == s.row,
                at + "the episode's row is not the log's");
        check(P.at[s.decision].step == static_cast<int>(k), at + "its decision does not name it");
        check(!s.candidates.empty() && static_cast<size_t>(s.row) <= s.candidates.size(), at + "its rows");
        if (s.row > 0) {
            ++reserves;
            check(s.plan >= 0 && P.plans[static_cast<size_t>(s.plan)].made_at == s.decision &&
                      P.plans[static_cast<size_t>(s.plan)].card == s.card,
                at + "made no plan of its card at its decision");
        } else {
            check(s.plan < 0, at + "row 0 made a plan");
        }
    }
    check(reserves == P.plans.size() && reserves > 0,
        "plans: " + std::to_string(P.plans.size()) + " plans for " + std::to_string(reserves) + " reserve rows");
}

// Each plan is in force at exactly its decisions; a seat has at most one; reserved handles only in
// the views that see the planner's hand.
static void check_in_force(const rmwork::CheckFn &check, const rmwork::Match &m) {
    using namespace rmwork;
    const MatchPlans &P = m.plans;
    bool exact = true, views = true, margins = true;
    for (size_t i = 0; i < m.decisions.size(); ++i) {
        const DecisionPlans &d = P.at[i];
        for (int s = 0; s < 2; ++s) {
            int want = -1;
            for (size_t k = 0; k < P.plans.size(); ++k) {
                const PlanInfo &p = P.plans[k];
                const size_t end = p.ended_at < 0 ? m.decisions.size() : static_cast<size_t>(p.ended_at);
                if (p.seat == s && i >= p.made_at && i < end) want = static_cast<int>(k);
            }
            if (d.in_force[static_cast<size_t>(s)] != want) exact = false;
            const uint64_t own = d.reserved[static_cast<size_t>(s)][static_cast<size_t>(s)];
            const uint64_t opp = d.reserved[static_cast<size_t>(1 - s)][static_cast<size_t>(s)];
            if (opp != 0 || ((want >= 0) != (own != 0)) || (want < 0 && d.reserved[VIEW_OMNI][static_cast<size_t>(s)]))
                views = false;
        }
        const int decider = m.decisions[i].decider;
        if (decider >= 0 && (d.in_force[static_cast<size_t>(decider)] >= 0) != !d.margins.empty()) margins = false;
        if (!d.margins.empty() && d.margins.size() != static_cast<size_t>(m.decisions[i].menu_rows)) margins = false;
    }
    check(exact, "plans: a decision's plan in force is not the plan made before it and not yet ended");
    check(views, "plans: a reserved card's handle is given to a view that does not see its seat's hand");
    check(margins, "plans: the reserve margins are not the decider's menu's exactly while its plan is in force");
    size_t ended = 0;
    for (const PlanInfo &p : P.plans) ended += p.outcome != featurize::PlanOutcome::NONE ? 1 : 0;
    check(ended == P.plans.size(), "plans: a finished match left a plan without an outcome");
}

// The omniscient log's plan lines are the engine's narrative's, the derived ends the same text; each
// seat's log holds only its own plans' lines.
static void check_logs(const rmwork::CheckFn &check, const rmwork::Match &m) {
    using namespace rmwork;
    std::multiset<std::string> narrative_ends, derived_ends;
    size_t made = 0;
    for (const LogLine &l : m.logs[VIEW_OMNI]) {
        if (l.kind != LogLine::Kind::PLAN) continue;
        if (l.text.find(" plans to keep mana for ") != std::string::npos) {
            ++made;
        } else {
            narrative_ends.insert(l.text);
        }
    }
    for (const PlanInfo &p : m.plans.plans) derived_ends.insert(plan_ended_line(m, p));
    check(made == m.plans.plans.size(),
        "plans: the narrative has " + std::to_string(made) + " plans made, the data " +
            std::to_string(m.plans.plans.size()));
    check(narrative_ends == derived_ends, "plans: the plans' outcomes are not the engine's narrative's");
    for (int s = 0; s < 2; ++s) {
        size_t own = 0;
        bool other = false;
        for (const LogLine &l : m.logs[static_cast<size_t>(s)]) {
            if (l.kind != LogLine::Kind::PLAN) continue;
            if (l.seat != s || l.text.compare(0, 8, s ? "Player B" : "Player A") != 0) other = true;
            ++own;
        }
        size_t want = 0;
        for (const PlanInfo &p : m.plans.plans) want += p.seat == s ? 2 : 0;
        check(!other, std::string("plans: seat ") + (s ? "B" : "A") + "'s log holds the opponent's plan line");
        check(own == want, std::string("plans: seat ") + (s ? "B" : "A") + "'s log has " + std::to_string(own) +
                               " plan lines for " + std::to_string(want));
    }
}

// The Table's badges in each view at the decisions with a plan in force (or a plan step).
static void check_table(const rmwork::CheckFn &check, rmwork::App &app, const std::function<void(int)> &frames) {
    using namespace rmwork;
    ReplaySession &s = app.replay();
    const Match &m = *s.match();
    size_t badged = 0, breaks = 0;
    bool exact = true, hidden = true, marked = true;
    for (size_t i = 0; i < m.decisions.size(); ++i) {
        const DecisionPlans &d = m.plans.at[i];
        if (d.in_force[0] < 0 && d.in_force[1] < 0) continue;
        for (int v = 0; v < VIEW_COUNT; ++v) {
            s.go_to(i);
            s.set_view(v);
            frames(1);
            const TableModel *t = app.table().model();
            if (!t) {
                exact = false;
                continue;
            }
            std::set<uint64_t> want, got;
            for (int p = 0; p < 2; ++p) {
                const uint64_t h = d.reserved[static_cast<size_t>(v)][static_cast<size_t>(p)];
                const int k = h ? t->find(h) : -1;
                if (k >= 0 && t->objects[static_cast<size_t>(k)].in_hand) want.insert(h);
                if (v == p && d.in_force[static_cast<size_t>(p)] >= 0 && k < 0) exact = false;
            }
            bool any_break = false;
            for (const TableObject &o : t->objects) {
                if (o.reserved) got.insert(o.handle);
                any_break = any_break || o.breaks_plan;
            }
            if (got != want) exact = false;
            badged += got.size();
            const int decider = m.decisions[i].decider;
            const bool sees = v == VIEW_OMNI || v == decider;
            if (!sees && any_break) marked = false;
            if (any_break) ++breaks;
            // The opponent's view: none of the planner's reserved cards.
            for (int p = 0; p < 2; ++p)
                if (v != VIEW_OMNI && v != p && d.reserved[static_cast<size_t>(v)][static_cast<size_t>(p)]) hidden = false;
        }
    }
    check(exact, "plans: the Table's reserved badges are not the views' reserved cards");
    check(hidden, "plans: the Table badges a card of the opponent's plan");
    check(marked, "plans: the Table marks a row that breaks a plan in a view that does not see the decision");
    check(badged > 0, "plans: the Table badged no reserved card");
    std::printf("Plans: Table: %zu reserved badges, %zu views with a row that breaks a plan\n", badged, breaks);
}

// The Inspector's and Choices' plan rows: the plan step to the deciding seat and the omniscient
// viewer only; a seat's plan in force only to itself and the omniscient viewer.
static void check_tools(const rmwork::CheckFn &check, rmwork::App &app) {
    using namespace rmwork;
    ReplaySession &s = app.replay();
    const Match &m = *s.match();
    ToolData td;
    bool step_ok = true, force_ok = true, fields_ok = true;
    for (const PlanStepInfo &st : m.plans.steps) {
        for (int v = 0; v < VIEW_COUNT; ++v) {
            const DecisionPlanView pv = decision_plan_view(m, st.decision, v);
            const bool sees = v == VIEW_OMNI || v == st.seat;
            if ((pv.step != nullptr) != sees) step_ok = false;
            if (pv.step && (pv.step_rows.size() != st.candidates.size() + 1 || pv.step_rows[0] != "No plan"))
                step_ok = false;
            if (!sees && !pv.margins.empty()) step_ok = false;
            s.go_to(st.decision);
            s.set_view(v);
            if (!td.refresh(s, app.table())) {
                fields_ok = false;
                continue;
            }
            bool field = false;
            for (const InspectorField &fl : inspector_fields(td))
                if (fl.name == "Plan step") field = true;
            if (field != sees) fields_ok = false;
        }
    }
    for (size_t i = 0; i < m.decisions.size(); ++i)
        for (int p = 0; p < 2; ++p) {
            const bool in_force = m.plans.at[i].in_force[static_cast<size_t>(p)] >= 0;
            for (int v = 0; v < VIEW_COUNT; ++v) {
                const DecisionPlanView pv = decision_plan_view(m, i, v);
                const bool shown = !pv.in_force[static_cast<size_t>(p)].empty();
                if (shown != (in_force && (v == VIEW_OMNI || v == p))) force_ok = false;
            }
        }
    check(step_ok, "plans: a plan step is shown to a view that does not see its decision, or not to one that does");
    check(force_ok, "plans: a plan in force is shown to the opponent's view, or not to its own");
    check(fields_ok, "plans: the Inspector's Plan step field is not exactly where the plan step is seen");
    s.go_to(0);
    s.set_view(VIEW_A);
}

// A match without plans has none, and replays as before.
static void check_plain(const rmwork::CheckFn &check, rmwork::App &app, const std::function<void(int)> &frames,
    const std::string &plain_log) {
    using namespace rmwork;
    if (!open_wait(app, frames, plain_log, {})) {
        check(false, "plans: the plain match does not open");
        return;
    }
    const Match &m = *app.replay().match();
    check(!m.plans.present && !m.plans.built && m.plans.at.empty() && m.plans.steps.empty(),
        "plans: a match without plan annotations has plan data");
    check(replay_arguments(m.log).empty(), "plans: a log without annotations is replayed with extra arguments");
    bool lines = false;
    for (int v = 0; v < VIEW_COUNT; ++v)
        for (const LogLine &l : m.logs[static_cast<size_t>(v)]) lines = lines || l.kind == LogLine::Kind::PLAN;
    check(!lines, "plans: a match without plans has plan lines");
    check(decision_plan_view(m, 0, VIEW_OMNI).any() == false, "plans: a match without plans shows a plan");
}

// A run directory with tables/spec.json, the plan input's "plan" key in it or not, and an export.
static bool write_tables(const std::string &run, bool plan) {
    std::string err;
    const std::string spec =
        std::string("{\"format\": \"feature_spec\"") + (plan ? ", \"plan\": {\"kinds\": [\"RESERVE\"]}" : "") + "}";
    return rmwork::make_dirs(run + "/tables") && rmwork::make_dirs(run + "/ckpt") &&
           rmwork::write_file_atomic(run + "/tables/spec.json", spec, &err) &&
           rmwork::write_file_atomic(run + "/ckpt/final.ts.pt", "x", &err);
}

// `flag` appears `times` times in `args`.
static bool has_flag(const std::vector<std::string> &args, const std::string &flag, int times) {
    return std::count(args.begin(), args.end(), flag) == times;
}

namespace rmwork {

void check_plan_spec_units(const CheckFn &check, const std::string &tmp) {
    const std::string root = tmp + "/plan_spec";
    const std::string plan = root + "/runs/planned", plain = root + "/runs/plain";
    check(write_tables(plan, true) && write_tables(plain, false), "Plan spec: the fixture cannot be written");
    const std::string plan_model = plan + "/ckpt/final.ts.pt", plain_model = plain + "/ckpt/final.ts.pt";
    check(model_spec(plan_model) == ModelSpec::PLAN, "Plan spec: a model whose tables have the plan key is not PLAN");
    check(model_spec(plain_model) == ModelSpec::PLAIN, "Plan spec: a model whose tables lack the plan key is not PLAIN");
    check(model_spec(root + "/models.zip!a.ts.pt") == ModelSpec::UNKNOWN && model_spec(tmp + "/x.ts.pt") == ModelSpec::UNKNOWN,
        "Plan spec: a zipped export or one without tables is not UNKNOWN");
    const std::string latest = root + "/runs/latest";
    std::string err;
    make_dirs(latest);
    check(write_file_atomic(latest + "/latest.json", "{\"run_dir\": \"" + plan + "\"}", &err) &&
              model_spec(latest + "/policy.ts.pt") == ModelSpec::PLAN,
        "Plan spec: runs/latest/ does not take its run_dir's tables");

    // Play: the engine runs with --feature-plan when the model opponent is on the plan input.
    NewGameSettings g;
    g.opponent = "model";
    g.model = plan_model;
    PlayConfig c;
    std::string why;
    check(play_config_from(g, &c, &why) && c.plan_input &&
              has_flag(play_arguments(c, "/x/game.rmlog", "/repo", "python3"), "--feature-plan", 1),
        "Plan spec: Play against a plan-input model does not run the engine with --feature-plan");
    g.model = plain_model;
    check(play_config_from(g, &c, &why) && !c.plan_input &&
              has_flag(play_arguments(c, "/x/game.rmlog", "/repo", "python3"), "--feature-plan", 0),
        "Plan spec: Play against a plain model runs the engine with --feature-plan");

    // Simulate: one flag for two plan-input models; a refusal naming the migration for mixed specs.
    SimulateSettings ss;
    for (auto &seat : ss.seats) {
        seat.agent = "model";
        seat.model = plan_model;
    }
    SimConfig sc;
    check(sim_config_from(ss, &sc, &why) && one_spec(sc, &why), "Plan spec: two plan-input models are refused");
    SimMatch m;
    m.seed = 1;
    const std::array<std::string, 2> models = {{plan_model, plan_model}};
    check(has_flag(simulation_arguments(sc, m, "/x/m.rmlog", models, "/repo", "python3"), "--feature-plan", 1),
        "Plan spec: Simulate of plan-input models does not pass --feature-plan once");
    ss.seats[1].model = plain_model;
    why.clear();
    check(sim_config_from(ss, &sc, &why) && !one_spec(sc, &why) &&
              why.find("python -m rmlearn.migrate SRC --plan-input") != std::string::npos,
        "Plan spec: mixed specs are not refused with the migration named: " + why);
    ss.seats[0].agent = "explore";
    check(sim_config_from(ss, &sc, &why) && one_spec(sc, &why) &&
              has_flag(simulation_arguments(sc, m, "/x/m.rmlog", models, "/repo", "python3"), "--feature-plan", 0),
        "Plan spec: a plain model against explore is refused or given --feature-plan");

    // The Models tool: an export on the plan input's spec is compatible with --feature-plan.
    featurize::Manifest now, now_plan, model;
    now.spec_hash = "plain";
    now.vocab_hash = now_plan.vocab_hash = model.vocab_hash = "v";
    now.text_model = now_plan.text_model = model.text_model = "t";
    now.layout_hash = now_plan.layout_hash = model.layout_hash = "l";
    now.tables_digest = now_plan.tables_digest = model.tables_digest = "d";
    now_plan.spec_hash = model.spec_hash = "plan";
    const CompatVerdict planned = compat_verdict_specs(model, now, now_plan, true);
    check(planned.compat == PolicyCompat::COMPATIBLE && planned.plan_input &&
              std::string(compat_verdict_text(planned)) == "compatible (--feature-plan)",
        "Plan spec: a plan-input export is not compatible with --feature-plan: " + std::string(compat_verdict_text(planned)));
    model.spec_hash = "plain";
    const CompatVerdict same = compat_verdict_specs(model, now, now_plan, true);
    check(same.compat == PolicyCompat::COMPATIBLE && !same.plan_input, "Plan spec: a plain export is not plain compatible");
    model.spec_hash = "other";
    check(compat_verdict_specs(model, now, now_plan, true).compat == PolicyCompat::INCOMPATIBLE &&
              compat_verdict_specs(model, now, featurize::Manifest(), true).compat == PolicyCompat::INCOMPATIBLE,
        "Plan spec: another spec is not incompatible");
}

void check_plans_data(const CheckFn &check, App &app, const std::function<void(int)> &frames, const PlanTestEnv &env,
    const std::string &plain_log, PlanTestLogs *logs) {
    make_dirs(env.tmp);
    const std::string log0 = env.tmp + "/explore.rmlog", log1 = env.tmp + "/planned.rmlog";
    std::string err;
    const bool played = run_engine(env,
        {"--deck-a", DECK, "--deck-b", DECK, "--agent-a", "explore", "--agent-b", "explore", "--game-seed",
            std::to_string(SEED), "--decision-log", log0},
        env.tmp + "/explore.txt", &err);
    check(played, "plans: the explore game: " + err);
    if (!played) return;
    check(open_wait(app, frames, log0, {}), "plans: the explore game does not open");
    if (!app.replay().loaded()) return;
    check(!app.replay().match()->plans.present, "plans: an explore game has plan data");
    featurize::Featurization f;
    if (!load_plan_features(env.engine, env.workdir, env.tmp + "/cards.rmst", &f, &err)) {
        check(false, "plans: the featurizer's inputs: " + err);
        return;
    }
    std::vector<Annotation> notes;
    check(find_plan_points(*app.replay().match(), f, &notes, &err), "plans: the plan points: " + err);
    check(notes.size() >= 3, "plans: only " + std::to_string(notes.size()) + " plan points in the explore game");
    if (notes.size() < 2) return;
    check(write_annotated(log0, log1, notes, &err), "plans: the annotated log: " + err);
    const std::string traj = env.tmp + "/traj";
    make_dirs(traj);
    // The engine checks every annotation (a plan point of its seat, the row's card) and records the plan steps.
    const bool replayed =
        run_engine(env, {"--replay", log1, "--feature-plan", "--trajectory-out", traj}, env.tmp + "/replay.txt", &err);
    check(replayed, "plans: the engine's --replay --feature-plan of the annotated log: " + err);
    const std::vector<std::string> eps = episodes_in(traj);
    check(eps.size() == 1, "plans: " + std::to_string(eps.size()) + " episodes of the annotated log's replay");
    if (logs && replayed) {
        logs->explore = log0;
        logs->planned = log1;
        logs->episodes = eps;
    }
    app.set_load_target(-1, -1, 0);
    if (!open_wait(app, frames, log1, eps)) {
        check(false, "plans: the annotated log does not open: " + app.error_message());
        return;
    }
    const Match &m = *app.replay().match();
    check(!m.plans.steps.empty() && app.replay().cursor() == m.plans.steps[0].decision,
        "plans: --plan-step's load target is not the first plan step's decision");
    std::string bytes;
    read_file(log1, &bytes);
    const EngineIdentity id = engine_identity(env.engine);
    check(replay_arguments(m.log) == std::vector<std::string>{"--feature-plan"} &&
              replay_cache_key(bytes, id, replay_arguments(m.log)) != replay_cache_key(bytes, id),
        "plans: the annotated log's replay is not keyed by --feature-plan");
    check_steps(check, m, notes);
    if (!m.plans.built) return;
    check_in_force(check, m);
    check_logs(check, m);
    check_table(check, app, frames);
    check_tools(check, app);
    size_t ended[featurize::PLAN_OUTCOMES] = {};
    for (const PlanInfo &p : m.plans.plans) ++ended[static_cast<size_t>(p.outcome)];
    std::printf("Plans: %zu plan steps, %zu plans (cast at the end step %zu, in response %zu, on its own turn %zu, "
                "left the hand %zu, dropped %zu)\n",
        m.plans.steps.size(), m.plans.plans.size(), ended[1], ended[2], ended[3], ended[4], ended[5]);
    // The second open is the cache's: the same plans.
    const size_t steps = m.plans.steps.size(), plans = m.plans.plans.size();
    if (open_wait(app, frames, log1, eps)) {
        const Match &again = *app.replay().match();
        check(again.from_cache && again.plans.steps.size() == steps && again.plans.plans.size() == plans,
            "plans: the cached replay's plans are not the first open's");
    }
    check_plain(check, app, frames, plain_log);
}

}  // namespace rmwork
