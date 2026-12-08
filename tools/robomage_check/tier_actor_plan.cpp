#include <signal.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <string>
#include <vector>

#include "../../src/featurize/json.h"
#include "../../src/featurize/setup.h"
#include "actor.h"
#include "proc.h"
#include "scan.h"
#include "traj.h"
#include "util.h"

// ── robomage_check actor tier: the plan input (--feature-plan; docs/featurizer.md §3.8) ──────────
//
// Under <out>/actor/plan/: the reference policy over tables exported with the plan types (rmfeat
// --plan), nn: self-play bo3 matches making plans; their decision logs' PLAN annotations, the
// episodes' plan steps, the narrative, trace and NN-STATS counts against each other; replays,
// reruns, re-featurization, rmserve and the continuous actor's results counters.

using featurize::Json;

namespace {

const char *const TIER = "actor";
const char *const TEXT_TABLE = "resources/embeddings/oracle_text.rmtb";
const size_t MAX_FAILS = 20;

// Counts read from a match's outputs.
struct PlanCounts {
        size_t annotations = 0, reserves = 0;        // PLAN lines, those with a row > 0
        size_t made = 0, ended = 0, game_end = 0;    // narrative lines: plans made, ended, ended at a game's end
        size_t trace_steps = 0, trace_in_force = 0;  // --trace-decisions lines
        size_t stats_steps = 0, stats_plans = 0, stats_outcomes = 0, stats_decisions = 0;  // NN-STATS
};

}  // namespace

static bool plan_policy(const rmcheck::Options &opt, rmcheck::Report &rep, const rmcheck::ActorSetup &a,
    const std::string &dir, std::string *ts);
static rmcheck::ProcSpec nn_spec(
    const rmcheck::Options &opt, const rmcheck::ActorSetup &a, const std::vector<std::string> &args);
static std::string run_problem(const rmcheck::ProcResult &r, const std::string &transcript);
static std::string decisions_of(const std::string &rmlog);
static std::string result_lines(const std::string &out);
static size_t stat_value(const std::string &line, const char *key);
static PlanCounts count_plans(const std::string &out, const std::string &rmlog);
static void check_counts(const PlanCounts &c, std::vector<std::string> *fails);
static void check_plan_steps(const std::vector<rmcheck::EpisodeFile> &eps, size_t *plan_steps, size_t *reserves,
    std::vector<std::string> *fails);
static void check_refusals(
    const rmcheck::Options &opt, rmcheck::Report &rep, const rmcheck::ActorSetup &a, const std::string &ts);
static void check_actor_loop(const rmcheck::Options &opt, rmcheck::Report &rep, const rmcheck::ActorSetup &a,
    const std::string &dir, const std::string &ts, size_t *game_end);

// The reference policy (TorchScript) over tables exported with the plan types (rmfeat --plan),
// rebuilt when its stamp (their spec hash and the script's) changes; `ts` gets its path.
static bool plan_policy(const rmcheck::Options &opt, rmcheck::Report &rep, const rmcheck::ActorSetup &a,
    const std::string &dir, std::string *ts) {
    const std::string tables = rmcheck::path_join(dir, "tables"), prefix = rmcheck::path_join(dir, "ref");
    rmcheck::remove_tree(tables);
    rmcheck::make_dirs(tables);
    rmcheck::ProcSpec exp;
    exp.argv = {opt.rmfeat, "--export-tables", a.cards, tables, "--text-table", TEXT_TABLE, "--plan"};
    exp.cwd = opt.bin_dir;
    exp.merge_stderr = true;
    const rmcheck::ProcResult er = rmcheck::run_process(exp);
    rmcheck::write_file(rmcheck::path_join(dir, "export_tables.txt"), er.out);
    if (!er.ok()) {
        rep.error(TIER, "plan: rmfeat --export-tables --plan " + er.status_text() + " (see " + dir + ")");
        return false;
    }
    *ts = prefix + ".ts.pt";
    std::string spec, script, old;
    rmcheck::read_file(rmcheck::path_join(tables, "spec.json"), &spec);
    rmcheck::read_file(a.script, &script);
    const std::string stamp =
        std::to_string(std::hash<std::string>()(spec)) + " " + std::to_string(std::hash<std::string>()(script)) + "\n";
    if (rmcheck::read_file(prefix + ".stamp", &old) && old == stamp && rmcheck::file_exists(*ts)) return true;
    rmcheck::ProcSpec build;
    build.argv = {a.python, a.script, "build", "--tables", tables, "--out", prefix, "--text-table",
        rmcheck::path_join(opt.bin_dir, TEXT_TABLE), "--formats", "ts"};
    build.timeout_s = 600;
    build.merge_stderr = true;
    build.env = {"HIP_VISIBLE_DEVICES=-1", "CUDA_VISIBLE_DEVICES=-1"};
    const rmcheck::ProcResult r = rmcheck::run_process(build);
    rmcheck::write_file(rmcheck::path_join(dir, "build_reference_policy.txt"), r.out);
    if (!r.ok()) {
        rep.error(TIER, "plan: make_reference_policy.py build (plan tables) " + r.status_text() + " (see " + dir + ")");
        return false;
    }
    rmcheck::write_file(prefix + ".stamp", stamp);
    return true;
}

static rmcheck::ProcSpec nn_spec(
    const rmcheck::Options &opt, const rmcheck::ActorSetup &a, const std::vector<std::string> &args) {
    rmcheck::ProcSpec spec;
    spec.argv = {a.nn_binary};
    spec.argv.insert(spec.argv.end(), args.begin(), args.end());
    spec.cwd = opt.bin_dir;
    spec.timeout_s = 1800;
    spec.env = {"HIP_VISIBLE_DEVICES=-1", "CUDA_VISIBLE_DEVICES=-1"};
    return spec;
}

// "" when the run ended well with no error or warning line and no drawn game, else what went wrong
// (the transcript is saved to `transcript`).
static std::string run_problem(const rmcheck::ProcResult &r, const std::string &transcript) {
    rmcheck::write_file(transcript, r.out + "\n=== engine stderr ===\n" + r.err);
    if (!r.ok()) return r.status_text() + " (see " + transcript + ")";
    for (const std::string &line : rmcheck::split_lines(r.out))
        if (rmcheck::starts_with(line, "GAME_RESULT: ") && rmcheck::ends_with(line, " draw"))
            return "a drawn game (see " + transcript + ")";
    std::vector<rmcheck::ScanLine> errs, warns;
    rmcheck::scan_transcript(r.out + r.err, &errs, &warns);
    if (!errs.empty()) return rmcheck::quoted(errs[0].line) + " (see " + transcript + ")";
    if (!warns.empty()) return rmcheck::quoted(warns[0].line) + " (see " + transcript + ")";
    return "";
}

// A decision log's lines after its header (decisions and annotations), "" when it cannot be read.
static std::string decisions_of(const std::string &rmlog) {
    std::string text;
    if (!rmcheck::read_file(rmlog, &text)) return "";
    const size_t at = text.find("DECISIONS\n");
    return at == std::string::npos ? "" : text.substr(at + 10);
}

static std::string result_lines(const std::string &out) {
    std::string r;
    for (const std::string &line : rmcheck::split_lines(out))
        if (rmcheck::starts_with(line, "GAME_RESULT: ") || rmcheck::starts_with(line, "MATCH_RESULT: "))
            r += line + "\n";
    return r;
}

// The value of ` <key>=` in an NN-STATS line (0 when absent).
static size_t stat_value(const std::string &line, const char *key) {
    const std::string k = std::string(" ") + key + "=";
    const size_t at = line.find(k);
    return at == std::string::npos ? 0 : std::strtoull(line.c_str() + at + k.size(), nullptr, 10);
}

static PlanCounts count_plans(const std::string &out, const std::string &rmlog) {
    PlanCounts c;
    for (const std::string &line : rmcheck::split_lines(decisions_of(rmlog))) {
        if (!rmcheck::starts_with(line, "PLAN ")) continue;
        ++c.annotations;
        char seat = 0;
        long long g = 0, sb = 0, d = 0, row = 0, card = 0;
        if (std::sscanf(line.c_str() + 5, "%c %lld %lld %lld %lld %lld", &seat, &g, &sb, &d, &row, &card) == 6 &&
            row > 0)
            ++c.reserves;
    }
    for (const std::string &line : rmcheck::split_lines(out)) {
        if (rmcheck::contains(line, " plans to keep mana for ")) ++c.made;
        if (rmcheck::contains(line, "'s plan for ") && rmcheck::contains(line, " ends: ")) {
            ++c.ended;
            if (rmcheck::contains(line, "dropped at the game's end")) ++c.game_end;
        }
        if (rmcheck::starts_with(line, "| plan step: ")) ++c.trace_steps;
        if (rmcheck::starts_with(line, "| plan in force: ")) ++c.trace_in_force;
        if (rmcheck::starts_with(line, "NN-STATS: ")) {
            c.stats_steps += stat_value(line, "plan_steps");
            c.stats_plans += stat_value(line, "plans");
            c.stats_decisions += stat_value(line, "decisions");
            for (const char *k : {"plans_cast_end_step", "plans_cast_response", "plans_cast_own_turn",
                     "plans_left_hand", "plans_dropped"})
                c.stats_outcomes += stat_value(line, k);
        }
    }
    return c;
}

// The match's counts agree: PLAN lines = NN-STATS plan steps = trace blocks; reserve rows = plans
// made (NN-STATS, narrative) = plans ended (narrative, NN-STATS outcomes); some of each row.
static void check_counts(const PlanCounts &c, std::vector<std::string> *fails) {
    auto n = [](size_t v) { return std::to_string(v); };
    if (c.annotations == 0 || c.annotations != c.stats_steps || c.annotations != c.trace_steps)
        fails->push_back("plan steps: " + n(c.annotations) + " PLAN lines, NN-STATS plan_steps " + n(c.stats_steps) +
                         ", " + n(c.trace_steps) + " trace blocks");
    if (c.reserves == 0 || c.reserves == c.annotations || c.reserves != c.stats_plans || c.reserves != c.made ||
        c.reserves != c.ended || c.reserves != c.stats_outcomes)
        fails->push_back("plans: " + n(c.reserves) + " reserve rows of " + n(c.annotations) + " PLAN lines, NN-STATS " +
                         n(c.stats_plans) + " made and " + n(c.stats_outcomes) + " ended, narrative " + n(c.made) +
                         " made and " + n(c.ended) + " ended (want both rows chosen, all equal)");
    if (c.reserves > 0 && c.trace_in_force == 0) fails->push_back("no '| plan in force:' trace line");
}

// Every plan step: μ a distribution with mass at its row, its row a plan row, plan_card -1, followed
// by its decision's step (same seat and key, not a plan step) whose plan_card is a token exactly
// when the row reserved a card.
static void check_plan_steps(const std::vector<rmcheck::EpisodeFile> &eps, size_t *plan_steps, size_t *reserves,
    std::vector<std::string> *fails) {
    for (const rmcheck::EpisodeFile &e : eps) {
        const std::vector<featurize::EpisodeStep> &st = e.ep.steps;
        for (size_t i = 0; i < st.size(); ++i) {
            const featurize::EpisodeStep &s = st[i];
            if (!s.plan_step) continue;
            ++*plan_steps;
            const std::string at = e.name + " step " + std::to_string(i) + ": ";
            double sum = 0;
            for (float m : s.mu) sum += m;
            if (!s.has_mu || s.chosen < 0 || static_cast<size_t>(s.chosen) >= s.mu.size() ||
                std::fabs(sum - 1) > 1e-4 || s.mu[static_cast<size_t>(s.chosen)] <= 0)
                fails->push_back(at + "the plan step's mu is no distribution with mass at its row");
            if (s.plan_card != -1) fails->push_back(at + "a plan step with a plan in force");
            if (s.chosen > 0) ++*reserves;
            if (i + 1 >= st.size() || st[i + 1].plan_step || st[i + 1].seat != s.seat || st[i + 1].game != s.game ||
                st[i + 1].decision != s.decision || st[i + 1].sideboarding != s.sideboarding) {
                fails->push_back(at + "not followed by its decision's step");
                continue;
            }
            if ((st[i + 1].plan_card >= 0) != (s.chosen > 0))
                fails->push_back(at + "row " + std::to_string(s.chosen) + ", the decision's plan_card " +
                                 std::to_string(st[i + 1].plan_card));
        }
    }
}

// The exports across the option: the plain export under --feature-plan and the plan export without
// it are refused (spec_hash: rebuild it from its checkpoint).
static void check_refusals(
    const rmcheck::Options &opt, rmcheck::Report &rep, const rmcheck::ActorSetup &a, const std::string &ts) {
    const struct {
            std::string model;
            bool plan;
    } cases[] = {{a.ts(), true}, {ts, false}};
    bool ok = true;
    for (const auto &c : cases) {
        std::vector<std::string> args = {"--agent-a", "nn:" + c.model, "--agent-b", "explore", "--game-seed", "1"};
        if (c.plan) args.push_back("--feature-plan");
        rmcheck::ProcSpec r = nn_spec(opt, a, args);
        r.merge_stderr = true;
        const rmcheck::ProcResult res = rmcheck::run_process(r);
        if (res.ok() || !rmcheck::contains(res.out, "spec_hash") ||
            !rmcheck::contains(res.out, "rebuild it from its checkpoint")) {
            ok = false;
            rep.error(TIER, "plan: nn:" + c.model + (c.plan ? " under" : " without") +
                                " --feature-plan: expected a spec_hash refusal (rebuild the export), got " +
                                res.status_text() + ": " + rmcheck::quoted(rmcheck::trim(res.out).substr(0, 200)));
        }
    }
    if (ok)
        rep.info(
            "plan: an export of the tables without the plan input is refused under --feature-plan, the plan "
            "export without it (spec_hash: rebuild it from its checkpoint)");
}

// robomage_nn --actor under --feature-plan, nn: self-play over two bo3 matches: every results line
// has each seat's plans_<x> and its outcomes summing to it, the totals the reserve rows of the
// runs' decision logs; and the actor smoke run's results (no --feature-plan) have no plan field.
static void check_actor_loop(const rmcheck::Options &opt, rmcheck::Report &rep, const rmcheck::ActorSetup &a,
    const std::string &dir, const std::string &ts, size_t *game_end) {
    const std::string adir = rmcheck::path_join(dir, "actor"), out = rmcheck::path_join(adir, "run");
    rmcheck::remove_tree(adir);
    rmcheck::make_dirs(adir);
    const std::string schedule = rmcheck::path_join(adir, "schedule.json");
    const std::string nn = featurize::json_quote("nn:" + ts);
    rmcheck::write_file(schedule,
        "{\"version\": \"plan\", \"entries\": [{\"id\": \"plan_self\", \"format\": \"bo3\", \"swap\": \"sides\", "
        "\"deck_a\": \"league/ur_tempo\", \"deck_b\": \"league/bug\", \"agent_a\": " +
            nn + ", \"agent_b\": " + nn + "}]}\n");
    rmcheck::ProcSpec spec = nn_spec(opt, a,
        {"--actor", "--actor-schedule", schedule, "--actor-out", out, "--actor-id", "3", "--actor-seed",
            std::to_string(opt.seed + 970), "--actor-matches", "2", "--feature-plan", "--narrative"});
    spec.merge_stderr = true;
    const rmcheck::ProcResult r = rmcheck::run_process(spec);
    rmcheck::write_file(out + ".txt", r.out);
    std::vector<std::string> fails;
    if (!r.ok()) fails.push_back("robomage_nn --actor --feature-plan " + r.status_text() + " (see " + out + ".txt)");
    for (const std::string &line : rmcheck::split_lines(r.out))
        if (rmcheck::contains(line, "dropped at the game's end")) ++*game_end;
    std::string text, err;
    size_t lines = 0, plans = 0, reserves = 0;
    if (!fails.empty() || !rmcheck::read_file(rmcheck::path_join(out, "a3.results.jsonl"), &text)) {
        if (fails.empty()) fails.push_back(out + ": no results file");
    } else {
        for (const std::string &line : rmcheck::split_lines(text)) {
            if (line.empty()) continue;
            Json j;
            if (!Json::parse(line, &j, &err)) {
                fails.push_back("a results line does not parse: " + err);
                break;
            }
            ++lines;
            for (const char *x : {"_a", "_b"}) {
                auto get = [&](const std::string &k) -> int64_t {
                    const Json *v = j.get(k);
                    return v && v->is_number() ? v->as_int() : -1;
                };
                const int64_t made = get(std::string("plans") + x);
                int64_t ended = 0;
                bool all = made >= 0;
                for (const char *k : {"cast_end_step", "cast_response", "cast_own_turn", "dropped", "left_hand"}) {
                    const int64_t v = get(std::string("plans_") + k + x);
                    all = all && v >= 0;
                    ended += v;
                }
                if (!all || ended != made)
                    fails.push_back("a results line's plans" + std::string(x) + " (" + std::to_string(made) +
                                    ") is missing or not the sum of its outcomes (" + std::to_string(ended) + ")");
                if (made > 0) plans += static_cast<size_t>(made);
            }
        }
        for (const std::string &dir2 : {rmcheck::path_join(out, "train/rmlog")})
            for (const std::string &f : rmcheck::list_dir(dir2, ".rmlog"))
                reserves += count_plans("", rmcheck::path_join(dir2, f)).reserves;
        if (lines == 0 || plans == 0 || plans != reserves)
            fails.push_back(std::to_string(lines) + " results lines counting " + std::to_string(plans) +
                            " plans, the decision logs' reserve rows " + std::to_string(reserves));
    }
    std::string smoke;
    if (rmcheck::read_file(rmcheck::path_join(a.dir, "smoke/run/a2.results.jsonl"), &smoke) &&
        rmcheck::contains(smoke, "\"plans_"))
        fails.push_back("the actor smoke run (no --feature-plan) has plan fields in its results");
    for (size_t k = 0; k < fails.size() && k < MAX_FAILS; ++k) rep.error(TIER, "plan: actor: " + fails[k]);
    if (fails.empty())
        rep.info("plan: robomage_nn --actor --feature-plan, 2 bo3 matches of nn: self-play: " + std::to_string(lines) +
                 " results lines, " + std::to_string(plans) +
                 " plans each ended one way, as the decision logs' reserve rows; none without the option");
}

namespace rmcheck {

void actor_plan_check(const Options &opt, Report &rep, const ActorSetup &a) {
    const std::string dir = path_join(a.dir, "plan");
    make_dirs(dir);
    std::string ts;
    if (!plan_policy(opt, rep, a, dir, &ts)) return;
    check_refusals(opt, rep, a, ts);
    // opt.seed + 15: at the default seed a match with no drawn game (seed + 13's game 2 ends in a
    // rules draw, Price of Progress killing both players) and a plan dropped at a game's end.
    const std::string seed = std::to_string(opt.seed + 15);
    const std::string live = path_join(dir, "match_live.rmtb"), rmlog = path_join(dir, "match.rmlog");
    for (const char *t : {"traj_match", "traj_replay"}) remove_tree(path_join(dir, t));
    const std::vector<std::string> common = {
        "--feature-plan", "--deck-a", "league/ur_tempo", "--deck-b", "league/bug", "--bo3", "--game-seed", seed};
    const std::string rmserve = path_join(dirname_of(a.nn_binary), "rmserve");
    const std::string sock = path_join(dir, "rmserve.sock");
    ServerRun server;
    std::string err;
    const bool served = file_exists(rmserve) &&
                        start_server(opt, {rmserve, "--socket", sock, "--policy", "0=" + ts}, sock, &server, &err);
    if (!served) rep.error(TIER, "plan: rmserve: " + (err.empty() ? rmserve + " missing" : err));
    struct Run {
            std::string name;
            std::vector<std::string> args;
            ProcResult result;
    };
    std::vector<Run> runs = {
        {"match",
            {"--agent-a", "nn:" + ts + ":stats:dump=" + live, "--agent-b", "nn:" + ts + ":stats", "--trajectory-out",
                path_join(dir, "traj_match"), "--trajectory-omniscient", "--narrative", "--trace-decisions",
                "--decision-log", rmlog},
            {}},
        {"rerun", {"--agent-a", "nn:" + ts, "--agent-b", "nn:" + ts, "--decision-log", path_join(dir, "rerun.rmlog")},
            {}},
        {"argmax",
            {"--agent-a", "nn:" + ts + ":argmax", "--agent-b", "nn:" + ts + ":argmax", "--decision-log",
                path_join(dir, "argmax.rmlog")},
            {}},
        {"remote",
            {"--agent-a", "nn:remote:" + sock + ":argmax", "--agent-b", "nn:remote:" + sock + ":argmax",
                "--decision-log", path_join(dir, "remote.rmlog")},
            {}},
    };
    if (!served) runs.pop_back();
    parallel_for(runs.size(), opt.jobs, [&](size_t i) {
        std::vector<std::string> args = runs[i].args;
        args.insert(args.end(), common.begin(), common.end());
        runs[i].result = run_process(nn_spec(opt, a, args));
    });
    if (served) {
        const ProcResult s = stop_server(&server, SIGTERM);
        write_file(path_join(dir, "rmserve.txt"), s.out + s.err);
    }
    bool ok = true;
    for (const Run &r : runs) {
        const std::string p = run_problem(r.result, path_join(dir, r.name + ".txt"));
        if (p.empty()) continue;
        rep.error(TIER, "plan: " + r.name + ": robomage_nn " + p);
        ok = false;
    }
    if (!ok) return;
    const std::string want = decisions_of(rmlog);
    if (want != decisions_of(path_join(dir, "rerun.rmlog")))
        rep.error(
            TIER, "plan: a rerun with the same seed wrote another decision log (" + dir + "/{match,rerun}.rmlog)");
    else
        rep.info("plan: a rerun of the nn: self-play bo3 under --feature-plan writes the same decision log");
    const std::string argmax = decisions_of(path_join(dir, "argmax.rmlog"));
    if (served) {
        if (argmax.empty() || !contains(argmax, "PLAN ") || argmax != decisions_of(path_join(dir, "remote.rmlog")))
            rep.error(TIER,
                "plan: the nn:remote: argmax match through rmserve is not the in-process one, or has no "
                "plan step (" +
                    dir + "/{argmax,remote}.rmlog)");
        else
            rep.info(
                "plan: nn:remote: through rmserve plays the in-process argmax bo3 under --feature-plan, plan "
                "steps and all");
    }
    PlanCounts c = count_plans(runs[0].result.out + runs[0].result.err, rmlog);
    std::vector<std::string> fails;
    check_counts(c, &fails);
    // The replays: the episodes again, a dump for rmfeat, and a plain replay (annotations unread).
    const std::string dump = path_join(dir, "match_replay.rmd");
    std::vector<std::vector<std::string>> replays = {
        {"--replay", rmlog, "--feature-plan", "--trajectory-out", path_join(dir, "traj_replay"),
            "--trajectory-omniscient"},
        {"--replay", rmlog, "--rmstate-dump", dump},
        {"--replay", rmlog},
    };
    std::vector<ProcResult> rr(replays.size());
    parallel_for(replays.size(), opt.jobs, [&](size_t i) {
        ProcSpec s;
        s.argv = {opt.binary};
        s.argv.insert(s.argv.end(), replays[i].begin(), replays[i].end());
        s.cwd = opt.bin_dir;
        s.timeout_s = 1800;
        rr[i] = run_process(s);
    });
    const char *names[] = {"replay_traj", "replay_dump", "replay_plain"};
    for (size_t i = 0; i < rr.size(); ++i) {
        const std::string p = run_problem(rr[i], path_join(dir, std::string(names[i]) + ".txt"));
        if (!p.empty()) {
            rep.error(TIER, "plan: robomage " + std::string(names[i]) + ": " + p);
            ok = false;
        }
    }
    if (!ok) return;
    if (result_lines(rr[2].out + rr[2].err) != result_lines(runs[0].result.out + runs[0].result.err))
        fails.push_back("a plain --replay of the log (no --feature-plan) gives other results");
    // The episodes.
    std::vector<EpisodeFile> eps, replayed;
    if (!read_episodes(path_join(dir, "traj_match"), &eps, &err) ||
        !read_episodes(path_join(dir, "traj_replay"), &replayed, &err)) {
        rep.error(TIER, "plan: trajectories: " + err);
        return;
    }
    for (const std::string &x : compare_replayed(eps, replayed)) fails.push_back(x);
    size_t dumped = 0, plan_steps = 0, reserves = 0;
    for (const std::string &x : check_against_dump(eps, 0, live, &dumped)) fails.push_back(x);
    check_plan_steps(eps, &plan_steps, &reserves, &fails);
    if (plan_steps != c.annotations || reserves != c.reserves)
        fails.push_back("the episodes' " + std::to_string(plan_steps) + " plan steps (" + std::to_string(reserves) +
                        " reserving) are not the log's " + std::to_string(c.annotations) + " PLAN lines (" +
                        std::to_string(c.reserves) + ")");
    // rmfeat over the replay's dump with the log's plans: nn:'s live tensors.
    const std::string feat_out = path_join(dir, "match_replay.rmtb");
    ProcSpec feat;
    feat.argv = {opt.rmfeat, "--featurize", dump, "--viewer", "A", "--out", feat_out, "--cards", a.cards,
        "--text-table", TEXT_TABLE, "--plan", "--plan-policy", "log:" + rmlog};
    feat.cwd = opt.bin_dir;
    feat.merge_stderr = true;
    const ProcResult fr = run_process(feat);
    write_file(path_join(dir, "match_replay_rmfeat.txt"), fr.out);
    std::string a_bytes, b_bytes;
    if (!fr.ok() || !read_file(live, &a_bytes) || !read_file(feat_out, &b_bytes) || a_bytes != b_bytes)
        fails.push_back("rmfeat --featurize --plan --plan-policy log: over a --replay's dump " + fr.status_text() +
                        " is not the bytes nn: featurized live (" + live + ")");
    for (size_t k = 0; k < fails.size() && k < MAX_FAILS; ++k) rep.error(TIER, "plan: " + fails[k]);
    if (fails.empty())
        rep.info("plan: nn: self-play bo3 under --feature-plan: " + std::to_string(c.annotations) + " plan steps (" +
                 std::to_string(c.reserves) + " plans) to " + std::to_string(c.stats_decisions) +
                 " decisions, the log, episodes, trace, narrative and NN-STATS agreeing; the episodes replayed "
                 "identically, " +
                 std::to_string(dumped) +
                 " live tensors re-featurized from the log's plans byte for byte, a plain replay the same match");
    // python/rmtraj.py on the plan steps.
    featurize::Featurization f;
    f.options.plan = true;
    if (!f.load(a.cards, path_join(opt.bin_dir, TEXT_TABLE), "", &err)) {
        rep.error(TIER, "plan: the featurizer's inputs with the plan input: " + err);
    } else {
        std::vector<std::pair<std::string, const EpisodeFile *>> for_python;
        for (const EpisodeFile &e : eps) for_python.emplace_back("plan_" + e.name, &e);
        traj_python_part(opt, rep, TIER, f.spec, for_python, dir);
    }
    size_t game_end = c.game_end;
    check_actor_loop(opt, rep, a, dir, ts, &game_end);
    if (game_end == 0)
        rep.error(TIER, "plan: no plan was ended by a game's end in the match or the actor run");
    else
        rep.info("plan: " + std::to_string(game_end) + " plans ended at a game's end (a bo3 game boundary)");
}

}  // namespace rmcheck
