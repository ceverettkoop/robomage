#include <string>
#include <vector>

#include "../../src/featurize/setup.h"
#include "gate.h"
#include "proc.h"
#include "scan.h"
#include "traj.h"
#include "util.h"

// ── robomage_check traj tier: the plan input (--feature-plan, docs/trajectory_format.md) ─────────
//
// Explore agents make no plan, so their episodes under --feature-plan are version 4 with every
// step a decision's (plan_step 0, plan_card -1); the nn: agent's plan steps are the actor tier's
// (tier_actor_plan.cpp).

namespace {

const char *const TIER = "traj";

}  // namespace

static rmcheck::ProcResult run_engine(const rmcheck::Options &opt, const std::vector<std::string> &args);
static std::string result_lines(const std::string &out);
static void check_annotation_refused(const rmcheck::Options &opt, rmcheck::Report &rep, const std::string &dir,
    const std::string &rmlog, const std::string &want_results);

static rmcheck::ProcResult run_engine(const rmcheck::Options &opt, const std::vector<std::string> &args) {
    rmcheck::ProcSpec spec;
    spec.argv = {opt.binary};
    spec.argv.insert(spec.argv.end(), args.begin(), args.end());
    spec.cwd = opt.bin_dir;
    spec.timeout_s = 900;
    spec.merge_stderr = true;
    return rmcheck::run_process(spec);
}

// The GAME_RESULT and MATCH_RESULT lines of an engine's output.
static std::string result_lines(const std::string &out) {
    std::string r;
    for (const std::string &line : rmcheck::split_lines(out))
        if (rmcheck::starts_with(line, "GAME_RESULT: ") || rmcheck::starts_with(line, "MATCH_RESULT: "))
            r += line + "\n";
    return r;
}

// The decision log with a plan annotation added before its first decision: a plain --replay plays
// the same match (the annotation is no decision), a --replay under --feature-plan refuses it.
static void check_annotation_refused(const rmcheck::Options &opt, rmcheck::Report &rep, const std::string &dir,
    const std::string &rmlog, const std::string &want_results) {
    std::string text;
    if (!rmcheck::read_file(rmlog, &text)) {
        rep.error(TIER, "plan: cannot read " + rmlog);
        return;
    }
    std::string edited;
    bool added = false, in_decisions = false;
    for (const std::string &line : rmcheck::split_lines(text)) {
        if (in_decisions && !added) {
            edited += "PLAN A 0 0 1 1 0\n";
            added = true;
        }
        if (line == "DECISIONS") in_decisions = true;
        edited += line + "\n";
    }
    const std::string log = rmcheck::path_join(dir, "annotated.rmlog");
    if (!added || !rmcheck::write_file(log, edited)) {
        rep.error(TIER, "plan: no DECISIONS line in " + rmlog);
        return;
    }
    const rmcheck::ProcResult plain = run_engine(opt, {"--replay", log});
    const rmcheck::ProcResult planned = run_engine(opt, {"--replay", log, "--feature-plan"});
    rmcheck::write_file(
        rmcheck::path_join(dir, "annotated_replay.txt"), plain.out + "\n=== --feature-plan ===\n" + planned.out);
    if (!plain.ok() || result_lines(plain.out) != want_results)
        rep.error(TIER, "plan: a plain --replay of a log with a plan annotation added " + plain.status_text() +
                            " or another result (see " + dir + "/annotated_replay.txt)");
    else if (planned.ok() || !rmcheck::contains(planned.out, "plan annotation"))
        rep.error(TIER,
            "plan: a --replay --feature-plan of a log with a plan annotation at no plan point was not "
            "refused naming the annotation: " +
                planned.status_text() + " (see " + dir + "/annotated_replay.txt)");
    else
        rep.info(
            "traj: plan: a decision log with a plan annotation added replays as before, and a --replay "
            "--feature-plan refuses it (not of a plan point)");
}

namespace rmcheck {

void traj_plan_part(const Options &opt, Report &rep) {
    const std::string dir = path_join(opt.out(TIER), "plan");
    remove_tree(dir);
    make_dirs(dir);
    featurize::Featurization f;
    f.options.plan = true;
    std::string err;
    if (!f.load(path_join(opt.out(TIER), "cards.rmst"), path_join(opt.bin_dir, "resources/embeddings/oracle_text.rmtb"),
            "", &err)) {
        rep.error(TIER, "plan: the featurizer's inputs with the plan input: " + err);
        return;
    }
    const std::string live_dir = path_join(dir, "live"), replay_dir = path_join(dir, "replay");
    const ProcResult live =
        run_engine(opt, {"--feature-plan", "--agent-a", "explore", "--agent-b", "explore", "--deck-a",
                            "league/ur_tempo", "--deck-b", "league/bug", "--bo3", "--game-seed",
                            std::to_string(opt.seed + 410), "--trajectory-out", live_dir, "--trajectory-omniscient"});
    write_file(path_join(dir, "live.txt"), live.out);
    const std::vector<std::string> logs = list_dir(live_dir, ".rmlog");
    if (!live.ok() || logs.size() != 1) {
        rep.error(TIER, "plan: the explore match under --feature-plan " + live.status_text() + " (see " + dir + ")");
        return;
    }
    const std::string rmlog = path_join(live_dir, logs[0]);
    const ProcResult replay = run_engine(
        opt, {"--replay", rmlog, "--feature-plan", "--trajectory-out", replay_dir, "--trajectory-omniscient"});
    write_file(path_join(dir, "replay.txt"), replay.out);
    std::vector<ScanLine> errors;
    scan_transcript(live.out + replay.out, &errors, nullptr);
    std::vector<EpisodeFile> eps, replayed;
    if (!replay.ok() || !errors.empty() || !read_episodes(live_dir, &eps, &err) ||
        !read_episodes(replay_dir, &replayed, &err)) {
        rep.error(TIER, "plan: the replay " + replay.status_text() + (errors.empty() ? "" : ": " + errors[0].line) +
                            " " + err + " (see " + dir + ")");
        return;
    }
    std::vector<std::string> fails = compare_replayed(eps, replayed);
    size_t steps = 0;
    for (const EpisodeFile &e : eps) {
        const featurize::RmtbAttr *v = e.ep.file.attr("episode_version");
        if (!v || v->i != featurize::EPISODE_PLAN_VERSION)
            fails.push_back(e.name + ": not a version " + std::to_string(featurize::EPISODE_PLAN_VERSION) + " episode");
        for (const featurize::EpisodeStep &s : e.ep.steps) {
            ++steps;
            if (s.plan_step || s.plan_card != -1)
                fails.push_back(e.name + ": an explore game has a plan step or a plan in force");
        }
    }
    std::string text;
    if (read_file(rmlog, &text) && contains(text, "\nPLAN "))
        fails.push_back(rmlog + ": an explore game's log holds a plan annotation");
    for (size_t k = 0; k < fails.size() && k < 20; ++k) rep.error(TIER, "plan: " + fails[k]);
    if (fails.empty())
        rep.info("traj: plan: an explore bo3 under --feature-plan: " + std::to_string(eps.size()) + " version " +
                 std::to_string(featurize::EPISODE_PLAN_VERSION) + " episodes, " + std::to_string(steps) +
                 " steps, no plan step, replayed identically");
    std::vector<std::pair<std::string, const EpisodeFile *>> for_python;
    for (const EpisodeFile &e : eps) for_python.emplace_back("plan_" + e.name, &e);
    traj_python_part(opt, rep, TIER, f.spec, for_python, dir);
    check_annotation_refused(opt, rep, dir, rmlog, result_lines(replay.out));
}

}  // namespace rmcheck
