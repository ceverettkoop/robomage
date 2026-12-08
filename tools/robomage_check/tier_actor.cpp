#include <unistd.h>

#include <cstdio>
#include <cstdlib>

#include "../../src/featurize/compat.h"
#include "../../src/featurize/rmtb.h"
#include "../../src/state_format/schema.h"
#include "actor.h"
#include "proc.h"
#include "scan.h"
#include "traj.h"
#include "util.h"

namespace {

// One robomage_nn match of the tier.
struct ActorMatch {
        std::string name;  // its files: <dir>/<name>.txt, .rmlog
        std::vector<std::string> args;
        rmcheck::ProcResult result;
};

const char *const TEXT_TABLE = "resources/embeddings/oracle_text.rmtb";

// The projected match's options: DeepNash's play-time projection, after a temperature low enough
// that the reference policy's nearly flat logits put rows below the threshold.
const double PROJECT_TEMP = 0.02;
const double PROJECT_THRESH = 0.03;
const int PROJECT_DISC = 16;
const char *const PROJECT_OPTIONS = "temp=0.02:thresh=0.03:disc=16";

// The history case's recent-event cap (--feature-history, rmfeat --history; docs/featurizer.md §3.7).
const char *const HISTORY_EVENTS = "32";

}  // namespace

static std::string file_stamp(const std::string &path);
static bool run_step(rmcheck::Report &rep, const char *tier, const std::string &what, const rmcheck::ProcSpec &spec,
    const std::string &log);
static std::string decisions_of(const std::string &rmlog);
static void check_match(rmcheck::Report &rep, const rmcheck::ActorSetup &a, const ActorMatch &m);
static void check_refusals(const rmcheck::Options &opt, rmcheck::Report &rep, const rmcheck::ActorSetup &a);
static void check_refeaturization(const rmcheck::Options &opt, rmcheck::Report &rep, const rmcheck::ActorSetup &a,
    const std::string &rmlog, const std::string &live);
static void check_exports(rmcheck::Report &rep, const rmcheck::ActorSetup &a, const std::string &live);
static void check_trajectories(const rmcheck::Options &opt, rmcheck::Report &rep, const rmcheck::ActorSetup &a,
    const std::string &live, const std::string &projected);
static bool build_variant(const rmcheck::Options &opt, rmcheck::Report &rep, const char *tier,
    const rmcheck::ActorSetup &a, const std::string &out_ts, void (*mutate)(featurize::Manifest *));
static void check_open_vocab(const rmcheck::Options &opt, rmcheck::Report &rep, const rmcheck::ActorSetup &a);
static bool history_policy(const rmcheck::Options &opt, rmcheck::Report &rep, const rmcheck::ActorSetup &a,
    const std::string &dir, std::string *ts);
static double stats_rows_mean(const std::string &out, const std::string &type);
static void check_history(const rmcheck::Options &opt, rmcheck::Report &rep, const rmcheck::ActorSetup &a);

// The FNV-1a 64 of a file's bytes (16 hex digits), "" when it cannot be read.
static std::string file_stamp(const std::string &path) {
    std::string bytes;
    if (!rmcheck::read_file(path, &bytes)) return "";
    return featurize::hex16(rmstate::fnv1a64(bytes.data(), bytes.size()));
}

// Runs one setup step; on failure an error naming `what` and the output saved to `log`.
static bool run_step(rmcheck::Report &rep, const char *tier, const std::string &what, const rmcheck::ProcSpec &spec,
    const std::string &log) {
    const rmcheck::ProcResult r = rmcheck::run_process(spec);
    rmcheck::write_file(log, r.out + r.err);
    std::vector<rmcheck::ScanLine> errors;
    rmcheck::scan_transcript(r.out + r.err, &errors, nullptr);
    if (r.ok() && errors.empty()) return true;
    rep.error(
        tier, what + " " + r.status_text() + (errors.empty() ? "" : ": " + errors[0].line) + " (see " + log + ")");
    return false;
}

// A decision log's decisions (the lines after DECISIONS), "" when it cannot be read.
static std::string decisions_of(const std::string &rmlog) {
    std::string text;
    if (!rmcheck::read_file(rmlog, &text)) return "";
    const size_t at = text.find("DECISIONS\n");
    return at == std::string::npos ? "" : text.substr(at);
}

// A match ran to its MATCH_RESULT with no error or warning line.
static void check_match(rmcheck::Report &rep, const rmcheck::ActorSetup &a, const ActorMatch &m) {
    const std::string path = rmcheck::path_join(a.dir, m.name + ".txt");
    rmcheck::write_file(path, m.result.out + "\n=== engine stderr ===\n" + m.result.err);
    if (!m.result.ok()) {
        rep.error("actor", m.name + ": robomage_nn " + m.result.status_text() + " (see " + path + ")");
        return;
    }
    std::string result;
    bool drawn = false;
    for (const std::string &line : rmcheck::split_lines(m.result.out)) {
        if (rmcheck::starts_with(line, "MATCH_RESULT: ")) result = line;
        drawn = drawn || (rmcheck::starts_with(line, "GAME_RESULT: ") && rmcheck::ends_with(line, " draw"));
    }
    if (result.empty() || drawn) rep.error("actor", m.name + ": no match result, or a drawn game (see " + path + ")");
    std::vector<rmcheck::ScanLine> errs, warns;
    rmcheck::scan_transcript(m.result.out + m.result.err, &errs, &warns);
    if (!errs.empty()) rep.error("actor", m.name + ": " + rmcheck::quoted(errs[0].line) + " (see " + path + ")");
    if (!warns.empty()) rep.error("actor", m.name + ": " + rmcheck::quoted(warns[0].line) + " (see " + path + ")");
    rep.info(m.name + ": " + result + " -> " + path);
}

// The plain engine refuses nn: naming `make actor`; the actor refuses an unknown option.
static void check_refusals(const rmcheck::Options &opt, rmcheck::Report &rep, const rmcheck::ActorSetup &a) {
    const struct {
            std::string binary, spec;
            const char *needle;
    } cases[] = {
        {opt.binary, "nn:" + a.ts(), "make actor"},
        {a.nn_binary, "nn:" + a.ts() + ":tmep=2", "unknown option"},
        {a.nn_binary, "nn:remote:" + rmcheck::path_join(a.dir, "none.sock") + ":" + PROJECT_OPTIONS, "cannot connect"},
        {a.nn_binary, "nn:" + a.ts() + ":policies=0", "nn:remote: only"},
        {a.nn_binary, "nn:" + a.ts() + ":thresh=1", "thresh= expects"},
        {a.nn_binary, "nn:" + a.ts() + ":disc=-16", "disc= expects"},
        {a.nn_binary, "nn:" + a.stale, "rebuild it from its checkpoint"},
        {a.nn_binary, "nn:" + a.drifted, "a known card's rows changed"},
    };
    for (const auto &c : cases) {
        rmcheck::ProcSpec spec;
        spec.argv = {c.binary, "--agent-a", c.spec, "--agent-b", "explore", "--game-seed", "1"};
        spec.cwd = opt.bin_dir;
        spec.merge_stderr = true;
        const rmcheck::ProcResult r = rmcheck::run_process(spec);
        if (r.ok() || !rmcheck::contains(r.out, c.needle))
            rep.error("actor", rmcheck::basename_of(c.binary) + " --agent-a " + c.spec +
                                   ": expected a refusal naming '" + c.needle + "', got " + r.status_text() + ": " +
                                   rmcheck::quoted(rmcheck::trim(r.out).substr(0, 200)));
    }
    rep.info(
        "refusals: robomage refuses nn: (naming `make actor`); robomage_nn refuses an unknown key, a remote-only key "
        "in process, a bad thresh= or disc=, nn:remote: (with thresh= and disc=) with no server, an export of the "
        "vocab before its last card (rebuild the export) and one of other card rows (the tables' digest)");
}

// rmfeat --featurize over a --replay of the match's decision log equals what nn: featurized live.
static void check_refeaturization(const rmcheck::Options &opt, rmcheck::Report &rep, const rmcheck::ActorSetup &a,
    const std::string &rmlog, const std::string &live) {
    const std::string dump = rmcheck::path_join(a.dir, "match_replay.rmd");
    const std::string out = rmcheck::path_join(a.dir, "match_replay.rmtb");
    rmcheck::ProcSpec replay;
    replay.argv = {opt.binary, "--replay", rmlog, "--rmstate-dump", dump};
    replay.cwd = opt.bin_dir;
    if (!run_step(
            rep, "actor", "robomage --replay of the nn: match", replay, rmcheck::path_join(a.dir, "match_replay.txt")))
        return;
    rmcheck::ProcSpec feat;
    feat.argv = {
        opt.rmfeat, "--featurize", dump, "--viewer", "A", "--out", out, "--cards", a.cards, "--text-table", TEXT_TABLE};
    feat.cwd = opt.bin_dir;
    if (!run_step(rep, "actor", "rmfeat --featurize of the replay's dump", feat,
            rmcheck::path_join(a.dir, "match_replay_rmfeat.txt")))
        return;
    std::string want, got, err;
    featurize::RmtbFile f;
    if (!rmcheck::read_file(live, &want) || !rmcheck::read_file(out, &got) || !featurize::rmtb_decode(want, &f, &err)) {
        rep.error("actor", "re-featurization: cannot read " + live + " or " + out + " " + err);
        return;
    }
    const featurize::RmtbArray *viewer = f.find("viewer");
    const size_t n = viewer ? static_cast<size_t>(viewer->count()) : 0;
    if (want != got || n == 0) {
        rep.error("actor", "re-featurization: rmfeat over the replay (" + out +
                               ") is not the bytes nn: featurized live (" + live + ", " + std::to_string(n) +
                               " decisions)");
        return;
    }
    rep.info(
        "re-featurization: rmfeat --featurize over a --replay of the match equals nn:'s live tensors byte for "
        "byte (" +
        std::to_string(n) + " decisions, " + std::to_string(want.size()) + " bytes)");
}

// The nn: matches' trajectory episodes (--trajectory-out): seat A's tensors those nn: featurized
// (dump=, the writer reusing them), its μ, replies, versions and evaluations the projected match's
// evals= file, and a --replay of the match's decision log writing the same episodes.
static void check_trajectories(const rmcheck::Options &opt, rmcheck::Report &rep, const rmcheck::ActorSetup &a,
    const std::string &live, const std::string &projected) {
    std::vector<rmcheck::EpisodeFile> match, replayed, proj;
    std::string err;
    rmcheck::ProcSpec replay;
    replay.argv = {opt.binary, "--replay", rmcheck::path_join(a.dir, "match.rmlog"), "--trajectory-out",
        rmcheck::path_join(a.dir, "traj_match_replay")};
    replay.cwd = opt.bin_dir;
    if (!run_step(rep, "actor", "robomage --replay --trajectory-out of the nn: match", replay,
            rmcheck::path_join(a.dir, "traj_match_replay.txt")))
        return;
    if (!rmcheck::read_episodes(rmcheck::path_join(a.dir, "traj_match"), &match, &err) ||
        !rmcheck::read_episodes(rmcheck::path_join(a.dir, "traj_match_replay"), &replayed, &err) ||
        !rmcheck::read_episodes(rmcheck::path_join(a.dir, "traj_projected"), &proj, &err)) {
        rep.error("actor", "trajectories: " + err);
        return;
    }
    size_t dumped = 0, evaluated = 0;
    std::vector<std::string> fails = rmcheck::check_against_dump(match, 0, live, &dumped);
    for (const std::vector<std::string> &more :
        {rmcheck::compare_replayed(match, replayed), rmcheck::check_against_evals(proj, 0, projected, &evaluated)})
        fails.insert(fails.end(), more.begin(), more.end());
    for (const std::string &f : fails) rep.error("actor", "trajectories: " + f);
    if (fails.empty())
        rep.info("trajectories: the nn: match's " + std::to_string(match.size()) + " episodes hold its " +
                 std::to_string(dumped) + " live tensors and replay identically; the projected match's " +
                 std::to_string(evaluated) + " steps carry its evals= mu, replies and evaluations");
}

// The reference policy's three exports agree on the match's decisions (make_reference_policy.py check).
static void check_exports(rmcheck::Report &rep, const rmcheck::ActorSetup &a, const std::string &live) {
    rmcheck::ProcSpec spec;
    spec.argv = {
        a.python, a.script, "check", "--out", a.prefix, "--tables", a.tables, "--tensors", live, "--decisions", "1000"};
    spec.timeout_s = 1800;
    spec.merge_stderr = true;
    const rmcheck::ProcResult r = rmcheck::run_process(spec);
    const std::string log = rmcheck::path_join(a.dir, "check_exports.txt");
    rmcheck::write_file(log, r.out);
    bool ok = false;
    for (const std::string &line : rmcheck::split_lines(r.out)) {
        if (!rmcheck::starts_with(line, "NN-CHECK: ")) continue;
        rep.info(line.substr(10));
        ok = ok || rmcheck::starts_with(line, "NN-CHECK: ok");
    }
    if (!r.ok() || !ok)
        rep.error("actor",
            "the reference policy's exports disagree or the check failed (" + r.status_text() + ", see " + log + ")");
}

// The reference policy (TorchScript) at `out_ts` over a copy of the tables whose manifest `mutate`
// changed (the other files linked): an export of other tables (a.stale, a.drifted).
static bool build_variant(const rmcheck::Options &opt, rmcheck::Report &rep, const char *tier,
    const rmcheck::ActorSetup &a, const std::string &out_ts, void (*mutate)(featurize::Manifest *)) {
    const std::string prefix = out_ts.substr(0, out_ts.size() - 6), dir = prefix + "_tables";
    rmcheck::remove_tree(dir);
    rmcheck::make_dirs(dir);
    for (const char *f : {"card.rmtb", "ability.rmtb", "part.rmtb", "spec.json", "registry.json"})
        if (symlink(rmcheck::path_join(a.tables, f).c_str(), rmcheck::path_join(dir, f).c_str()) != 0) {
            rep.error(tier, "cannot link " + rmcheck::path_join(dir, f));
            return false;
        }
    std::string text, err;
    featurize::Manifest m;
    if (!rmcheck::read_file(rmcheck::path_join(a.tables, "manifest.json"), &text) ||
        !featurize::parse_manifest_json(text, &m, &err) || m.vocab.empty()) {
        rep.error(tier, "the exported tables' manifest.json: " + (err.empty() ? "unreadable or empty" : err));
        return false;
    }
    mutate(&m);
    rmcheck::write_file(rmcheck::path_join(dir, "manifest.json"), featurize::manifest_json(m, false) + "\n");
    rmcheck::ProcSpec build;
    build.argv = {a.python, a.script, "build", "--tables", dir, "--out", prefix, "--text-table",
        rmcheck::path_join(opt.bin_dir, TEXT_TABLE), "--formats", "ts"};
    build.timeout_s = 600;
    build.merge_stderr = true;
    build.env = {"HIP_VISIBLE_DEVICES=-1", "CUDA_VISIBLE_DEVICES=-1"};
    const rmcheck::ProcResult r = rmcheck::run_process(build);
    rmcheck::write_file(prefix + "_build.txt", r.out);
    if (r.ok()) return true;
    rep.error(tier, "make_reference_policy.py build (" + out_ts + ") " + r.status_text() + ": " +
                        rmcheck::quoted(rmcheck::trim(r.out).substr(0, 300)));
    return false;
}

// The checkpoint migration's acceptance (learn/open_vocab_acceptance.py gate): the gate's subset of
// the fixture checkpoints (originals under runs/, git-ignored) migrated in memory and run on the
// fixture decisions of the gate's sources as this build featurizes them, against their recorded
// outputs; the cut-over's files against their migration; a synthetic one-card expansion. A
// clone without the original checkpoints prints its skipped: line.
static void check_open_vocab(const rmcheck::Options &opt, rmcheck::Report &rep, const rmcheck::ActorSetup &a) {
    rmcheck::ProcSpec spec;
    spec.argv = {a.python, rmcheck::path_join(opt.repo, "learn/open_vocab_acceptance.py"), "gate", "--out-dir",
        rmcheck::path_join(a.dir, "open_vocab"), "--engine", opt.binary, "--rmfeat", opt.rmfeat};
    spec.cwd = opt.repo;
    spec.timeout_s = 1800;
    spec.merge_stderr = true;
    spec.env = {"HIP_VISIBLE_DEVICES=-1", "CUDA_VISIBLE_DEVICES=-1"};
    const rmcheck::ProcResult r = rmcheck::run_process(spec);
    const std::string log = rmcheck::path_join(a.dir, "open_vocab.txt");
    rmcheck::write_file(log, r.out);
    std::string last;
    for (const std::string &line : rmcheck::split_lines(r.out))
        if (!line.empty()) last = line;
    if (r.ok() && rmcheck::starts_with(last, "skipped: ")) {
        rep.info("open_vocab: " + last);
        return;
    }
    if (!r.ok() || !rmcheck::starts_with(last, "OPEN-VOCAB-ACCEPTANCE: ok")) {
        rep.error(
            "actor", "learn/open_vocab_acceptance.py gate " + r.status_text() + ": " + last + " (see " + log + ")");
        return;
    }
    rep.info("open_vocab: " + last.substr(std::string("OPEN-VOCAB-ACCEPTANCE: ").size()) + " -> " + log);
}

// The reference policy (TorchScript) over tables exported with the history types (rmfeat --history),
// rebuilt when its stamp (their spec hash and the script's) changes; `ts` gets its path.
static bool history_policy(const rmcheck::Options &opt, rmcheck::Report &rep, const rmcheck::ActorSetup &a,
    const std::string &dir, std::string *ts) {
    const std::string tables = rmcheck::path_join(dir, "tables"), prefix = rmcheck::path_join(dir, "ref");
    rmcheck::remove_tree(tables);
    rmcheck::make_dirs(tables);
    rmcheck::ProcSpec exp;
    exp.argv = {
        opt.rmfeat, "--export-tables", a.cards, tables, "--text-table", TEXT_TABLE, "--history", HISTORY_EVENTS};
    exp.cwd = opt.bin_dir;
    if (!run_step(rep, "actor", "rmfeat --export-tables --history", exp, rmcheck::path_join(dir, "export_tables.txt")))
        return false;
    *ts = prefix + ".ts.pt";
    const std::string stamp = file_stamp(rmcheck::path_join(tables, "spec.json")) + " " + file_stamp(a.script) + "\n";
    std::string old;
    if (rmcheck::read_file(prefix + ".stamp", &old) && old == stamp && rmcheck::file_exists(*ts)) return true;
    rmcheck::ProcSpec build;
    build.argv = {a.python, a.script, "build", "--tables", tables, "--out", prefix, "--text-table",
        rmcheck::path_join(opt.bin_dir, TEXT_TABLE), "--formats", "ts"};
    build.timeout_s = 600;
    build.merge_stderr = true;
    build.env = {"HIP_VISIBLE_DEVICES=-1", "CUDA_VISIBLE_DEVICES=-1"};
    const rmcheck::ProcResult r = rmcheck::run_process(build);
    const std::string log = rmcheck::path_join(dir, "build_reference_policy.txt");
    rmcheck::write_file(log, r.out);
    if (!r.ok()) {
        rep.error("actor", "make_reference_policy.py build (history tables) " + r.status_text() + " (see " + log + ")");
        return false;
    }
    rmcheck::write_file(prefix + ".stamp", stamp);
    return true;
}

// The rows_mean of token type `type` in rmfeat --stats output (RMFEAT_STATS: type <name> rows_mean=…), -1
// when it is not listed.
static double stats_rows_mean(const std::string &out, const std::string &type) {
    const std::string head = "RMFEAT_STATS: type " + type + " rows_mean=";
    for (const std::string &line : rmcheck::split_lines(out))
        if (rmcheck::starts_with(line, head.c_str())) return std::strtod(line.c_str() + head.size(), nullptr);
    return -1;
}

// The recent-event history case (docs/featurizer.md §3.7), under <out>/actor/history/: the reference
// policy exported over the history tables, an nn: self-play bo3 match under --feature-history (seat A
// dump= and recorded); rmfeat --featurize --history over a --replay of its decision log
// equal to nn:'s live tensors byte for byte, with history tokens; its episodes holding those tensors
// and a --replay --trajectory-out --feature-history writing the same episodes; the replay under
// --selfcheck-featurize --feature-history clean, with history tokens compared; and the exports
// refused across the option (an export of the tables without history under --feature-history, the
// history export without it: the spec hash, rebuild it).
static void check_history(const rmcheck::Options &opt, rmcheck::Report &rep, const rmcheck::ActorSetup &a) {
    const std::string dir = rmcheck::path_join(a.dir, "history");
    rmcheck::make_dirs(dir);
    std::string ts;
    if (!history_policy(opt, rep, a, dir, &ts)) return;
    const std::string live = rmcheck::path_join(dir, "match_live.rmtb"), rmlog = rmcheck::path_join(dir, "match.rmlog");
    for (const char *t : {"traj_match", "traj_replay"}) rmcheck::remove_tree(rmcheck::path_join(dir, t));
    ActorMatch m{"match",
        {"--feature-history", HISTORY_EVENTS, "--agent-a", "nn:" + ts + ":dump=" + live, "--agent-b", "nn:" + ts,
            "--deck-a", "league/ur_tempo", "--deck-b", "league/death_and_taxes", "--trajectory-out",
            rmcheck::path_join(dir, "traj_match"), "--trajectory-seats", "A", "--bo3", "--game-seed",
            std::to_string(opt.seed + 11), "--narrative", "--decision-log", rmlog},
        {}};
    rmcheck::ProcSpec spec;
    spec.argv = {a.nn_binary};
    spec.argv.insert(spec.argv.end(), m.args.begin(), m.args.end());
    spec.cwd = opt.bin_dir;
    spec.timeout_s = 1800;
    m.result = rmcheck::run_process(spec);
    rmcheck::ActorSetup ha = a;
    ha.dir = dir;
    check_match(rep, ha, m);
    if (!m.result.ok()) return;
    // The replays: a dump for rmfeat, the episodes again, the featurizer's self-check.
    const std::string dump = rmcheck::path_join(dir, "match_replay.rmd");
    struct Step {
            std::string what, log;
            rmcheck::ProcSpec spec;
            rmcheck::ProcResult result;
    };
    std::vector<Step> steps(3);
    steps[0].what = "robomage --replay --rmstate-dump";
    steps[0].spec.argv = {opt.binary, "--replay", rmlog, "--rmstate-dump", dump};
    steps[1].what = "robomage --replay --trajectory-out --feature-history";
    steps[1].spec.argv = {opt.binary, "--replay", rmlog, "--trajectory-out", rmcheck::path_join(dir, "traj_replay"),
        "--trajectory-seats", "A", "--feature-history", HISTORY_EVENTS};
    steps[2].what = "robomage --replay --selfcheck-featurize --feature-history";
    steps[2].spec.argv = {opt.binary, "--replay", rmlog, "--selfcheck-featurize", "--feature-history", HISTORY_EVENTS};
    const char *logs[] = {"match_replay.txt", "traj_replay.txt", "selfcheck.txt"};
    rmcheck::parallel_for(steps.size(), opt.jobs, [&](size_t i) {
        steps[i].spec.cwd = opt.bin_dir;
        steps[i].spec.timeout_s = 1800;
        steps[i].log = rmcheck::path_join(dir, logs[i]);
        steps[i].result = rmcheck::run_process(steps[i].spec);
        rmcheck::write_file(steps[i].log, steps[i].result.out + steps[i].result.err);
    });
    bool ok = true;
    for (const Step &st : steps) {
        std::vector<rmcheck::ScanLine> errors;
        rmcheck::scan_transcript(st.result.out + st.result.err, &errors, nullptr);
        if (st.result.ok() && errors.empty()) continue;
        rep.error("actor", "history: " + st.what + " " + st.result.status_text() +
                               (errors.empty() ? "" : ": " + errors[0].line) + " (see " + st.log + ")");
        ok = false;
    }
    if (!ok) return;
    // rmfeat over the replay's dump: nn:'s live tensors, with history tokens.
    const std::string out = rmcheck::path_join(dir, "match_replay.rmtb");
    rmcheck::ProcSpec feat;
    feat.argv = {opt.rmfeat, "--featurize", dump, "--viewer", "A", "--out", out, "--cards", a.cards, "--text-table",
        TEXT_TABLE, "--history", HISTORY_EVENTS, "--stats"};
    feat.cwd = opt.bin_dir;
    const rmcheck::ProcResult fr = rmcheck::run_process(feat);
    rmcheck::write_file(rmcheck::path_join(dir, "match_replay_rmfeat.txt"), fr.out + fr.err);
    std::string want, got, err;
    featurize::RmtbFile f;
    const double events = stats_rows_mean(fr.out, "hist_event"), cards = stats_rows_mean(fr.out, "hist_card");
    if (!fr.ok() || !rmcheck::read_file(live, &want) || !rmcheck::read_file(out, &got) ||
        !featurize::rmtb_decode(want, &f, &err)) {
        rep.error("actor", "history: rmfeat --featurize --history over the replay " + fr.status_text() + " " + err +
                               " (see " + rmcheck::path_join(dir, "match_replay_rmfeat.txt") + ")");
        return;
    }
    const featurize::RmtbArray *viewer = f.find("viewer");
    const size_t n = viewer ? static_cast<size_t>(viewer->count()) : 0;
    if (want != got || n == 0 || events <= 0 || cards <= 0)
        rep.error("actor", "history: rmfeat --featurize --history over the replay (" + out +
                               ") is not the bytes nn: featurized live (" + live + ", " + std::to_string(n) +
                               " decisions), or has no history tokens (hist_event " + rmcheck::fmt1(events) +
                               ", hist_card " + rmcheck::fmt1(cards) + " a decision)");
    else
        rep.info("history: rmfeat --featurize --history over a --replay of the nn: match under --feature-history " +
                 std::string(HISTORY_EVENTS) + " equals nn:'s live tensors byte for byte (" + std::to_string(n) +
                 " decisions; " + rmcheck::fmt1(events) + " event and " + rmcheck::fmt1(cards) +
                 " card history tokens a decision)");
    // The episodes: seat A's steps the live tensors; the replay's the same episodes.
    std::vector<rmcheck::EpisodeFile> match, replayed;
    if (!rmcheck::read_episodes(rmcheck::path_join(dir, "traj_match"), &match, &err) ||
        !rmcheck::read_episodes(rmcheck::path_join(dir, "traj_replay"), &replayed, &err)) {
        rep.error("actor", "history: trajectories: " + err);
        return;
    }
    size_t dumped = 0;
    std::vector<std::string> fails = rmcheck::check_against_dump(match, 0, live, &dumped);
    for (const std::string &x : rmcheck::compare_replayed(match, replayed)) fails.push_back(x);
    for (const std::string &x : fails) rep.error("actor", "history: trajectories: " + x);
    if (fails.empty())
        rep.info("history: the match's " + std::to_string(match.size()) + " episodes hold its " +
                 std::to_string(dumped) + " live tensors and a --replay --feature-history writes them again");
    // The self-check: every match summary clean, history tokens compared.
    size_t summaries = 0, tokens = 0;
    for (const std::string &line : rmcheck::split_lines(steps[2].result.out + steps[2].result.err)) {
        if (!rmcheck::starts_with(line, "SELFCHECK-FEATURIZE: ")) continue;
        ++summaries;
        const size_t at = line.find(" history_tokens=");
        if (at != std::string::npos) tokens += std::strtoull(line.c_str() + at + 16, nullptr, 10);
    }
    if (summaries == 0 || tokens == 0)
        rep.error("actor",
            "history: --selfcheck-featurize --feature-history compared no history tokens (see " + steps[2].log + ")");
    else
        rep.info("history: --selfcheck-featurize --feature-history over the replay clean, " + std::to_string(tokens) +
                 " history tokens compared");
    // The exports across the option: the spec hash refused, rebuild the export.
    const struct {
            std::string model;
            bool history;
    } cases[] = {{a.ts(), true}, {ts, false}};
    for (const auto &c : cases) {
        rmcheck::ProcSpec r;
        r.argv = {a.nn_binary, "--agent-a", "nn:" + c.model, "--agent-b", "explore", "--game-seed", "1"};
        if (c.history) r.argv.insert(r.argv.end(), {"--feature-history", HISTORY_EVENTS});
        r.cwd = opt.bin_dir;
        r.merge_stderr = true;
        const rmcheck::ProcResult res = rmcheck::run_process(r);
        if (res.ok() || !rmcheck::contains(res.out, "spec_hash") ||
            !rmcheck::contains(res.out, "rebuild it from its checkpoint"))
            rep.error("actor", "history: nn:" + c.model + (c.history ? " under" : " without") +
                                   " --feature-history: expected a spec_hash refusal (rebuild the export), got " +
                                   res.status_text() + ": " + rmcheck::quoted(rmcheck::trim(res.out).substr(0, 200)));
    }
    rep.info(
        "history: an export of the tables without history is refused under --feature-history, the history "
        "export without it (spec_hash: rebuild it from its checkpoint)");
}

namespace rmcheck {

const char *const TORCH_PYTHON_ENV = "ROBOMAGE_TORCH_PYTHON";

bool actor_setup(const Options &opt, Report &rep, const char *tier, ActorSetup *out, std::string *skip) {
    ActorSetup &a = *out;
    a.nn_binary = path_join(dirname_of(opt.binary), "robomage_nn");
    if (access(a.nn_binary.c_str(), X_OK) != 0) {
        *skip = "no " + a.nn_binary + " (`make actor` builds it)";
        return false;
    }
    const char *py = std::getenv(TORCH_PYTHON_ENV);
    if (!py || !*py) {
        *skip = std::string("$") + TORCH_PYTHON_ENV +
                " is not set (a Python with torch, onnx, onnxscript and onnxruntime builds the reference policy)";
        return false;
    }
    skip->clear();
    a.python = py;
    a.script = path_join(opt.repo, "tools/nn/make_reference_policy.py");
    a.dir = opt.out("actor");
    a.cards = path_join(a.dir, "cards.rmst");
    a.tables = path_join(a.dir, "tables");
    a.prefix = path_join(a.dir, "ref");
    ProcSpec cards;
    cards.argv = {opt.binary, "--cards-frame", a.cards};
    cards.cwd = opt.bin_dir;
    if (!run_step(rep, tier, "robomage --cards-frame", cards, path_join(a.dir, "cards_frame.txt"))) return false;
    remove_tree(a.tables);
    make_dirs(a.tables);
    ProcSpec tables;
    tables.argv = {opt.rmfeat, "--export-tables", a.cards, a.tables, "--text-table", TEXT_TABLE};
    tables.cwd = opt.bin_dir;
    if (!run_step(rep, tier, "rmfeat --export-tables", tables, path_join(a.dir, "export_tables.txt"))) return false;
    const std::string stamp = file_stamp(path_join(a.tables, "spec.json")) + " " + file_stamp(a.script) + "\n";
    const std::string stamp_path = a.prefix + ".stamp";
    std::string old;
    a.stale = path_join(a.dir, "stale.ts.pt");
    a.drifted = path_join(a.dir, "drifted.ts.pt");
    if (read_file(stamp_path, &old) && old == stamp && file_exists(a.ts()) && file_exists(a.pt2()) &&
        file_exists(a.prefix + ".onnx") && file_exists(a.stale) && file_exists(a.drifted)) {
        rep.info("reference policy: " + a.prefix + ".{ts.pt,pt2,onnx} (current)");
        return true;
    }
    std::remove(stamp_path.c_str());
    ProcSpec build;
    build.argv = {a.python, a.script, "build", "--tables", a.tables, "--out", a.prefix, "--text-table",
        path_join(opt.bin_dir, TEXT_TABLE)};
    build.timeout_s = 1800;
    build.merge_stderr = true;
    build.env = {"HIP_VISIBLE_DEVICES=-1", "CUDA_VISIBLE_DEVICES=-1"};  // a CPU export; never the GPU
    const ProcResult r = run_process(build);
    const std::string log = path_join(a.dir, "build_reference_policy.txt");
    write_file(log, r.out);
    if (!r.ok()) {
        rep.error(tier, "tools/nn/make_reference_policy.py build " + r.status_text() + " (see " + log + ")");
        return false;
    }
    if (!build_variant(opt, rep, tier, a, a.stale, [](featurize::Manifest *m) { m->vocab.pop_back(); }) ||
        !build_variant(
            opt, rep, tier, a, a.drifted, [](featurize::Manifest *m) { m->tables_digest = "0123456789abcdef"; }))
        return false;
    write_file(stamp_path, stamp);
    rep.info("reference policy: built " + a.prefix + ".{ts.pt,pt2,onnx} in " + fmt1(r.seconds) + " s (" + log + "); " +
             a.stale + " of the tables before their last card, " + a.drifted + " of other card rows");
    return true;
}

// The actor tier (docs/ci.md): the policy projection's checks (projection_checks), then
// robomage_nn and the reference policy (actor_setup; skipped without them). An nn: (TorchScript,
// sampled) vs explore bo3 match with no error or warning, its live tensors (nn:...:dump=) equal to
// rmfeat's over a --replay of its decision log, a sampled bo3 match under thresh= and disc= whose
// behaviour distributions are the projection (check_projected_evals), the .pt2 export playing the
// same argmax bo3 match as the TorchScript one, the refusals, the three exports' agreement on the
// match's decisions, then the remote evaluation checks (actor_remote_checks), the actor's hot
// reload of an in-process model (actor_reload_check), the continuous smoke run (actor_smoke_check),
// the actor's sideboard exploration (actor_sb_explore_check), the recent-event history case
// (check_history) and the plan input case (actor_plan_check); first the checkpoint migration's
// acceptance (check_open_vocab).
void tier_actor(const Options &opt, Report &rep) {
    projection_checks(rep);
    ActorSetup a;
    std::string skip;
    if (!actor_setup(opt, rep, "actor", &a, &skip)) {
        if (!skip.empty()) rep.info("actor: skipped: " + skip);
        return;
    }
    check_open_vocab(opt, rep, a);
    const std::string live = path_join(a.dir, "match_live.rmtb");
    const std::string projected = path_join(a.dir, "projected_evals.rmtb");
    const std::string seed = std::to_string(opt.seed + 7);
    for (const char *t : {"traj_match", "traj_match_replay", "traj_projected"}) remove_tree(path_join(a.dir, t));
    std::vector<ActorMatch> matches = {
        {"match",
            {"--agent-a", "nn:" + a.ts() + ":dump=" + live, "--agent-b", "explore", "--deck-a", "league/reanimator",
                "--deck-b", "league/wrb_energy", "--trajectory-out", path_join(a.dir, "traj_match")},
            {}},
        {"projected",
            {"--agent-a", "nn:" + a.ts() + ":" + PROJECT_OPTIONS + ":evals=" + projected, "--agent-b", "explore",
                "--deck-a", "league/burn", "--deck-b", "league/uw_control", "--trajectory-out",
                path_join(a.dir, "traj_projected")},
            {}},
        {"argmax_ts",
            {"--agent-a", "nn:" + a.ts() + ":argmax", "--agent-b", "explore", "--deck-a", "league/ur_tempo", "--deck-b",
                "league/bug"},
            {}},
        {"argmax_pt2",
            {"--agent-a", "nn:" + a.pt2() + ":argmax", "--agent-b", "explore", "--deck-a", "league/ur_tempo",
                "--deck-b", "league/bug"},
            {}},
    };
    parallel_for(matches.size() + 1, opt.jobs, [&](size_t i) {
        if (i == matches.size()) {
            check_refusals(opt, rep, a);
            return;
        }
        ActorMatch &m = matches[i];
        ProcSpec spec;
        spec.argv = {a.nn_binary};
        spec.argv.insert(spec.argv.end(), m.args.begin(), m.args.end());
        spec.argv.insert(spec.argv.end(),
            {"--bo3", "--game-seed", seed, "--narrative", "--decision-log", path_join(a.dir, m.name + ".rmlog")});
        spec.cwd = opt.bin_dir;
        spec.timeout_s = 1800;
        m.result = run_process(spec);
    });
    for (const ActorMatch &m : matches) check_match(rep, a, m);
    if (matches[1].result.ok())
        check_projected_evals(rep, projected, PROJECT_OPTIONS, PROJECT_TEMP, PROJECT_THRESH, PROJECT_DISC);
    const std::string ts = decisions_of(path_join(a.dir, "argmax_ts.rmlog"));
    const std::string pt2 = decisions_of(path_join(a.dir, "argmax_pt2.rmlog"));
    if (ts.empty() || ts != pt2)
        rep.error("actor",
            "the .pt2 export's argmax match is not the TorchScript one's (" + a.dir + "/argmax_{ts,pt2}.rmlog)");
    else
        rep.info("argmax: the .pt2 and TorchScript exports play the same bo3 match (" +
                 std::to_string(split_lines(ts).size() - 1) + " decisions)");
    if (matches[0].result.ok()) {
        check_refeaturization(opt, rep, a, path_join(a.dir, "match.rmlog"), live);
        check_exports(rep, a, live);
    }
    if (matches[0].result.ok() && matches[1].result.ok()) check_trajectories(opt, rep, a, live, projected);
    actor_remote_checks(opt, rep, a);
    actor_reload_check(opt, rep, a);
    actor_smoke_check(opt, rep, a);
    actor_sb_explore_check(opt, rep, a);
    check_history(opt, rep, a);
    actor_plan_check(opt, rep, a);
}

}  // namespace rmcheck
