#include "selftest_episode_index.h"

#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <thread>

#include "../../src/featurize/episode.h"
#include "../../src/featurize/rmtb.h"
#include "episode_index.h"
#include "files.h"
#include "rmlog.h"
#include "subprocess.h"

namespace {

using Frames = std::function<void(int)>;
using rmwork::CheckFn;

// How long a scan, an engine run or a load may take.
const double TIMEOUT_S = 600;

// One game of a made-up match.
struct FakeGame {
        int game = 0;  // 0-based
        int winner = -1;
        std::string end = "win";
        std::string first = "A";
        int steps = 6;
        int plan_steps = 0;
        int game_decisions = 9;
        int wins_a = 0, wins_b = 0;  // the score at its start
        bool far_plans = false;      // the plan_step array lies past the bytes the index reads first
        std::string versions_a = "7", versions_b = "7";
};

// A made-up match: where its files go and what they say.
struct FakeMatch {
        std::string episode_dir, stem;
        std::string log;         // where the log is written ("" none)
        std::string rmlog_attr;  // the episodes' `rmlog` attribute
        std::string format = "bo3";
        uint64_t seed = 0;
        int64_t game_seed = -1;
        std::string deck_a = "league/burn", deck_b = "league/bug";
        std::string agent_a = "nn:/runs/x/exports/final.ts.pt:argmax", agent_b = "explore";
        std::vector<FakeGame> games;
        int replies = 20;
        bool concede_match = false;  // the log's last reply is -3
};

}  // namespace

static void frames_of(rmwork::App &app, int n);
static void press_key(rmwork::App &app, ImGuiKey key);
static bool wait_until(const Frames &frames, const std::function<bool()> &done, double seconds);
static bool write(const std::string &path, const std::string &text);
static std::string fake_log(const FakeMatch &m);
static featurize::RmtbFile fake_episode(const FakeMatch &m, const FakeGame &g);
static std::string episode_path(const FakeMatch &m, const FakeGame &g);
static bool write_match(const FakeMatch &m);
static FakeGame game_of(int game, int winner, int wins_a, int wins_b);
static std::vector<FakeMatch> fake_set(const std::string &root, const std::string &workdir);
static bool write_problems(const std::string &root, const FakeMatch &valid);
static bool write_set(const std::string &root, const std::string &workdir, std::vector<FakeMatch> *set);
static const rmwork::IndexedMatch *find_match(const rmwork::EpisodeIndex &x, const std::string &name);
static bool has_problem(const rmwork::EpisodeIndex &x, const std::string &file, const std::string &what);
static void check_fake_match(const CheckFn &check, const rmwork::EpisodeIndex &x, const FakeMatch &f,
    const std::string &name, const std::string &result, int winner);
static void check_head_reader(const CheckFn &check, const std::string &episode);
static void check_rows(const CheckFn &check, const rmwork::EpisodeIndex &x);
static void check_stats(const CheckFn &check, const rmwork::EpisodeIndex &x, const std::vector<FakeMatch> &set);
static void check_scan_thread(
    const CheckFn &check, const std::string &root, const std::string &workdir, const rmwork::EpisodeIndex &want);
static bool same_index(const rmwork::EpisodeIndex &a, const rmwork::EpisodeIndex &b);
static bool run_engine(const rmwork::EpisodeIndexTestEnv &env, const std::vector<std::string> &args,
    const std::string &out, std::string *err);
static std::vector<std::string> names_with(const std::string &dir, const std::string &suffix);
static bool copy_file(const std::string &from, const std::string &to);
static std::string make_data_set(
    const CheckFn &check, const rmwork::EpisodeIndexTestEnv &env, const std::string &bo3_log);
static void check_against_files(const CheckFn &check, const rmwork::EpisodeIndex &x);
static void check_opened_row(const CheckFn &check, rmwork::App &app, const rmwork::IndexedMatch &row);

static void frames_of(rmwork::App &app, int n) {
    for (int i = 0; i < n; ++i) {
        app.begin_frame();
        ImGui::NewFrame();
        app.frame();
        ImGui::Render();
    }
}

// Presses and releases `key`, a frame each.
static void press_key(rmwork::App &app, ImGuiKey key) {
    ImGui::GetIO().AddKeyEvent(key, true);
    frames_of(app, 1);
    ImGui::GetIO().AddKeyEvent(key, false);
    frames_of(app, 1);
}

// Frames until `done` holds; false past `seconds`.
static bool wait_until(const Frames &frames, const std::function<bool()> &done, double seconds) {
    const auto start = std::chrono::steady_clock::now();
    while (!done()) {
        frames(1);
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
        if (std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() > seconds) return false;
    }
    return true;
}

static bool write(const std::string &path, const std::string &text) {
    std::string err;
    return rmwork::make_dirs(rmwork::parent_dir(path)) && rmwork::write_file_atomic(path, text, &err);
}

static std::string fake_log(const FakeMatch &m) {
    std::string out = "RMLOG v3\nSEED " + std::to_string(m.seed) + "\nFLAGS " + (m.format == "bo3" ? "bo3 " : "") +
                      "machine\nDECK_A " + m.deck_a + "\n4 Mountain\nEND_DECK\nDECK_B " + m.deck_b +
                      "\n4 Island\nEND_DECK\nDECISIONS\n";
    for (int i = 0; i < m.replies; ++i) out += i + 1 == m.replies && m.concede_match ? "-3\n" : "0\n";
    return out;
}

// An episode file with the attributes of docs/trajectory_format.md §3.1 and the per-step arrays the
// index looks at (no tensors: the index never reads them).
static featurize::RmtbFile fake_episode(const FakeMatch &m, const FakeGame &g) {
    featurize::RmtbFile f;
    f.kind = "episode";
    f.set_attr("episode_version", static_cast<int64_t>(g.plan_steps > 0 || g.far_plans ? 4 : 3));
    f.set_attr("layout_hash", std::string("0000000000000000"));
    f.set_attr("format", m.format);
    f.set_attr("game", static_cast<int64_t>(g.game));
    f.set_attr("wins_a", static_cast<int64_t>(g.wins_a));
    f.set_attr("wins_b", static_cast<int64_t>(g.wins_b));
    f.set_attr("first", g.first);
    f.set_attr("deck_a", m.deck_a);
    f.set_attr("deck_b", m.deck_b);
    f.set_attr("engine_seed", static_cast<int64_t>(m.seed));
    f.set_attr("game_engine_seed", static_cast<int64_t>(g.first.empty() ? -1 : static_cast<int64_t>(m.seed) + g.game));
    f.set_attr("game_seed", m.game_seed);
    f.set_attr("agent_a", m.agent_a);
    f.set_attr("agent_b", m.agent_b);
    f.set_attr("seats", std::string("AB"));
    f.set_attr("policy_versions_a", g.versions_a);
    f.set_attr("policy_versions_b", g.versions_b);
    f.set_attr("rmlog", m.rmlog_attr);
    f.set_attr("result_a", static_cast<int64_t>(g.winner == 0 ? 1 : g.winner == 1 ? -1 : 0));
    f.set_attr("result_b", static_cast<int64_t>(g.winner == 1 ? 1 : g.winner == 0 ? -1 : 0));
    f.set_attr("end_reason", g.end);
    f.set_attr("decisions", static_cast<int64_t>(g.steps));
    f.set_attr("game_decisions", static_cast<int64_t>(g.game_decisions));
    const uint64_t d = static_cast<uint64_t>(g.steps);
    std::vector<int64_t> seat(d), plan(d, 0);
    for (size_t i = 0; i < d; ++i) seat[i] = static_cast<int64_t>(i % 2);
    for (int i = 0; i < g.plan_steps; ++i) plan[static_cast<size_t>(i) * 2 % d] = 1;
    f.arrays.push_back(featurize::rmtb_ints("seat", featurize::Dtype::U8, {d}, seat));
    if (g.far_plans)
        f.arrays.push_back(
            featurize::rmtb_ints("policy_version", featurize::Dtype::I64, {3000}, std::vector<int64_t>(3000, 7)));
    if (g.plan_steps > 0 || g.far_plans)
        f.arrays.push_back(featurize::rmtb_ints("plan_step", featurize::Dtype::U8, {d}, plan));
    f.arrays.push_back(featurize::rmtb_floats("mu", featurize::Dtype::F32, {40}, std::vector<float>(40, 0.25f)));
    return f;
}

static std::string episode_path(const FakeMatch &m, const FakeGame &g) {
    return m.episode_dir + "/" + m.stem + ".g" + std::to_string(g.game + 1) + ".rmtraj";
}

static bool write_match(const FakeMatch &m) {
    bool ok = m.log.empty() || write(m.log, fake_log(m));
    ok = rmwork::make_dirs(m.episode_dir) && ok;
    for (const FakeGame &g : m.games) {
        std::string err;
        ok = featurize::rmtb_write_file(episode_path(m, g), fake_episode(m, g), &err) && ok;
    }
    return ok;
}

static FakeGame game_of(int game, int winner, int wins_a, int wins_b) {
    FakeGame g;
    g.game = game;
    g.winner = winner;
    g.wins_a = wins_a;
    g.wins_b = wins_b;
    g.first = game % 2 == 0 ? "A" : "B";
    g.steps = 6 + game * 2;
    g.game_decisions = 9 + game * 3;
    return g;
}

// The made-up set under `root`, in the order the checks name its matches:
//   0 beside/m1    bo3 beside its log, A wins 2-1, plan steps (game 3's past the first bytes)
//   1 beside/m2    bo1 beside its log, capped
//   2 beside/m3    bo3, B wins game 1 and the match is conceded while sideboarding (game 2 never started)
//   3 run          a run's rmlog/selfplay and episodes/selfplay: B wins 2-0 after a drawn game
//   4 out          an actor's eval/rmlog and eval/traj: the match conceded in game 1
//   5 loose/y      the log named by an absolute `rmlog` attribute, outside the root
//   6 loose/z      the log named by an `rmlog` attribute relative to the engine's working directory
//   7 orphan/o     no log
static std::vector<FakeMatch> fake_set(const std::string &root, const std::string &workdir) {
    std::vector<FakeMatch> set(8);
    FakeMatch &m1 = set[0];
    m1.episode_dir = root + "/beside/m1";
    m1.stem = "match";
    m1.log = m1.episode_dir + "/match.rmlog";
    m1.rmlog_attr = "/no/such/dir/match.rmlog";
    m1.seed = 11;
    m1.game_seed = 300;
    m1.replies = 41;
    m1.games = {game_of(0, 0, 0, 0), game_of(1, 1, 1, 0), game_of(2, 0, 1, 1)};
    m1.games[0].plan_steps = 2;
    m1.games[1].versions_a = "9,7";
    m1.games[2].plan_steps = 3;
    m1.games[2].far_plans = true;
    FakeMatch &m2 = set[1];
    m2.episode_dir = root + "/beside/m2";
    m2.stem = "match";
    m2.log = m2.episode_dir + "/match.rmlog";
    m2.format = "bo1";
    m2.seed = 12;
    m2.deck_a = "league/storm";
    m2.deck_b = "league/burn";
    m2.games = {game_of(0, -1, 0, 0)};
    m2.games[0].end = "cap";
    m2.games[0].game_decisions = 4000;
    FakeMatch &m3 = set[2];
    m3.episode_dir = root + "/beside/m3";
    m3.stem = "s19";
    m3.log = m3.episode_dir + "/s19.rmlog";
    m3.seed = 19;
    m3.games = {game_of(0, 1, 0, 0), game_of(1, 1, 0, 1)};
    m3.games[1].first = "";
    m3.games[1].end = "concession";
    m3.games[1].game_decisions = 2;
    m3.concede_match = true;
    FakeMatch &run = set[3];
    run.episode_dir = root + "/run/episodes/selfplay";
    run.stem = "a0-m3";
    run.log = root + "/run/rmlog/selfplay/a0-m3.rmlog";
    run.seed = 13;
    run.agent_b = run.agent_a;
    run.games = {game_of(0, 1, 0, 0), game_of(1, -1, 0, 1), game_of(2, 1, 0, 1)};
    run.games[1].end = "draw";
    FakeMatch &out = set[4];
    out.episode_dir = root + "/out/eval/traj";
    out.stem = "x";
    out.log = root + "/out/eval/rmlog/x.rmlog";
    out.seed = 14;
    out.deck_a = "league/bug";
    out.deck_b = "league/storm";
    out.games = {game_of(0, 0, 0, 0)};
    out.games[0].end = "concession";
    out.concede_match = true;
    FakeMatch &y = set[5];
    y.episode_dir = root + "/loose";
    y.stem = "y";
    y.log = rmwork::parent_dir(root) + "/elsewhere/y-log.rmlog";
    y.rmlog_attr = y.log;
    y.format = "bo1";
    y.seed = 15;
    y.games = {game_of(0, 1, 0, 0)};
    FakeMatch &z = set[6];
    z.episode_dir = root + "/loose";
    z.stem = "z";
    z.log = workdir + "/logs/z-log.rmlog";
    z.rmlog_attr = "logs/z-log.rmlog";
    z.format = "bo1";
    z.seed = 16;
    z.games = {game_of(0, 0, 0, 0)};
    FakeMatch &o = set[7];
    o.episode_dir = root + "/orphan";
    o.stem = "o";
    o.format = "bo1";
    o.seed = 17;
    o.deck_a = o.deck_b = "league/storm";
    o.games = {game_of(0, 0, 0, 0)};
    return set;
}

// The files the index must leave out, and what it must not take for a match.
static bool write_problems(const std::string &root, const FakeMatch &valid) {
    bool ok = write(root + "/beside/m1/junk.g1.rmtraj", "this is not an episode\n");
    std::string bytes, err;
    ok = rmwork::read_file(episode_path(valid, valid.games[0]), &bytes) && ok;
    ok = write(root + "/beside/m2/match.g2.rmtraj", bytes.substr(0, bytes.size() - 24)) && ok;
    ok = write(root + "/beside/m2/short.g1.rmtraj", bytes.substr(0, 40)) && ok;
    featurize::RmtbFile other = fake_episode(valid, valid.games[0]);
    other.kind = "tensors";
    ok = featurize::rmtb_write_file(root + "/beside/m2/tensors.g1.rmtraj", other, &err) && ok;
    // An episode of another match beside the run's episodes of a0-m3.
    FakeMatch wrong = valid;
    wrong.seed = 999;
    FakeGame g4 = game_of(3, 0, 0, 0);
    ok = featurize::rmtb_write_file(root + "/run/episodes/selfplay/a0-m3.g4.rmtraj", fake_episode(wrong, g4), &err) &&
         ok;
    // A second episode of the orphan's game 1 under another file name.
    FakeMatch o = valid;
    o.seed = 17;
    ok = featurize::rmtb_write_file(root + "/orphan/o.g5.rmtraj", fake_episode(o, game_of(0, 1, 0, 0)), &err) && ok;
    ok = featurize::rmtb_write_file(root + "/beside/noname.rmtraj", fake_episode(valid, valid.games[0]), &err) && ok;
    // A log that is no RMLOG beside a valid episode: the match stays, without a log.
    FakeMatch b = valid;
    b.seed = 18;
    b.format = "bo1";
    ok = write(root + "/badlog/b.rmlog", "garbage\n") && ok;
    ok = featurize::rmtb_write_file(root + "/badlog/b.g1.rmtraj", fake_episode(b, game_of(0, 0, 0, 0)), &err) && ok;
    // A log with no episode, and a hidden directory.
    FakeMatch none = valid;
    none.seed = 20;
    ok = write(root + "/run/rmlog/selfplay/a0-m9.rmlog", fake_log(none)) && ok;
    ok = rmwork::make_dirs(root + "/.hidden") &&
         featurize::rmtb_write_file(root + "/.hidden/h.g1.rmtraj", fake_episode(valid, valid.games[0]), &err) && ok;
    return ok;
}

// Writes the made-up set and its problem files under `root`.
static bool write_set(const std::string &root, const std::string &workdir, std::vector<FakeMatch> *set) {
    *set = fake_set(root, workdir);
    bool written = true;
    for (const FakeMatch &m : *set) written = write_match(m) && written;
    return write_problems(root, (*set)[0]) && written;
}

static const rmwork::IndexedMatch *find_match(const rmwork::EpisodeIndex &x, const std::string &name) {
    for (const rmwork::IndexedMatch &m : x.matches)
        if (m.name == name) return &m;
    return nullptr;
}

// A problem of the file whose path ends with `file`, its text containing `what`.
static bool has_problem(const rmwork::EpisodeIndex &x, const std::string &file, const std::string &what) {
    for (const rmwork::IndexProblem &p : x.problems)
        if (p.path.size() >= file.size() && p.path.compare(p.path.size() - file.size(), file.size(), file) == 0 &&
            p.what.find(what) != std::string::npos)
            return true;
    return false;
}

static void check_fake_match(const CheckFn &check, const rmwork::EpisodeIndex &x, const FakeMatch &f,
    const std::string &name, const std::string &result, int winner) {
    const std::string at = "Episode index: " + name + ": ";
    const rmwork::IndexedMatch *m = find_match(x, name);
    check(m != nullptr, at + "not indexed");
    if (!m) return;
    check(m->log == f.log, at + "its log is " + m->log + ", not " + f.log);
    check(m->decks[0] == f.deck_a && m->decks[1] == f.deck_b && m->agents[0] == f.agent_a &&
              m->agents[1] == f.agent_b && m->format == f.format,
        at + "its decks, agents or format are not the episodes'");
    check(m->engine_seed == f.seed && m->game_seed == f.game_seed &&
              m->seed() == (f.game_seed >= 0 ? static_cast<uint64_t>(f.game_seed) : f.seed),
        at + "its seeds are not the episodes'");
    check(
        m->result == result && m->winner == winner, at + "its result is \"" + m->result + "\", not \"" + result + "\"");
    int64_t steps = 0, plans = 0, decisions = 0;
    int capped = 0, draws = 0;
    bool games_ok = m->games.size() == f.games.size();
    for (size_t i = 0; games_ok && i < f.games.size(); ++i) {
        const FakeGame &want = f.games[i];
        const rmwork::IndexedGame &got = m->games[i];
        games_ok = got.game == want.game + 1 && got.path == episode_path(f, want) && got.winner == want.winner &&
                   got.end_reason == want.end && got.first == want.first && got.played == !want.first.empty() &&
                   got.steps == want.steps && got.plan_steps == want.plan_steps &&
                   got.game_decisions == want.game_decisions;
        steps += want.steps;
        plans += want.plan_steps;
        decisions += want.game_decisions;
        capped += want.end == "cap";
        draws += want.end == "draw";
    }
    check(games_ok, at + "its games are not the episodes' (winner, end, steps, plan steps, decisions)");
    check(m->steps == steps && m->plan_steps == plans && m->capped == capped && m->draws == draws,
        at + "its step, plan-step, capped or drawn counts do not add up");
    check(m->decisions == (f.log.empty() ? decisions : f.replies), at + "its decisions are not the log's replies");
}

// rmtb_decode_head on the start of a file gives the whole-file decoder's attributes and arrays, and
// refuses a start that ends inside the meta.
static void check_head_reader(const CheckFn &check, const std::string &episode) {
    std::string bytes, err;
    featurize::RmtbFile whole, head;
    std::vector<uint64_t> offsets;
    const bool read = rmwork::read_file(episode, &bytes) && featurize::rmtb_decode(bytes, &whole, &err);
    check(read, "Episode index: the made-up episode does not decode: " + err);
    if (!read) return;
    const uint64_t need = featurize::rmtb_head_size(bytes.substr(0, 12), &err);
    check(need > 12 && need < bytes.size(), "Episode index: rmtb_head_size does not give the meta's end");
    bool same = featurize::rmtb_decode_head(bytes.substr(0, static_cast<size_t>(need)), &head, &offsets, &err) &&
                head.kind == whole.kind && head.attrs.size() == whole.attrs.size() &&
                head.arrays.size() == whole.arrays.size() && offsets.size() == whole.arrays.size();
    for (size_t i = 0; same && i < whole.attrs.size(); ++i)
        same = head.attrs[i].key == whole.attrs[i].key && head.attrs[i].is_int == whole.attrs[i].is_int &&
               head.attrs[i].i == whole.attrs[i].i && head.attrs[i].s == whole.attrs[i].s;
    for (size_t i = 0; same && i < whole.arrays.size(); ++i)
        same = head.arrays[i].name == whole.arrays[i].name && head.arrays[i].data.empty() &&
               head.arrays[i].count() == whole.arrays[i].count() &&
               bytes.compare(static_cast<size_t>(offsets[i]), whole.arrays[i].data.size(), whole.arrays[i].data) == 0;
    check(same, "Episode index: rmtb_decode_head differs from rmtb_decode (attrs, arrays, offsets): " + err);
    check(!featurize::rmtb_decode_head(bytes.substr(0, static_cast<size_t>(need) - 8), &head, &offsets, &err),
        "Episode index: rmtb_decode_head takes a start that ends inside the meta");
    check(featurize::rmtb_head_size("RMTX\x01\x00\x00\x00\x08\x00\x00\x00", &err) == 0,
        "Episode index: rmtb_head_size takes another magic");
}

// The filter, the sorts, the agents' short form.
static void check_rows(const CheckFn &check, const rmwork::EpisodeIndex &x) {
    using namespace rmwork;
    const size_t n = x.matches.size();
    IndexFilter f;
    check(index_rows(x, f, IndexSort::NAME, false).size() == n, "Episode index: the empty filter drops matches");
    bool ordered = true;
    for (int s = 0; s < INDEX_SORT_COUNT; ++s) {
        const IndexSort sort = static_cast<IndexSort>(s);
        IndexSort parsed = IndexSort::NAME;
        ordered = ordered && parse_index_sort(index_sort_key(sort), &parsed) && parsed == sort;
        const std::vector<size_t> up = index_rows(x, f, sort, false), down = index_rows(x, f, sort, true);
        std::vector<size_t> a = up, b = down;
        std::sort(a.begin(), a.end());
        std::sort(b.begin(), b.end());
        ordered = ordered && up.size() == n && a == b && std::adjacent_find(a.begin(), a.end()) == a.end();
    }
    check(ordered, "Episode index: a sort key does not parse back, or a sort loses or repeats a row");
    IndexSort none = IndexSort::NAME;
    check(!parse_index_sort("length", &none), "Episode index: an unknown sort key parses");
    const std::vector<size_t> by_decisions = index_rows(x, f, IndexSort::DECISIONS, true);
    bool desc = true;
    for (size_t i = 1; i < by_decisions.size(); ++i)
        desc = desc && x.matches[by_decisions[i - 1]].decisions >= x.matches[by_decisions[i]].decisions;
    check(desc, "Episode index: decisions descending is not in order");
    const std::vector<size_t> by_games = index_rows(x, f, IndexSort::GAMES, false);
    bool asc = true;
    for (size_t i = 1; i < by_games.size(); ++i)
        asc = asc && x.matches[by_games[i - 1]].games.size() <= x.matches[by_games[i]].games.size();
    check(asc, "Episode index: games ascending is not in order");
    const std::vector<size_t> by_result = index_rows(x, f, IndexSort::RESULT, false);
    bool grouped = true;
    for (size_t i = 1; i < by_result.size(); ++i) {
        const int a = x.matches[by_result[i - 1]].winner, b = x.matches[by_result[i]].winner;
        grouped = grouped && (a < 0 ? 2 : a) <= (b < 0 ? 2 : b);
    }
    check(grouped, "Episode index: the result order is not seat A's wins, seat B's, then no winner");
    f.text = "STORM";
    size_t storm = 0;
    for (const IndexedMatch &m : x.matches) storm += m.decks[0] == "league/storm" || m.decks[1] == "league/storm";
    check(storm >= 2 && index_rows(x, f, IndexSort::NAME, false).size() == storm,
        "Episode index: the filter does not find the decks, case ignored");
    f.text = "storm cap";
    check(
        index_rows(x, f, IndexSort::NAME, false).size() == 1, "Episode index: the filter's words are not all required");
    f.text = "explore";
    size_t explore = 0;
    for (const IndexedMatch &m : x.matches) explore += m.agents[1] == "explore";
    check(explore > 0 && index_rows(x, f, IndexSort::NAME, false).size() == explore,
        "Episode index: the filter does not find the agents");
    f.text = "run/rmlog";
    check(index_rows(x, f, IndexSort::NAME, false).size() == 1, "Episode index: the filter does not find the name");
    f = IndexFilter();
    f.draws_only = true;
    check(index_rows(x, f, IndexSort::NAME, false).size() == 1, "Episode index: \"draws\" keeps other matches");
    f = IndexFilter();
    f.capped_only = true;
    check(index_rows(x, f, IndexSort::NAME, false).size() == 1, "Episode index: \"capped\" keeps other matches");
    f = IndexFilter();
    f.plans_only = true;
    check(index_rows(x, f, IndexSort::NAME, false).size() == 1, "Episode index: \"plans\" keeps other matches");
    f.text = "no such deck";
    const std::vector<size_t> empty = index_rows(x, f, IndexSort::NAME, false);
    const IndexStats none_stats = index_stats(x, empty);
    check(empty.empty() && none_stats.matches == 0 && none_stats.games == 0 && none_stats.decks.empty() &&
              none_stats.mean_decisions() == 0.0,
        "Episode index: the statistics of no rows are not empty");
    check(agent_short("nn:/runs/x/exports/final.ts.pt:argmax") == "nn:final.ts.pt:argmax" &&
              agent_short("explore") == "explore" &&
              agent_short("nn:remote:/tmp/s.sock:policies=0,1") == "nn:remote:s.sock:policies=0,1" &&
              agent_short("").empty(),
        "Episode index: an agent's short form is not its spec with the paths' file names");
}

// The statistics over every row against the made-up games.
static void check_stats(const CheckFn &check, const rmwork::EpisodeIndex &x, const std::vector<FakeMatch> &set) {
    using namespace rmwork;
    const std::vector<size_t> rows = index_rows(x, IndexFilter(), IndexSort::NAME, false);
    const IndexStats st = index_stats(x, rows);
    size_t episodes = 0, games = 0, capped = 0, draws = 0, wins[2] = {0, 0};
    int64_t decisions = 0, longest = 0, plans = 0;
    for (const FakeMatch &m : set) {
        for (const FakeGame &g : m.games) {
            ++episodes;
            plans += g.plan_steps;
            if (g.first.empty()) continue;
            ++games;
            capped += g.end == "cap";
            draws += g.end == "draw";
            if (g.winner >= 0) ++wins[g.winner];
            decisions += g.game_decisions;
            longest = std::max<int64_t>(longest, g.game_decisions);
        }
    }
    // The match beside the log that is no RMLOG (write_problems): one bo1 game seat A won.
    ++episodes, ++games, ++wins[0];
    decisions += 9;
    check(st.matches == x.matches.size() && st.episodes == episodes && st.episodes == x.episodes && st.games == games,
        "Episode index: the statistics' matches, episodes or games are not the set's");
    check(st.capped == capped && st.draws == draws && st.seat_wins[0] == wins[0] && st.seat_wins[1] == wins[1] &&
              st.seat_wins[0] + st.seat_wins[1] + st.capped + st.draws == st.games,
        "Episode index: games won, capped and drawn do not add up to the games");
    check(st.decisions == decisions && st.max_decisions == longest && st.plan_steps == plans &&
              st.mean_decisions() * static_cast<double>(games) > static_cast<double>(decisions) - 0.5 &&
              st.mean_decisions() * static_cast<double>(games) < static_cast<double>(decisions) + 0.5,
        "Episode index: the decisions per game (mean, longest) or the plan steps are not the set's");
    size_t deck_games = 0, deck_wins = 0;
    bool decks_ok = std::is_sorted(
        st.decks.begin(), st.decks.end(), [](const DeckStats &a, const DeckStats &b) { return a.deck < b.deck; });
    for (const DeckStats &d : st.decks) {
        deck_games += static_cast<size_t>(d.games);
        deck_wins += static_cast<size_t>(d.wins);
        decks_ok =
            decks_ok && d.games == d.seat_games[0] + d.seat_games[1] && d.wins == d.seat_wins[0] + d.seat_wins[1];
    }
    check(decks_ok && deck_games == 2 * games && deck_wins == wins[0] + wins[1],
        "Episode index: the decks' games are not twice the games, or their wins not the games won");
    // The mirror match counts twice for its deck: the orphan's storm game, won by seat A.
    const auto storm =
        std::find_if(st.decks.begin(), st.decks.end(), [](const DeckStats &d) { return d.deck == "league/storm"; });
    check(storm != st.decks.end() && storm->games == 4 && storm->wins == 1 && storm->seat_games[0] == 2 &&
              storm->seat_wins[0] == 1 && storm->seat_games[1] == 2 && storm->seat_wins[1] == 0,
        "Episode index: storm's games and wins by seat are not the set's");
    check(st.match_wins[0] + st.match_wins[1] + 1 == st.matches,
        "Episode index: every match but the capped one has a winner");
}

static bool same_index(const rmwork::EpisodeIndex &a, const rmwork::EpisodeIndex &b) {
    bool same = a.root == b.root && a.matches.size() == b.matches.size() && a.problems.size() == b.problems.size() &&
                a.episodes == b.episodes && a.files_seen == b.files_seen && a.bytes_read == b.bytes_read;
    for (size_t i = 0; same && i < a.matches.size(); ++i)
        same = a.matches[i].name == b.matches[i].name && a.matches[i].log == b.matches[i].log &&
               a.matches[i].result == b.matches[i].result && a.matches[i].steps == b.matches[i].steps &&
               a.matches[i].games.size() == b.matches[i].games.size();
    for (size_t i = 0; same && i < a.problems.size(); ++i)
        same = a.problems[i].path == b.problems[i].path && a.problems[i].what == b.problems[i].what;
    return same;
}

// EpisodeScan: its thread's index is the synchronous one's; a cancelled scan has no match.
static void check_scan_thread(
    const CheckFn &check, const std::string &root, const std::string &workdir, const rmwork::EpisodeIndex &want) {
    using namespace rmwork;
    ScanProgress cancelled;
    cancelled.cancel.store(true);
    const EpisodeIndex none = scan_episode_directory(root, workdir, &cancelled);
    check(none.cancelled && none.matches.empty() && none.problems.empty(),
        "Episode index: a cancelled scan returns matches");
    ScanProgress progress;
    const EpisodeIndex again = scan_episode_directory(root, workdir, &progress);
    check(!again.cancelled && same_index(again, want) && progress.reading.load() &&
              progress.found.load() == want.files_seen && progress.read.load() == want.files_seen &&
              progress.directories.load() == want.directories,
        "Episode index: a second scan differs, or its progress does not end at the files found");
    EpisodeScan scan;
    EpisodeIndex got;
    std::string phase;
    double fraction = 0;
    scan.progress(&phase, &fraction);
    check(!scan.busy() && !scan.take(&got) && phase.empty(), "Episode index: an idle scan is busy");
    scan.start(root, workdir);
    check(scan.busy(), "Episode index: a started scan is not busy");
    const auto started = std::chrono::steady_clock::now();
    while (!scan.finished() &&
           std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count() < TIMEOUT_S)
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    scan.progress(&phase, &fraction);
    check(scan.finished() && phase.rfind("Reading episodes ", 0) == 0 && fraction > 0.999,
        "Episode index: the finished scan's progress is \"" + phase + "\"");
    check(scan.take(&got) && !scan.busy() && same_index(got, want) && !scan.take(&got),
        "Episode index: the scan's thread does not hand over the synchronous scan's index, once");
    // A scan started and cancelled at once ends, whichever of the two it turns out to be.
    scan.start(root, workdir);
    scan.cancel();
    const auto restarted = std::chrono::steady_clock::now();
    while (!scan.finished() &&
           std::chrono::duration<double>(std::chrono::steady_clock::now() - restarted).count() < TIMEOUT_S)
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    check(scan.take(&got) && (got.cancelled ? got.matches.empty() : same_index(got, want)),
        "Episode index: a scan cancelled at its start neither stops nor finishes whole");
}

static bool run_engine(const rmwork::EpisodeIndexTestEnv &env, const std::vector<std::string> &args,
    const std::string &out, std::string *err) {
    std::vector<std::string> argv = {env.engine};
    argv.insert(argv.end(), args.begin(), args.end());
    rmwork::ChildProcess child;
    if (!child.start(argv, env.workdir, out, out + ".err", err)) return false;
    while (child.poll()) std::this_thread::sleep_for(std::chrono::milliseconds(10));
    if (!child.ok()) *err = child.status_text() + " (see " + out + ".err)";
    return child.ok();
}

// The names in `dir` ending with `suffix`, sorted.
static std::vector<std::string> names_with(const std::string &dir, const std::string &suffix) {
    rmwork::FilePicker picker;
    std::vector<std::string> out;
    if (!picker.navigate(dir)) return out;
    picker.set_filter(rmwork::FileFilter::ALL);
    for (const rmwork::PickerEntry &e : picker.entries())
        if (!e.dir && e.name.size() > suffix.size() &&
            e.name.compare(e.name.size() - suffix.size(), suffix.size(), suffix) == 0)
            out.push_back(e.name);
    std::sort(out.begin(), out.end());
    return out;
}

static bool copy_file(const std::string &from, const std::string &to) {
    std::string bytes;
    return rmwork::read_file(from, &bytes) && write(to, bytes);
}

// The data set under env.tmp: the bo3 match beside its log and in a run's layout, a bo1 match the
// engine plays in an actor's layout, a truncated episode and a foreign file; "" when it cannot be made.
static std::string make_data_set(
    const CheckFn &check, const rmwork::EpisodeIndexTestEnv &env, const std::string &bo3_log) {
    using namespace rmwork;
    const std::string set = env.tmp + "/set";
    const std::string src = parent_dir(bo3_log);
    const std::vector<std::string> eps = names_with(src, ".rmtraj");
    std::string log_name = bo3_log.substr(src.size() + 1);
    const std::string stem = log_name.substr(0, log_name.size() - 6);
    bool ok = !eps.empty() && copy_file(bo3_log, set + "/beside/first/" + log_name) &&
              copy_file(bo3_log, set + "/run/rmlog/selfplay/a0-m1.rmlog");
    for (const std::string &e : eps) {
        ok = ok && copy_file(src + "/" + e, set + "/beside/first/" + e);
        ok = ok && copy_file(src + "/" + e, set + "/run/episodes/selfplay/a0-m1" + e.substr(stem.size()));
    }
    check(ok, "Episode index data: the bo3 match cannot be copied into the set");
    const std::string played = env.tmp + "/bo1";
    std::string err;
    const bool ran = run_engine(env,
        {"--agent-a", "explore", "--agent-b", "explore", "--deck-a", "league/burn", "--deck-b", "league/bug",
            "--game-seed", "9", "--trajectory-out", played},
        env.tmp + "/bo1.out", &err);
    const std::vector<std::string> logs = names_with(played, ".rmlog"), played_eps = names_with(played, ".rmtraj");
    check(ran && logs.size() == 1 && played_eps.size() == 1,
        "Episode index data: the engine does not play the bo1 match: " + err);
    if (!ok || !ran || logs.size() != 1 || played_eps.size() != 1) return "";
    ok = copy_file(played + "/" + logs[0], set + "/out/eval/rmlog/" + logs[0]) &&
         copy_file(played + "/" + played_eps[0], set + "/out/eval/traj/" + played_eps[0]);
    std::string bytes;
    ok = ok && read_file(src + "/" + eps[0], &bytes) &&
         write(set + "/beside/first/" + stem + ".g9.rmtraj", bytes.substr(0, bytes.size() / 2)) &&
         write(set + "/foreign/notes.g1.rmtraj", "not an episode\n");
    check(ok, "Episode index data: the set's other files cannot be written");
    return ok ? set : "";
}

// Every indexed game against its episode read whole, every match against its log.
static void check_against_files(const CheckFn &check, const rmwork::EpisodeIndex &x) {
    using namespace rmwork;
    for (const IndexedMatch &m : x.matches) {
        const std::string at = "Episode index data: " + m.name + ": ";
        std::string text, err;
        RmlogInfo log;
        const bool parsed = read_file(m.log, &text) && parse_rmlog(text, &log, &err);
        check(parsed, at + "its log does not parse: " + err);
        if (!parsed) continue;
        check(log.seed == m.engine_seed && static_cast<int64_t>(log.replies.size()) == m.decisions &&
                  log.deck_a == m.decks[0] && log.deck_b == m.decks[1] && log.has_flag("bo3") == (m.format == "bo3"),
            at + "its seed, decisions, decks or format are not the log's");
        int64_t engine_decisions = 0;
        for (const IndexedGame &g : m.games) {
            featurize::RmtbFile file;
            featurize::Episode ep;
            const bool read =
                featurize::rmtb_read_file(g.path, &file, &err) && featurize::read_episode(file, &ep, &err);
            check(read, at + "game " + std::to_string(g.game) + " does not read: " + err);
            if (!read) continue;
            int64_t plans = 0;
            bool keys = true;
            for (const featurize::EpisodeStep &s : ep.steps) {
                plans += s.plan_step;
                keys = keys && s.game == g.game - 1;
            }
            const featurize::RmtbAttr *ra = file.attr("result_a"), *rb = file.attr("result_b");
            const int winner = ra && ra->i > 0 ? 0 : rb && rb->i > 0 ? 1 : -1;
            check(keys && static_cast<int64_t>(ep.steps.size()) == g.steps && plans == g.plan_steps &&
                      winner == g.winner && file.attr("end_reason") && file.attr("end_reason")->s == g.end_reason,
                at + "game " + std::to_string(g.game) + ": its steps, plan steps, winner or end are not the episode's");
            engine_decisions += g.game_decisions;
        }
        check(engine_decisions == m.decisions, at + "the games' decisions do not add up to the log's replies");
    }
}

// The match loaded in Replay is `row`'s: the log, the decisions, the games' winners, the score and the
// episodes, as the engine's replay reports them.
static void check_opened_row(const CheckFn &check, rmwork::App &app, const rmwork::IndexedMatch &row) {
    using namespace rmwork;
    const std::string at = "Episode index data: " + row.name + " opened: ";
    check(app.replay().loaded() && !app.error_open(), at + "it does not load: " + app.error_message());
    if (!app.replay().loaded()) return;
    const Match &m = *app.replay().match();
    check(m.log_path == row.log, at + "Replay holds " + m.log_path);
    check(static_cast<int64_t>(m.decisions.size()) == row.decisions, at + "the replay's decisions are not the row's");
    check(m.result.known && m.result.winner == row.winner && m.result.wins[0] == row.wins[0] &&
              m.result.wins[1] == row.wins[1],
        at + "the replay's result is \"" + m.result.text + "\", the row's \"" + row.result + "\"");
    bool winners = m.result.game_winners.size() == row.games.size();
    for (size_t i = 0; winners && i < row.games.size(); ++i) winners = m.result.game_winners[i] == row.games[i].winner;
    check(winners, at + "the replay's game winners are not the row's");
    check(m.episode_files.size() == row.games.size() &&
              static_cast<int64_t>(m.episode_steps.size() + m.plans.episode_steps.size()) == row.steps,
        at + "the episodes joined are not the row's games and steps");
    check(m.agents[0] == row.agents[0] && m.agents[1] == row.agents[1], at + "the agents are not the row's");
    check(m.bo3() == (row.format == "bo3"), at + "the format is not the row's");
}

namespace rmwork {

void check_episode_index_units(const CheckFn &check, const std::string &tmp) {
    const std::string root = tmp + "/episode_index/set", workdir = tmp + "/episode_index/work";
    std::vector<FakeMatch> set;
    const bool written = write_set(root, workdir, &set);
    check(written, "Episode index: the made-up set cannot be written");
    if (!written) return;
    const EpisodeIndex x = scan_episode_directory(root + "/", workdir);
    check(x.root == root && !x.cancelled, "Episode index: the root is " + x.root);
    check(x.matches.size() == 9, "Episode index: " + std::to_string(x.matches.size()) + " matches, not 9");
    check_fake_match(check, x, set[0], "beside/m1/match", "A 2-1", 0);
    check_fake_match(check, x, set[1], "beside/m2/match", "cap 0-0", -1);
    check_fake_match(check, x, set[2], "beside/m3/s19", "B 0-2", 1);
    check_fake_match(check, x, set[3], "run/rmlog/selfplay/a0-m3", "B 0-2", 1);
    check_fake_match(check, x, set[4], "out/eval/rmlog/x", "A 1-0", 0);
    check_fake_match(check, x, set[5], set[5].log.substr(0, set[5].log.size() - 6), "B 0-1", 1);
    check_fake_match(check, x, set[6], set[6].log.substr(0, set[6].log.size() - 6), "A 1-0", 0);
    check_fake_match(check, x, set[7], "orphan/o", "A 1-0", 0);
    if (const IndexedMatch *m1 = find_match(x, "beside/m1/match"))
        check(m1->versions[0] == "7,9" && m1->versions[1] == "7",
            "Episode index: the versions over the games are \"" + m1->versions[0] + "\", not \"7,9\"");
    const IndexedMatch *bad = find_match(x, "badlog/b");
    check(bad && bad->log.empty() && bad->games.size() == 1 && bad->result == "A 1-0",
        "Episode index: the match beside a log that is no RMLOG is not kept without its log");
    check(x.problems.size() == 8, "Episode index: " + std::to_string(x.problems.size()) + " problems, not 8");
    check(has_problem(x, "junk.g1.rmtraj", "not an RMTB file"), "Episode index: a text file is not a problem");
    check(has_problem(x, "m2/match.g2.rmtraj", "cut short"), "Episode index: a truncated episode is not a problem");
    check(has_problem(x, "short.g1.rmtraj", "cut short"),
        "Episode index: an episode cut inside its meta is not a problem");
    check(has_problem(x, "tensors.g1.rmtraj", "kind tensors"), "Episode index: another kind's file is not a problem");
    check(
        has_problem(x, "a0-m3.g4.rmtraj", "another match"), "Episode index: another match's episode is not a problem");
    check(has_problem(x, "o.g5.rmtraj", "second episode of game 1"),
        "Episode index: a game's second episode is not a problem");
    check(has_problem(x, "noname.rmtraj", "not named"), "Episode index: a file without .g<n> is not a problem");
    check(has_problem(x, "badlog/b.rmlog", "RMLOG"), "Episode index: a log that is no RMLOG is not a problem");
    check(!find_match(x, "run/rmlog/selfplay/a0-m9") && x.files_seen == 21 && x.episodes == 14,
        "Episode index: a log without episodes is a match, or the files and episodes counted are not 21 and 14");
    bool natural = true;
    for (size_t i = 1; i < x.matches.size(); ++i)
        natural = natural && !natural_less(x.matches[i].name, x.matches[i - 1].name);
    check(natural, "Episode index: the matches are not in the natural order of their names");
    check(scan_episode_directory(tmp + "/episode_index/none", workdir).matches.empty(),
        "Episode index: a missing directory has matches");
    check_head_reader(check, episode_path(set[0], set[0].games[2]));
    check_rows(check, x);
    check_stats(check, x, set);
    check_scan_thread(check, root, workdir, x);
    Settings s = default_settings(), back;
    s.episodes_dir = root;
    std::string err;
    check(settings_from_json(settings_to_json(s), &back, &err) && back.episodes_dir == root &&
              default_settings().episodes_dir.empty(),
        "Episode index: the settings' episodes_dir does not round-trip: " + err);
    check(!settings_from_json("{\"episodes_dir\": 3}", &back, &err), "Episode index: a numeric episodes_dir is read");
}

void check_episode_index_app(const CheckFn &check, const ConfigPaths &paths, const std::string &tmp) {
    // The set check_episode_index_units checks the index of.
    const std::string root = tmp + "/episode_index/set";
    std::vector<FakeMatch> set;
    check(write_set(root, tmp + "/episode_index/work", &set), "Episodes: the made-up set cannot be written");
    Settings s = default_settings();
    s.engine.binary = tmp + "/episode_index/no-engine";
    s.engine.workdir = tmp + "/episode_index/work";
    s.models.reevaluate_on_open = false;
    App app(s, paths, false);
    const Frames frames = [&app](int n) { frames_of(app, n); };
    frames_of(app, 2);
    EpisodeBrowser &b = app.episode_browser();
    check(!b.is_open() && !b.has_directory(), "Episodes: the window is open before a directory is");
    app.open_episode_directory(root);
    check(b.is_open() && b.scanning() && app.working() && app.settings().episodes_dir == root,
        "Episodes: opening a directory does not start its scan and keep it in the settings");
    check(wait_until(frames, [&b] { return !b.scanning(); }, TIMEOUT_S), "Episodes: the scan does not end");
    frames_of(app, 3);
    check(b.index().matches.size() == 9 && b.rows().size() == 9 && b.stats().matches == 9 &&
              app.status_message().find("Indexed 9 matches") == 0,
        "Episodes: the window does not show the nine matches: " + app.status_message());
    const std::vector<std::string> lines = b.summary_lines();
    check(lines.size() == 6 && lines[0].rfind("9 matches", 0) == 0 && lines[2].find("Capped games 1") == 0 &&
              lines[5].find("Plan steps 5") == 0,
        "Episodes: the summary lines are not the set's" + (lines.empty() ? std::string() : ": " + lines[0]));
    // The arrow keys and Enter: the window has the focus.
    press_key(app, ImGuiKey_DownArrow);
    press_key(app, ImGuiKey_DownArrow);
    check(b.selected() == 1, "Episodes: the down arrow does not move the selection");
    press_key(app, ImGuiKey_UpArrow);
    check(b.selected() == 0, "Episodes: the up arrow does not move the selection");
    // A row without a log is refused; one with a log starts Replay's load.
    IndexFilter f;
    f.text = "orphan";
    b.set_filter(f);
    frames_of(app, 2);
    check(
        b.rows().size() == 1 && b.selected() == -1, "Episodes: the filter set on the window does not narrow the rows");
    app.run_episode_request(b.activate(0));
    check(!app.loading() && app.status_message().find("No decision log") == 0,
        "Episodes: a match without a log is opened: " + app.status_message());
    f.text = "beside";
    b.set_filter(f);
    b.set_sort(IndexSort::DECISIONS, true);
    frames_of(app, 2);
    check(b.rows().size() == 3 && b.sort() == IndexSort::DECISIONS && b.descending() &&
              b.index().matches[b.rows()[0]].name == "beside/m1/match",
        "Episodes: the sort set on the window is not the rows' order after a frame");
    const std::string m1 = b.index().matches[b.rows()[0]].log, second = b.index().matches[b.rows()[1]].log;
    check(b.neighbour(m1, 1) == second && b.neighbour(second, -1) == m1 && b.neighbour(m1, -1).empty() &&
              b.neighbour(second, 2).empty() && b.neighbour("/no/such.rmlog", 1).empty(),
        "Episodes: the neighbours of a row are not the rows before and after it");
    b.select(0);
    press_key(app, ImGuiKey_Enter);
    check(app.loading() || app.error_open(), "Episodes: Enter on the selected row does not start Replay's load");
    check(wait_until(frames, [&app] { return !app.loading(); }, TIMEOUT_S), "Episodes: the row's load does not end");
    frames_of(app, 3);
    check(app.error_open() && b.is_open(), "Episodes: without an engine the load's failure is not in the error dialog");
    press_key(app, ImGuiKey_Escape);
    frames_of(app, 2);
    // The files left out.
    EpisodeBrowserRequest problems;
    problems.kind = EpisodeBrowserRequest::Kind::PROBLEMS;
    app.run_episode_request(problems);
    frames_of(app, 2);
    check(app.error_open() && app.error_title() == "Files left out of the index" &&
              app.error_message().find("8 files") == 0 && b.problems_text(3).find("5 more") != std::string::npos,
        "Episodes: the files left out are not in the error dialog: " + app.error_message());
    press_key(app, ImGuiKey_Escape);
    frames_of(app, 2);
    // File → Episodes after the window was closed; the start page's action and the window's button.
    b.close();
    frames_of(app, 2);
    app.show_episodes();
    frames_of(app, 2);
    check(b.is_open() && !b.scanning() && b.index().matches.size() == 9,
        "Episodes: File \xE2\x86\x92 Episodes does not show the index again");
    app.run_start_request({StartRequest::Kind::PICK_EPISODES, "", 0});
    frames_of(app, 2);
    check(app.file_picker().is_open() && app.file_picker().purpose() == App::PICK_EPISODES &&
              app.file_picker().filter() == FileFilter::DIRECTORIES &&
              app.file_picker().directory() == parent_dir(root),
        "Episodes: the start page's action does not open the picker on directories beside the last one");
    press_key(app, ImGuiKey_Escape);
    frames_of(app, 2);
    EpisodeBrowserRequest rescan;
    rescan.kind = EpisodeBrowserRequest::Kind::RESCAN;
    app.run_episode_request(rescan);
    check(b.scanning(), "Episodes: Rescan does not start a scan");
    b.cancel();
    check(wait_until(frames, [&b] { return !b.scanning(); }, TIMEOUT_S), "Episodes: a cancelled scan does not end");
    frames_of(app, 2);
    check(b.index().cancelled ? b.rows().empty() : b.rows().size() == 3,
        "Episodes: a cancelled scan leaves rows of neither the old nor the new index");
    // A fresh App with the directory in its settings indexes it from File → Episodes.
    Settings kept = default_settings();
    kept.episodes_dir = root;
    App next(kept, paths, false);
    frames_of(next, 2);
    next.show_episodes();
    check(next.episode_browser().scanning() && next.episode_browser().directory() == root,
        "Episodes: File \xE2\x86\x92 Episodes does not index the settings' directory");
    check(wait_until([&next](int n) { frames_of(next, n); }, [&next] { return !next.episode_browser().scanning(); },
              TIMEOUT_S) &&
              next.episode_browser().index().matches.size() == 9,
        "Episodes: the settings' directory is not indexed");
}

void check_episode_index_data(const CheckFn &check, App &app, const std::function<void(int)> &frames,
    const EpisodeIndexTestEnv &env, const std::string &bo3_log) {
    make_dirs(env.tmp);
    const std::string set = make_data_set(check, env, bo3_log);
    if (set.empty()) return;
    const EpisodeIndex x = scan_episode_directory(set, env.workdir);
    check(x.matches.size() == 3 && x.problems.size() == 2, "Episode index data: " + std::to_string(x.matches.size()) +
                                                               " matches and " + std::to_string(x.problems.size()) +
                                                               " problems, not 3 and 2");
    check(has_problem(x, ".g9.rmtraj", "cut short") && has_problem(x, "notes.g1.rmtraj", "not an RMTB file"),
        "Episode index data: the truncated episode and the foreign file are not the problems");
    check(find_match(x, "run/rmlog/selfplay/a0-m1") && x.matches[0].name.rfind("beside/first/", 0) == 0 &&
              x.matches[1].name.rfind("out/eval/rmlog/", 0) == 0,
        "Episode index data: the three layouts are not the three matches");
    check_against_files(check, x);
    if (x.matches.size() != 3) return;
    check(x.matches[0].format == "bo3" && x.matches[0].agents[0] == "explore" && x.matches[0].agents[1] == "random" &&
              x.matches[0].decks[0] == "league/burn" && x.matches[0].decks[1] == "league/ur_tempo" &&
              x.matches[0].game_seed == 3 && x.matches[0].games.size() >= 2 && x.matches[0].winner >= 0,
        "Episode index data: the bo3 match's decks, agents, seed or games are not what the engine played");
    check(x.matches[1].format == "bo1" && x.matches[1].agents[0] == "explore" && x.matches[1].game_seed == 9 &&
              x.matches[1].games.size() == 1 && x.matches[1].versions[0].empty(),
        "Episode index data: the bo1 match's format, agents or seed are not what the engine played");
    check(x.matches[0].versions[1] == "0", "Episode index data: the random seat's policy version is not 0");
    // Through the window: every row opened in Replay is the match of its row.
    EpisodeBrowser &b = app.episode_browser();
    b.set_filter(IndexFilter());
    b.set_sort(IndexSort::NAME, false);
    app.open_episode_directory(set);
    check(wait_until(frames, [&b] { return !b.scanning(); }, TIMEOUT_S), "Episode index data: the scan does not end");
    frames(3);
    check(b.rows().size() == 3 && b.is_open(), "Episode index data: the window does not list the three matches");
    if (b.rows().size() != 3) return;
    IndexStats replayed;
    for (int r = 0; r < 3; ++r) {
        const IndexedMatch row = b.index().matches[b.rows()[static_cast<size_t>(r)]];
        if (r == 0) {
            app.run_episode_request(b.activate(r));
        } else {
            // The next match of the list, as the window's button asks for it.
            const std::string next = b.neighbour(app.replay().match()->log_path, 1);
            check(next == row.log, "Episode index data: the next match of the list is " + next);
            EpisodeBrowserRequest open;
            open.kind = EpisodeBrowserRequest::Kind::OPEN_MATCH;
            open.path = row.log;
            app.run_episode_request(open);
        }
        check(app.loading(), "Episode index data: " + row.name + ": the row does not start a load");
        check(wait_until(
                  frames, [&app] { return !app.loading(); }, TIMEOUT_S),
            "Episode index data: " + row.name + ": the load does not end");
        frames(3);
        check_opened_row(check, app, row);
        check(b.is_open(), "Episode index data: the window closes when a match opens");
        if (!app.replay().loaded()) return;
        const MatchResult &res = app.replay().match()->result;
        for (int w : res.game_winners)
            if (w >= 0) ++replayed.seat_wins[static_cast<size_t>(w)];
        replayed.games += res.game_winners.size();
        if (res.winner >= 0) ++replayed.match_wins[static_cast<size_t>(res.winner)];
    }
    const IndexStats &st = b.stats();
    check(st.matches == 3 && st.games == replayed.games && st.seat_wins == replayed.seat_wins &&
              st.match_wins == replayed.match_wins && st.episodes == x.episodes,
        "Episode index data: the statistics are not the replays' games and winners");
    size_t deck_games = 0;
    for (const DeckStats &d : st.decks) deck_games += static_cast<size_t>(d.games);
    check(deck_games == 2 * st.games && st.seat_wins[0] + st.seat_wins[1] + st.draws + st.capped == st.games,
        "Episode index data: the statistics do not add up");
    b.close();
    frames(2);
    std::printf("rmwork: Episodes: %zu matches, %zu episodes indexed in %.3f s (%llu bytes read)\n", x.matches.size(),
        x.episodes, x.seconds, static_cast<unsigned long long>(x.bytes_read));
}

}  // namespace rmwork
