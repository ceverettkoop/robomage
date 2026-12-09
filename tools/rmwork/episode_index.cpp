#include "episode_index.h"

#include <dirent.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <map>
#include <set>

#include "../../src/featurize/rmtb.h"
#include "file_picker.h"
#include "files.h"
#include "rmlog.h"

namespace {

// The bytes of an episode read first: its meta (about 3 kB) and, for a short game, the per-step
// arrays before the tensors.
const size_t HEAD_BYTES = 8192;
// Directories deeper than this under the root are not entered (a symbolic link back up the tree).
const int MAX_DEPTH = 16;
const unsigned MAX_THREADS = 8;

// What one episode's attributes say.
struct EpisodeHead {
        rmwork::IndexedGame game;
        std::array<std::string, 2> decks, agents, versions;
        std::string format;
        uint64_t engine_seed = 0;
        int64_t game_seed = -1;
        std::array<int, 2> wins_before{{0, 0}};
        std::string rmlog;  // the `rmlog` attribute
};

// The episodes of one match: the files named `<stem>.g<n>.rmtraj` in one directory.
struct Group {
        std::string dir, stem;
        std::vector<std::string> files;
};

// What a group became.
struct GroupResult {
        bool has_match = false;
        rmwork::IndexedMatch match;
        std::vector<rmwork::IndexProblem> problems;
        size_t episodes = 0;
        uint64_t bytes = 0;
};

}  // namespace

static bool ends_with(const std::string &s, const std::string &suffix);
static std::string base_name(const std::string &path);
static std::string lower(const std::string &s);
static std::string relative_to(const std::string &path, const std::string &root);
static void list_tree(
    const std::string &root, rmwork::ScanProgress *progress, std::vector<std::string> *episodes, size_t *directories);
static bool episode_stem(const std::string &name, std::string *stem);
static bool pread_exact(int fd, uint64_t offset, size_t n, std::string *out);
static int64_t attr_int(const featurize::RmtbFile &f, const char *key, int64_t fallback);
static std::string attr_str(const featurize::RmtbFile &f, const char *key);
static bool read_episode_head(const std::string &path, EpisodeHead *out, uint64_t *bytes, std::string *err);
static std::string find_log(const Group &g, const std::string &attr, const std::string &engine_workdir);
static std::string merge_versions(const std::string &a, const std::string &b);
static void set_result(rmwork::IndexedMatch *m, const EpisodeHead &last, bool match_conceded);
static GroupResult index_group(
    const Group &g, const std::string &root, const std::string &engine_workdir, rmwork::ScanProgress *progress);
static std::string sort_text(const rmwork::IndexedMatch &m, rmwork::IndexSort s);
static int64_t sort_number(const rmwork::IndexedMatch &m, rmwork::IndexSort s);
static bool sort_is_number(rmwork::IndexSort s);

static bool ends_with(const std::string &s, const std::string &suffix) {
    return s.size() >= suffix.size() && s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

static std::string base_name(const std::string &path) {
    const size_t slash = path.rfind('/');
    return slash == std::string::npos ? path : path.substr(slash + 1);
}

static std::string lower(const std::string &s) {
    std::string out = s;
    for (char &c : out)
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    return out;
}

// `path` without `root`'s prefix when it lies under it.
static std::string relative_to(const std::string &path, const std::string &root) {
    if (path.size() > root.size() + 1 && path.compare(0, root.size(), root) == 0 && path[root.size()] == '/')
        return path.substr(root.size() + 1);
    return path;
}

// Every *.rmtraj under `root`, each directory's in name order; stops once `progress` is cancelled.
static void list_tree(
    const std::string &root, rmwork::ScanProgress *progress, std::vector<std::string> *episodes, size_t *directories) {
    std::vector<std::pair<std::string, int>> stack = {{root, 0}};
    while (!stack.empty()) {
        if (progress && progress->cancel.load()) return;
        const std::string dir = stack.back().first;
        const int depth = stack.back().second;
        stack.pop_back();
        DIR *h = opendir(dir.c_str());
        if (!h) continue;
        ++*directories;
        std::vector<std::string> files, subs;
        while (const dirent *e = readdir(h)) {
            const std::string name = e->d_name;
            if (name.empty() || name[0] == '.') continue;
            if (e->d_type == DT_DIR) {
                subs.push_back(name);
            } else if (ends_with(name, ".rmtraj")) {
                files.push_back(name);
            } else if ((e->d_type == DT_LNK || e->d_type == DT_UNKNOWN) && !ends_with(name, ".rmlog") &&
                       rmwork::path_kind(dir + "/" + name) == rmwork::PathKind::DIRECTORY) {
                subs.push_back(name);
            }
        }
        closedir(h);
        std::sort(files.begin(), files.end());
        for (const std::string &f : files) episodes->push_back(dir + "/" + f);
        if (depth < MAX_DEPTH)
            for (const std::string &s : subs) stack.emplace_back(dir + "/" + s, depth + 1);
        if (progress) {
            progress->directories.store(*directories);
            progress->found.store(episodes->size());
        }
    }
}

// "<stem>.g<n>.rmtraj" -> stem.
static bool episode_stem(const std::string &name, std::string *stem) {
    if (!ends_with(name, ".rmtraj")) return false;
    const std::string body = name.substr(0, name.size() - 7);
    const size_t g = body.rfind(".g");
    if (g == std::string::npos || g == 0 || g + 2 >= body.size()) return false;
    if (body.find_first_not_of("0123456789", g + 2) != std::string::npos) return false;
    *stem = body.substr(0, g);
    return true;
}

static bool pread_exact(int fd, uint64_t offset, size_t n, std::string *out) {
    out->resize(n);
    size_t got = 0;
    while (got < n) {
        const ssize_t r = pread(fd, &(*out)[got], n - got, static_cast<off_t>(offset + got));
        if (r <= 0) break;
        got += static_cast<size_t>(r);
    }
    out->resize(got);
    return got == n;
}

static int64_t attr_int(const featurize::RmtbFile &f, const char *key, int64_t fallback) {
    const featurize::RmtbAttr *a = f.attr(key);
    return a && a->is_int ? a->i : fallback;
}

static std::string attr_str(const featurize::RmtbFile &f, const char *key) {
    const featurize::RmtbAttr *a = f.attr(key);
    return a && !a->is_int ? a->s : std::string();
}

// The attributes of the episode at `path` and its plan steps, from the start of the file and the
// plan_step array alone; `bytes` counts what was read.
static bool read_episode_head(const std::string &path, EpisodeHead *out, uint64_t *bytes, std::string *err) {
    const int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        *err = "cannot be opened";
        return false;
    }
    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
        close(fd);
        *err = "is not a file";
        return false;
    }
    const uint64_t size = static_cast<uint64_t>(st.st_size);
    posix_fadvise(fd, 0, 0, POSIX_FADV_RANDOM);
    std::string head;
    pread_exact(fd, 0, static_cast<size_t>(std::min<uint64_t>(HEAD_BYTES, size)), &head);
    *bytes += head.size();
    const uint64_t need = featurize::rmtb_head_size(head, err);
    bool ok = need != 0;
    if (ok && need > size) {
        *err = "is cut short: its meta ends at byte " + std::to_string(need) + " of " + std::to_string(size);
        ok = false;
    }
    if (ok && need > head.size()) {
        std::string rest;
        ok = pread_exact(fd, head.size(), static_cast<size_t>(need - head.size()), &rest);
        *bytes += rest.size();
        head += rest;
        if (!ok) *err = "cannot be read";
    }
    featurize::RmtbFile file;
    std::vector<uint64_t> offsets;
    ok = ok && featurize::rmtb_decode_head(head, &file, &offsets, err);
    if (ok && file.kind != "episode") {
        *err = "is an RMTB file of kind " + file.kind + ", not an episode";
        ok = false;
    }
    const int64_t version = ok ? attr_int(file, "episode_version", 0) : 0;
    if (ok && version != 3 && version != 4) {
        *err = "is an episode of version " + std::to_string(version) + " (3 and 4 are read)";
        ok = false;
    }
    if (ok) {
        uint64_t end = need;
        if (!file.arrays.empty())
            end = offsets.back() + file.arrays.back().count() * featurize::dtype_width(file.arrays.back().dtype);
        if (end != size) {
            *err = (size < end ? "is cut short: " : "does not end with its arrays: ") + std::to_string(size) +
                   " bytes, its arrays end at " + std::to_string(end);
            ok = false;
        }
    }
    if (!ok) {
        close(fd);
        return false;
    }
    *out = EpisodeHead();
    rmwork::IndexedGame &g = out->game;
    g.path = path;
    g.version = static_cast<int>(version);
    g.game = static_cast<int>(attr_int(file, "game", 0)) + 1;
    const int64_t result_a = attr_int(file, "result_a", 0), result_b = attr_int(file, "result_b", 0);
    g.winner = result_a > 0 ? 0 : result_b > 0 ? 1 : -1;
    g.end_reason = attr_str(file, "end_reason");
    g.first = attr_str(file, "first");
    g.played = !g.first.empty();
    g.steps = attr_int(file, "decisions", 0);
    g.game_decisions = attr_int(file, "game_decisions", 0);
    out->decks = {{attr_str(file, "deck_a"), attr_str(file, "deck_b")}};
    out->agents = {{attr_str(file, "agent_a"), attr_str(file, "agent_b")}};
    out->versions = {{attr_str(file, "policy_versions_a"), attr_str(file, "policy_versions_b")}};
    out->format = attr_str(file, "format");
    out->engine_seed = static_cast<uint64_t>(attr_int(file, "engine_seed", 0));
    out->game_seed = attr_int(file, "game_seed", -1);
    out->wins_before = {{static_cast<int>(attr_int(file, "wins_a", 0)), static_cast<int>(attr_int(file, "wins_b", 0))}};
    out->rmlog = attr_str(file, "rmlog");
    for (size_t i = 0; i < file.arrays.size(); ++i) {
        const featurize::RmtbArray &a = file.arrays[i];
        if (a.name != "plan_step" || a.dtype != featurize::Dtype::U8) continue;
        const uint64_t n = a.count();
        std::string flags;
        if (offsets[i] + n <= head.size()) {
            flags = head.substr(static_cast<size_t>(offsets[i]), static_cast<size_t>(n));
        } else {
            pread_exact(fd, offsets[i], static_cast<size_t>(n), &flags);
            *bytes += flags.size();
        }
        for (char c : flags) g.plan_steps += c != 0;
    }
    close(fd);
    return true;
}

// The decision log of a group's episodes: by the layouts of episodes.h, then the episodes' `rmlog`
// attribute; "" when neither names a file.
static std::string find_log(const Group &g, const std::string &attr, const std::string &engine_workdir) {
    std::vector<std::string> candidates = {g.dir + "/" + g.stem + ".rmlog"};
    const std::string up = rmwork::parent_dir(g.dir);
    if (base_name(up) == "episodes")
        candidates.push_back(rmwork::parent_dir(up) + "/rmlog/" + base_name(g.dir) + "/" + g.stem + ".rmlog");
    if (base_name(g.dir) == "traj") candidates.push_back(up + "/rmlog/" + g.stem + ".rmlog");
    if (!attr.empty()) candidates.push_back(attr[0] == '/' ? attr : engine_workdir + "/" + attr);
    for (const std::string &c : candidates)
        if (rmwork::path_kind(c) == rmwork::PathKind::FILE) return c;
    return "";
}

// Two comma-separated lists of versions as one, ascending, each once.
static std::string merge_versions(const std::string &a, const std::string &b) {
    std::set<long long> all;
    for (const std::string *list : {&a, &b}) {
        size_t start = 0;
        while (start < list->size()) {
            size_t comma = list->find(',', start);
            if (comma == std::string::npos) comma = list->size();
            const std::string item = list->substr(start, comma - start);
            if (!item.empty()) all.insert(std::atoll(item.c_str()));
            start = comma + 1;
        }
    }
    std::string out;
    for (long long v : all) out += (out.empty() ? "" : ",") + std::to_string(v);
    return out;
}

// The match's score, winner and result text from its last episode (the score at its start and its
// own result). `match_conceded`: the log holds a match concession, so the last game's winner won
// the match whatever the score.
static void set_result(rmwork::IndexedMatch *m, const EpisodeHead &last, bool match_conceded) {
    m->wins = last.wins_before;
    if (last.game.winner >= 0) ++m->wins[static_cast<size_t>(last.game.winner)];
    const int need = m->format == "bo3" ? 2 : 1;
    const std::string score = std::to_string(m->wins[0]) + "-" + std::to_string(m->wins[1]);
    for (int s = 0; s < 2; ++s)
        if (m->wins[static_cast<size_t>(s)] >= need) m->winner = s;
    if (m->winner < 0 && match_conceded && last.game.end_reason == "concession") m->winner = last.game.winner;
    if (m->winner >= 0) {
        m->result = std::string(m->winner == 0 ? "A " : "B ") + score;
    } else if (last.game.end_reason == "cap" || last.game.end_reason == "quit" || last.game.end_reason == "draw") {
        m->result = last.game.end_reason + " " + score;
    } else {
        m->result = "unfinished " + score;
    }
}

static GroupResult index_group(
    const Group &g, const std::string &root, const std::string &engine_workdir, rmwork::ScanProgress *progress) {
    GroupResult out;
    std::vector<EpisodeHead> heads;
    for (const std::string &path : g.files) {
        EpisodeHead h;
        std::string err;
        if (read_episode_head(path, &h, &out.bytes, &err)) {
            heads.push_back(std::move(h));
        } else {
            out.problems.push_back({path, err});
        }
        if (progress) progress->read.fetch_add(1);
    }
    if (heads.empty()) return out;
    rmwork::IndexedMatch &m = out.match;
    m.log = find_log(g, heads[0].rmlog, engine_workdir);
    rmwork::RmlogInfo log;
    bool has_log = !m.log.empty();
    if (has_log) {
        std::string text, err;
        if (!rmwork::read_file(m.log, &text)) err = "cannot be read";
        if (!err.empty() || !rmwork::parse_rmlog(text, &log, &err)) {
            out.problems.push_back({m.log, err});
            m.log.clear();
            has_log = false;
        }
        out.bytes += text.size();
    }
    // The episodes of the log's match (without a log: of the first episode's), one per game.
    const uint64_t seed = has_log ? log.seed : heads[0].engine_seed;
    std::vector<EpisodeHead> kept;
    for (EpisodeHead &h : heads) {
        const std::string &path = h.game.path;
        if (h.engine_seed != seed) {
            out.problems.push_back(
                {path, "is of another match: its engine seed " + std::to_string(h.engine_seed) + ", " +
                           (has_log ? "the log's " : "the first episode's ") + std::to_string(seed)});
            continue;
        }
        const bool twice =
            std::any_of(kept.begin(), kept.end(), [&h](const EpisodeHead &k) { return k.game.game == h.game.game; });
        if (twice) {
            out.problems.push_back({path, "is a second episode of game " + std::to_string(h.game.game)});
            continue;
        }
        kept.push_back(std::move(h));
    }
    if (kept.empty()) return out;
    std::sort(
        kept.begin(), kept.end(), [](const EpisodeHead &a, const EpisodeHead &b) { return a.game.game < b.game.game; });
    const std::string named = has_log ? m.log.substr(0, m.log.size() - 6) : g.dir + "/" + g.stem;
    m.name = relative_to(named, root);
    m.decks = kept[0].decks;
    m.agents = kept[0].agents;
    m.format = kept[0].format;
    m.engine_seed = seed;
    m.game_seed = kept[0].game_seed;
    int64_t game_decisions = 0;
    for (const EpisodeHead &h : kept) {
        for (size_t s = 0; s < 2; ++s) m.versions[s] = merge_versions(m.versions[s], h.versions[s]);
        m.steps += h.game.steps;
        m.plan_steps += h.game.plan_steps;
        game_decisions += h.game.game_decisions;
        m.capped += h.game.end_reason == "cap";
        m.draws += h.game.end_reason == "draw";
        m.games.push_back(h.game);
    }
    m.decisions = has_log ? static_cast<int64_t>(log.replies.size()) : game_decisions;
    const bool match_conceded = has_log && std::find(log.replies.begin(), log.replies.end(), -3) != log.replies.end();
    set_result(&m, kept.back(), match_conceded);
    out.episodes = kept.size();
    out.has_match = true;
    return out;
}

static bool sort_is_number(rmwork::IndexSort s) {
    return s == rmwork::IndexSort::GAMES || s == rmwork::IndexSort::DECISIONS || s == rmwork::IndexSort::SEED;
}

static int64_t sort_number(const rmwork::IndexedMatch &m, rmwork::IndexSort s) {
    switch (s) {
        case rmwork::IndexSort::GAMES:
            return static_cast<int64_t>(m.games.size());
        case rmwork::IndexSort::DECISIONS:
            return m.decisions;
        case rmwork::IndexSort::SEED:
            return static_cast<int64_t>(m.seed());
        default:
            return 0;
    }
}

static std::string sort_text(const rmwork::IndexedMatch &m, rmwork::IndexSort s) {
    switch (s) {
        case rmwork::IndexSort::NAME:
            return m.name;
        case rmwork::IndexSort::DECK_A:
            return m.decks[0];
        case rmwork::IndexSort::DECK_B:
            return m.decks[1];
        case rmwork::IndexSort::AGENTS:
            return rmwork::agent_short(m.agents[0]) + "\n" + rmwork::agent_short(m.agents[1]);
        case rmwork::IndexSort::RESULT:
            // Seat A's wins first, then seat B's, then the matches nobody won.
            return std::string(m.winner == 0 ? "0" : m.winner == 1 ? "1" : "2") + m.result;
        case rmwork::IndexSort::VERSIONS:
            return m.versions[0] + "\n" + m.versions[1];
        default:
            return "";
    }
}

namespace rmwork {

EpisodeIndex scan_episode_directory(const std::string &dir, const std::string &engine_workdir, ScanProgress *progress) {
    const auto started = std::chrono::steady_clock::now();
    EpisodeIndex index;
    index.root = absolute_path(dir);
    while (index.root.size() > 1 && index.root.back() == '/') index.root.pop_back();
    std::vector<std::string> files;
    list_tree(index.root, progress, &files, &index.directories);
    index.files_seen = files.size();
    if (progress) {
        progress->found.store(files.size());
        progress->reading.store(true);
    }
    // Files are listed a directory at a time in name order, so a match's episodes are adjacent.
    std::vector<Group> groups;
    std::map<std::string, size_t> group_of;
    for (const std::string &path : files) {
        std::string stem;
        if (!episode_stem(base_name(path), &stem)) {
            index.problems.push_back({path, "is not named <log stem>.g<n>.rmtraj"});
            if (progress) progress->read.fetch_add(1);
            continue;
        }
        const std::string dir_of = parent_dir(path);
        const auto at = group_of.emplace(dir_of + "/" + stem, groups.size());
        if (at.second) groups.push_back({dir_of, stem, {}});
        groups[at.first->second].files.push_back(path);
    }
    std::vector<GroupResult> results(groups.size());
    std::atomic<size_t> next{0};
    const auto work = [&] {
        while (!(progress && progress->cancel.load())) {
            const size_t i = next.fetch_add(1);
            if (i >= groups.size()) return;
            results[i] = index_group(groups[i], index.root, engine_workdir, progress);
        }
    };
    const unsigned threads = std::max(
        1u, std::min({MAX_THREADS, std::thread::hardware_concurrency(), static_cast<unsigned>(groups.size())}));
    std::vector<std::thread> pool;
    for (unsigned t = 1; t < threads; ++t) pool.emplace_back(work);
    work();
    for (std::thread &t : pool) t.join();
    if (progress && progress->cancel.load()) {
        index.cancelled = true;
        index.problems.clear();
    } else {
        for (GroupResult &r : results) {
            index.bytes_read += r.bytes;
            index.episodes += r.episodes;
            for (IndexProblem &p : r.problems) index.problems.push_back(std::move(p));
            if (r.has_match) index.matches.push_back(std::move(r.match));
        }
        std::sort(index.matches.begin(), index.matches.end(),
            [](const IndexedMatch &a, const IndexedMatch &b) { return natural_less(a.name, b.name); });
        std::sort(index.problems.begin(), index.problems.end(),
            [](const IndexProblem &a, const IndexProblem &b) { return a.path < b.path; });
    }
    index.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    return index;
}

std::string agent_short(const std::string &spec) {
    std::string out;
    size_t start = 0;
    while (start <= spec.size()) {
        size_t colon = spec.find(':', start);
        if (colon == std::string::npos) colon = spec.size();
        const std::string part = spec.substr(start, colon - start);
        out += (start ? ":" : "") + (part.find('/') == std::string::npos ? part : base_name(part));
        start = colon + 1;
    }
    return out;
}

const char *index_sort_key(IndexSort s) {
    static const char *const KEYS[INDEX_SORT_COUNT] = {
        "name", "deck_a", "deck_b", "agents", "result", "games", "decisions", "versions", "seed"};
    return KEYS[static_cast<int>(s)];
}

bool parse_index_sort(const std::string &key, IndexSort *out) {
    for (int i = 0; i < INDEX_SORT_COUNT; ++i) {
        if (key != index_sort_key(static_cast<IndexSort>(i))) continue;
        *out = static_cast<IndexSort>(i);
        return true;
    }
    return false;
}

bool index_filter_admits(const IndexFilter &f, const IndexedMatch &m) {
    if (f.draws_only && m.draws == 0) return false;
    if (f.capped_only && m.capped == 0) return false;
    if (f.plans_only && m.plan_steps == 0) return false;
    if (f.text.empty()) return true;
    const std::string hay = lower(m.name + "\n" + m.decks[0] + "\n" + m.decks[1] + "\n" + m.agents[0] + "\n" +
                                  m.agents[1] + "\n" + m.result + "\n" + m.format);
    const std::string text = lower(f.text);
    size_t start = 0;
    while (start < text.size()) {
        size_t sp = text.find(' ', start);
        if (sp == std::string::npos) sp = text.size();
        if (sp > start && hay.find(text.substr(start, sp - start)) == std::string::npos) return false;
        start = sp + 1;
    }
    return true;
}

std::vector<size_t> index_rows(const EpisodeIndex &index, const IndexFilter &f, IndexSort sort, bool descending) {
    std::vector<size_t> rows;
    for (size_t i = 0; i < index.matches.size(); ++i)
        if (index_filter_admits(f, index.matches[i])) rows.push_back(i);
    if (sort == IndexSort::NAME) {
        if (descending) std::reverse(rows.begin(), rows.end());
        return rows;
    }
    // The matches are in name order, which a stable sort keeps among equals.
    if (sort_is_number(sort)) {
        std::vector<int64_t> key(index.matches.size());
        for (size_t i : rows) key[i] = sort_number(index.matches[i], sort);
        std::stable_sort(rows.begin(), rows.end(),
            [&](size_t a, size_t b) { return descending ? key[a] > key[b] : key[a] < key[b]; });
    } else {
        std::vector<std::string> key(index.matches.size());
        for (size_t i : rows) key[i] = sort_text(index.matches[i], sort);
        std::stable_sort(rows.begin(), rows.end(), [&](size_t a, size_t b) {
            return descending ? natural_less(key[b], key[a]) : natural_less(key[a], key[b]);
        });
    }
    return rows;
}

IndexStats index_stats(const EpisodeIndex &index, const std::vector<size_t> &rows) {
    IndexStats st;
    std::map<std::string, DeckStats> decks;
    for (size_t r : rows) {
        const IndexedMatch &m = index.matches[r];
        ++st.matches;
        if (m.winner >= 0) ++st.match_wins[static_cast<size_t>(m.winner)];
        st.plan_steps += m.plan_steps;
        for (const IndexedGame &g : m.games) {
            ++st.episodes;
            if (!g.played) continue;
            ++st.games;
            st.decisions += g.game_decisions;
            st.max_decisions = std::max(st.max_decisions, g.game_decisions);
            st.capped += g.end_reason == "cap";
            st.draws += g.end_reason == "draw";
            if (g.winner >= 0) ++st.seat_wins[static_cast<size_t>(g.winner)];
            for (size_t s = 0; s < 2; ++s) {
                DeckStats &d = decks[m.decks[s]];
                d.deck = m.decks[s];
                ++d.games;
                ++d.seat_games[s];
                if (g.winner == static_cast<int>(s)) {
                    ++d.wins;
                    ++d.seat_wins[s];
                }
            }
        }
    }
    for (auto &d : decks) st.decks.push_back(std::move(d.second));
    return st;
}

EpisodeScan::~EpisodeScan() {
    cancel();
    join();
}

void EpisodeScan::join() {
    if (thread_.joinable()) thread_.join();
}

void EpisodeScan::start(const std::string &dir, const std::string &engine_workdir) {
    cancel();
    join();
    dir_ = dir;
    progress_.cancel.store(false);
    progress_.directories.store(0);
    progress_.found.store(0);
    progress_.read.store(0);
    progress_.reading.store(false);
    done_.store(false);
    busy_ = true;
    thread_ = std::thread([this, engine_workdir] {
        result_ = scan_episode_directory(dir_, engine_workdir, &progress_);
        done_.store(true);
    });
}

void EpisodeScan::progress(std::string *phase, double *fraction) const {
    *fraction = -1;
    phase->clear();
    if (!busy_) return;
    const size_t found = progress_.found.load(), read = progress_.read.load();
    if (!progress_.reading.load()) {
        *phase = "Listing \xE2\x80\xA6 " + std::to_string(progress_.directories.load()) + " directories, " +
                 std::to_string(found) + " episodes";
        return;
    }
    *phase = "Reading episodes " + std::to_string(read) + " / " + std::to_string(found);
    *fraction = found ? static_cast<double>(read) / static_cast<double>(found) : 1.0;
}

bool EpisodeScan::take(EpisodeIndex *out) {
    if (!busy_ || !done_.load()) return false;
    join();
    *out = std::move(result_);
    result_ = EpisodeIndex();
    busy_ = false;
    return true;
}

}  // namespace rmwork
