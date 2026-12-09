#ifndef RMWORK_EPISODE_INDEX_H
#define RMWORK_EPISODE_INDEX_H

#include <array>
#include <atomic>
#include <cstdint>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

// ── The index of a directory of recorded matches (the Episode Browser's data; no ImGui) ──────────
//
// Every trajectory episode under a directory, at any depth, grouped into matches with their decision
// logs (the three layouts of episodes.h: the log beside its episodes, a run's `rmlog/<purpose>/` with
// `episodes/<purpose>/`, an actor's `<purpose>/rmlog` with `traj`; then the episode's own `rmlog`
// attribute). A decision log with no episode is no match of the index. What a match says comes from
// its files alone: the episodes' attributes (decks, agents, format, seeds, policy versions, results,
// end reasons, step counts; docs/trajectory_format.md §3.1) and the log's header and replies (the
// engine seed, the match's decisions, a match concession), never from a file's or a directory's name.
//
// Reading is cheap: an episode's attributes are in the RMTB meta at the start of the file
// (featurize::rmtb_decode_head), so the index reads the first kilobytes of each episode and, for a
// version 4 episode, its `plan_step` array (a byte per step) where it lies; the tensors are never
// read. A directory of 29 000 episodes holding 17 GB is indexed from 265 MB of reads in a second or
// two, on a few threads, so nothing is cached between sessions. A file that is not an episode (or not an RMLOG
// log), is cut short, or is of another match than its log is a problem of the index and is left out.
//
// EpisodeScan runs scan_episode_directory on a thread of its own with progress and cancel, as the
// loader does for a replay.

namespace rmwork {

// One game of a match: its episode.
struct IndexedGame {
        int game = 0;                // 1-based (the `game` attribute + 1)
        std::string path;            // the episode file
        int version = 0;             // episode_version
        int winner = -1;             // 0 A, 1 B, -1 none (a draw, the cap, a quit)
        std::string end_reason;      // win, concession, draw, cap, quit
        std::string first;           // "A" / "B"; "" when the game never started
        bool played = false;         // the game started (not a match conceded while sideboarding before it)
        int64_t steps = 0;           // the steps in the file (`decisions`)
        int64_t plan_steps = 0;      // of them plan steps
        int64_t game_decisions = 0;  // every decision read in the episode, both seats
};

struct IndexedMatch {
        std::string name;  // the log (else the episodes' stem) relative to the index's root, without ".rmlog"
        std::string log;   // the decision log; "" when none was found
        std::array<std::string, 2> decks;     // seat A's, seat B's
        std::array<std::string, 2> agents;    // each seat's decider, as the episodes name it
        std::array<std::string, 2> versions;  // each seat's policy versions over the games, ascending, comma-separated
        std::string format;                   // "bo1" / "bo3"
        uint64_t engine_seed = 0;
        int64_t game_seed = -1;           // --game-seed, -1 when the run was given none
        std::vector<IndexedGame> games;   // ascending by game
        std::array<int, 2> wins{{0, 0}};  // games won, from the last episode's score and result
        int winner = -1;                  // the match's: 0 A, 1 B, -1 none
        std::string result;               // "A 2-1", "B 1-0", "draw 0-0", "cap 1-0", "quit 0-1", "unfinished 1-0"
        int64_t decisions = 0;            // the log's replies; without a log the episodes' game_decisions
        int64_t steps = 0;                // the episodes' steps
        int64_t plan_steps = 0;           // of them plan steps
        int capped = 0;                   // games ended by the cap
        int draws = 0;                    // drawn games
        // The seed a person names the match by: the game seed, else the engine seed.
        uint64_t seed() const { return game_seed >= 0 ? static_cast<uint64_t>(game_seed) : engine_seed; }
};

struct IndexProblem {
        std::string path;
        std::string what;
};

struct EpisodeIndex {
        std::string root;
        std::vector<IndexedMatch> matches;   // natural order of their names
        std::vector<IndexProblem> problems;  // files left out, by path
        size_t episodes = 0;                 // episode files indexed
        size_t files_seen = 0;               // *.rmtraj found
        size_t directories = 0;              // directories listed
        uint64_t bytes_read = 0;
        double seconds = 0;  // what the scan took
        bool cancelled = false;
};

// A scan's progress and its cancel flag, shared with the thread that asked for it.
struct ScanProgress {
        std::atomic<bool> cancel{false};
        std::atomic<size_t> directories{0};  // listed so far
        std::atomic<size_t> found{0};        // episodes found so far
        std::atomic<size_t> read{0};         // episodes read so far
        std::atomic<bool> reading{false};    // the listing is done: `found` is final
};

// Indexes `dir`. `engine_workdir`: what an episode's relative `rmlog` attribute is relative to.
// `progress` (optional) is updated as it goes; once its cancel flag is set the scan returns an index
// with `cancelled` and no match.
EpisodeIndex scan_episode_directory(
    const std::string &dir, const std::string &engine_workdir, ScanProgress *progress = nullptr);

// An agent spec as a table shows it: every path in it reduced to its file name
// ("nn:/runs/x/exports/final.ts.pt:argmax" -> "nn:final.ts.pt:argmax").
std::string agent_short(const std::string &spec);

// ── Rows: a filter and an order over the matches ──

struct IndexFilter {
        std::string text;  // every space-separated word in the name, a deck, an agent or the result, case ignored
        bool draws_only = false;   // matches with a drawn game
        bool capped_only = false;  // matches with a capped game
        bool plans_only = false;   // matches with a plan step
};

enum class IndexSort {
    NAME,
    DECK_A,
    DECK_B,
    AGENTS,
    RESULT,
    GAMES,
    DECISIONS,
    VERSIONS,
    SEED
};
inline constexpr int INDEX_SORT_COUNT = 9;
// "name", "deck_a", "deck_b", "agents", "result", "games", "decisions", "versions", "seed".
const char *index_sort_key(IndexSort s);
// The sort of that key; false for an unknown one.
bool parse_index_sort(const std::string &key, IndexSort *out);

bool index_filter_admits(const IndexFilter &f, const IndexedMatch &m);
// The matches the filter admits, ordered by `sort` (ties by name), as indices into index.matches.
std::vector<size_t> index_rows(const EpisodeIndex &index, const IndexFilter &f, IndexSort sort, bool descending);

// ── Statistics over a set of rows ──

struct DeckStats {
        std::string deck;
        int games = 0;  // games played with it (a mirror game counts twice)
        int wins = 0;
        std::array<int, 2> seat_games{{0, 0}};  // of them as seat A, as seat B
        std::array<int, 2> seat_wins{{0, 0}};
        double win_rate() const { return games ? static_cast<double>(wins) / games : 0.0; }
};

struct IndexStats {
        size_t matches = 0;
        size_t episodes = 0;
        size_t games = 0;                          // episodes whose game started
        size_t capped = 0;                         // games ended by the cap
        size_t draws = 0;                          // drawn games
        std::array<size_t, 2> seat_wins{{0, 0}};   // games won by seat A, by seat B
        std::array<size_t, 2> match_wins{{0, 0}};  // matches won by seat A, by seat B
        int64_t decisions = 0;                     // the games' game_decisions
        int64_t max_decisions = 0;                 // the longest game's
        int64_t plan_steps = 0;
        std::vector<DeckStats> decks;  // by name
        double mean_decisions() const {
            return games ? static_cast<double>(decisions) / static_cast<double>(games) : 0.0;
        }
};

IndexStats index_stats(const EpisodeIndex &index, const std::vector<size_t> &rows);

// ── The scan on its own thread ──

class EpisodeScan {
    public:
        EpisodeScan() = default;
        EpisodeScan(const EpisodeScan &) = delete;
        EpisodeScan &operator=(const EpisodeScan &) = delete;
        ~EpisodeScan();
        // Starts indexing `dir` (a running scan is cancelled and waited for first).
        void start(const std::string &dir, const std::string &engine_workdir);
        // A scan was started and its index not taken yet.
        bool busy() const { return busy_; }
        bool finished() const { return done_.load(); }
        void cancel() { progress_.cancel.store(true); }
        // The phase ("Listing … 12 directories, 340 episodes", "Reading episodes 120 / 340") and the
        // fraction read (-1 while listing).
        void progress(std::string *phase, double *fraction) const;
        // Hands the finished scan's index over; false while it runs or when none was started.
        bool take(EpisodeIndex *out);
        const std::string &directory() const { return dir_; }

    private:
        void join();
        std::string dir_;
        std::thread thread_;
        std::atomic<bool> done_{false};
        bool busy_ = false;
        ScanProgress progress_;
        EpisodeIndex result_;
};

}  // namespace rmwork

#endif /* RMWORK_EPISODE_INDEX_H */
