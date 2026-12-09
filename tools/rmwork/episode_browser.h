#ifndef RMWORK_EPISODE_BROWSER_H
#define RMWORK_EPISODE_BROWSER_H

#include <string>
#include <vector>

#include "episode_index.h"

// ── The Episodes window: a directory of recorded matches (docs/workbench.md §5) ──────────────────
//
// A floating window (not a docked tool, like the Simulations window: it belongs to no mode's layout,
// and it stays over Replay while a match chosen from it is looked at, so the next one is a click
// away), opened by File → Open Episode Directory…, File → Episodes, the start page's action and
// --episodes DIR. The directory is indexed on the index's thread (episode_index.h), with the progress
// and a Cancel in the window.
//
// At the top the directory, Open Folder… (the file picker on directories), Rescan, the previous / next
// match buttons (the rows before and after the match open in Replay, in the list's order) and what the
// scan found (matches, episodes, the time, the files left out: a click shows them in the error
// dialog). Then the filter: words found in a match's name, decks, agents, result or format, and
// "Draws", "Capped" and "Plans" to keep the matches with a drawn game, a capped game, a plan step.
// On the left the matches, a row each with sortable columns (a click on a header; again for the other
// direction): the name, seat A's and seat B's deck (the winner's in the positive colour), the seats'
// agents, the result, the games (a letter per game: A, B, = a draw, c the cap, q a quit, - never
// started), the match's decisions, the seats' policy versions and the seed. A double click on a row,
// or Enter on the selected one (the up and down arrows move the selection), opens its decision log in
// Replay, where its episodes join it (episodes.h); a match with no decision log cannot be opened and
// says so. On the right the statistics of the rows shown: matches, games, episodes, decisions per
// game (mean, longest), capped and drawn games, games and matches won by seat, plan steps, and per
// deck the games played with it and the share won, overall and as seat A and seat B (a click on a deck
// filters by it).

namespace rmwork {

// What the window asks the App to do.
struct EpisodeBrowserRequest {
        enum class Kind {
            NONE,
            OPEN_MATCH,  // the decision log `path` in Replay
            NO_LOG,      // the match named `path` has no decision log
            PICK,        // the file picker on directories
            RESCAN,      // index the directory again
            PROBLEMS     // the files left out, in the error dialog
        };
        Kind kind = Kind::NONE;
        std::string path;
};

class EpisodeBrowser {
    public:
        // Starts indexing `dir` and opens the window (brought to the front).
        void open(const std::string &dir, const std::string &engine_workdir);
        // Shows the window with the index it has.
        void show();
        void close() { open_ = false; }
        bool is_open() const { return open_; }
        // A directory was given (indexed or being indexed).
        bool has_directory() const { return !dir_.empty(); }
        const std::string &directory() const { return dir_; }
        // The scan runs.
        bool scanning() const { return scan_.busy(); }
        void cancel() { scan_.cancel(); }
        // Takes a finished scan's index (once a frame); true when it took one.
        bool poll();
        // Draws the window while open; what was asked for this frame. `opened_log`: the decision log
        // open in Replay ("" none), whose row is marked.
        EpisodeBrowserRequest draw(const std::string &opened_log);

        const EpisodeIndex &index() const { return index_; }
        // The rows shown (indices into index().matches) and their statistics, as the filter and sort stand.
        const std::vector<size_t> &rows();
        const IndexStats &stats();
        void set_filter(const IndexFilter &f);
        const IndexFilter &filter() const { return filter_; }
        void set_sort(IndexSort sort, bool descending);
        IndexSort sort() const { return sort_; }
        bool descending() const { return descending_; }
        // Selects shown row `row` (-1 none).
        void select(int row) { selected_ = row; }
        int selected() const { return selected_; }
        // What a double click on shown row `row` asks for.
        EpisodeBrowserRequest activate(int row);
        // The decision log of the row `step` rows after the row of `log` among the shown rows that have
        // one (-1 the one before); "" at the list's end or when `log` is no shown row.
        std::string neighbour(const std::string &log, int step);
        // The statistics panel's lines above the per-deck table, as drawn.
        std::vector<std::string> summary_lines();
        // The problems as the error dialog lists them (a line per file, at most `max`).
        std::string problems_text(size_t max) const;

    private:
        void refresh();
        void draw_header(const std::string &opened_log, EpisodeBrowserRequest *req);
        void draw_filter();
        void draw_matches(const std::string &opened_log, EpisodeBrowserRequest *req);
        void draw_stats();
        void handle_keys(EpisodeBrowserRequest *req);
        bool open_ = false;
        bool appearing_ = false;
        std::string dir_;
        EpisodeScan scan_;
        EpisodeIndex index_;
        IndexFilter filter_;
        char filter_text_[160] = "";
        IndexSort sort_ = IndexSort::NAME;
        bool descending_ = false;
        bool push_sort_ = false;  // the table's header takes sort_ at its next draw
        bool stale_ = true;       // rows_ and stats_ are to be computed again
        bool scroll_to_selected_ = false;
        std::vector<size_t> rows_;
        IndexStats stats_;
        int selected_ = -1;
};

}  // namespace rmwork

#endif /* RMWORK_EPISODE_BROWSER_H */
