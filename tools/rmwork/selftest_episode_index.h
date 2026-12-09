#ifndef RMWORK_SELFTEST_EPISODE_INDEX_H
#define RMWORK_SELFTEST_EPISODE_INDEX_H

#include <functional>
#include <string>

#include "app.h"
#include "selftest_table.h"

// ── The Episode Browser's checks (episode_index.h, episode_browser.h; docs/workbench.md §5) ───────
//
// --selftest, without ImGui (check_episode_index_units), on a made-up set under `tmp` (RMTB files of
// kind `episode` holding the attributes and the per-step arrays the index reads, and RMLOG logs): a
// match in each layout (the log beside its episodes, a run's rmlog/ and episodes/, an actor's rmlog and
// traj, the `rmlog` attribute absolute and relative to the engine's working directory, no log at all)
// indexed with its decks, agents, versions, seeds, games, step and plan-step counts (a plan_step array
// past the bytes read first too) and result (a bo3 won 2-1, a capped bo1, a drawn game, a match
// conceded, a game never started); a log without episodes no match; a file that is no RMTB file, one
// cut short, one of another kind, an episode of another match, a second episode of a game, a name
// that is not `<stem>.g<n>.rmtraj` and a log that is no RMLOG each a problem, the other matches
// unaffected; the head reader against the whole-file decoder; the filter, every sort key in both
// directions, the statistics adding up, the neighbours of a row; a cancelled scan; EpisodeScan's
// thread handing over the same index; the settings' `episodes_dir` round trip. With ImGui
// (check_episode_index_app): the window from open_episode_directory, File → Episodes, the start
// page's action and the picker, the filter and sort set on it, the arrow keys and Enter, a row
// starting Replay's load, a row without a log refused, the files left out in the error dialog.
//
// --selftest-data (check_episode_index_data), with the engine: the bo3 match `bo3_log` (its episodes
// beside it) copied into the beside-the-log and run layouts and a bo1 match the engine plays into the
// actor's layout, with a truncated episode and a foreign file added: every indexed game against the
// episode read whole (featurize::read_episode: steps, plan steps, the attributes) and every match
// against its log; each row opened in Replay from the browser is the match of its row (the log, the
// decisions, the games' winners, the score and winner as the engine's replay reports them, every
// episode joined); the next match from the list; the statistics against the replays' results.

namespace rmwork {

struct EpisodeIndexTestEnv {
        std::string engine;   // the plain engine (robomage)
        std::string workdir;  // its working directory
        std::string tmp;      // a scratch directory
};

void check_episode_index_units(const CheckFn &check, const std::string &tmp);
void check_episode_index_app(const CheckFn &check, const ConfigPaths &paths, const std::string &tmp);
void check_episode_index_data(const CheckFn &check, App &app, const std::function<void(int)> &frames,
    const EpisodeIndexTestEnv &env, const std::string &bo3_log);

}  // namespace rmwork

#endif /* RMWORK_SELFTEST_EPISODE_INDEX_H */
