#ifndef ROBOMAGE_CHECK_TRAJ_H
#define ROBOMAGE_CHECK_TRAJ_H

#include <cstdint>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "../../src/featurize/episode.h"
#include "gate.h"

// ── robomage_check: trajectory episodes (--trajectory-out, docs/trajectory_format.md) ─────────
//
// Shared by the traj tier (tier_traj.cpp) and the actor tier's nn: checks: the episodes of a
// directory read with the C++ reader (src/featurize/episode.h), and their comparisons.

namespace rmcheck {

struct EpisodeFile {
        std::string path, name;
        int game_number = 0;  // n of <stem>.g<n>.rmtraj
        featurize::Episode ep;
};

// The decision lines of a decision log (menu rows and concession sentinels), in order; its PLAN
// annotation lines left out.
std::vector<int64_t> logged_replies(const std::string &rmlog);
// Each GAME_RESULT line's game number and Player A's result (+1, -1, 0).
std::map<int, int> game_results(const std::string &out);

// The episodes of `dir` (*.rmtraj) in game order, read; false with `err` (a file that does not
// read, or a temporary file left behind).
bool read_episodes(const std::string &dir, std::vector<EpisodeFile> *out, std::string *err);

// "" when an episode's step tensors equal the featurizer's (`featurized`), its tok_num rounded to
// f16 as the episode stores it; else the first difference.
std::string compare_tensors(const featurize::Tensors &episode, const featurize::Tensors &featurized);

// Failures where the episodes of a --replay of the run's decision log differ from the live ones:
// the same files, every array byte for byte but the behaviour policy's (has_mu, mu, policy_version,
// eval_*) and the teacher labels, the same attrs but the agents', the game seed and the policy
// versions.
std::vector<std::string> compare_replayed(
    const std::vector<EpisodeFile> &live, const std::vector<EpisodeFile> &replayed);

// Failures where the recorded steps of `seat` (0 A, 1 B) in `eps` (its plan steps left out: an nn:
// agent writes none to evals= or dump=) differ from an nn: agent's
// evals= file: one step per evaluation in order, μ, the chosen row, the policy version and every
// policy's value and log π equal. `checked` gets the steps compared.
std::vector<std::string> check_against_evals(
    const std::vector<EpisodeFile> &eps, int seat, const std::string &evals, size_t *checked);

// Failures where the recorded steps of `seat` in `eps` (its plan steps left out) differ from an nn: agent's dump=
// tensors file (compare_tensors, step by step).
std::vector<std::string> check_against_dump(
    const std::vector<EpisodeFile> &eps, int seat, const std::string &dump, size_t *checked);

// python/pycheck.py --part traj reads the episodes `eps` (each a name and a file) with
// python/rmtraj.py: every step's scalars (plan_step and plan_card among them) and μ, and its
// tensors (and the omniscient tensors and targets) as tensors and targets files of `spec` the C++
// reader's view was written to under `dir`; failures under `tier`.
void traj_python_part(const Options &opt, Report &rep, const char *tier, const featurize::FeatureSpec &spec,
    const std::vector<std::pair<std::string, const EpisodeFile *>> &eps, const std::string &dir);

// The traj tier's plan input checks (traj_plan.cpp, --feature-plan): explore games under the option
// write version 4 episodes with no plan step, replayed identically and read by python/rmtraj.py; a
// decision log with a plan annotation added replays as before, but a --replay under --feature-plan
// refuses it (no plan point / another decision).
void traj_plan_part(const Options &opt, Report &rep);

// The traj tier's teacher channel checks (traj_teacher.cpp, --teacher-a/-b).
void traj_teacher_part(const Options &opt, Report &rep);

}  // namespace rmcheck

#endif /* ROBOMAGE_CHECK_TRAJ_H */
