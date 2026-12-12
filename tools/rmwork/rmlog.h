#ifndef RMWORK_RMLOG_H
#define RMWORK_RMLOG_H

#include <cstdint>
#include <string>
#include <vector>

// ── A decision log's header and replies (RMLOG v3, src/input_logger.cpp) ────────────────────────
//
// "RMLOG v3", SEED, FLAGS, the two embedded decklists (DECK_A / DECK_B … END_DECK), DECISIONS, then
// one reply per line: a menu row, -1, or a concession sentinel (-2 / -3); a QUIT line ends a run a
// human seat quit. A "PLAN <A|B> <game> <sideboarding 0|1> <decision> <row> <card>" line (an agent's
// plan step before the next reply, docs/game_running.md) is no reply: it is kept as a plan annotation.
// The workbench reads the log to check a file before replaying it, to count the decisions the replay
// must produce, to name each decision's reply and to know the plans made (plans.h).

namespace rmwork {

// One PLAN line: seat `seat`'s plan step at the decision of key (game, sideboarding, decision), its
// row (0 no plan, k the k-th candidate) and the reserved card's vocab id (-1 for row 0).
struct RmlogPlan {
        int seat = 0;  // 0 A, 1 B
        int game = 0;
        bool sideboarding = false;
        int64_t decision = 0;
        int64_t row = 0;
        int64_t card = -1;
};

struct RmlogInfo {
        uint64_t seed = 0;
        std::string flags;  // the FLAGS tokens as written ("bo3 machine")
        std::string deck_a, deck_b;
        std::vector<int> replies;  // one per decision, in order
        bool quit = false;         // the log ends with QUIT
        std::vector<RmlogPlan> plans;  // the PLAN lines, in order
        std::string random_script;     // the RANDOM_SCRIPT block's lines ("" when the log has none)
        // FLAGS names `token` ("bo3", "no-auto-mana").
        bool has_flag(const std::string &token) const;
        // The value of FLAGS' `key=value` token ("A" for "imported=A"); "" when FLAGS has none.
        std::string flag_value(const std::string &key) const;
};

// False with `err` when `text` is not an RMLOG v3 log: another first line, a missing header field,
// a decklist without END_DECK, a RANDOM_SCRIPT block without END_RANDOM_SCRIPT, a reply that is
// not an integer, a PLAN line that is not one.
bool parse_rmlog(const std::string &text, RmlogInfo *out, std::string *err);

}  // namespace rmwork

#endif /* RMWORK_RMLOG_H */
