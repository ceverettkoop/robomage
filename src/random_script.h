#ifndef RANDOM_SCRIPT_H
#define RANDOM_SCRIPT_H

#include <string>
#include <vector>

#include "components/zone.h"
#include "ecs/entity.h"

// Scripted random outcomes (--random-script FILE, --random-script-text TEXT; docs/game_running.md
// "Scripted random outcomes"): a list of results the game's random events take in place of the
// generator's, each the next of the list in the order the game asks for them. The generator is
// drawn from exactly as without a script, so every unscripted random event is unchanged; the
// script only rearranges what the generator produced.
//
// The text, one outcome per line (`;` outside quotes also ends a line; `#` starts a comment):
//
//   strict                                  an event of a scripted kind past the last outcome is
//                                           fatal (without it the generator's result stands)
//   game <n>                                the outcomes below are game n's of the match (default 1)
//   shuffle <A|B> top ["<card>" ...]        a shuffle of that seat's library; the named cards are
//                                           put on top afterwards, in order (top first)
//   order <A|B> "<card>" ...                a random order of that seat's cards: the order they are
//                                           put, first first (top first for a bottom placement)
//   order <A|B> unrecorded                  that random order, the generator's order standing
//
// Card names are double-quoted (\" and \\ escape); they resolve as a deck line's do. The script
// is recorded in the RMLOG header (its RANDOM_SCRIPT block), so --replay plays the same outcomes.

// Sets the match's script from `text` (`source` names it in messages); fatal on a malformed line
// or a card that does not resolve.
void random_script_set(const std::string &text, const std::string &source);
// The script as the RMLOG header's RANDOM_SCRIPT block writes it, one line per outcome (and its
// strict / game lines); "" when there is no script.
std::string random_script_header_text();
// Starts game `game_number` (1-based) of the match: its outcomes on cur_game.random_script.
void random_script_begin_game(int game_number);
// At the game's end: "RANDOM-SCRIPT: N of M outcomes unused" on stderr when outcomes were left.
void random_script_end_game();

// The order of `owner`'s library just shuffled by the generator (`library`, top first) that the
// script's next outcome makes: its named cards on top, in order, the others in the generator's
// order. `leaving` are cards about to leave the library (a search's find, CR 701.23): they keep
// their places and are never a named card, so the named cards are the top once they have left.
// Returns `library` unchanged when no outcome applies.
std::vector<Entity> random_script_shuffle(
    Zone::Ownership owner, const std::vector<Entity> &library, const std::vector<Entity> &leaving);
// Puts `cards` in a random order: the game generator's (stable_shuffle), then the script's when
// its next outcome is this order. Fewer than two cards is no random event and takes no outcome.
void random_order(std::vector<Entity> &cards);

#endif /* RANDOM_SCRIPT_H */
