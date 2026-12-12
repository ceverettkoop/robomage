#ifndef RANDOM_OUTCOME_H
#define RANDOM_OUTCOME_H

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "zone.h"

struct CardData;

// One scripted random outcome (--random-script, src/random_script.h): the result a random event
// of the game takes in place of the generator's. The generator is still drawn from as without a
// script, so every unscripted random event after it is unchanged.
struct RandomOutcome {
        enum Kind : uint8_t {
            SHUFFLE,  // a library shuffle: `cards` are put on top afterwards, in order (top first)
            ORDER,    // a random order of a set of cards: `cards` in the order they are put
        };
        Kind kind = SHUFFLE;
        Zone::Ownership seat = Zone::UNKNOWN;  // whose library is shuffled / whose cards are ordered
        // ORDER only: false = the order is not recorded ("order B unrecorded"), the generator's stands.
        bool recorded = true;
        std::vector<std::string> cards;  // card names as the script writes them
        // The printed card each of `cards` names (card_data_by_name), what a library card is matched
        // against: the engine's own name resolution, so punctuation and case do not matter.
        std::vector<const CardData *> keys;
        int game = 1;  // the game of the match it belongs to (1-based)
        int line = 0;  // its line in the script text, for messages
};

// The script's outcomes for the game in progress and the next one to take: game state on
// Game::random_script, so a snapshot restores the cursor with everything else. The outcomes are
// shared and never change once the game starts.
struct RandomScriptCursor {
        std::shared_ptr<const std::vector<RandomOutcome>> outcomes;  // null: no script for this game
        size_t next = 0;                                             // the index of the next outcome to take
        bool strict = false;  // a scripted kind's event past the last outcome is fatal
        int game = 1;         // the game of the match these are for
};

#endif /* RANDOM_OUTCOME_H */
