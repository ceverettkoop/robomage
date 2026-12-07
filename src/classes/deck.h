#ifndef DECK_H
#define DECK_H

#include <cstddef>
#include <string>
#include <utility>
#include <vector>

struct Deck;

struct Deck {
        Deck() {};
        Deck(std::string path);
        // Build a deck from raw decklist text (same format as a .dk file). Used by
        // replay to reconstruct the decks embedded in an RMLOG v3 decision log.
        static Deck from_string(const std::string& text);
        std::vector<std::pair<size_t, std::string>> main_deck;
        std::vector<std::pair<size_t, std::string>> sideboard;
        // Verbatim decklist file content (including SIDEBOARD: section); embedded in
        // v2 decision logs so a replay is self-contained.
        std::string raw_text;

       private:
        // Reads decklist text: "<count> <card name>" lines, blank lines, and the "SIDEBOARD:" line
        // after which entries are sideboard cards. Any other line is fatal, named by `source` and
        // its line number.
        void parse_text(const std::string& text, const std::string& source);
};

#endif /* DECK_H */
