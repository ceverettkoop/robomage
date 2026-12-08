#include "deck.h"

#include <fstream>
#include <sstream>

#include "../card_db.h"
#include "../error.h"
#include "../str_util.h"

extern std::string RESOURCE_DIR;

Deck::Deck(std::string path) {
    auto stream = std::fstream(path);
    if (!stream.is_open()) {
        fatal_error("Failed to open decklist at " + path);
        return;
    }

    std::stringstream buffer;
    buffer << stream.rdbuf();
    raw_text = buffer.str();
    parse_text(raw_text, path);
}

Deck Deck::from_string(const std::string &text) {
    Deck deck;
    deck.raw_text = text;
    deck.parse_text(text, "decklist text");
    return deck;
}

void Deck::parse_text(const std::string &text, const std::string &source) {
    std::istringstream stream(text);
    std::string raw_line;
    bool in_sideboard = false;
    size_t line_number = 0;

    while (std::getline(stream, raw_line)) {
        line_number++;
        // Trailing whitespace (a carriage return included) is no part of a line.
        size_t end = raw_line.size();
        while (end > 0 && std::isspace(static_cast<unsigned char>(raw_line[end - 1]))) end--;
        const std::string line = raw_line.substr(0, end);
        if (line.empty()) continue;

        if (line == "SIDEBOARD:") {
            in_sideboard = true;
            continue;
        }

        const size_t space_pos = line.find(' ');
        int count = 0;
        const std::string card_name = space_pos == std::string::npos ? "" : trim(line.substr(space_pos + 1));
        if (space_pos == std::string::npos || !parse_int_literal(line.substr(0, space_pos), count) || count <= 0 ||
            card_name.empty())
            fatal_error(source + " line " + std::to_string(line_number) +
                        ": not a decklist line (\"<count> <card name>\" or \"SIDEBOARD:\"): \"" + line + "\"");

        if (in_sideboard) {
            sideboard.push_back({static_cast<size_t>(count), card_name});
        } else {
            main_deck.push_back({static_cast<size_t>(count), card_name});
        }
    }
}
