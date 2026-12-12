#include "random_script.h"

#include <cstdio>
#include <cstdlib>
#include <memory>

#include "card_db.h"
#include "classes/game.h"
#include "cli_output.h"
#include "components/carddata.h"
#include "components/random_outcome.h"
#include "ecs/coordinator.h"
#include "error.h"
#include "queries/characteristics.h"
#include "stable_rng.h"

extern Coordinator global_coordinator;
extern Game cur_game;

// The match's script (configuration, like the decks): every game's outcomes, in script order.
static std::vector<RandomOutcome> script_outcomes;
static bool script_strict = false;
static bool script_given = false;

struct ScriptToken {
        std::string text;
        bool quoted = false;
};

static std::vector<std::pair<int, std::string>> script_lines(const std::string &text);
static bool tokenize_line(const std::string &line, std::vector<ScriptToken> *out, std::string *err);
static bool parse_seat(const ScriptToken &t, Zone::Ownership *seat);
static std::string quote_name(const std::string &name);
static std::string seat_letter(Zone::Ownership seat);
static std::string outcome_text(const RandomOutcome &o);
static std::string outcome_label(const RandomScriptCursor &c, size_t index);
static const RandomOutcome *take_outcome(RandomOutcome::Kind kind, Zone::Ownership seat, const std::string &event);
static const CardData *entity_key(Entity e);
static std::string names_list(const std::vector<Entity> &cards);
static std::vector<Entity> pull_named(
    const RandomOutcome &o, std::vector<Entity> &pool, const std::string &label, const std::string &where);

// The script's lines, numbered from 1: a newline or a `;` outside double quotes ends one.
static std::vector<std::pair<int, std::string>> script_lines(const std::string &text) {
    std::vector<std::pair<int, std::string>> out;
    std::string cur;
    int line_no = 1;
    bool quoted = false;
    for (size_t i = 0; i < text.size(); ++i) {
        const char c = text[i];
        if (quoted && c == '\\' && i + 1 < text.size()) {
            cur += c;
            cur += text[++i];
            continue;
        }
        if (c == '"') quoted = !quoted;
        if (c == '\n' || (c == ';' && !quoted)) {
            out.push_back({line_no, cur});
            cur.clear();
            if (c == '\n') {
                ++line_no;
                quoted = false;
            }
            continue;
        }
        cur += c;
    }
    out.push_back({line_no, cur});
    return out;
}

// Splits a line into words and double-quoted names; a `#` outside quotes ends it.
static bool tokenize_line(const std::string &line, std::vector<ScriptToken> *out, std::string *err) {
    size_t i = 0;
    while (i < line.size()) {
        const char c = line[i];
        if (c == ' ' || c == '\t' || c == '\r') {
            ++i;
            continue;
        }
        if (c == '#') break;
        ScriptToken t;
        if (c == '"') {
            t.quoted = true;
            ++i;
            bool closed = false;
            while (i < line.size()) {
                if (line[i] == '\\' && i + 1 < line.size()) {
                    t.text += line[i + 1];
                    i += 2;
                    continue;
                }
                if (line[i] == '"') {
                    closed = true;
                    ++i;
                    break;
                }
                t.text += line[i++];
            }
            if (!closed) {
                *err = "a card name has no closing quote";
                return false;
            }
        } else {
            while (i < line.size() && line[i] != ' ' && line[i] != '\t' && line[i] != '\r' && line[i] != '"')
                t.text += line[i++];
        }
        out->push_back(t);
    }
    return true;
}

static bool parse_seat(const ScriptToken &t, Zone::Ownership *seat) {
    if (t.quoted) return false;
    if (t.text == "A" || t.text == "a")
        *seat = Zone::PLAYER_A;
    else if (t.text == "B" || t.text == "b")
        *seat = Zone::PLAYER_B;
    else
        return false;
    return true;
}

void random_script_set(const std::string &text, const std::string &source) {
    script_outcomes.clear();
    script_strict = false;
    script_given = true;
    int game = 1;
    for (const auto &numbered : script_lines(text)) {
        const std::string where = source + " line " + std::to_string(numbered.first);
        std::vector<ScriptToken> toks;
        std::string err;
        if (!tokenize_line(numbered.second, &toks, &err)) fatal_error("random script: " + where + ": " + err);
        if (toks.empty()) continue;
        const std::string &word = toks[0].text;
        if (toks[0].quoted) fatal_error("random script: " + where + ": a line starts with a card name");
        if (word == "strict" && toks.size() == 1) {
            script_strict = true;
            continue;
        }
        if (word == "game" && toks.size() == 2 && !toks[1].quoted) {
            const int n = std::atoi(toks[1].text.c_str());
            if (n < 1 || std::to_string(n) != toks[1].text)
                fatal_error("random script: " + where + ": game expects a number from 1, got '" + toks[1].text + "'");
            game = n;
            continue;
        }
        RandomOutcome o;
        o.game = game;
        o.line = numbered.first;
        size_t first_card = 0;
        if (word == "shuffle" && toks.size() >= 3 && parse_seat(toks[1], &o.seat) && !toks[2].quoted &&
            toks[2].text == "top") {
            o.kind = RandomOutcome::SHUFFLE;
            first_card = 3;
        } else if (word == "order" && toks.size() >= 3 && parse_seat(toks[1], &o.seat)) {
            o.kind = RandomOutcome::ORDER;
            first_card = 2;
            if (toks.size() == 3 && !toks[2].quoted && toks[2].text == "unrecorded") {
                o.recorded = false;
                first_card = 3;
            }
        } else {
            fatal_error("random script: " + where +
                        ": expected 'shuffle <A|B> top \"<card>\" ...', 'order <A|B> "
                        "\"<card>\" ...', 'order <A|B> unrecorded', 'game <n>' or 'strict', got '" +
                        numbered.second + "'");
        }
        for (size_t i = first_card; i < toks.size(); ++i) {
            if (!toks[i].quoted)
                fatal_error("random script: " + where + ": card names are double-quoted, got '" + toks[i].text + "'");
            const CardData *cd = card_data_by_name(toks[i].text);
            if (!cd) fatal_error("random script: " + where + ": no card named \"" + toks[i].text + "\"");
            o.cards.push_back(toks[i].text);
            o.keys.push_back(cd);
        }
        script_outcomes.push_back(o);
    }
}

static std::string quote_name(const std::string &name) {
    std::string out = "\"";
    for (char c : name) {
        if (c == '"' || c == '\\') out += '\\';
        out += c;
    }
    return out + "\"";
}

static std::string seat_letter(Zone::Ownership seat) {
    return seat == Zone::PLAYER_A ? "A" : seat == Zone::PLAYER_B ? "B" : "?";
}

// One outcome as a script line.
static std::string outcome_text(const RandomOutcome &o) {
    std::string out =
        o.kind == RandomOutcome::SHUFFLE ? "shuffle " + seat_letter(o.seat) + " top" : "order " + seat_letter(o.seat);
    if (o.kind == RandomOutcome::ORDER && !o.recorded) return out + " unrecorded";
    for (const std::string &c : o.cards) out += " " + quote_name(c);
    return out;
}

std::string random_script_header_text() {
    if (!script_given) return "";
    std::string out;
    if (script_strict) out += "strict\n";
    int game = 1;
    for (const RandomOutcome &o : script_outcomes) {
        if (o.game != game) {
            game = o.game;
            out += "game " + std::to_string(game) + "\n";
        }
        out += outcome_text(o) + "\n";
    }
    return out;
}

void random_script_begin_game(int game_number) {
    RandomScriptCursor c;
    c.game = game_number;
    c.strict = script_strict;
    if (script_given) {
        auto mine = std::make_shared<std::vector<RandomOutcome>>();
        for (const RandomOutcome &o : script_outcomes)
            if (o.game == game_number) mine->push_back(o);
        c.outcomes = std::move(mine);
    }
    cur_game.random_script = c;
}

void random_script_end_game() {
    const RandomScriptCursor &c = cur_game.random_script;
    if (!c.outcomes || c.next >= c.outcomes->size()) return;
    std::fflush(stdout);
    std::fprintf(stderr, "RANDOM-SCRIPT: %zu of %zu outcomes unused (game %d; the next: line %d, %s)\n",
        c.outcomes->size() - c.next, c.outcomes->size(), c.game, (*c.outcomes)[c.next].line,
        outcome_text((*c.outcomes)[c.next]).c_str());
}

// "random script outcome 2 of 3 (game 1, line 4: shuffle B top ...)"
static std::string outcome_label(const RandomScriptCursor &c, size_t index) {
    const RandomOutcome &o = (*c.outcomes)[index];
    std::string text = outcome_text(o);
    if (text.size() > 120) text = text.substr(0, 117) + "...";
    return "random script outcome " + std::to_string(index + 1) + " of " + std::to_string(c.outcomes->size()) +
           " (game " + std::to_string(c.game) + ", line " + std::to_string(o.line) + ": " + text + ")";
}

// The next outcome when it is `kind` for `seat`, taken; nullptr when the script has none left (or
// there is none) and the generator's result stands. Any other next outcome is fatal: the game
// asked for `event` (a description) instead.
static const RandomOutcome *take_outcome(RandomOutcome::Kind kind, Zone::Ownership seat, const std::string &event) {
    RandomScriptCursor &c = cur_game.random_script;
    if (!c.outcomes) return nullptr;
    if (c.next >= c.outcomes->size()) {
        if (c.strict)
            fatal_error("random script (strict): the game asks for " + event + " after all " +
                        std::to_string(c.outcomes->size()) + " outcomes of game " + std::to_string(c.game) +
                        " were taken");
        return nullptr;
    }
    const RandomOutcome &o = (*c.outcomes)[c.next];
    if (o.kind != kind || o.seat != seat)
        fatal_error(outcome_label(c, c.next) + " is next, but the game asks for " + event);
    ++c.next;
    return &o;
}

static const CardData *entity_key(Entity e) {
    if (!global_coordinator.entity_has_component<CardData>(e)) return nullptr;
    return card_data_by_name(global_coordinator.GetComponent<CardData>(e).name);
}

static std::string names_list(const std::vector<Entity> &cards) {
    std::string out;
    for (Entity e : cards) {
        if (!out.empty()) out += ", ";
        out += entity_name(e);
    }
    return out;
}

// Takes out of `pool`, for each of `o`'s cards in turn, the first card of that name left in it, and
// returns them in `o`'s order; fatal when `pool` has too few of a name (`where` says what it is).
static std::vector<Entity> pull_named(
    const RandomOutcome &o, std::vector<Entity> &pool, const std::string &label, const std::string &where) {
    std::vector<Entity> named;
    for (size_t k = 0; k < o.keys.size(); ++k) {
        size_t at = 0;
        while (at < pool.size() && entity_key(pool[at]) != o.keys[k]) ++at;
        if (at == pool.size()) {
            size_t wanted = 0;
            for (const CardData *key : o.keys) wanted += key == o.keys[k] ? 1 : 0;
            fatal_error(label + ": \"" + o.cards[k] + "\" (" + std::to_string(wanted) + " named) is not in " + where +
                        " often enough");
        }
        named.push_back(pool[at]);
        pool.erase(pool.begin() + static_cast<long>(at));
    }
    return named;
}

std::vector<Entity> random_script_shuffle(
    Zone::Ownership owner, const std::vector<Entity> &library, const std::vector<Entity> &leaving) {
    const size_t index = cur_game.random_script.next;
    const RandomOutcome *o =
        take_outcome(RandomOutcome::SHUFFLE, owner, "a shuffle of " + player_name(owner) + "'s library");
    if (!o) return library;
    const std::string label = outcome_label(cur_game.random_script, index);
    std::vector<bool> stays(library.size(), true);
    std::vector<Entity> pool;
    for (size_t i = 0; i < library.size(); ++i) {
        for (Entity l : leaving)
            if (library[i] == l) stays[i] = false;
        if (stays[i]) pool.push_back(library[i]);
    }
    const std::string where = player_name(owner) + "'s library (" + std::to_string(pool.size()) + " cards" +
                              (pool.size() < library.size() ? ", the card being found excluded)" : ")");
    std::vector<Entity> order = pull_named(*o, pool, label, where);
    order.insert(order.end(), pool.begin(), pool.end());
    std::vector<Entity> out(library.size());
    size_t next = 0;
    for (size_t i = 0; i < library.size(); ++i) out[i] = stays[i] ? order[next++] : library[i];
    return out;
}

void random_order(std::vector<Entity> &cards) {
    stable_shuffle(cards, cur_game.rng.engine);
    if (cards.size() < 2) return;
    Zone::Ownership seat = global_coordinator.GetComponent<Zone>(cards[0]).owner;
    for (Entity e : cards)
        if (global_coordinator.GetComponent<Zone>(e).owner != seat) seat = Zone::UNKNOWN;
    const std::string whose = seat == Zone::UNKNOWN ? "both players'" : player_name(seat) + "'s";
    const size_t index = cur_game.random_script.next;
    const RandomOutcome *o = take_outcome(RandomOutcome::ORDER, seat,
        "a random order of " + whose + " " + std::to_string(cards.size()) + " cards (" + names_list(cards) + ")");
    if (!o || !o->recorded) return;
    const std::string label = outcome_label(cur_game.random_script, index);
    if (o->keys.size() != cards.size())
        fatal_error(label + " names " + std::to_string(o->keys.size()) + " cards, but the game orders " +
                    std::to_string(cards.size()) + " (" + names_list(cards) + ")");
    std::vector<Entity> pool = cards;
    cards = pull_named(*o, pool, label, "the cards ordered (" + names_list(cards) + ")");
}
