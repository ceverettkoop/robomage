#include "selfcheck.h"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <map>
#include <random>
#include <set>
#include <string>
#include <utility>

#include "../card_db.h"
#include "../card_vocab.h"
#include "../classes/game.h"
#include "../components/carddata.h"
#include "../components/player.h"
#include "../components/zone.h"
#include "../ecs/coordinator.h"
#include "../error.h"
#include "../game_driver.h"
#include "../queries/face_down.h"
#include "../queries/players.h"
#include "../queries/visibility.h"
#include "../queries/zones.h"
#include "../snapshot.h"
#include "../stable_rng.h"
#include "../systems/state_manager.h"
#include "decode.h"
#include "encode.h"
#include "handles.h"
#include "knowledge_feed.h"
#include "schema.h"
#include "selfcheck_featurize.h"
#include "selfcheck_knowledge.h"
#include "stream.h"

using rmstate::DecodedFrame;
using rmstate::DecodedTable;
using rmstate::TableId;

namespace {

// What the self-check has done, for the summary line.
struct Stats {
        size_t decisions = 0;
        size_t frames = 0;
        size_t events = 0;
        size_t permutations = 0;
        size_t snapshots = 0;
        size_t errors = 0;
};

// A snapshot check in progress: the decision it saved and the frames that decision encoded.
struct SnapshotCheck {
        bool active = false;
        size_t saved_at = 0;  // Stats::decisions at the save
        int game = -1;        // match_game_number at the save
        std::vector<LegalAction> actions;
        Zone::Ownership decider = Zone::UNKNOWN;
        bool priority_window = false;
        // The continuous-effects registry at the save (derived state the snapshot leaves out).
        std::vector<ActiveStatic> statics;
        std::string frames[3];  // indexed like VIEWERS
};

// The changes a permutation made, so that everything can be put back exactly.
struct Permutation {
        std::vector<std::pair<Entity, Zone>> zones;  // the original Zone of every card it moved
        std::vector<Entity> holders;                 // the cards whose identities it permuted
        std::vector<size_t> from;                    // holders[i] holds the card holders[from[i]] held
};

}  // namespace

static const Zone::Ownership VIEWERS[] = {Zone::PLAYER_A, Zone::PLAYER_B, Zone::UNKNOWN};
// The snapshot slots the snapshot check uses.
static const int SAVED_SLOT = 2;
static const int RESUME_SLOT = 3;
// Decisions that must pass between a snapshot check's save and its restore.
static const size_t SNAPSHOT_K = 3;
// ERROR: lines printed before the rest are only counted.
static const size_t MAX_ERROR_LINES = 40;

static Stats stats;
static SnapshotCheck snap;
static bool match_frames_checked = false;
// The seat a live ScrambledIdentities scrambles for (UNKNOWN = none).
static Zone::Ownership scramble_viewer = Zone::UNKNOWN;

static bool is_seat(Zone::Ownership p);
static int viewer_index(Zone::Ownership viewer);
static const char *viewer_word(Zone::Ownership viewer);
static std::string context();
static void report(const char *check, Zone::Ownership viewer, const std::string &detail);
static bool in_window(Entity e, const Zone &z, Zone::Ownership viewer, bool any_audience);
static bool hidden_from(Entity e, Zone::Ownership viewer);
static std::vector<size_t> inverse(const std::vector<size_t> &from);
static int other_card_id(int id);
static int scramble_card_id(Entity e, int id);
static const rmstate::Schema &schema();
static std::string value_text(const rmstate::Value &v);
static std::string row_card(const DecodedTable &t, size_t row);
static std::string describe_difference(const std::string &a, const std::string &b);
static void compare_frames(
    const char *check, Zone::Ownership viewer, const std::string &expected, const std::string &actual);
static bool roundtrip(Zone::Ownership viewer, const std::string &payload, DecodedFrame *out);
static int column(const DecodedTable &t, const char *name);
static uint64_t cell(const DecodedTable &t, size_t row, int col);
static size_t rows_of(const DecodedFrame &f, TableId id);
static void check_complete(Zone::Ownership viewer, const DecodedFrame &f, size_t menu_rows);
static void check_pool_mana(Zone::Ownership viewer, const DecodedFrame &f);
static void check_menu_types(Zone::Ownership viewer, const DecodedFrame &f);
static void check_references(Zone::Ownership viewer, const DecodedFrame &f, const std::set<uint64_t> &handles);
static bool is_word_char(char ch);
static const std::vector<std::vector<std::string>> &vocab_names_by_initial();
static std::vector<std::string> card_names_in(const std::string &text);
static const std::vector<std::string> &names_shown_by(int card_id);
static void check_names(Zone::Ownership viewer, const DecodedFrame &f);
static void check_frame(Zone::Ownership viewer, const std::string &payload, size_t menu_rows);
static std::string with_knowledge(Zone::Ownership viewer, const std::string &payload);
static void check_match_frames();
static std::vector<Entity> public_choice_cards(const std::vector<LegalAction> &actions);
static void check_scramble(Zone::Ownership viewer, const std::vector<LegalAction> &actions, Zone::Ownership decider,
    const std::vector<ObsEvent> &events, const std::vector<Entity> &keep, const std::string &frame,
    const std::string &known, bool terminal);
static void permute_hidden(Zone::Ownership viewer, const std::vector<Entity> &keep, std::mt19937 &gen, Permutation &p);
static void undo_permutation(Permutation &p);
static void check_permutation(Zone::Ownership viewer, const std::vector<LegalAction> &actions, Zone::Ownership decider,
    const std::vector<ObsEvent> &events, const std::vector<Entity> &keep, const std::string &frame,
    const std::string &known);
static void start_snapshot_check(
    const std::vector<LegalAction> &actions, Zone::Ownership decider, const std::string frames[3]);
static void finish_snapshot_check();

// ── Reporting ─────────────────────────────────────────────────────────────────────────────────

static bool is_seat(Zone::Ownership p) {
    return p == Zone::PLAYER_A || p == Zone::PLAYER_B;
}

static int viewer_index(Zone::Ownership viewer) {
    return viewer == Zone::PLAYER_A ? 0 : viewer == Zone::PLAYER_B ? 1 : 2;
}

static const char *viewer_word(Zone::Ownership viewer) {
    return viewer == Zone::PLAYER_A ? "A" : viewer == Zone::PLAYER_B ? "B" : "omniscient";
}

// Where the game is, for an ERROR: line: the decision as the frame header numbers it.
static std::string context() {
    return "decision " + std::to_string(rmstate_decision_number()) + " (game " +
           std::to_string(match_game_number < 0 ? 0 : match_game_number) + ", turn " +
           std::to_string(cur_game.turn_state.turn) + ", step " +
           std::to_string(static_cast<int>(cur_game.turn_state.step)) + (sideboard_phase ? ", sideboarding" : "") + ")";
}

static void report(const char *check, Zone::Ownership viewer, const std::string &detail) {
    ++stats.errors;
    if (stats.errors > MAX_ERROR_LINES) return;
    // While the RMSTATE stream is on stdout is stderr's descriptor with a buffer of its own: a
    // partly buffered narrative line would otherwise run into this one.
    std::fflush(stdout);
    non_fatal_error(
        std::string("selfcheck-state ") + check + ": viewer " + viewer_word(viewer) + ", " + context() + ": " + detail);
    if (stats.errors == MAX_ERROR_LINES) non_fatal_error("selfcheck-state: further failures are only counted");
}

void selfcheck_state_mismatch(const char *check, Zone::Ownership viewer, const std::string &detail) {
    report(check, viewer, detail);
}

std::string selfcheck_decision_context() {
    return context();
}

bool selfcheck_state_enabled() {
    return selfcheck_state;
}

// ── Hidden identities (docs/state_format.md §3, decided here without queries/visibility.h) ────

// Whether a reveal window on `e` (the object it is now) is shown to `viewer`, or with
// `any_audience` to anyone.
static bool in_window(Entity e, const Zone &z, Zone::Ownership viewer, bool any_audience) {
    for (const Game::RevealWindow &w : cur_game.reveal_windows) {
        if (w.card.lki_entity() != e || w.card.gen != z.obj_gen) continue;
        if (any_audience || w.audience == Zone::UNKNOWN || w.audience == viewer) return true;
    }
    return false;
}

// Whether `viewer` (a seat) cannot see `e`'s identity: a card in a library, another player's hand
// or sideboard, or face down (except a face-down permanent or spell the viewer controls), and not
// in one of the viewer's reveal windows.
static bool hidden_from(Entity e, Zone::Ownership viewer) {
    if (!is_seat(viewer) || !global_coordinator.entity_has_component<Zone>(e)) return false;
    const Zone &z = global_coordinator.GetComponent<Zone>(e);
    bool seen = false;
    if (is_face_down(e)) {
        seen = (z.location == Zone::BATTLEFIELD || z.location == Zone::STACK) && source_controller(e) == viewer;
    } else {
        switch (z.location) {
            case Zone::BATTLEFIELD:
            case Zone::STACK:
            case Zone::GRAVEYARD:
            case Zone::EXILE:
                seen = true;
                break;
            case Zone::HAND:
            case Zone::SIDEBOARD:
                seen = z.owner == viewer;
                break;
            case Zone::LIBRARY:
                seen = false;
                break;
        }
    }
    return !seen && !in_window(e, z, viewer, false);
}

// The permutation that undoes `from`.
static std::vector<size_t> inverse(const std::vector<size_t> &from) {
    std::vector<size_t> inv(from.size());
    for (size_t i = 0; i < from.size(); ++i) inv[from[i]] = i;
    return inv;
}

// Another valid card id in the same band (cards, tokens) as `id`: the next registered one.
static int other_card_id(int id) {
    if (id >= TOKEN_VOCAB_BASE) {
        for (int i = 0; i < TOKEN_VOCAB_SIZE; ++i)
            if (token_vocab_entries[i].index == id) return token_vocab_entries[(i + 1) % TOKEN_VOCAB_SIZE].index;
        return token_vocab_entries[0].index;
    }
    for (int i = 0; i < CARD_VOCAB_SIZE; ++i)
        if (card_vocab_entries[i].index == id) return card_vocab_entries[(i + 1) % CARD_VOCAB_SIZE].index;
    return card_vocab_entries[0].index;
}

// card_identity's test-mode scrambler (set_card_identity_scrambler): a card with CardData already
// holds a substitute identity, so only an object without one (a token) needs its id replaced.
static int scramble_card_id(Entity e, int id) {
    if (id < 0 || global_coordinator.entity_has_component<CardData>(e) || !hidden_from(e, scramble_viewer)) return id;
    return other_card_id(id);
}

// A face-down permanent or spell's identity is the card under it (FaceDownCard), so each of
// `holders` that is one changes places with that card: once to put it where identities are moved,
// once more to lie on its face again.
static void turn_over_face_down(const std::vector<Entity> &holders) {
    for (Entity e : holders) {
        if (!face_down_card(e)) continue;
        CardData &on_top = global_coordinator.GetComponent<CardData>(e);
        FaceDownCard &under = global_coordinator.GetComponent<FaceDownCard>(e);
        const std::shared_ptr<const CardData> card = under.card;
        under.card = std::make_shared<const CardData>(std::move(on_top));
        on_top = *card;
    }
}

// Moves the identities of `holders`: each takes that of holders[from[i]].
static void permute_identities(const std::vector<Entity> &holders, const std::vector<size_t> &from) {
    turn_over_face_down(holders);
    global_coordinator.PermuteComponents<CardData>(holders, from);
    turn_over_face_down(holders);
}

// The hidden cards, sorted by name, each take the identity of the card `shift` places on, where
// `shift` is the largest number of copies of one name among them: so every card gets another name
// whenever no name has more than half the copies.
ScrambledIdentities::ScrambledIdentities(Zone::Ownership viewer, const std::vector<Entity> &keep) {
    if (!is_seat(viewer) || is_seat(scramble_viewer)) return;
    active_ = true;
    scramble_viewer = viewer;
    std::vector<std::pair<std::string, Entity>> hidden;
    for (Entity e : zoned_entities()) {
        if (!global_coordinator.entity_has_component<CardData>(e) || !hidden_from(e, viewer)) continue;
        if (std::find(keep.begin(), keep.end(), e) != keep.end()) continue;
        const CardData *under = face_down_card(e);
        hidden.push_back({(under ? *under : global_coordinator.GetComponent<CardData>(e)).name, e});
    }
    std::sort(hidden.begin(), hidden.end());
    size_t shift = 0;
    for (size_t i = 0, run = 0; i < hidden.size(); ++i) {
        run = i > 0 && hidden[i].first == hidden[i - 1].first ? run + 1 : 1;
        shift = std::max(shift, run);
    }
    for (size_t i = 0; i < hidden.size(); ++i) {
        holders_.push_back(hidden[i].second);
        from_.push_back((i + shift) % hidden.size());
    }
    permute_identities(holders_, from_);
    set_card_identity_scrambler(scramble_card_id);
}

ScrambledIdentities::~ScrambledIdentities() {
    if (!active_) return;
    permute_identities(holders_, inverse(from_));
    set_card_identity_scrambler(nullptr);
    scramble_viewer = Zone::UNKNOWN;
}

// ── Frames ────────────────────────────────────────────────────────────────────────────────────

// The schema every frame is decoded with, from this engine's own SCHEMA frame.
static const rmstate::Schema &schema() {
    static rmstate::Schema s;
    static bool built = false;
    if (!built) {
        const rmstate::DecodeResult res = rmstate::decode_schema_frame(encode_schema_frame(Zone::UNKNOWN), &s);
        if (!res.ok()) fatal_error("--selfcheck-state: the SCHEMA frame does not decode: " + res.message);
        built = true;
    }
    return s;
}

static std::string value_text(const rmstate::Value &v) {
    if (!v.text.empty()) return "\"" + v.text + "\"";
    return std::to_string(v.bits);
}

// " (<card name>)" for a row whose table has a card column naming a card, else empty.
static std::string row_card(const DecodedTable &t, size_t row) {
    const int c = column(t, "card");
    if (c < 0) return "";
    const uint64_t id = cell(t, row, c);
    const char *name = id == rmstate::NONE16 ? nullptr : card_index_to_name(static_cast<int>(id));
    return name ? std::string(" (") + name + ")" : "";
}

// The first difference between two frames, as table, row and column when both decode.
static std::string describe_difference(const std::string &a, const std::string &b) {
    DecodedFrame fa, fb;
    if (!rmstate::decode_frame(a, schema(), &fa).ok() || !rmstate::decode_frame(b, schema(), &fb).ok()) {
        size_t at = 0;
        while (at < a.size() && at < b.size() && a[at] == b[at]) ++at;
        return "bytes differ from offset " + std::to_string(at) + " (sizes " + std::to_string(a.size()) + ", " +
               std::to_string(b.size()) + ")";
    }
    std::set<uint16_t> ids;
    for (const DecodedTable &t : fa.tables) ids.insert(t.id);
    for (const DecodedTable &t : fb.tables) ids.insert(t.id);
    for (uint16_t id : ids) {
        const DecodedTable *ta = fa.table(id);
        const DecodedTable *tb = fb.table(id);
        const std::string name = (ta ? ta : tb)->def->name;
        const size_t na = ta ? ta->rows.size() : 0;
        const size_t nb = tb ? tb->rows.size() : 0;
        for (size_t r = 0; r < std::min(na, nb); ++r)
            for (size_t c = 0; c < ta->rows[r].size(); ++c)
                if (ta->rows[r][c].bits != tb->rows[r][c].bits || ta->rows[r][c].text != tb->rows[r][c].text)
                    return "table " + name + " row " + std::to_string(r) + row_card(*ta, r) + " column " +
                           ta->def->columns[c].name + ": " + value_text(ta->rows[r][c]) + " vs " +
                           value_text(tb->rows[r][c]);
        if (na != nb) return "table " + name + ": " + std::to_string(na) + " rows vs " + std::to_string(nb);
    }
    return "frame headers differ";
}

// `actual` must be `expected`'s bytes; a difference is reported for `check`.
static void compare_frames(
    const char *check, Zone::Ownership viewer, const std::string &expected, const std::string &actual) {
    if (expected != actual) report(check, viewer, describe_difference(expected, actual));
}

// Decodes `payload` into `out` and re-encodes it: the bytes must come back the same.
static bool roundtrip(Zone::Ownership viewer, const std::string &payload, DecodedFrame *out) {
    const rmstate::DecodeResult res = rmstate::decode_frame(payload, schema(), out);
    if (!res.ok()) {
        report("roundtrip", viewer, "the frame does not decode: " + res.message);
        return false;
    }
    std::string again;
    const rmstate::DecodeResult enc = rmstate::encode_frame(*out, &again);
    if (!enc.ok()) {
        report("roundtrip", viewer, "the decoded frame does not re-encode: " + enc.message);
        return false;
    }
    compare_frames("roundtrip", viewer, payload, again);
    return true;
}

static int column(const DecodedTable &t, const char *name) {
    for (size_t c = 0; c < t.def->columns.size(); ++c)
        if (t.def->columns[c].name == name) return static_cast<int>(c);
    return -1;
}

static uint64_t cell(const DecodedTable &t, size_t row, int col) {
    return col < 0 ? 0 : t.rows[row][static_cast<size_t>(col)].bits;
}

static size_t rows_of(const DecodedFrame &f, TableId id) {
    const DecodedTable *t = f.table(static_cast<uint16_t>(id));
    return t ? t->rows.size() : 0;
}

// pool_mana's rows against the pools: all that isn't plain mana, each player's in the player row's
// count of that color.
static void check_pool_mana(Zone::Ownership viewer, const DecodedFrame &f) {
    size_t carrying[3] = {0, 0, 0};
    for (Zone::Ownership seat : {Zone::PLAYER_A, Zone::PLAYER_B})
        for (const ManaUnit &unit : global_coordinator.GetComponent<Player>(get_player_entity(seat)).mana)
            if (unit.restriction || unit.rider) carrying[seat]++;
    size_t shown[3] = {0, 0, 0};
    if (const DecodedTable *t = f.table(static_cast<uint16_t>(TableId::POOL_MANA))) {
        const int seat_col = column(*t, "player"), color_col = column(*t, "color"), count_col = column(*t, "count");
        for (size_t r = 0; r < t->rows.size(); ++r) {
            const uint64_t seat = cell(*t, r, seat_col);
            const auto color = static_cast<Colors>(cell(*t, r, color_col));
            const size_t count = cell(*t, r, count_col);
            shown[seat] += count;
            const ManaPool &pool = global_coordinator.GetComponent<Player>(get_player_entity(static_cast<Zone::Ownership>(seat))).mana;
            if (count > pool.count(color)) report("complete", viewer, "pool_mana holds more than the pool's color");
        }
    }
    for (Zone::Ownership seat : {Zone::PLAYER_A, Zone::PLAYER_B})
        if (shown[seat] != carrying[seat])
            report("complete", viewer, std::string("pool_mana of ") + trace_seat_word(seat) + " shows " +
                   std::to_string(shown[seat]) + ", pool carries " + std::to_string(carrying[seat]));
}

// The complete check (selfcheck.h) of one decoded STATE frame against the game.
static void check_complete(Zone::Ownership viewer, const DecodedFrame &f, size_t menu_rows) {
    const Zone::Ownership v = is_seat(viewer) ? viewer : Zone::UNKNOWN;
    // The object table: handles, and rows per (zone, owner).
    std::set<uint64_t> handles;
    std::map<std::pair<uint64_t, uint64_t>, size_t> rows_at;
    if (const DecodedTable *obj = f.table(static_cast<uint16_t>(TableId::OBJECT))) {
        const int hc = column(*obj, "handle"), zc = column(*obj, "zone"), oc = column(*obj, "owner");
        for (size_t r = 0; r < obj->rows.size(); ++r) {
            const uint64_t h = cell(*obj, r, hc);
            if (h == 0 || !handles.insert(h).second)
                report("complete", viewer,
                    "object row " + std::to_string(r) + " has handle " + std::to_string(h) +
                        (h == 0 ? "" : ", which another row has too"));
            ++rows_at[{cell(*obj, r, zc), cell(*obj, r, oc)}];
        }
    }
    // The game, counted independently: each zone's size per owner, and the objects the viewer
    // can identify (every public one, their own hand and sideboard, their windows).
    std::map<std::pair<uint64_t, uint64_t>, size_t> engine_at;
    size_t counts[3][7] = {};
    for (Entity e : zoned_entities()) {
        const Zone &z = global_coordinator.GetComponent<Zone>(e);
        if (is_seat(z.owner) && z.location >= 0 && z.location < 7) ++counts[z.owner][z.location];
        const bool public_zone = z.location == Zone::BATTLEFIELD || z.location == Zone::STACK ||
                                 z.location == Zone::GRAVEYARD || z.location == Zone::EXILE;
        const bool own = is_seat(v) && z.owner == v && (z.location == Zone::HAND || z.location == Zone::SIDEBOARD);
        const bool identifiable = individually_identifiable(e, v);
        const uint32_t h = handle_peek(v, e);
        if (identifiable && (h == 0 || !handles.count(h)))
            report("complete", viewer,
                std::string("an object it can identify (") + trace_zone_word(z.location) + " of " +
                    trace_seat_word(z.owner) + ") has no object row");
        if (!identifiable && h != 0)
            report("complete", viewer,
                std::string("an object it cannot identify (") + trace_zone_word(z.location) + " of " +
                    trace_seat_word(z.owner) + ") holds handle " + std::to_string(h));
        if (public_zone || own || !is_seat(v))
            ++engine_at[{static_cast<uint64_t>(z.location), static_cast<uint64_t>(z.owner)}];
    }
    for (const auto &kv : engine_at) {
        const auto at = rows_at.find(kv.first);
        const size_t got = at == rows_at.end() ? 0 : at->second;
        if (got != kv.second)
            report("complete", viewer,
                std::to_string(got) + " object rows in " +
                    trace_zone_word(static_cast<Zone::ZoneValue>(kv.first.first)) + " of " +
                    trace_seat_word(static_cast<Zone::Ownership>(kv.first.second)) + ", which holds " +
                    std::to_string(kv.second) + (is_seat(v) ? " visible objects" : " objects"));
    }
    // The player rows' zone counts.
    if (const DecodedTable *pl = f.table(static_cast<uint16_t>(TableId::PLAYER))) {
        const int pc = column(*pl, "player");
        const std::pair<const char *, Zone::ZoneValue> zones[] = {{"hand", Zone::HAND}, {"library", Zone::LIBRARY},
            {"graveyard", Zone::GRAVEYARD}, {"exile", Zone::EXILE}, {"sideboard", Zone::SIDEBOARD}};
        if (pl->rows.size() != 2) report("complete", viewer, std::to_string(pl->rows.size()) + " player rows");
        for (size_t r = 0; r < pl->rows.size(); ++r) {
            const uint64_t seat = cell(*pl, r, pc);
            if (seat != Zone::PLAYER_A && seat != Zone::PLAYER_B) continue;
            for (const auto &zn : zones) {
                const uint64_t got = cell(*pl, r, column(*pl, zn.first));
                if (got != counts[seat][zn.second])
                    report("complete", viewer,
                        std::string("player ") + trace_seat_word(static_cast<Zone::Ownership>(seat)) + " " + zn.first +
                            " count " + std::to_string(got) + ", zone holds " +
                            std::to_string(counts[seat][zn.second]));
            }
        }
    } else {
        report("complete", viewer, "no player table");
    }
    check_pool_mana(viewer, f);
    // The reveal table lists the viewer's windows; the menu, the actions as offered.
    const size_t windows = reveal_windows_for(v).size();
    if (rows_of(f, TableId::REVEAL) != windows)
        report("complete", viewer,
            std::to_string(rows_of(f, TableId::REVEAL)) + " reveal rows for " + std::to_string(windows) + " windows");
    if (rows_of(f, TableId::MENU) != menu_rows)
        report("complete", viewer,
            std::to_string(rows_of(f, TableId::MENU)) + " menu rows for " + std::to_string(menu_rows) + " actions");
    check_menu_types(viewer, f);
    check_references(viewer, f, handles);
}

// A menu row's type says what the row does: at a priority decision, the action taken with
// priority (its PASS_PRIORITY row is the pass and the only one); at any other decision, CHOICE,
// or ACTIVATE_ABILITY for a mana ability activated while a cost is paid.
static void check_menu_types(Zone::Ownership viewer, const DecodedFrame &f) {
    const DecodedTable *menu = f.table(static_cast<uint16_t>(TableId::MENU));
    if (!menu) return;
    const bool window = priority_window_open();
    const int cc = column(*menu, "category"), tc = column(*menu, "type");
    for (size_t r = 0; r < menu->rows.size(); ++r) {
        const uint64_t type = cell(*menu, r, tc);
        const bool pass = cell(*menu, r, cc) == static_cast<uint64_t>(ActionCategory::PASS_PRIORITY);
        const bool fits =
            window ? type != CHOICE && (type == PASS_PRIORITY) == pass : type == CHOICE || type == ACTIVATE_ABILITY;
        if (!fits)
            report("complete", viewer,
                "menu row " + std::to_string(r) + " has type " + std::to_string(type) + " at " +
                    (window ? "a priority decision" : "a choice") + (pass ? " (the pass)" : ""));
    }
}

// Every handle a snapshot table names is an object row's, and every row: reference is in range.
// The event tables may name objects that have since gone, so only their row: references count.
static void check_references(Zone::Ownership viewer, const DecodedFrame &f, const std::set<uint64_t> &handles) {
    const uint16_t first_event = static_cast<uint16_t>(TableId::EVENT);
    for (const DecodedTable &t : f.tables) {
        for (size_t c = 0; c < t.def->columns.size(); ++c) {
            const rmstate::ColumnDef &col = t.def->columns[c];
            const bool handle = col.tag == "handle" && t.id < first_event &&
                                !(t.id == static_cast<uint16_t>(TableId::OBJECT) && col.name == "handle");
            const bool row_ref = col.tag.rfind("row:", 0) == 0;
            if (!handle && !row_ref) continue;
            size_t target_rows = 0;
            if (row_ref) {
                const std::string target = col.tag.substr(4);
                for (const DecodedTable &u : f.tables)
                    if (u.def->name == target) target_rows = u.rows.size();
            }
            for (size_t r = 0; r < t.rows.size(); ++r) {
                const rmstate::Value &val = t.rows[r][c];
                if (handle && val.bits != 0 && !handles.count(val.bits))
                    report("complete", viewer,
                        "table " + t.def->name + " row " + std::to_string(r) + " column " + col.name +
                            " names handle " + std::to_string(val.bits) + ", which has no object row");
                if (row_ref && !rmstate::value_is_all_ones(val, col.storage) && val.bits >= target_rows)
                    report("complete", viewer,
                        "table " + t.def->name + " row " + std::to_string(r) + " column " + col.name + " names row " +
                            std::to_string(val.bits) + " of " + std::to_string(target_rows));
            }
        }
    }
}

// ── Card names in text (the names check) ──────────────────────────────────────────────────────

// A letter, a digit or a byte of a multibyte UTF-8 character: what a card name must not run on
// into for an occurrence to count (so "Island" is not found in "Islandwalk").
static bool is_word_char(char ch) {
    const unsigned char u = static_cast<unsigned char>(ch);
    return u >= 0x80 || std::isalnum(u) != 0;
}

// Every vocab card name (both faces of a double-faced card are entries), and a face's name as its
// script spells it when that differs (an accented `Name:`, the spelling the engine's text uses),
// grouped by first byte, each group longest first.
static const std::vector<std::vector<std::string>> &vocab_names_by_initial() {
    static const std::vector<std::vector<std::string>> by_initial = [] {
        std::set<std::string> names;
        for (int i = 0; i < CARD_VOCAB_SIZE; ++i) {
            const std::string name = card_vocab_entries[i].name;
            if (name.empty()) continue;
            names.insert(name);
            if (const CardData *cd = card_data_by_name(name))
                for (const CardData *face : {cd, static_cast<const CardData *>(cd->backside.get())})
                    if (face != nullptr && !face->name.empty() &&
                        card_name_to_index(face->name) == card_vocab_entries[i].index)
                        names.insert(face->name);
        }
        std::vector<std::vector<std::string>> out(256);
        for (const std::string &name : names) out[static_cast<unsigned char>(name[0])].push_back(name);
        for (std::vector<std::string> &group : out)
            std::stable_sort(group.begin(), group.end(),
                [](const std::string &a, const std::string &b) { return a.size() > b.size(); });
        return out;
    }();
    return by_initial;
}

// The vocab card names `text` contains as whole words, in order of appearance: at each place a
// word starts, the longest name found there (a name inside a longer one it is part of, such as
// "Force" in "Force of Will", is not counted).
static std::vector<std::string> card_names_in(const std::string &text) {
    std::vector<std::string> found;
    const std::vector<std::vector<std::string>> &by_initial = vocab_names_by_initial();
    size_t i = 0;
    while (i < text.size()) {
        if (i > 0 && is_word_char(text[i - 1])) {
            ++i;
            continue;
        }
        const std::string *hit = nullptr;
        for (const std::string &name : by_initial[static_cast<unsigned char>(text[i])]) {
            const size_t end = i + name.size();
            if (end > text.size() || text.compare(i, name.size(), name) != 0) continue;
            if (end < text.size() && is_word_char(text[end])) continue;
            hit = &name;
            break;
        }
        if (hit == nullptr) {
            ++i;
            continue;
        }
        if (std::find(found.begin(), found.end(), *hit) == found.end()) found.push_back(*hit);
        i += hit->size();
    }
    return found;
}

// The card names a frame makes explicit by showing card `card_id`: its name, the names of both
// faces of its card, and the card names its faces' oracle text mentions (public text: a fetch land
// names the land types it finds).
static const std::vector<std::string> &names_shown_by(int card_id) {
    static std::map<int, std::vector<std::string>> cache;
    auto it = cache.find(card_id);
    if (it != cache.end()) return it->second;
    std::vector<std::string> names;
    const char *vocab_name = card_index_to_name(card_id);
    if (vocab_name != nullptr && vocab_name[0] != '\0') {
        names.push_back(vocab_name);
        if (const CardData *cd = card_data_by_name(vocab_name)) {
            for (const CardData *face : {cd, static_cast<const CardData *>(cd->backside.get())}) {
                if (face == nullptr) continue;
                names.push_back(face->name);
                for (const std::string &n : card_names_in(face->oracle_text)) names.push_back(n);
            }
        }
    }
    return cache.emplace(card_id, std::move(names)).first->second;
}

// The names check of one seat's decoded STATE frame: every card name a text column holds (a menu
// entry's description above all: it is built by the engine before the encoder sees it, so the
// scramble and permutation checks cannot see what it names) must be the name of a card the frame
// shows in a card column, or one that card's own text makes public (names_shown_by). The seat's
// own 75 (own_deck) does not count: it says which cards the seat has, not where. A description
// naming a hidden card whose name the frame shows nowhere else is reported.
static void check_names(Zone::Ownership viewer, const DecodedFrame &f) {
    std::set<std::string> shown;
    for (const DecodedTable &t : f.tables) {
        if (t.id == static_cast<uint16_t>(TableId::OWN_DECK) || t.id >= static_cast<uint16_t>(TableId::K_META))
            continue;
        for (size_t c = 0; c < t.def->columns.size(); ++c) {
            const rmstate::ColumnDef &col = t.def->columns[c];
            if (col.tag != "card") continue;
            for (const std::vector<rmstate::Value> &row : t.rows)
                if (!rmstate::value_is_all_ones(row[c], col.storage))
                    for (const std::string &n : names_shown_by(static_cast<int>(row[c].bits))) shown.insert(n);
        }
    }
    for (const DecodedTable &t : f.tables) {
        for (size_t c = 0; c < t.def->columns.size(); ++c) {
            if (t.def->columns[c].tag != "text") continue;
            for (size_t r = 0; r < t.rows.size(); ++r) {
                const std::string &text = t.rows[r][c].text;
                for (const std::string &name : card_names_in(text))
                    if (!shown.count(name))
                        report("names", viewer,
                            "table " + t.def->name + " row " + std::to_string(r) + " column " + t.def->columns[c].name +
                                " names " + name + ", which no card column of the frame shows: \"" + text + "\"");
            }
        }
    }
}

// Roundtrip, complete and (for a seat) names for one STATE frame.
static void check_frame(Zone::Ownership viewer, const std::string &payload, size_t menu_rows) {
    ++stats.frames;
    DecodedFrame f;
    if (!roundtrip(viewer, payload, &f)) return;
    check_complete(viewer, f, menu_rows);
    if (is_seat(viewer)) check_names(viewer, f);
}

// `payload`, a STATE frame the self-check built for `viewer`, as the self-check's knowledge
// instance for a seat extends it: fed to the instance, with its k_* tables appended (the
// instance's error lines are failures of the knowledge check). The omniscient frame as it is.
static std::string with_knowledge(Zone::Ownership viewer, const std::string &payload) {
    if (!is_seat(viewer)) return payload;
    std::string out = payload;
    std::vector<std::string> errors;
    knowledge_append_tables(ObsConsumer::SELFCHECK, viewer, &out, &errors);
    for (const std::string &e : errors) report("knowledge", viewer, e.rfind("ERROR: ", 0) == 0 ? e.substr(7) : e);
    return out;
}

// Once per match: each viewer's SCHEMA, CARDS and DECKLISTS frames decode and re-encode the same,
// and the seats' frames start the self-check's knowledge instances.
static void check_match_frames() {
    if (match_frames_checked) return;
    match_frames_checked = true;
    for (Zone::Ownership viewer : VIEWERS) {
        const std::vector<std::string> payloads = encode_match_frames(viewer);
        for (const std::string &payload : payloads) {
            DecodedFrame f;
            roundtrip(viewer, payload, &f);
            knowledge_feed_match_frame(ObsConsumer::SELFCHECK, viewer, payload);
        }
        selfcheck_featurize_match_frames(viewer, payloads);
    }
}

// ── Leak checks ───────────────────────────────────────────────────────────────────────────────

// The cards menu choices make public themselves (LegalAction::card_is_public: a name to name, a
// revealed tutor target): their identities belong in the menu whatever zone they are in.
static std::vector<Entity> public_choice_cards(const std::vector<LegalAction> &actions) {
    std::vector<Entity> out;
    for (const LegalAction &la : actions) {
        if (!la.card_is_public) continue;
        for (Entity e : {la.source_entity, la.target_entity})
            if (e != 0) out.push_back(e);
    }
    return out;
}

// The scramble check of one seat's frame (`known`: the frame with its k_* tables, for
// --selfcheck-featurize).
static void check_scramble(Zone::Ownership viewer, const std::vector<LegalAction> &actions, Zone::Ownership decider,
    const std::vector<ObsEvent> &events, const std::vector<Entity> &keep, const std::string &frame,
    const std::string &known, bool terminal) {
    std::string scrambled;
    {
        ScrambledIdentities scramble(viewer, keep);
        scrambled = encode_state_frame(viewer, actions, decider, events, terminal);
    }
    compare_frames("scramble", viewer, frame, scrambled);
    selfcheck_featurize_compare("scramble", viewer, known, scrambled);
}

void selfcheck_state_event(Zone::Ownership viewer, const ObsEvent &built, const ObsEvent &scrambled) {
    ++stats.events;
    const std::string a = encode_events_frame(viewer, {built});
    const std::string b = encode_events_frame(viewer, {scrambled});
    if (a != b) report("scramble", viewer, "an event as it is built: " + describe_difference(a, b));
}

// Permutes everything hidden from `viewer` (a seat), keeping every live reveal window fixed:
// the opponent's hidden hand, library and sideboard cards are dealt at random among those cards'
// places (zone and library position), the viewer's own hidden library cards among their
// positions, and then the identities (CardData) of every card hidden from the viewer, per owner,
// are shuffled among them (a card in a window shown only to the other player keeps its place
// but not its identity; a face-down object stays where it is, as the objects that refer to it
// expect, with another identity). Owners, zone sizes, identity stamps and handles stay as they
// were. `keep` cards are left alone.
static void permute_hidden(Zone::Ownership viewer, const std::vector<Entity> &keep, std::mt19937 &gen, Permutation &p) {
    const Zone::Ownership opp = opponent_of(viewer);
    std::vector<Entity> dealt, own;
    std::vector<Entity> identities[3];
    for (Entity e : zoned_entities()) {
        if (!global_coordinator.entity_has_component<CardData>(e) || !hidden_from(e, viewer)) continue;
        if (std::find(keep.begin(), keep.end(), e) != keep.end()) continue;
        const Zone &z = global_coordinator.GetComponent<Zone>(e);
        if (!is_seat(z.owner)) continue;
        const bool hidden_zone =
            z.location == Zone::HAND || z.location == Zone::LIBRARY || z.location == Zone::SIDEBOARD;
        if (hidden_zone || is_face_down(e)) identities[z.owner].push_back(e);
        if (!hidden_zone || is_face_down(e) || in_window(e, z, viewer, true)) continue;
        if (z.owner == opp)
            dealt.push_back(e);
        else if (z.location == Zone::LIBRARY)
            own.push_back(e);
    }
    std::vector<Zone> places;
    for (Entity e : dealt) {
        p.zones.push_back({e, global_coordinator.GetComponent<Zone>(e)});
        places.push_back(p.zones.back().second);
    }
    stable_shuffle(places, gen);
    for (size_t i = 0; i < dealt.size(); ++i) {
        Zone &z = global_coordinator.GetComponent<Zone>(dealt[i]);
        z.location = places[i].location;
        z.distance_from_top = places[i].distance_from_top;
    }
    std::vector<size_t> positions;
    for (Entity e : own) {
        p.zones.push_back({e, global_coordinator.GetComponent<Zone>(e)});
        positions.push_back(p.zones.back().second.distance_from_top);
    }
    stable_shuffle(positions, gen);
    for (size_t i = 0; i < own.size(); ++i)
        global_coordinator.GetComponent<Zone>(own[i]).distance_from_top = positions[i];
    for (const std::vector<Entity> &pool : identities) {
        std::vector<size_t> order(pool.size());
        for (size_t i = 0; i < order.size(); ++i) order[i] = i;
        stable_shuffle(order, gen);
        const size_t base = p.holders.size();
        for (size_t i = 0; i < pool.size(); ++i) {
            p.holders.push_back(pool[i]);
            p.from.push_back(base + order[i]);
        }
    }
    permute_identities(p.holders, p.from);
}

static void undo_permutation(Permutation &p) {
    permute_identities(p.holders, inverse(p.from));
    for (const auto &kv : p.zones) global_coordinator.GetComponent<Zone>(kv.first) = kv.second;
    p = Permutation{};
}

// The permutation check of one seat's frame (`known`: with its k_* tables, for
// --selfcheck-featurize). The seat's handle table is put back as well: a permutation that changed
// what the seat can identify would retire handles (and show as a difference).
static void check_permutation(Zone::Ownership viewer, const std::vector<LegalAction> &actions, Zone::Ownership decider,
    const std::vector<ObsEvent> &events, const std::vector<Entity> &keep, const std::string &frame,
    const std::string &known) {
    ++stats.permutations;
    std::mt19937 gen(static_cast<uint32_t>(0x5e1fc4ecu ^ (stats.decisions * 2654435761u) ^ viewer));
    const Game::HandleTable table = cur_game.handle_tables[HandleMove::slot(viewer)];
    Permutation p;
    permute_hidden(viewer, keep, gen, p);
    const std::string permuted = encode_state_frame(viewer, actions, decider, events);
    undo_permutation(p);
    cur_game.handle_tables[HandleMove::slot(viewer)] = table;
    compare_frames("permutation", viewer, frame, permuted);
    selfcheck_featurize_compare("permutation", viewer, known, permuted);
}

// ── Snapshot check ────────────────────────────────────────────────────────────────────────────

// Records the decision whose state SAVED_SLOT now holds.
static void start_snapshot_check(
    const std::vector<LegalAction> &actions, Zone::Ownership decider, const std::string frames[3]) {
    snap.active = true;
    snap.saved_at = stats.decisions;
    snap.game = match_game_number;
    snap.actions = actions;
    snap.decider = decider;
    snap.priority_window = priority_window_open();
    snap.statics = g_active_statics;
    for (int i = 0; i < 3; ++i) snap.frames[i] = frames[i];
}

// At a loop-safe decision at least SNAPSHOT_K decisions after the save: saves the current state,
// restores the saved decision, encodes every viewer's frame there (with that decision's menu,
// decider and priority window, and the events its frames drained) and compares, then restores
// the current state. The restore runs at a loop-safe decision (one re-derived from the restored
// data, snapshot.h), and the state put back is the one just saved, so play goes on unchanged.
// Both restores are exact: the continuous-effects registry is put back from copies instead of
// re-derived (snapshot_restore_exact), because at a decision in the middle of a flow the
// characteristics the engine last derived can lag the state (they are re-derived at each
// state-based pass) and a re-derivation would change them.
static void finish_snapshot_check() {
    ++stats.snapshots;
    const bool window = priority_window_open();
    const std::vector<ActiveStatic> statics = g_active_statics;
    snapshot_save(RESUME_SLOT);
    snapshot_restore_exact(SAVED_SLOT);
    selfcheck_knowledge_restored();
    g_active_statics = snap.statics;
    set_priority_window_open(snap.priority_window);
    std::string frames[3];
    for (Zone::Ownership viewer : VIEWERS)
        frames[viewer_index(viewer)] = with_knowledge(viewer,
            encode_state_frame(viewer, snap.actions, snap.decider, take_obs_events(viewer, ObsConsumer::SELFCHECK)));
    set_priority_window_open(window);
    snapshot_restore_exact(RESUME_SLOT);
    g_active_statics = statics;
    for (Zone::Ownership viewer : VIEWERS)
        compare_frames("snapshot", viewer, snap.frames[viewer_index(viewer)], frames[viewer_index(viewer)]);
    snap = SnapshotCheck{};
}

// ── Entry points ──────────────────────────────────────────────────────────────────────────────

void selfcheck_state_decision(const std::vector<LegalAction> &actions) {
    if (!selfcheck_state_enabled()) return;
    ++stats.decisions;
    snapshot_set_quiet(true);
    const bool sampled = stats.decisions % static_cast<size_t>(std::max(1, selfcheck_state_sample)) == 0;
    // A snapshot is saved and restored only at a loop-safe decision (the state is all in cur_game
    // and the ECS, snapshot.h), never between games.
    const bool restorable = snapshot_loop_safe() && !sideboard_phase;
    if (snap.active && (snap.game != match_game_number || !snapshot_slot_live(SAVED_SLOT))) snap = SnapshotCheck{};
    const bool start = sampled && restorable && !snap.active;
    // The match frames first, so that a snapshot saved at the first decision holds the knowledge
    // instances they start.
    check_match_frames();
    if (start) {
        snapshot_save(SAVED_SLOT);
        selfcheck_knowledge_saved();
    }

    const Zone::Ownership decider = rmstate_deciding_seat();
    const std::vector<Entity> keep = public_choice_cards(actions);
    std::string frames[3];
    for (Zone::Ownership viewer : VIEWERS) {
        const int i = viewer_index(viewer);
        const std::vector<ObsEvent> events = take_obs_events(viewer, ObsConsumer::SELFCHECK);
        // The leak checks compare the frame as encoded, before its knowledge tables: those are a
        // function of the knowledge instance and the frame's bytes alone, so equal bytes give
        // equal tables, and the instance takes each real frame exactly once.
        const std::string plain = encode_state_frame(viewer, actions, decider, events);
        frames[i] = with_knowledge(viewer, plain);
        const bool gets_menu = !is_seat(viewer) || viewer == decider;
        check_frame(viewer, frames[i], gets_menu ? actions.size() : 0);
        if (!is_seat(viewer)) continue;
        selfcheck_featurize_seat_frame(viewer, frames[i], viewer == decider);
        check_scramble(viewer, actions, decider, events, keep, plain, frames[i], false);
        if (sampled) check_permutation(viewer, actions, decider, events, keep, plain, frames[i]);
    }
    selfcheck_featurize_omniscient(frames[viewer_index(Zone::UNKNOWN)]);
    selfcheck_knowledge_decision(frames[viewer_index(Zone::PLAYER_A)], frames[viewer_index(Zone::PLAYER_B)]);
    if (start)
        start_snapshot_check(actions, decider, frames);
    else if (snap.active && restorable && stats.decisions - snap.saved_at >= SNAPSHOT_K)
        finish_snapshot_check();
}

void selfcheck_state_match_over() {
    if (!selfcheck_state_enabled()) return;
    snap = SnapshotCheck{};
    check_match_frames();
    for (Zone::Ownership viewer : VIEWERS) {
        const std::vector<ObsEvent> events = take_obs_events(viewer, ObsConsumer::SELFCHECK);
        const std::string frame = encode_state_frame(viewer, {}, Zone::UNKNOWN, events, true);
        const std::string known = with_knowledge(viewer, frame);
        check_frame(viewer, known, 0);
        if (!is_seat(viewer)) continue;
        selfcheck_featurize_seat_frame(viewer, known, false);
        check_scramble(viewer, {}, Zone::UNKNOWN, events, {}, frame, known, true);
    }
    std::fflush(stdout);
    std::fprintf(stderr,
        "SELFCHECK-STATE: decisions=%zu frames=%zu events=%zu permutations=%zu snapshots=%zu errors=%zu\n",
        stats.decisions, stats.frames, stats.events, stats.permutations, stats.snapshots, stats.errors);
    std::fflush(stderr);
    selfcheck_knowledge_match_over();
    selfcheck_featurize_match_over();
}
