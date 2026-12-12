#include "game_driver.h"

#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>
#include <unordered_set>
#include <vector>

#include "action_processor.h"
#include "agents/driver.h"
#include "agents/teacher.h"
#include "agents/trajectory.h"
#include "card_db.h"
#include "companion.h"
#include "classes/deck.h"
#include "classes/deck_state.h"
#include "classes/game.h"
#include "classes/match_context.h"
#include "choice_labels.h"
#include "cli_output.h"
#include "components/ability.h"
#include "components/carddata.h"
#include "components/creature.h"
#include "components/damage.h"
#include "components/effect.h"
#include "components/entry_info.h"
#include "components/face_down_card.h"
#include "components/permanent.h"
#include "components/player.h"
#include "components/prepared_copy.h"
#include "components/spell.h"
#include "components/token.h"
#include "components/zone.h"
#include "ecs/coordinator.h"
#include "error.h"
#include "queries/characteristics.h"
#include "queries/players.h"
#include "queries/visibility.h"
#include "queries/zones.h"
#include "input_logger.h"
#include "random_script.h"
#include "snapshot.h"
#include "state_format/events.h"
#include "state_format/stream.h"
#include "systems/orderer.h"
#include "systems/stack_manager.h"
#include "systems/state_manager.h"
#include "resolution.h"

// Per-game seed for a bo3 game: the match seed plus the game's index.
static unsigned int match_game_seed(const MatchContext &ctx);
// MATCH_RESULT line for a conceded match (CR 104.3a): the conceder's opponent
// wins, reported with the games actually played so the score still reads true.
static void print_match_concede_result(const MatchContext &ctx);
static int sideboard_copy_ordinal(size_t copies);
// The largest sideboard option ordinal (sideboard_copy_ordinal).
static constexpr int SIDEBOARD_ORDINAL_MAX = 63;
// Completed swaps per sideboarding player in machine mode (run_sideboard_phase).
static constexpr int SIDEBOARD_SWAP_CAP = 15;
// The widest sideboarding menu run_sideboard_phase may emit (fatal past it).
static constexpr size_t SIDEBOARD_MENU_LIMIT = 64;
static void deck_move_one_copy(std::vector<std::pair<size_t, std::string>> &from,
                               std::vector<std::pair<size_t, std::string>> &to,
                               size_t from_idx);

// ── Pregame gate (Family F): mulligans + opening-hand actions as loop-top
// decisions. One stage step (≤1 decision) per main-loop iteration; all state
// lives in cur_game.pregame (snapshot-covered), so a RESTORE targeting any
// pregame decision re-derives it at the gate.
static void run_pregame_step(EcsSystems &sys, const Deck &deck_a, const Deck &deck_b);
static void post_restore_recompute_statics();
static void pregame_mull_decide(EcsSystems &sys);
static void pregame_mull_bottom(EcsSystems &sys);
static void pregame_fiat_setup(EcsSystems &sys, const Deck &deck_a, const Deck &deck_b);
static void pregame_opening_actions(EcsSystems &sys);
static int pregame_ask(std::vector<LegalAction> &actions);
static void log_mull_decision(Zone::Ownership owner, bool kept, int mulls);
static bool reenter_suspended_resolution(EcsSystems &sys);
static void discard_conceded_game_suspensions();
static Deck deck_with_presets(const Deck &deck, Zone::Ownership owner);
// The test-harness presets set up the position a run starts from: its first game alone.
static bool presets_apply_to_this_game();
// The zone presets, placed.
static void place_zone_presets(EcsSystems &sys, Game::PregameState &pg);
static std::vector<std::string> padded_library(
    const std::vector<std::string> &hand, const std::vector<std::string> &library);
static std::string deck_line_name(const std::string &card);
static std::string sideboard_card_label(const std::string &deck_name);
[[noreturn]] static void end_run_without_result(const std::string &line);

std::string RESOURCE_DIR;
Coordinator global_coordinator = Coordinator();
Deck DEFAULT_DECK_ONE;
Deck DEFAULT_DECK_TWO;
Game cur_game;
bool has_human_player = false;
bool human_player_is_a = false;
bool human_seat[2] = {false, false};
// Narrative spectator: pins game_log_private output to one player's view even
// when both seats are driven over the machine protocol (the TUI play mode wants
// one-sided narrative without routing input through the human-keyboard path).
bool log_viewer_set = false;
Zone::Ownership log_viewer_owner = Zone::UNKNOWN;

std::string replay_file_path;
bool replay_mode = false;
bool machine_mode = false;
std::string deck_a_name = "delver";
std::string deck_b_name = "delver";
bool seed_override = false;
unsigned int seed_value = 0;
bool no_shuffle = false;
// --offer-cancel: every cast-time and activation-time prompt also offers "Cancel", which reverses
// the proposal (CR 733.1). A testing aid for the rewind; off by default, so the machine action
// space is unchanged.
bool offer_cast_cancel = false;
// auto-mana (on unless --no-auto-mana), match-wide for every consumer: ordinary mana abilities stay
// off the priority menu, the greedy payer (auto_pay_mana) pays the part of a cost the pool doesn't
// cover, and hybrid pips resolve to the first payable assignment. Off, every mana ability is
// offered at priority and costs are paid through the interactive payment loop
// (pay_mana_cost). Recorded in the RMLOG header.
bool auto_mana = true;
bool narrative_mode = false;
bool bo3_mode = false;
// Machine mode writes no decision log unless --log-decisions is passed (training
// runs millions of episodes). CLI/interactive games always log — it's their save-game.
bool log_decisions_flag = false;
// --decision-log FILE: the decision log's path (implies --log-decisions); empty = the default,
// resources/logs/game_<seed>.log.
std::string decision_log_path;
// --trace-visibility: narrate every reveal window as it opens and closes (VISIBILITY: lines,
// src/queries/visibility.cpp). A debugging aid; off by default, so no output changes.
bool trace_visibility = false;
// --trace-handles: print every viewer's handle table at each decision and narrate each handle
// as it is issued, linked and retired (HANDLES: / HANDLE: lines, src/state_format/handles.cpp).
// A debugging aid; off by default, so no output changes.
bool trace_handles = false;
// --trace-events: narrate every observation event as it is queued, per viewer (EVENT: lines,
// src/state_format/events.cpp). A debugging aid; off by default, so no output changes.
bool trace_events = false;
// --closed-decklist: each seat's state-format frames carry only its own registered list
// (docs/state_format.md decision 11). Recorded in the RMLOG header.
bool closed_decklist = false;
// --imported A|B: the game is a recorded human game whose named seat's hidden information was
// recorded and whose other seat's was inferred by the converter (0 = A, 1 = B; -1 = not imported).
// Changes no play and no frame; recorded in the RMLOG header, written into every trajectory episode,
// and it refuses --trajectory-omniscient (agents/trajectory.h) and --actor.
int imported_seat = -1;
// --rmstate-dump FILE: every viewer's state-format frames are written to FILE at each decision
// (state_format/dump.h); empty = off.
std::string rmstate_dump_path;
// --rmstate-card-scripts: every CARDS frame carries each card's raw script text in its front-face
// row's `script` column, and each token's in its row (state_format/encode.cpp); off = empty.
bool rmstate_card_scripts = false;
// --state-dump json: every frame --rmstate-dump writes is also rendered as a JSON line into
// FILE.jsonl, and --rmstate-read prints its stream as JSON lines (state_format/json.h).
bool state_dump_json = false;
// --rmstate-read FILE: decode, re-encode and compare an RMSTATE stream instead of playing
// (state_format/recode.h); empty = off.
std::string rmstate_read_path;
// --knowledge-a / --knowledge-b off|expert: each seat's knowledge sidecar level (an
// rmstate::KnowledgeLevel value: 0 off, 1 expert), which only sets the k_* tables of that seat's
// RMSTATE frames (state_format/knowledge_feed.h); play is the same.
int knowledge_level_a = 1;
int knowledge_level_b = 1;
// --selfcheck-state: the state format's self-checks run at every decision (state_format/selfcheck.h);
// failures print ERROR: lines. Play, the RNG and the frames are the same with or without it.
bool selfcheck_state = false;
// --selfcheck-state-sample N: the sampled self-checks (permutation leak, snapshot) start at every
// Nth decision.
int selfcheck_state_sample = 8;
// --selfcheck-knowledge (implies --selfcheck-state): the knowledge sidecar's k_* tables are checked
// against the true world at every decision (state_format/selfcheck_knowledge.h).
bool selfcheck_knowledge = false;
std::vector<std::string> battlefield_a_cards;
std::vector<std::string> battlefield_b_cards;
std::vector<std::string> face_down_a_cards;
std::vector<std::string> face_down_b_cards;
std::vector<std::string> graveyard_a_cards;
std::vector<std::string> graveyard_b_cards;
std::vector<std::string> exile_a_cards;
std::vector<std::string> exile_b_cards;
std::vector<std::string> sideboard_a_cards;
std::vector<std::string> sideboard_b_cards;
// Test-harness starting-life overrides (-1 = use the normal 20). Let scenarios exercise
// life-payment costs (fetch lands, Toxic Deluge, phyrexian mana) at a chosen life total.
int life_a_override = -1;
int life_b_override = -1;
// --hand-a / --hand-b and --library-a / --library-b: a seat's stacked deck (load_launch_deck).
std::vector<std::string> hand_a_cards;
std::vector<std::string> hand_b_cards;
std::vector<std::string> library_a_cards;
std::vector<std::string> library_b_cards;
// --max-decisions N: the run stops at decision N + 1 (end_run_at_decision_cap); -1 = no cap.
long max_decisions = -1;
// --max-game-decisions N: a game stops at its decision N + 1 (cap_current_game); -1 = no cap.
long max_game_decisions = -1;
// --agent-a / --agent-b: a seat's in-process agent spec (agents/agent.h); empty = none.
std::string agent_a_spec;
std::string agent_b_spec;
// --play / --actions: one global script for both seats (agents/driver.h).
bool play_script_given = false;
std::string play_script_specs;
bool actions_script_given = false;
std::string actions_script;
// --trace-decisions: the board and menu of every decision on the game log (agents/trace.h).
bool trace_decisions = false;
// --featurize-seats: featurize every in-process agent seat's decision (agents/driver.h).
bool featurize_seats = false;
// --game-seed N: the engine seed is the drivers' engine seed of game seed N
// (agents/game_seed.h), and the agents' shared generator is seeded with N.
bool game_seed_given = false;
uint64_t game_seed_value = 0;
// --check-decks [--check-decks-dir DIR ...]: check the decks instead of playing (deck_check.h).
bool check_decks_flag = false;
std::vector<std::string> check_decks_dirs;

// match state (accessible for state serialization)
int match_game_number = -1;  // -1 = single game, 0-2 = bo3 game index
int match_wins_a = 0;
int match_wins_b = 0;
bool sideboard_phase = false;
Zone::Ownership sideboard_phase_player = Zone::UNKNOWN;
// The phase state currently being driven (null outside the phase). The serializer
// reads the progress scalars straight off it rather than off mirror globals, so
// they can never drift from the phase's own bookkeeping. Points into g_match_ctx,
// which is a global object — a match restore assigns into it rather than moving
// it, so the pointer stays valid across a sideboard-rooted rollback.
const SideboardPhaseState *sideboard_phase_state = nullptr;

// The whole bo3 match's between-game state in one snapshottable value struct.
// play_bo3_match dispatches over its `stage`; the legacy globals above remain
// authoritative-in-sync (the state format and input_logger read them). Exposed (Stage 2)
// so the match-scoped game snapshot can capture/restore it across init_ecs().
MatchContext g_match_ctx;

// Incremented each init_ecs(); the snapshot captures its value so a restore can
// tell a card_db.clear()+reload happened across the rollback (see game_driver.h).
uint64_t g_card_db_generation = 0;

// ── Concession (CR 104.3a) — see game_driver.h for the contract ─────────────
// Armed by concede_current_game(); consumed by InputLogger::get_input, which
// hands back choice 0 at every decision below the concede until the main loop
// exits on the already-decided game.
static bool g_concede_unwinding = false;
static int g_concede_unwind_count = 0;
// A runaway unwind (a menu family that never terminates under repeated
// first-choice selection) would silently auto-play forever; cap it loudly.
static const int CONCEDE_UNWIND_CAP = 10000;
// Latched by CONCEDE_MATCH until the match ends (reset per match).
static bool g_match_conceded = false;
static Zone::Ownership g_match_conceder = Zone::UNKNOWN;

// The per-game decision cap (cap_current_game): the current game was stopped by it, and the
// match stops after it (reset per match).
static bool g_game_capped = false;
static bool g_match_capped = false;

// Set whenever a concession sentinel is read at a decision (in
// concede_current_game). run_sideboard_phase queries it so the choice-0 the
// concession hands back is treated as a safe no-op there rather than as a real
// sideboard menu pick — while the deck is off-size (mid-swap), index 0 is a
// genuine swap, not Done. Query-and-clear.
static bool g_concede_read_this_decision = false;

bool concede_unwind_pending() { return g_concede_unwinding; }

bool concede_read_this_decision() {
    bool v = g_concede_read_this_decision;
    g_concede_read_this_decision = false;
    return v;
}

void concede_clear_read_flag() { g_concede_read_this_decision = false; }

int concede_unwind_choice() {
    if (++g_concede_unwind_count > CONCEDE_UNWIND_CAP) {
        fatal_error("concede: cooperative unwind exceeded " +
                    std::to_string(CONCEDE_UNWIND_CAP) +
                    " decisions without reaching the main loop");
    }
    return 0;
}

void concede_reset_unwind() {
    g_concede_unwinding = false;
    g_concede_unwind_count = 0;
}

bool match_conceded() { return g_match_conceded; }
Zone::Ownership match_conceder() { return g_match_conceder; }

void concede_current_game(Zone::Ownership conceder, bool whole_match) {
    // Flag this read so the sideboard phase can tell a handed-back choice 0
    // apart from a real menu index 0 (see run_sideboard_phase).
    g_concede_read_this_decision = true;
    if (conceder != Zone::PLAYER_A && conceder != Zone::PLAYER_B) {
        // Guard rail: no seat owns this decision (should be unreachable — every
        // decision is read with priority, or the sideboard player, seated).
        non_fatal_error("concede: no player owns the pending decision — ignored");
        return;
    }
    if (whole_match) {
        // Latched even with no live game (a concede during the between-games
        // sideboard phase still ends the match).
        g_match_conceded = true;
        g_match_conceder = conceder;
        game_log("%s concedes the match.\n", player_name(conceder).c_str());
    } else {
        game_log("%s concedes.\n", player_name(conceder).c_str());
    }
    // Guard rail: nothing to concede when no game is live — the game is already
    // decided (a parked prompt draining under an ended game) or we are between
    // games. The match latch above still stands; the caller treats the sentinel
    // as choice 0 for the decision at hand.
    if (cur_game.ended) {
        game_log("(no live game to concede)\n");
        return;
    }
    cur_game.player_loses(conceder, player_name(conceder) + " concedes");
    g_concede_unwinding = true;
    g_concede_unwind_count = 0;
}

void cap_current_game(size_t game_decisions) {
    g_game_capped = true;
    g_match_capped = true;
    cur_game.end_game_at_cap("Decision cap: " + std::to_string(game_decisions) + " decisions (--max-game-decisions)");
    g_concede_unwinding = true;
    g_concede_unwind_count = 0;
}

bool game_capped() {
    return g_game_capped;
}

void reset_match_state() {
    match_game_number = -1;
    match_wins_a = 0;
    match_wins_b = 0;
    g_match_conceded = false;
    g_match_conceder = Zone::UNKNOWN;
    g_match_capped = false;
    deck_state_reset();
}

void report_game_end(int game_number, int winner) {
    agents_game_end();
    if (g_game_capped) {
        std::fflush(stdout);
        std::printf("GAME_CAP: %d stopped after %ld decisions (--max-game-decisions; no result)\n", game_number,
            max_game_decisions);
        std::fflush(stdout);
    } else {
        print_game_result(game_number, winner);
    }
    trajectory_game_end(winner);
}

// The conceded game's suspended state (CR 104.3a: the conceder leaves the game
// at once, so nothing it had in flight continues): the parked query, the
// resolution frame, every flow continuation that can park one, and an
// unfinished pregame. The game is over; dropping them lets the decision loop
// exit with nothing parked.
static void discard_conceded_game_suspensions() {
    cur_game.pending = Game::PendingDecisions();
    cur_game.resolution = ResolutionFrame();
    cur_game.pregame.stage = Game::PregameState::DONE;
}

// True while play_single_game's decision loop is running. Blocking fallbacks
// gate on it: a prompt fired OUTSIDE the loop has no loop top to suspend to,
// so it must block inline. Since the pregame gate (Batch 13) the whole pregame
// — including the preplaced-preset SBE pass — runs INSIDE the loop, so those
// fallbacks are defensive only.
static bool g_in_main_loop = false;
bool in_main_loop() { return g_in_main_loop; }

// Set around the main loop's priority-decision emission (see priority_window_open
// in game_driver.h).
static bool g_priority_window_open = false;
bool priority_window_open() { return g_priority_window_open; }
void set_priority_window_open(bool open) { g_priority_window_open = open; }

// The StateManager the post-restore hook recomputes through; rebound by every
// init_ecs so the hook always targets the current game's system instance.
static std::shared_ptr<StateManager> g_hook_state_manager;

static void post_restore_recompute_statics() {
    if (g_hook_state_manager) g_hook_state_manager->apply_continuous_effects(cur_game);
}

EcsSystems init_ecs() {
    card_db.clear();
    ++g_card_db_generation;
    global_coordinator.Init();
    global_coordinator.RegisterComponent<Ability>();
    global_coordinator.RegisterComponent<CardData>();
    global_coordinator.RegisterComponent<Creature>();
    global_coordinator.RegisterComponent<Damage>();
    global_coordinator.RegisterComponent<Permanent>();
    global_coordinator.RegisterComponent<Player>();
    global_coordinator.RegisterComponent<Spell>();
    global_coordinator.RegisterComponent<Zone>();
    global_coordinator.RegisterComponent<Token>();
    global_coordinator.RegisterComponent<EntryInfo>();
    global_coordinator.RegisterComponent<PreparedCopy>();
    global_coordinator.RegisterComponent<FaceDownCard>();

    auto orderer = global_coordinator.RegisterSystem<Orderer>();
    auto state_manager = global_coordinator.RegisterSystem<StateManager>();
    auto stack_manager = global_coordinator.RegisterSystem<StackManager>();
    Orderer::init();
    StateManager::init();
    StackManager::init();
    bind_zoned_entities(orderer->mEntities);

    // A snapshot restore must re-derive the rule-613 derived state
    // (g_active_statics) before a restored parked decision resumes — the parked
    // re-emission path deliberately runs no SBE pass, so without this the resumed
    // cast/payment reads the PREVIOUS simulation's statics (see snapshot.h).
    g_hook_state_manager = state_manager;
    snapshot_set_post_restore_hook(post_restore_recompute_statics);

    return {orderer, state_manager, stack_manager};
}

// Returns winner: Zone::PLAYER_A (1) or Zone::PLAYER_B (2), or Zone::UNKNOWN (0) for a draw
int play_single_game(EcsSystems &sys, const Deck &deck_a, const Deck &deck_b,
                     bool player_a_goes_first, unsigned int seed) {
    // A snapshot from a previous game of the match must never be restorable
    // into this game's fresh ECS — UNLESS a match-scoped snapshot is live: a
    // sideboard-rooted search sim rolls forward into THIS game precisely to search,
    // and dropping its snapshot here would strand the rollback. The guard keeps
    // the original invariant for ordinary game starts (no match snapshot live).
    if (!snapshot_any_match_scope_live()) snapshot_release_all();
    // A concession belongs to the game it was made in: never carry its unwind
    // latch into this game (the previous game of a bo3 may have ended on one).
    concede_reset_unwind();
    g_game_capped = false;
    InputLogger::instance().begin_game();
    // Decklist stores for the state serializer (see deck_state.h for why there
    // are two). The REGISTERED list is what the opponent sees, so it is captured
    // ONCE per match, from the pre-board Deck structs: match_game_number is -1
    // for a single game and 0 for game 1 of a bo3, and 1/2 for the post-board
    // games — so this guard freezes it exactly at the registered 75. Without the
    // guard, game 2+ would refresh it from the already-sideboarded structs and
    // hand each player their opponent's entire board plan.
    if (match_game_number <= 0) {
        deck_state_set_registered(Zone::PLAYER_A, deck_with_presets(deck_a, Zone::PLAYER_A));
        deck_state_set_registered(Zone::PLAYER_B, deck_with_presets(deck_b, Zone::PLAYER_B));
    }
    // The LIVE list is each player's own current configuration, so it DOES track
    // the post-sideboard structs and is refreshed every game.
    deck_state_set_live(Zone::PLAYER_A, deck_a);
    deck_state_set_live(Zone::PLAYER_B, deck_b);
    // The observation events' queues and seq counters run for the whole match (events.h).
    ObsEventState obs_events = obs_events_for_next_game();
    cur_game = Game(seed);
    cur_game.obs_events = std::move(obs_events);
    random_script_begin_game(match_game_number < 0 ? 1 : match_game_number + 1);
    cur_game.generate_players(deck_a, deck_b);
    // Apply starting-life overrides (test harness --life-a/--life-b) before any play.
    if (life_a_override >= 0 && presets_apply_to_this_game())
        global_coordinator.GetComponent<Player>(cur_game.player_a_entity).life_total = life_a_override;
    if (life_b_override >= 0 && presets_apply_to_this_game())
        global_coordinator.GetComponent<Player>(cur_game.player_b_entity).life_total = life_b_override;
    sys.orderer->generate_libraries(deck_a, deck_b);
    obs_game_start(player_a_goes_first);
    trajectory_game_start(player_a_goes_first, seed);

    // Pre-game section header: mulligans, test-harness fiat setup, and the CR 103.6b
    // opening-hand actions all print under PREGAME, before the first turn header.
    cli_print_pregame_header();
    sys.orderer->draw_hands();
    // The pregame itself (mulligans → fiat setup → opening-hand actions → the
    // first-turn seat init) runs as loop-top decisions via the pregame gate in
    // the main loop below (Family F): initialize the stage machine here; the
    // first loop iterations drive it to DONE before the first turn header.
    cur_game.pregame.stage = Game::PregameState::MULL_DECIDE;
    cur_game.pregame.a_goes_first = player_a_goes_first;

    size_t prev_turn = (size_t)-1;
    g_in_main_loop = true;
    // Loop while the game is live — or while a suspended resolution / parked
    // query is still in flight even though the game is already decided: a
    // resolving effect can end the game mid-resolution (Orderer::draw sets
    // `ended` the instant a player draws from an empty library) and then park
    // a later prompt of the SAME resolution (Brainstorm's put-back after the
    // fatal draw). The old blocking prompt ran to completion under the
    // already-decided game; the suspended form must too — the pending branch
    // emits it, the resume finishes the resolution, and the in-body `ended`
    // checks then break with the frame cleared (satisfying the guard below).
    // Likewise a live pregame stage keeps the loop running even under an
    // already-decided game (a preset scenario — --life-a 0, a mulligan redraw
    // off an empty stacked library — can set `ended` mid-pregame): the old
    // synchronous pregame block always ran to completion regardless, so the
    // gate-driven one must too.
    while (!cur_game.ended || cur_game.pending.query.active || cur_game.resolution.active ||
           cur_game.pregame.stage != Game::PregameState::DONE) {
        // A concession ended the game: whatever decision it was read at (a
        // parked query, a pregame step, a priority window, a prompt below the
        // loop that the unwind carried back here), the game's suspended state is
        // discarded and the loop exits — no parked prompt of the conceded game
        // is answered or resumed, but for a mid-payment prompt: the payment it
        // belongs to runs out on first choices, and what follows it is discarded.
        if (cur_game.ended && concede_unwind_pending() &&
            !(cur_game.pending.query.active && cur_game.pending.query.mid_payment)) {
            discard_conceded_game_suspensions();
            break;
        }
        // Set by the RESOLUTION dispatch below when a resumed resolution ran to
        // completion inside its direct advance_step call: skip straight to the
        // post-resolution half of the iteration (the post-advance SBE + legal
        // actions) — exactly where today's single-call flow stands after
        // advance_step returns false. Turn-based actions / mandatory choices /
        // the pre-advance SBE already ran when the resolution first began, and
        // SBAs never apply mid-resolution.
        bool resolution_just_completed = false;
        // A suspended decision (pending_query.h) is emitted here — the FIRST
        // thing each iteration, before the turn header and before turn-based
        // actions / mandatory choices / SBE run (a suspended trigger placement
        // or combat sub-prompt must not let combat damage run underneath it).
        // The stored menu is re-emitted verbatim; loop-safe (snapshot.h).
        if (cur_game.pending.query.active) {
            PendingQuery &pq = cur_game.pending.query;
            if (!pq.answered) {
                if (cur_game.priority.player_a_has_priority != pq.chooser_is_a)
                    fatal_error("pending query: priority is not at the chooser");
                // Reset the pending-decision baseline to the arm-time value (0:
                // every family arms from a loop-top-driven flow with no ambient
                // pending decision). A SNAPSHOT at this decision is captured
                // while the scope below holds pending.decision_source =
                // pq.decision_source, so a RESTORE re-enters with that value
                // still set — without the reset the recreated scope would
                // capture it as its prev and leak it past the answer, desyncing
                // the restored line's next observation from the natural one
                // (the same hazard run_sideboard_phase documents). No-op on the
                // natural line.
                cur_game.pending.decision_source = 0;
                PendingDecisionScope pending(pq.decision_source);
                snapshot_set_loop_safe(true);
                int choice = InputLogger::instance().get_input(pq.menu);
                snapshot_set_loop_safe(false);
                // A concession read here: the loop top discards the parked query.
                if (concede_unwind_pending() && !pq.mid_payment) continue;
                pq.answer = choice;
                pq.answered = true;
            }
            // Dispatch the latched answer back to the suspended flow. Each tag's
            // resume path lands with its conversion batch.
            switch (pq.tag) {
                case PendingQuery::ATTACK_TARGET:
                case PendingQuery::BLOCK_TARGET:
                    resume_combat_target_choice(cur_game);
                    break;
                case PendingQuery::DAMAGE_ASSIGN:
                    resume_damage_assignment(cur_game, sys.orderer);
                    // The resume may arm the NEXT pick's query (same or next
                    // attacker): loop back so the pending branch emits it before
                    // anything (turn-based actions, SBE) runs underneath it. When
                    // the assignment completes instead, fall through — turn-based
                    // actions find every attacker decided and deal combat damage,
                    // exactly as the single-call flow did.
                    if (cur_game.pending.query.active) continue;
                    break;
                case PendingQuery::ACTIVATION:
                    resume_activation_flow(cur_game, sys.orderer);
                    // The resume may arm the NEXT activation prompt (the
                    // loyalty-X ladder after the X ladder, the target after
                    // the ladders, a secondary-cost pick after the payment):
                    // loop back so the pending branch emits it before anything
                    // (turn-based actions, SBE) runs underneath the half-paid
                    // activation. When the flow completes (mana produced /
                    // ability on the stack) or cancels (payment rewind), fall
                    // through to the normal flow — exactly the next loop
                    // iteration after today's blocking process_action returned.
                    if (cur_game.pending.query.active) continue;
                    break;
                case PendingQuery::SPECIAL_ACTION:
                    resume_special_action(cur_game, sys.orderer);
                    // The resume may arm the payment's next prompt; when the payment completes or
                    // fails, fall through to the normal flow, as for an activation.
                    if (cur_game.pending.query.active) continue;
                    break;
                case PendingQuery::CAST:
                    resume_cast_flow(cur_game, sys.orderer);
                    // The resume may arm the NEXT cast prompt (the following
                    // kicker/phyrexian pip, the X ladder, the gift y/n, ...):
                    // loop back so the pending branch emits it before anything
                    // (turn-based actions, SBE) runs underneath the half-cast
                    // spell. When the flow completes (spell on the stack +
                    // take_action) or cancels (payment rewind), fall through to
                    // the normal flow — exactly the next loop iteration after
                    // today's blocking process_action returned.
                    if (cur_game.pending.query.active) continue;
                    // A cast made during a resolution (CR 608.2g,
                    // cast_during_resolution) completed: that resolution
                    // continues, exactly as a resumed RESOLUTION query does.
                    if (cur_game.resolution.active) {
                        if (reenter_suspended_resolution(sys)) continue;
                        resolution_just_completed = true;
                    }
                    break;
                case PendingQuery::TRIGGER_PLACE:
                    resume_trigger_placement(cur_game, sys.orderer);
                    // The resume may park the NEXT placement decision (the next
                    // ordering pick, or a trigger target): loop back so the
                    // pending branch emits it before anything (turn-based
                    // actions, SBE) runs underneath it. When the placement
                    // completes instead, fall through to the normal flow — the
                    // suspended state_based_effects call returned early
                    // mid-contract, and re-running it from the top is a provable
                    // no-op: process_turn_based_actions is idempotent per step
                    // (flag-guarded), the SBA fixpoint re-applies nothing (state
                    // unchanged but for the stack), and the trigger re-scan
                    // drains only the placement's own push_ability_onto_stack
                    // zone-change events, which no trigger matches — the same
                    // (empty) yield today's next SBE call gets from them.
                    if (cur_game.pending.query.active) {
                        if (cur_game.pending.query.answered)
                            fatal_error("trigger placement resume did not consume its latched answer");
                        continue;
                    }
                    break;
                case PendingQuery::TURN_DRAW:
                    resume_pending_draws(cur_game, sys.orderer);
                    // The resume may arm the NEXT draw's dredge question (a
                    // multi-card batch): loop back so the pending branch emits
                    // it before anything runs underneath the half-drawn batch.
                    // When the batch completes, run the step-change epilogue
                    // advance_step deferred at suspension, then fall through
                    // to the normal flow — exactly the next loop iteration
                    // after today's blocking advance_step returned true.
                    if (cur_game.pending.query.active) continue;
                    cur_game.finish_suspended_turn_draw();
                    break;
                case PendingQuery::SBE_LATCHED:
                    // No site resume call — leave the ANSWERED query latched and
                    // fall into the normal flow below. process_turn_based_actions
                    // re-runs idempotently (flag-guarded per step), then
                    // state_based_effects re-runs from scratch on the frozen
                    // state: already-applied SBAs are silent no-ops, the deriving
                    // scan re-finds the identical question (the legend conflict /
                    // the mid-apply ETB choice), and the site's pq_take_latched
                    // consumes the answer in place — skipping its arm-time logs,
                    // which printed at first arrival. Tripwires: pq_take_latched
                    // fatals on a key mismatch (a different question derived
                    // first), and state_based_effects fatals if it settles
                    // without re-deriving the question at all.
                    break;
                case PendingQuery::RESOLUTION: {
                    // What replaced a turn-based draw asked: the draw batch re-enters it.
                    if (cur_game.pending.draw.active) {
                        resume_pending_draws(cur_game, sys.orderer);
                        if (cur_game.pending.query.active) continue;
                        cur_game.finish_suspended_turn_draw();
                        break;
                    }
                    // Suspended again (a follow-up ask armed a new query): loop
                    // back so the pending branch emits it before anything runs.
                    if (reenter_suspended_resolution(sys)) continue;
                    // Completed: fall through to the post-resolution half below.
                    resolution_just_completed = true;
                    break;
                }
                default:
                    fatal_error("pending query dispatch not implemented for tag " +
                                std::to_string(static_cast<int>(pq.tag)));
            }
        }
        // Pregame gate (Family F): while the pregame stage machine is live,
        // each iteration drives exactly one pregame step (at most one decision,
        // emitted loop-safe inside run_pregame_step) and loops — nothing below
        // (turn header, turn-based actions, SBE, advance_step) may run until
        // the pregame completes. Placed AFTER the pending-query branch so a
        // query armed DURING a pregame stage — a preplaced Cavern's ETB
        // choose-type riding SBE_LATCHED, a trigger placement parked by the
        // post-opening-hand SBE — is emitted and dispatched first, with its
        // fall-through landing back here to resume the interrupted stage.
        if (cur_game.pregame.stage != Game::PregameState::DONE) {
            run_pregame_step(sys, deck_a, deck_b);
            continue;
        }
        // The game may already be decided when a drained decision falls
        // through to here — a parked prompt answered under an ended game (the
        // documented Brainstorm-put-back-after-fatal-draw case), or a
        // resolution/advance that ended the game via a "wins the game"
        // effect. Nothing below may run on a finished game — no turn-based
        // actions, no SBE trigger scan, no new decisions (CR 104.1: the game
        // ends immediately) — so exit now.
        if (cur_game.ended) break;

        if (!resolution_just_completed) {
            if ((!InputLogger::instance().is_machine_mode() || narrative_mode) &&
                cur_game.turn_state.turn != prev_turn) {
                cli_print_turn_header(cur_game.turn_state.turn, cur_game.turn_state.player_a_turn);
                prev_turn = cur_game.turn_state.turn;
            }

            sys.state_manager->process_turn_based_actions(cur_game, sys.orderer);
            if (cur_game.is_mandatory_choice_pending()) {
                proc_mandatory_choice(cur_game, sys.orderer);
                continue;
            }
            sys.state_manager->state_based_effects(cur_game, sys.orderer);
            // A trigger placement suspended inside state_based_effects: loop
            // back so the pending branch emits the parked decision before
            // advance_step (or anything else) runs underneath it. Checked
            // BEFORE the game-end break: one SBE call can both observe an
            // already-ended game and park a question (a non-life ending —
            // deck-out, a "wins the game" effect — doesn't stop the trigger
            // scan the way the life SBA's early return does), and breaking
            // with the query parked trips the loop-exit invariant fatal.
            if (decision_suspended()) continue;
            if (cur_game.ended) break;
            if (cur_game.advance_step(sys.stack_manager, sys.orderer)) {
                continue;
            }
        }
        // A mandatory choice armed DURING a resolution — the miracle trigger
        // arming its cast window (CR 702.94a: that cast decision is part of the
        // trigger's resolution, not a later priority action) — must be presented
        // before priority is offered on the post-resolution state. A completed
        // resolution reaches here without re-running the pre-advance check
        // above, and letting the armed flag linger across one priority round
        // breaks snapshot restores: the restored loop-top re-derivation DOES
        // run the pre-advance check, so a search rooted at that priority
        // decision re-derived the miracle prompt instead of its own menu (the
        // az_mcts world-consistency violation).
        if (cur_game.is_mandatory_choice_pending()) {
            proc_mandatory_choice(cur_game, sys.orderer);
            continue;
        }
        // Post-advance SBE: something resolved (or nothing advanced) this
        // iteration — run state-based effects before offering priority. A
        // resolution completed via the RESOLUTION dispatch lands here directly,
        // which is exactly where the single-call flow stood after its
        // advance_step returned false.
        sys.state_manager->state_based_effects(cur_game, sys.orderer);
        // A trigger placement suspended inside the post-advance SBE: loop back
        // so the pending branch emits the parked decision before priority is
        // offered on a half-placed batch. Checked BEFORE the game-end break
        // for the same reason as the pre-advance site: an SBE call may park a
        // question under an already-ended game, and the parked decision must
        // drain before the loop may exit.
        if (decision_suspended()) continue;
        if (cur_game.ended) break;

        // Diagnostic tripwire (stranded-flow hunt): this is a quiescent point —
        // no run_*_flow is on the C++ stack and no query is parked — so every
        // suspended-flow flag must be clear. A flag still set here means some
        // flow path returned without either arming a pending query or clearing
        // its own state; catch it NOW (with the step/turn context) instead of at
        // the game-end invariant check.
        if (!cur_game.pending.query.active &&
            (cur_game.pending.cast.active || cur_game.pending.activation.active ||
             cur_game.pending.special_action.active || cur_game.pending.draw.active)) {
            std::string which;
            if (cur_game.pending.cast.active) which += " pending.cast";
            if (cur_game.pending.activation.active) which += " pending.activation";
            if (cur_game.pending.special_action.active) which += " pending.special_action";
            if (cur_game.pending.draw.active) which += " pending.draw";
            fatal_error("stranded suspended-flow flag at quiescent loop point:" + which +
                        " (turn=" + std::to_string(cur_game.turn_state.turn) +
                        " step=" + std::to_string(static_cast<int>(cur_game.turn_state.step)) + ")");
        }
        auto legal_actions = sys.state_manager->determine_legal_actions(cur_game, sys.orderer, sys.stack_manager);
        // A lone pass is taken here, unasked (InputLogger::get_input takes every other one-row menu).
        if (legal_actions.size() == 1) {
            cur_game.pass_priority();
            continue;
        }

        g_priority_window_open = true;
        // The priority decision is loop-safe: the whole state lives in cur_game +
        // ECS here, and re-entering the loop top on that data re-derives this
        // same decision (the snapshot round-trip CI test proves it byte-for-byte).
        snapshot_set_loop_safe(true);
        int choice = InputLogger::instance().get_input(legal_actions);
        g_priority_window_open = false;
        snapshot_set_loop_safe(false);
        // A concession read here takes no action; the loop top ends the game's loop.
        if (concede_unwind_pending()) continue;
        process_action(legal_actions[static_cast<size_t>(choice)], cur_game, sys.orderer);
    }
    // A real game end must never strand a suspended resolution:
    // the winner is decided by state-based effects, which never run while a
    // resolution is parked, so an active frame/query here is a protocol bug.
    // (A concession discards its game's suspended state at the loop top, so it
    // reaches here with nothing parked too.)
    // Same for a half-finished cast or activation: pending.cast /
    // pending.activation are active only while their query is parked or their
    // run_*_flow is on the stack, never at loop exit. A live pregame stage is
    // equally impossible here — the loop condition keeps running the gate (even
    // under an ended game) until the stage machine reaches DONE. Likewise a
    // turn-draw batch: pending.draw is active only while its query is parked or
    // resume_pending_draws is on the stack (an ended game mid-batch clears it).
    if (cur_game.resolution.active || cur_game.pending.query.active ||
        cur_game.pending.cast.active || cur_game.pending.activation.active ||
        cur_game.pending.special_action.active || cur_game.pending.draw.active ||
        cur_game.pregame.stage != Game::PregameState::DONE) {
        std::string which;
        if (cur_game.resolution.active) which += " resolution";
        if (cur_game.pending.query.active)
            which += " pending.query(tag=" + std::to_string(static_cast<int>(cur_game.pending.query.tag)) + ")";
        if (cur_game.pending.cast.active) which += " pending.cast";
        if (cur_game.pending.activation.active) which += " pending.activation";
        if (cur_game.pending.special_action.active) which += " pending.special_action";
        if (cur_game.pending.draw.active) which += " pending.draw";
        if (cur_game.pregame.stage != Game::PregameState::DONE) which += " pregame";
        fatal_error("game ended with a suspended resolution/pending query still parked:" + which);
    }
    g_in_main_loop = false;
    random_script_end_game();
    // Leave auto-choice mode behind with the game: the between-games sideboard
    // phase and the next game must emit their own queries again.
    concede_reset_unwind();
    reveal_face_down_objects();
    obs_game_end(cur_game.winner);
    // A single game is a whole match (play_bo3_match reports a bo3 match's end).
    if (match_game_number < 0) {
        obs_match_end(
            cur_game.winner, cur_game.winner == Zone::PLAYER_A ? 1 : 0, cur_game.winner == Zone::PLAYER_B ? 1 : 0);
        rmstate_match_over();
        teacher_match_over();
    }
    return cur_game.winner;
}

// Re-enter the suspended resolution DIRECTLY via advance_step, skipping turn-based actions /
// mandatory choices / SBE — SBAs don't apply mid-resolution (CR 704.3 timing), and the whole
// resolution completes inside advance_step calls, so nothing may run between its halves. The
// pass flags are still true (left set at suspension), so advance_step re-enters resolve_top, the
// phased resolve skips to the suspended point, and a pending ask consumes its latched answer.
// Returns true when the resolution suspended again (a follow-up ask armed a new query), false
// when it completed (advance_step reset the pass flags).
static bool reenter_suspended_resolution(EcsSystems &sys) {
    bool advanced = cur_game.advance_step(sys.stack_manager, sys.orderer);
    // Purity tripwire: a resumed resolution must consume the latched answer at the very ask
    // that armed it — a still-answered query means the handler diverged on re-entry.
    if (cur_game.pending.query.active && cur_game.pending.query.answered)
        fatal_error("resolution resume did not consume its latched answer");
    return advanced;
}

// ── Pregame gate stages (Family F) ──────────────────────────────────────────

// Emit one pregame decision from the loop gate. Loop-safe (snapshot.h): the
// decision re-derives from PregameState + the live hands on gate re-entry (the
// sideboard-style re-derivation property).
static int pregame_ask(std::vector<LegalAction> &actions) {
    snapshot_set_loop_safe(true);
    int choice = InputLogger::instance().get_input(actions);
    snapshot_set_loop_safe(false);
    return choice;
}

// Keep/mulligan outcomes are public knowledge (both players see them), so
// log via game_log. On a London-mulligan keep the final hand is 7 minus the
// number of mulligans taken (the rest get bottomed).
static void log_mull_decision(Zone::Ownership owner, bool kept, int mulls) {
    if (kept)
        game_log("%s keeps a %d-card hand.\n", player_name(owner).c_str(), 7 - mulls);
    else
        game_log("%s mulligans.\n", player_name(owner).c_str());
}

// One keep/mulligan decision (CR 103.4). Seat order replicates the old nested
// round loop: CR 103.5 announces each round of decisions in turn order,
// starting player first — that matters in bo3 games 2-3, where the loser of
// the previous game (possibly B) is on the play; always letting A decide first
// handed B a systematic information edge in those games.
static void pregame_mull_decide(EcsSystems &sys) {
    Game::PregameState &pg = cur_game.pregame;
    if (pg.a_kept && pg.b_kept) {
        pg.stage = Game::PregameState::FIAT_SETUP;
        return;
    }
    const Zone::Ownership first = pg.a_goes_first ? Zone::PLAYER_A : Zone::PLAYER_B;
    const Zone::Ownership second = pg.a_goes_first ? Zone::PLAYER_B : Zone::PLAYER_A;
    const bool first_kept = (first == Zone::PLAYER_A) ? pg.a_kept : pg.b_kept;
    const bool second_kept = (second == Zone::PLAYER_A) ? pg.a_kept : pg.b_kept;
    Zone::Ownership seat;
    if (!pg.first_seat_decided_this_round && !first_kept) {
        seat = first;
    } else if (!second_kept) {
        seat = second;
    } else {
        // Second seat kept in an earlier round and the first seat mulliganed
        // this round: the round rolls and the first seat decides again.
        pg.first_seat_decided_this_round = false;
        seat = first;
    }
    bool &kept = (seat == Zone::PLAYER_A) ? pg.a_kept : pg.b_kept;
    int &mulligans = (seat == Zone::PLAYER_A) ? pg.mulls_a : pg.mulls_b;
    // Priority seat per the established decide_for convention: A decides with
    // priority true, B with false — regardless of who goes first.
    cur_game.priority.player_a_has_priority = (seat == Zone::PLAYER_A);
    {
        auto hand_display = sys.orderer->get_hand(seat);
        game_log_private(seat, "%s hand:\n", player_name(seat).c_str());
        for (auto card : hand_display) {
            auto &data = global_coordinator.GetComponent<CardData>(card);
            game_log_private(seat, "%s\n", data.name.c_str());
        }
    }
    std::vector<LegalAction> mull_actions = {
        LegalAction(CHOICE, std::string("Keep")),
        LegalAction(CHOICE, std::string("Mulligan")),
    };
    mull_actions[0].category = ActionCategory::KEEP_HAND;
    mull_actions[1].category = ActionCategory::MULLIGAN;
    int choice = pregame_ask(mull_actions);
    // Round bookkeeping: deciding as the round's first seat marks the round
    // half-done; deciding as the second seat completes (rolls) the round.
    pg.first_seat_decided_this_round = (seat == first);
    if (choice == 0) {
        kept = true;
        log_mull_decision(seat, true, mulligans);
        if (mulligans > 0) {
            pg.bottoming_owner = seat;
            pg.bottom_remaining = mulligans;
            pg.stage = Game::PregameState::MULL_BOTTOM;
        }
    } else {
        log_mull_decision(seat, false, mulligans);
        mulligans++;
        if (mulligans == 7) {
            kept = true;
            log_mull_decision(seat, true, mulligans);
            pg.bottoming_owner = seat;
            pg.bottom_remaining = mulligans;
            pg.stage = Game::PregameState::MULL_BOTTOM;
        } else {
            auto hand = sys.orderer->get_hand(seat);
            for (auto card : hand) {
                sys.orderer->add_to_zone(false, card, Zone::LIBRARY);
            }
            sys.orderer->shuffle_library(seat);
            sys.orderer->draw(seat, 7, false);
        }
    }
}

// One London bottoming pick (CR 103.4a): the menu is re-derived from the live
// hand each call, exactly like the old per-iteration rebuild. Priority is
// already at the bottoming owner (their keep decision seated it).
static void pregame_mull_bottom(EcsSystems &sys) {
    Game::PregameState &pg = cur_game.pregame;
    Zone::Ownership owner = pg.bottoming_owner;
    auto hand = sys.orderer->get_hand(owner);
    if (pg.bottom_remaining <= 0 || hand.empty()) {
        pg.bottom_remaining = 0;
        pg.stage = Game::PregameState::MULL_DECIDE;
        return;
    }
    game_log("%s: Choose card to put on library bottom (%d remaining):\n",
             player_name(owner).c_str(), pg.bottom_remaining);
    std::vector<LegalAction> btm_actions;
    for (auto card : hand) {
        auto &cd = global_coordinator.GetComponent<CardData>(card);
        LegalAction la(CHOICE, card, cd.name);
        la.category = ActionCategory::BOTTOM_DECK_CARD;
        btm_actions.push_back(la);
    }
    int choice = pregame_ask(btm_actions);
    sys.orderer->add_to_zone(true, hand[static_cast<size_t>(choice)], Zone::LIBRARY);
    pg.bottom_remaining--;
    if (pg.bottom_remaining == 0) pg.stage = Game::PregameState::MULL_DECIDE;
}

// `deck` plus the cards a test-harness preset starts `owner` with outside the deck (battlefield,
// graveyard and exile presets to the main deck, sideboard presets to the sideboard), so the
// registered decklist the opponent's observation reveals against includes every card that player
// actually has in the game.
// The library of a stacked deck padded to STACKED_DECK_MIN cards with the hand: copies of the
// library's last card, else of a basic land in the hand, else Mountains.
static std::vector<std::string> padded_library(
    const std::vector<std::string> &hand, const std::vector<std::string> &library) {
    constexpr size_t STACKED_DECK_MIN = 15;
    static const char *basics[] = {"Mountain", "Forest", "Island", "Swamp", "Plains"};
    std::vector<std::string> out = library;
    if (hand.size() + out.size() >= STACKED_DECK_MIN) return out;
    std::string filler;
    if (!library.empty()) filler = library.back();
    for (const std::string &card : hand) {
        if (!filler.empty()) break;
        for (const char *basic : basics)
            if (card == basic) filler = card;
    }
    if (filler.empty()) filler = "Mountain";
    while (hand.size() + out.size() < STACKED_DECK_MIN) out.push_back(filler);
    return out;
}

// A card's name as a deck-file line writes it (apostrophes dropped).
static std::string deck_line_name(const std::string &card) {
    std::string out;
    for (size_t i = 0; i < card.size(); ++i) {
        if (card[i] == '\'') continue;
        if (card.compare(i, 3, "\xE2\x80\x99") == 0) {
            i += 2;
            continue;
        }
        out.push_back(card[i]);
    }
    return out;
}

Deck load_launch_deck(Zone::Ownership seat) {
    const bool a = seat == Zone::PLAYER_A;
    const std::vector<std::string> &hand = a ? hand_a_cards : hand_b_cards;
    const std::vector<std::string> &library = a ? library_a_cards : library_b_cards;
    std::string &name = a ? deck_a_name : deck_b_name;
    if (hand.empty()) {
        if (!library.empty())
            cli_warning(
                std::string("--library-") + (a ? "a" : "b") + " has no effect without --hand-" + (a ? "a" : "b"));
        return Deck(RESOURCE_DIR + "/decks/" + name + ".dk");
    }
    std::string text;
    for (const std::string &card : hand) text += "1 " + deck_line_name(card) + "\n";
    for (const std::string &card : padded_library(hand, library)) text += "1 " + deck_line_name(card) + "\n";
    text += "\nSIDEBOARD:\n";
    name = a ? "stacked_a" : "stacked_b";
    return Deck::from_string(text);
}

// Ends the run before the decision at hand is decided, `line` its last line of output.
[[noreturn]] static void end_run_without_result(const std::string &line) {
    std::fflush(stdout);
    std::printf("%s\n", line.c_str());
    std::fflush(stdout);
    std::exit(0);
}

[[noreturn]] void end_run_at_decision_cap(size_t decisions) {
    trajectory_end_run(featurize::EndReason::CAP);
    end_run_without_result(
        "MAX_DECISIONS: stopped after " + std::to_string(decisions) + " decisions (--max-decisions; no result)");
}

[[noreturn]] void end_run_at_recorded_quit(size_t decision) {
    trajectory_end_run(featurize::EndReason::QUIT);
    end_run_without_result("QUIT: the recorded session quit at decision " + std::to_string(decision) + " (no result)");
}

static Deck deck_with_presets(const Deck &deck, Zone::Ownership owner) {
    bool a = owner == Zone::PLAYER_A;
    Deck out = deck;
    for (const auto *zone : {a ? &battlefield_a_cards : &battlefield_b_cards,
                             a ? &face_down_a_cards : &face_down_b_cards,
                             a ? &graveyard_a_cards : &graveyard_b_cards,
                             a ? &exile_a_cards : &exile_b_cards})
        for (const auto &name : *zone) out.main_deck.push_back({1, name});
    for (const auto &name : a ? sideboard_a_cards : sideboard_b_cards)
        out.sideboard.push_back({1, name});
    return out;
}

static bool presets_apply_to_this_game() { return match_game_number <= 0; }

static void place_zone_presets(EcsSystems &sys, Game::PregameState &pg) {
    // place pre-set battlefield permanents
    if (!battlefield_a_cards.empty()) {
        auto placed = sys.orderer->place_on_battlefield(battlefield_a_cards, Zone::PLAYER_A);
        pg.preplaced.insert(pg.preplaced.end(), placed.begin(), placed.end());
    }
    if (!battlefield_b_cards.empty()) {
        auto placed = sys.orderer->place_on_battlefield(battlefield_b_cards, Zone::PLAYER_B);
        pg.preplaced.insert(pg.preplaced.end(), placed.begin(), placed.end());
    }
    for (Zone::Ownership seat : {Zone::PLAYER_A, Zone::PLAYER_B}) {
        const auto &cards = seat == Zone::PLAYER_A ? face_down_a_cards : face_down_b_cards;
        auto placed = sys.orderer->place_on_battlefield(cards, seat, SpellOverlay::FACE_DOWN);
        pg.preplaced.insert(pg.preplaced.end(), placed.begin(), placed.end());
    }
    // pre-set graveyard cards (test harness): no Permanent/Creature components are
    // attached, so they are skipped by the summoning-sickness clear below.
    if (!graveyard_a_cards.empty())
        sys.orderer->place_in_graveyard(graveyard_a_cards, Zone::PLAYER_A);
    if (!graveyard_b_cards.empty())
        sys.orderer->place_in_graveyard(graveyard_b_cards, Zone::PLAYER_B);
    // pre-set exile / sideboard ("outside the game") cards so zone-change effects
    // that pull from those zones (e.g. Karn's -2) can be exercised in isolation.
    if (!exile_a_cards.empty())
        sys.orderer->place_in_zone(exile_a_cards, Zone::PLAYER_A, Zone::EXILE);
    if (!exile_b_cards.empty())
        sys.orderer->place_in_zone(exile_b_cards, Zone::PLAYER_B, Zone::EXILE);
    if (!sideboard_a_cards.empty())
        sys.orderer->place_in_zone(sideboard_a_cards, Zone::PLAYER_A, Zone::SIDEBOARD);
    if (!sideboard_b_cards.empty())
        sys.orderer->place_in_zone(sideboard_b_cards, Zone::PLAYER_B, Zone::SIDEBOARD);
}

// Promptless fiat setup: test-harness presets, companions, and the preplaced-
// permanent SBE pass. The gate runs INSIDE the main loop, so a preplaced
// permanent's ETB choice (Cavern's choose-type, Disruptor Flute's name-a-card)
// now legitimately suspends via SBE_LATCHED instead of taking the old blocking
// fallback: this function bails on the parked query, the loop emits it, and
// the resumed SBE pass re-finds the question and consumes the latched answer
// (fiat_placed / preplaced.clear() keep the re-entry idempotent).
static void pregame_fiat_setup(EcsSystems &sys, const Deck &deck_a, const Deck &deck_b) {
    Game::PregameState &pg = cur_game.pregame;
    if (!pg.fiat_placed) {
        if (presets_apply_to_this_game()) place_zone_presets(sys, pg);
        // Companion (CR 702.139): instantiate each player's chosen companion as a sideboard
        // entity (if not already one) and record it, gated on the starting deck meeting the
        // companion's restriction.
        setup_companions(deck_a, deck_b, sys.orderer);
        pg.fiat_placed = true;
    }
    // run SBE once to attach Permanent/Creature components, then clear summoning sickness
    if (!pg.preplaced.empty()) {
        sys.state_manager->state_based_effects(cur_game, sys.orderer);
        if (decision_suspended()) return;
        for (auto e : pg.preplaced) {
            if (global_coordinator.entity_has_component<Permanent>(e)) {
                global_coordinator.GetComponent<Permanent>(e).has_summoning_sickness = false;
            }
        }
        pg.preplaced.clear();
    }
    pg.stage = Game::PregameState::OPENING_ACTIONS;
}

// CR 103.6: after mulligans resolve (and any test-harness fiat setup above), each player
// in APNAP order — starting player first — may take opening-hand actions (CR 103.6b,
// Leyline of the Void: begin the game with it on the battlefield). One y/n offer per
// gate call; when both players are exhausted, run state-based effects if anything moved
// (so a card put onto the battlefield gets its Permanent component before the first
// turn begins), then seat the first turn and finish the pregame.
static void pregame_opening_actions(EcsSystems &sys) {
    Game::PregameState &pg = cur_game.pregame;
    const Zone::Ownership order[2] = {pg.a_goes_first ? Zone::PLAYER_A : Zone::PLAYER_B,
                                      pg.a_goes_first ? Zone::PLAYER_B : Zone::PLAYER_A};
    while (pg.oh_player_idx < 2) {
        Zone::Ownership player = order[pg.oh_player_idx];
        bool is_starting_player = (pg.oh_player_idx == 0);
        // Snapshot the kept hand up front: a resolved ability moves its card out of the hand,
        // and no new card can join the opening hand mid-phase (CR 103.5: the opening hand is
        // the hand kept after mulligan resolution).
        if (!pg.oh_hand_init) {
            pg.oh_hand = sys.orderer->get_hand(player);
            pg.oh_card_idx = 0;
            pg.oh_hand_init = true;
        }
        while (pg.oh_card_idx < pg.oh_hand.size()) {
            Entity card = pg.oh_hand[pg.oh_card_idx];
            if (!global_coordinator.entity_has_component<CardData>(card)) {
                pg.oh_card_idx++;
                continue;
            }
            auto &cd = global_coordinator.GetComponent<CardData>(card);
            if (cd.opening_hand_abilities.empty()) {
                pg.oh_card_idx++;
                continue;
            }
            // :!PlayFirst (Gemstone Caverns): only offered to a player NOT going first.
            if (cd.opening_hand_not_first && is_starting_player) {
                pg.oh_card_idx++;
                continue;
            }
            const AbilityDef &first_ab = *cd.opening_hand_abilities.front();
            std::string prompt =
                (first_ab.kind == EffectKind::ChangeZone && first_ab.destination == Zone::BATTLEFIELD)
                    ? "begin the game with " + cd.name + " on the battlefield"
                    : "use " + cd.name + "'s opening-hand ability";
            // The y/n is seated on `player` with the request_optional_yesno
            // convention (priority save/set/restore + the exact same two-option
            // menu), but emitted through the loop gate so it is loop-safe.
            std::vector<LegalAction> yn = optional_yesno_menu(prompt);
            // The card is the pending-decision source. The baseline is reset to 0 first
            // (nothing is pending in the pregame): a SNAPSHOT here captures the scoped value,
            // and without the reset a RESTORE's recreated scope would capture it as its prev
            // and leak it past the answer.
            bool prev_priority = cur_game.priority.player_a_has_priority;
            cur_game.priority.player_a_has_priority = (player == Zone::PLAYER_A);
            int choice;
            {
                cur_game.pending.decision_source = 0;
                PendingDecisionScope pending(card);
                choice = pregame_ask(yn);
            }
            cur_game.priority.player_a_has_priority = prev_priority;
            pg.oh_card_idx++;
            if (choice == 1) {
                // Same instantiation pattern as gift_abilities in resolve_ability: copy the
                // parsed template, wire this card as the source and its holder as controller,
                // and run it through the normal resolve pipeline so zone-change replacements/
                // ETB machinery apply.
                for (const AbilityDef *oh_def : cd.opening_hand_abilities) {
                    Ability ab(oh_def);
                    ab.source = ObjectRef::of(card);
                    ab.controller = player;
                    resolve_ability(ab, sys.orderer);
                }
                pg.oh_any_ran = true;
            }
            return;  // at most one decision per gate call
        }
        pg.oh_player_idx++;
        pg.oh_hand_init = false;
    }
    // Both players exhausted. The post-move SBE may itself park a decision (an
    // ETB choice or trigger placement of a card put onto the battlefield): bail
    // and let the resumed pass settle it — the re-entry lands back here with
    // oh_player_idx already past both players.
    if (pg.oh_any_ran) {
        sys.state_manager->state_based_effects(cur_game, sys.orderer);
        if (decision_suspended()) return;
    }
    cur_game.turn_state.player_a_turn = pg.a_goes_first;
    cur_game.priority.player_a_has_priority = pg.a_goes_first;
    pg.stage = Game::PregameState::DONE;
}

static void run_pregame_step(EcsSystems &sys, const Deck &deck_a, const Deck &deck_b) {
    switch (cur_game.pregame.stage) {
        case Game::PregameState::MULL_DECIDE:
            pregame_mull_decide(sys);
            break;
        case Game::PregameState::MULL_BOTTOM:
            pregame_mull_bottom(sys);
            break;
        case Game::PregameState::FIAT_SETUP:
            pregame_fiat_setup(sys, deck_a, deck_b);
            break;
        case Game::PregameState::OPENING_ACTIONS:
            pregame_opening_actions(sys);
            break;
        case Game::PregameState::DONE:
            break;
    }
}

// How many copies a sideboard IN/OUT choice moves between, as the per-action
// option_ordinal, so "4x Lightning Bolt" and "1x Island" are told apart by more than
// their card. Clamped to SIDEBOARD_ORDINAL_MAX: a 60-basic deck tallies to 60, inside
// the clamp.
static int sideboard_copy_ordinal(size_t copies) {
    if (copies > static_cast<size_t>(SIDEBOARD_ORDINAL_MAX)) return SIDEBOARD_ORDINAL_MAX;
    return static_cast<int>(copies);
}

// Move ONE copy of from[from_idx] into `to`, merging by name. Both deck sections
// are (count, name) lists with one entry per distinct name, so this decrements
// (or erases) the source entry and increments (or appends) the destination one.
// The sideboard phase moves single copies in both directions; keeping the
// bookkeeping here means the two directions cannot drift apart.
static void deck_move_one_copy(std::vector<std::pair<size_t, std::string>> &from,
                               std::vector<std::pair<size_t, std::string>> &to,
                               size_t from_idx) {
    const std::string name = from[from_idx].second;  // by value: `from` is mutated below
    bool merged = false;
    for (auto &entry : to) {
        if (entry.second == name) {
            entry.first++;
            merged = true;
            break;
        }
    }
    if (!merged) to.push_back({1, name});
    if (from[from_idx].first > 1)
        from[from_idx].first--;
    else
        from.erase(from.begin() + static_cast<long>(from_idx));
}

// Present sideboard choices IN-FIRST: at a balanced deck the menu is Done plus
// every distinct sideboard card as a "+1", and each such choice is answered by a
// menu of every distinct maindeck card as the balancing "-1". A swap therefore
// always opens with its IN half. Only the final CONFIGURATION matters, and any
// reachable configuration is a pair of name-disjoint multisets of equal size,
// playable as in1,out1,in2,out2,... — so offering the order as a choice bought no
// expressiveness and only multiplied the decisions a search over configurations
// has to burn.
//
// Balance is enforced by the action mask, not by validating at the end: `st.delta`
// is the maindeck's drift from its size at phase start, is only ever 0 or +1, and
// while it is +1 only cuts are offered and Done is withheld. So an off-size deck
// cannot be expressed at all — which for a learned policy is strictly better than
// rejecting it after the fact, since no sample is wasted on an illegal line.
//
// STRANDED +1 (every maindeck name is already locked in, so no genuine completion
// exists): exactly one forced cut of an arbitrary maindeck card is offered, so the
// deck can never be stuck off-size. It is credited as a completed swap — even when
// it cuts the very name just brought in — and sets `st.force_done`, so the next
// balanced menu is Done-only and the phase ends on an explicit Done. A deck with
// no (usable) sideboard therefore gets a Done-only balanced menu rather than a
// 60-entry cut menu it can do nothing useful with.
//
// All persistent state (swap count, the one-shot direction locks, the drift, the
// outstanding card and force_done) lives in `st`, and the menu is a pure function
// of it plus `deck` — so a MATCH-scoped restore re-derives the identical menu,
// which is what keeps a sideboard prompt a loop-safe search root.
// The card a deck line names, by the card's name rather than the line's spelling ("Dead/Gone" is
// Dead // Gone, "Mishras Bauble" Mishra's Bauble); the line's spelling for a card that does not load.
static std::string sideboard_card_label(const std::string &deck_name) {
    const Entity e = load_card(deck_name);
    if (e == 0 || !global_coordinator.entity_has_component<CardData>(e)) return deck_name;
    return whole_card_name(global_coordinator.GetComponent<CardData>(e));
}

void run_sideboard_phase(Deck &deck, SideboardPhaseState &st) {
    Zone::Ownership player = st.player;
    sideboard_phase = true;
    sideboard_phase_player = player;
    sideboard_phase_state = &st;
    // Repoint priority to the sideboarding player (the established engine pattern:
    // every prompt is issued with priority.player_a_has_priority pointing at the chooser).
    // cur_game is discarded (replaced by Game(seed)) when the next game starts, so
    // nothing to restore.
    cur_game.priority.player_a_has_priority = (player == Zone::PLAYER_A);
    // Reset the pending-decision baseline to 0 for this phase. The OUT menu wraps
    // its query in a PendingDecisionScope(in_card_eid) whose RAII prev-restore
    // depends on the baseline: on the natural first pass it is 0. A resume after a
    // MATCH-scoped restore re-enters with the snapshot's in_card_eid still sitting
    // in cur_game.pending.decision_source, so without this reset the recreated
    // scope would capture in_card_eid as its prev and leak it into the post-swap IN
    // menu — desyncing the restored line's observation from the natural one. This
    // is a no-op in normal play (no decision is pending between games).
    cur_game.pending.decision_source = 0;
    const char *player_name = (player == Zone::PLAYER_A) ? "Player A" : "Player B";
    // One-shot direction locks (see SideboardPhaseState). Both reset between
    // phases, i.e. game 3's sideboarding starts fresh.
    std::unordered_set<std::string> &sided_out_names = st.sided_out_names;
    std::unordered_set<std::string> &sided_in_names = st.sided_in_names;
    // Per-action lookups from the built menu back into the deck. Parallel to
    // `actions`: entry i says which deck section slot i moves a copy out of.
    std::vector<size_t> action_deck_idx;
    std::vector<bool> action_is_in;   // true = sideboard->maindeck (+1)

    // Clear any stale read flag left by the just-ended game's in-game
    // concession, so only a sentinel read DURING this phase trips the no-op
    // guard below.
    concede_clear_read_flag();

    while (true) {
        // ── Build this decision's menu ───────────────────────────────────────
        // Balanced: Done plus every distinct sideboard card as a "+1". At +1: every
        // distinct maindeck card as the balancing "-1", or the lone forced cut when
        // none is left. Balance is an ACTION-MASK invariant rather than a post-hoc
        // validation: with a cut outstanding Done is withheld and nothing may be
        // added, so an off-size deck is not merely rejected — it cannot be expressed.
        std::vector<LegalAction> actions;
        action_deck_idx.clear();
        action_is_in.clear();
        // True when this pass offers ONLY the forced cut of a stranded +1. Purely
        // per-iteration (recomputed every pass); the apply block reads it to latch
        // the persistent st.force_done.
        bool forced_this_menu = false;
        // Keep the three parallel vectors aligned; every menu entry goes through here.
        auto add_choice = [&](const char *verb, size_t deck_idx, size_t copies, const std::string &name, bool is_in) {
            actions.emplace_back(
                ActionType::CHOICE, std::string(verb) + std::to_string(copies) + "x " + sideboard_card_label(name));
            actions.back().category = is_in ? ActionCategory::SIDEBOARD_IN
                                            : ActionCategory::SIDEBOARD_OUT;
            actions.back().option_ordinal = sideboard_copy_ordinal(copies);
            // Load the card so the choice carries its vocab index for ML.
            actions.back().source_entity = load_card(name);
            action_deck_idx.push_back(deck_idx);
            action_is_in.push_back(is_in);
        };

        // Done is legal only at a balanced deck. Kept at index 0 when present so
        // the "first choice" convention (auto-pass drivers, scripted_action) still
        // finishes the phase rather than making an arbitrary swap.
        const bool balanced = (st.delta == 0);
        if (balanced) {
            actions.emplace_back(ActionType::CHOICE, "Done sideboarding");
            actions.back().category = ActionCategory::SIDEBOARD_DONE;
            action_deck_idx.push_back(0);
            action_is_in.push_back(false);
            // A swap always opens with its IN half. After a forced cut only Done
            // remains, so the phase ends on the very next decision.
            if (!st.force_done) {
                for (size_t i = 0; i < deck.sideboard.size(); i++) {
                    const std::string &name = deck.sideboard[i].second;
                    if (sided_out_names.count(name)) continue;
                    add_choice("Sideboard in: ", i, deck.sideboard[i].first, name, true);
                }
            }
        } else {
            // The -1 pole is unreachable: nothing but an IN is ever offered while
            // balanced, so an outstanding move can only leave the deck oversized.
            if (st.delta != 1)
                fatal_error("sideboard drift is " + std::to_string(st.delta) +
                            ", outside {0, +1} — every swap opens with its IN half");
            for (size_t i = 0; i < deck.main_deck.size(); i++) {
                const std::string &name = deck.main_deck[i].second;
                if (sided_in_names.count(name)) continue;
                add_choice("Sideboard out: ", i, deck.main_deck[i].first, name, false);
            }
            // STRANDED: every maindeck name is locked in, so no genuine completion
            // exists. Offer ONE forced cut (of an arbitrary maindeck card, ignoring
            // the lock) so the deck can never be stuck off-size; it completes the
            // pair and force-ends the phase — see the header comment.
            if (actions.empty()) {
                if (deck.main_deck.empty())
                    fatal_error("sideboard: maindeck is empty at drift +1 — the "
                                "outstanding IN half must have put a card there");
                forced_this_menu = true;
                add_choice("Sideboard out: ", 0, deck.main_deck[0].first,
                           deck.main_deck[0].second, false);
            }
        }

        // The one-shot locks bound the menu to Done + (distinct sideboard) while
        // balanced, and to (distinct maindeck) — or the lone forced cut — at +1,
        // comfortably inside SIDEBOARD_MENU_LIMIT for any real deck; a wider menu means the
        // locks failed, so it is fatal.
        if (actions.size() > SIDEBOARD_MENU_LIMIT)
            fatal_error("sideboard menu has " + std::to_string(actions.size()) +
                        " entries, exceeds SIDEBOARD_MENU_LIMIT=" + std::to_string(SIDEBOARD_MENU_LIMIT) +
                        " (the swap locks failed)");

        // Cap completed swaps, for every consumer, so a runaway agent cannot spin here.
        // Checked only while balanced: interrupting mid-move would strand the deck
        // off-size. It can also pre-empt the Done-only menu a forced cut sets up —
        // if the stranding swap was the SIDEBOARD_SWAP_CAP'th one this fires first.
        // The deck is balanced on either path, so the worst-case decision count is
        // unchanged (Done is simply replaced by the auto-finish).
        if (balanced && st.sb_swaps >= SIDEBOARD_SWAP_CAP) {
            game_log("%s hit sideboard swap limit (%d), auto-finishing.\n",
                     player_name, SIDEBOARD_SWAP_CAP);
            break;
        }

        // A player's post-board configuration is hidden from the opponent, so
        // the lines naming cards go to the sideboarding player's view only; an
        // opponent viewer gets one redacted summary when the phase ends.
        if (balanced)
            game_log_private(player, "\n%s sideboarding (%zu in sideboard, %d swap(s) made):\n",
                             player_name, deck.sideboard.size(), st.sb_swaps);
        else
            game_log_private(player, "\n%s must balance %s (%+d): choose a card to cut.\n", player_name,
                sideboard_card_label(st.unpaired_name).c_str(), st.delta);

        // With a move outstanding, expose the unpaired card as the pending-decision
        // source so the observation shows WHICH card the balancing move is for.
        // Entity 0 is the "none" sentinel, so this is a no-op while balanced.
        PendingDecisionScope pending(balanced ? 0 : load_card(st.unpaired_name));
        // Loop-safe: the menu above is a pure function of (deck, the one-shot name
        // sets, delta, unpaired_name, force_done), all of which live in `st` and are
        // restored wholesale, so re-entry after a rollback re-derives this exact
        // menu — the forced cut of a stranded +1 included.
        snapshot_set_loop_safe(true);
        int choice = InputLogger::instance().get_input(actions);
        snapshot_set_loop_safe(false);

        // A concession read during sideboarding is a safe no-op, never a menu
        // pick: apply_concede_input hands back choice 0, which is only "Done"
        // while the deck is balanced. A MATCH concession ends the whole match at
        // the dispatcher top, so stop sideboarding now. A GAME concession has no
        // live game to concede; while off-size (mid-swap) choice 0 is a real
        // swap, so ignore it and re-prompt instead of mutating the deck. While
        // balanced, choice 0 IS Done, so fall through and end the phase as before.
        if (concede_read_this_decision()) {
            if (match_conceded()) break;
            if (!balanced) continue;
        }

        const size_t pick = static_cast<size_t>(choice);
        if (balanced && pick == 0) break;  // Done

        // ── Apply the chosen single-card move ────────────────────────────────
        const bool is_in = action_is_in[pick];
        const size_t deck_idx = action_deck_idx[pick];
        const std::string moved = is_in ? deck.sideboard[deck_idx].second
                                        : deck.main_deck[deck_idx].second;

        if (is_in)
            deck_move_one_copy(deck.sideboard, deck.main_deck, deck_idx);
        else
            deck_move_one_copy(deck.main_deck, deck.sideboard, deck_idx);

        if (is_in)
            sided_in_names.insert(moved);
        else
            sided_out_names.insert(moved);
        if (balanced) {
            // Opening half of a swap — always the IN. The deck is now oversized and
            // the next decision offers only cuts.
            st.delta = 1;
            st.unpaired_name = moved;
            game_log_private(player, "Bringing in %s.\n", sideboard_card_label(moved).c_str());
        } else {
            // Closing half: the pair is complete, so this counts as a swap. The
            // forced cut of a stranded +1 counts too, INCLUDING when it cuts the
            // very name just brought in — that leaves the deck exactly as it
            // started, which is a legal (if pointless) configuration, and the
            // phase force-ends on the next decision either way.
            game_log_private(player, "Swapped %s for %s.\n", sideboard_card_label(moved).c_str(),
                sideboard_card_label(st.unpaired_name).c_str());
            st.delta = 0;
            st.unpaired_name.clear();
            st.sb_swaps++;
            if (forced_this_menu) st.force_done = true;
        }

        // The move mutated `deck`, so the sideboarding player's own-view store must
        // track it after EVERY move, not just completed pairs — the observation's
        // self-deck blocks are read from it mid-phase. (The registered store is
        // deliberately NOT touched — see deck_state.h.)
        deck_state_set_live(player, deck);
    }

    // Every exit path leaves the deck balanced: Done is only offered at delta 0 and
    // the swap cap is only checked there, and an outstanding +1 always has a cut to
    // balance it (the forced one when every maindeck name is locked), so the loop
    // can never be left mid-swap.
    game_log_redacted(player, "%s sideboards: %d swap(s).\n", player_name, st.sb_swaps);
    sideboard_phase = false;
    sideboard_phase_player = Zone::UNKNOWN;
    sideboard_phase_state = nullptr;
}

int play_bo3_match(Deck deck_a, Deck deck_b, unsigned int seed,
                   const std::function<void(int, bool)> &before_game,
                   const std::function<void(int, int)> &after_game) {
    // Initialize the match context from the params. All between-game state lives
    // here so the loop is a resumable dispatcher over ctx.stage. The legacy
    // globals (match_wins_a/b, match_game_number, sideboard_phase*) are kept in
    // sync as we go — they remain the values the state format and input_logger read.
    MatchContext &ctx = g_match_ctx;
    ctx = MatchContext();
    ctx.active = true;
    ctx.deck_a = deck_a;
    ctx.deck_b = deck_b;
    ctx.base_seed = seed;
    ctx.a_goes_first = true;
    ctx.game_num = 0;
    ctx.wins_a = 0;
    ctx.wins_b = 0;
    ctx.stage = MatchContext::PLAY_GAME;

    // Concessions, caps and decklists never carry across matches; game 1's play_single_game
    // repopulates both decklist stores.
    reset_match_state();

    bool match_done = false;
    while (!match_done) {
        // CR 104.3a: a conceded MATCH ends here whatever the game score is (the
        // sentinel may have arrived between games, during a sideboard phase).
        // The in-game case is caught right after that game's GAME_RESULT below.
        if (g_match_conceded) {
            print_match_concede_result(ctx);
            match_done = true;
            break;
        }

        switch (ctx.stage) {
        case MatchContext::PLAY_GAME: {
            // A drawn game counts for neither player, so the match plays on until one player has
            // won two games; repeated draws are practically impossible, so a match this long
            // means the engine is stuck.
            if (ctx.game_num >= MAX_MATCH_GAMES)
                fatal_error("bo3 match reached " + std::to_string(MAX_MATCH_GAMES) +
                            " games without a match winner");
            match_game_number = ctx.game_num;
            // A sideboard-rooted sim rolls forward into this game only to search;
            // its real-match side effects (the before_game hook, the banner) must
            // not fire. Suppress them while a match snapshot lives.
            bool simulating = snapshot_any_match_scope_live();
            if (!simulating) {
                game_log("\n----- MATCH GAME %d -----\n", ctx.game_num + 1);
                if (before_game) before_game(ctx.game_num, ctx.a_goes_first);
            }

            EcsSystems sys = init_ecs();
            int winner = play_single_game(sys, ctx.deck_a, ctx.deck_b, ctx.a_goes_first,
                                          match_game_seed(ctx));

            // A game that ended with no winner is a draw (CR 104.4a): it counts for neither player.
            if (winner == Zone::PLAYER_A) {
                ctx.wins_a++;
                match_wins_a = ctx.wins_a;
            } else if (winner == Zone::PLAYER_B) {
                ctx.wins_b++;
                match_wins_b = ctx.wins_b;
            }
            report_game_end(ctx.game_num + 1, winner);

            if (after_game) after_game(ctx.game_num, winner);

            // The decision cap stopped this game: the match stops with it, with no result.
            if (g_match_capped) {
                match_done = true;
                break;
            }

            // A CONCEDE_MATCH sentinel taken during this game: the game result
            // above stands (it is an ordinary loss), and the match ends now.
            if (g_match_conceded) {
                print_match_concede_result(ctx);
                match_done = true;
                break;
            }

            if (ctx.wins_a == 2) {
                std::printf("MATCH_RESULT: Player A wins %d-%d\n", ctx.wins_a, ctx.wins_b);
                std::fflush(stdout);
                match_done = true;
                break;
            }
            if (ctx.wins_b == 2) {
                std::printf("MATCH_RESULT: Player B wins %d-%d\n", ctx.wins_a, ctx.wins_b);
                std::fflush(stdout);
                match_done = true;
                break;
            }

            // The loser goes first next game (CR 103.1); after a draw, the player who went first
            // in the drawn game goes first again.
            if (winner == Zone::PLAYER_A || winner == Zone::PLAYER_B)
                ctx.a_goes_first = (winner != Zone::PLAYER_A);

            // sideboarding phase - ECS from the just-ended game is still valid
            // (card_db works for load_card)
            ctx.sb = SideboardPhaseState();
            ctx.sb.player = Zone::PLAYER_A;
            ctx.stage = MatchContext::SIDEBOARD_A;
            break;
        }
        case MatchContext::SIDEBOARD_A: {
            run_sideboard_phase(ctx.deck_a, ctx.sb);
            ctx.sb = SideboardPhaseState();
            ctx.sb.player = Zone::PLAYER_B;
            ctx.stage = MatchContext::SIDEBOARD_B;
            break;
        }
        case MatchContext::SIDEBOARD_B: {
            run_sideboard_phase(ctx.deck_b, ctx.sb);
            ctx.game_num++;
            ctx.stage = MatchContext::PLAY_GAME;
            break;
        }
        }
    }

    // A conceded match is won by the conceder's opponent regardless of the game
    // tally (which can be level, or even in the conceder's favour); a capped one has no winner.
    const int result = g_match_capped            ? static_cast<int>(Zone::UNKNOWN)
                       : g_match_conceded        ? static_cast<int>(opponent_of(g_match_conceder))
                       : ctx.wins_a > ctx.wins_b ? Zone::PLAYER_A
                                                 : Zone::PLAYER_B;
    obs_match_end(result, ctx.wins_a, ctx.wins_b);
    rmstate_match_over();
    teacher_match_over();
    trajectory_match_over();
    match_game_number = -1;
    ctx.active = false;
    return result;
}

void print_game_result(int game_number, int winner) {
    if (winner == Zone::PLAYER_A || winner == Zone::PLAYER_B)
        std::printf("GAME_RESULT: %d Player %s wins\n", game_number,
                    winner == Zone::PLAYER_A ? "A" : "B");
    else
        std::printf("GAME_RESULT: %d draw\n", game_number);
    std::fflush(stdout);
}

static void print_match_concede_result(const MatchContext &ctx) {
    const char *winner = (g_match_conceder == Zone::PLAYER_A) ? "B" : "A";
    std::printf("MATCH_RESULT: Player %s wins %d-%d\n", winner, ctx.wins_a, ctx.wins_b);
    std::fflush(stdout);
}

static unsigned int match_game_seed(const MatchContext &ctx) {
    return ctx.base_seed + static_cast<unsigned int>(ctx.game_num);
}
