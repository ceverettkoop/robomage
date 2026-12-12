#include "app.h"

#include <unistd.h>

#include <algorithm>
#include <cstdlib>
#include <utility>

#include "../../src/agents/decision_view.h"
#include "episodes.h"
#include "eval_connection.h"
#include "files.h"
#include "imgui_internal.h"
#include "model_zip.h"
#include "panels.h"
#include "paths.h"
#include "plans.h"
#include "replay_cache.h"
#include "theme.h"
#include "widgets.h"

namespace {

// The toolbar's game combo box, in font heights (300 px at the default 14).
const float GAME_COMBO_EMS = 21.5f;
// The status bar's load progress bar, in font heights.
const float PROGRESS_EMS = 9.0f;
// The start page's window.
const char *const START_PAGE_WINDOW = "##rmwork.start";
// How often the start page scans its lists again while shown, and looks at its status paths.
const double START_SCAN_S = 5.0;
const double START_STATUS_S = 1.0;

}  // namespace

static std::string file_name(const std::string &path);
static std::string seconds_text(double s);
static uint64_t next_random(uint64_t *state);
static bool auto_play_holds(const std::string &until, const agents::DecisionView &v);
static std::string served_names(const std::vector<rmwork::ServedPolicy> &policies);

static std::string file_name(const std::string &path) {
    const size_t slash = path.rfind('/');
    return slash == std::string::npos ? path : path.substr(slash + 1);
}

static std::string seconds_text(double s) {
    char buf[32];
    std::snprintf(buf, sizeof buf, "%.1f s", s);
    return buf;
}

// "re p3, re p4": the re-evaluated names of served policies.
static std::string served_names(const std::vector<rmwork::ServedPolicy> &policies) {
    std::string out;
    for (const rmwork::ServedPolicy &p : policies)
        out += (out.empty() ? "" : ", ") + rmwork::policy_name(rmwork::reevaluated_id(p.id));
    return out;
}

// splitmix64: the auto_play rule's generator.
static uint64_t next_random(uint64_t *state) {
    uint64_t z = (*state += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

// Whether auto_play stops at decision `v`: "stack", the stack holds an object; "combat", the menu
// declares attackers or blockers ("attack" / "block": attackers / blockers only); "damage", it assigns
// an attacker's combat damage among its blockers; "sideboard", it is a sideboarding decision;
// "target", it chooses a target or a point of divided damage; "mana", it pays a cost with a mana
// ability (--no-auto-mana); "pick", it is a card picker's (card_picker.h: a search, a card put on top
// or the bottom, a dig's …; not the London mulligan's bottom pick); "mulligan", it keeps or mulligans
// the opening hand; "bottom", it puts a card of a kept hand on the bottom (the London mulligan); "mode",
// it chooses a mode; "x", an X or a delve count; "order", the next trigger to put on the stack; "name",
// a card to name; "discard", "sacrifice", "return", "legend": a card to discard, a permanent to
// sacrifice, to return, the legend to keep; "unless", whether to pay an unless cost; "choice", a yes/no
// or another row-only decision (table_decision.h's CHOICE); "cost", a non-mana cost paid with a card
// (an alternative cost's exile, convoke's tap); "priority", a priority decision offering more than a pass
// and mana (a land to play, a spell to cast, an ability to activate).
static bool auto_play_holds(const std::string &until, const agents::DecisionView &v) {
    if (until == "stack") return v.stack().rows() > 0;
    if (until == "priority") {
        for (size_t i = 0; i < v.n(); ++i) {
            const std::string &c = v.category(i);
            if (c == "PLAY_LAND" || c == "CAST_SPELL" || c == "ACTIVATE_ABILITY" || c == "TURN_FACE_UP" ||
                c == "COMPANION")
                return true;
        }
        return false;
    }
    static const std::pair<const char *, const char *> CATEGORY[] = {{"mode", "CHOOSE_MODE"}, {"x", "CHOOSE_X"},
        {"order", "ORDER_TRIGGERS"}, {"name", "NAME_CARD"}, {"discard", "DISCARD"},
        {"sacrifice", "SACRIFICE_PERMANENT"}, {"return", "RETURN_PERMANENT"}, {"legend", "KEEP_LEGEND"},
        {"unless", "PAY_UNLESS"}};
    for (const auto &c : CATEGORY)
        if (until == c.first) {
            for (size_t i = 0; i < v.n(); ++i)
                if (v.category(i) == c.second) return true;
            return false;
        }
    if (until == "choice") {
        static const char *const ROW_ONLY[] = {"OPTIONAL_YESNO", "SHUFFLE", "CHOOSE_REPLACEMENT", "OTHER_CHOICE",
            "CHOOSE_COLOR", "CHOOSE_TYPE", "CHOOSE_MANA_COLOR"};
        for (size_t i = 0; i < v.n(); ++i)
            for (const char *c : ROW_ONLY)
                if (v.category(i) == c) return true;
        return false;
    }
    if (until == "cost") {
        const agents::Table menu = v.table("menu");
        for (size_t i = 0; i < v.n(); ++i)
            if (v.category(i) == "PAYING_COSTS" && menu.u(i, menu.col("source")) != 0 &&
                v.description(i).rfind("Tap ", 0) != 0 && v.description(i).find(" for (") == std::string::npos)
                return true;
        for (size_t i = 0; i < v.n(); ++i)
            if (v.category(i) == "PAYING_COSTS" && v.description(i).find("(Convoke)") != std::string::npos) return true;
        return false;
    }
    if (until == "pick") return rmwork::card_pick_menu(v) && !rmwork::london_bottom_menu(v);
    if (until == "bottom") return rmwork::london_bottom_menu(v);
    if (until == "mulligan") {
        for (size_t i = 0; i < v.n(); ++i)
            if (v.category(i) == "KEEP_HAND") return true;
        return false;
    }
    if (until == "target" || until == "mana") {
        const agents::Table menu = v.table("menu");
        for (size_t i = 0; i < v.n(); ++i) {
            const std::string &c = v.category(i);
            if (until == "target" && (c == "SELECT_TARGET" || c == "DIVIDE_DAMAGE")) return true;
            if (until == "mana" && c == "PAYING_COSTS" && menu.u(i, menu.col("source")) != 0) return true;
        }
        return false;
    }
    if (until == "sideboard") {
        const agents::Table header = v.table("header");
        return header.rows() && header.u(0, header.col("sideboarding")) != 0;
    }
    const bool attack = until == "combat" || until == "attack", block = until == "combat" || until == "block";
    for (size_t i = 0; i < v.n(); ++i) {
        const std::string &c = v.category(i);
        if (attack && (c == "SELECT_ATTACKER" || c == "CONFIRM_ATTACKERS")) return true;
        if (block && (c == "SELECT_BLOCKER" || c == "CONFIRM_BLOCKERS")) return true;
        if (until == "damage" && c == "ASSIGN_DAMAGE") return true;
    }
    return false;
}

namespace rmwork {

App::App(const Settings &settings, const ConfigPaths &paths, bool persist)
    : settings_(settings), paths_(paths), persist_(persist), saved_json_(settings_to_json(settings)) {
    for (int m = 0; m < MODE_COUNT; ++m) {
        for (int t = 0; t < TOOL_COUNT; ++t) {
            window_names_[m][t] = tool_window_name(static_cast<Mode>(m), static_cast<Tool>(t));
            submit_order_[m].push_back(static_cast<Tool>(t));
        }
    }
    status_ =
        "Drag a tab to move a tool; drag the gaps between tools to resize them. View lists every tool and the "
        "preset layouts.";
    settings_dialog_.set_card_images(&card_images_);
}

void App::begin_frame() {
    check_health();
    if (find_theme(settings_.theme) < 0) settings_.theme = DEFAULT_THEME;
    if (applied_theme_ != settings_.theme) {
        apply_theme(settings_.theme);
        applied_theme_ = settings_.theme;
    }
    settings_.font = sanitize_font_choice(settings_.font);
    if (font_applied_ && applied_font_ == settings_.font) return;
    apply_font(settings_.font);
    applied_font_ = settings_.font;
    font_applied_ = true;
}

// The card images follow Settings → Card Printings: the cache, the overrides, images or text.
void App::update_card_images() {
    card_images_.configure(image_cache_path(settings_), printings_path(paths_.dir));
    card_images_.new_frame();
    const CardRenderer *r = settings_.card_images ? &image_renderer_ : nullptr;
    table_.set_renderer(r);
    tools_.players().set_renderer(r);
    tools_.sideboard().set_renderer(r);
}

void App::frame() {
    update_card_images();
    poll_loader();
    poll_reevaluation();
    poll_play();
    poll_simulation();
    run_server();
    poll_compare();
    replay_.tick(ImGui::GetTime());
    handle_keys();
    // The toolbar and the status bar read the tools' data: it follows the match, cursor and viewer.
    tools_.set_choosing(choosing());
    tools_.set_magnify(settings_.keys[action_index(Action::MAGNIFY)]);
    tools_.sideboard().set_play(mode() == Mode::PLAY ? &play_ : nullptr);
    tools_.begin_frame(session(), table_, links_);
    update_attribution();
    apply_sideboard_spec();
    draw_menu_bar();
    draw_toolbar();
    draw_status_bar();
    if (start_page_.poll()) start_status_at_ = -1;
    models_.set_open(!start_shown_ && settings_.tools[mode_index(mode())][tool_index(Tool::MODELS)]);
    if (start_shown_) {
        draw_start_page();
    } else {
        draw_dock();
        draw_tools();
    }
    settings_dialog_.draw(&settings_, paths_.settings);
    Mode show_mode = mode();
    std::string show_name;
    if (layout_dialogs_.draw(&settings_, &show_mode, &show_name)) {
        set_mode(show_mode);
        request_named_layout(show_name);
    }
    draw_play_dialogs();
    draw_simulation();
    draw_episodes();
    draw_reevaluate_dialog();
    if (error_dialog_.draw()) status("Diagnostics copied to the clipboard");
    std::string picked;
    if (picker_.draw(&picked)) pick_done(picked);
    std::string run_log;
    if (run_browser_.draw(&run_log)) open_replay(run_log);
    if (new_game_pressed_) {
        new_game_pressed_ = false;
        open_new_game();
    }
    save_if_changed();
}

bool App::working() const {
    if (card_images_.textures().busy() || models_.busy()) return true;
    if (loader_.busy() || reeval_.running() || (run_browser_.is_open() && !run_browser_.ready())) return true;
    if (episodes_.scanning()) return true;
    if (compare_waiting()) return true;
    if (compare_view_.picker_asked() && settings_.tools[mode_index(mode())][tool_index(Tool::COMPARE)]) return true;
    if (attribution_.busy() || attribution_.running() || slot_stats_.building() || attr_waiting_) return true;
    if (tokens_load_ && !evaluator_.status(tokens_load_).finished()) return true;
    if (!attr_expand_.empty() && attribution_.base()) return true;
    if (start_shown_ && !start_page_.fresh()) return true;
    if (simulation_.running()) return true;
    if (!play_.running()) return false;
    return !play_.view().loaded() || auto_playing() || play_.model_read().thinking() ||
           play_.model_read().state() == ModelReader::State::CONNECTING;
}

void App::open_new_game() {
    new_game_.open(
        settings_.new_game, settings_, engine_override_.empty() ? engine_binary_path(settings_) : engine_override_);
}

std::string App::play_engine(Opponent o, std::string *why) const {
    const std::string configured = engine_override_.empty() ? engine_binary_path(settings_) : engine_override_;
    return absolute_path(play_engine_binary(absolute_path(configured), o, why));
}

bool App::start_game(const NewGameSettings &g, const std::vector<std::string> &setup) {
    settings_.new_game = g;
    PlayConfig c;
    std::string why;
    if (!play_config_from(g, &c, &why)) {
        report_error("The game could not start", why, "");
        return false;
    }
    c.setup = setup;
    // A model or socket typed as a relative path is the repository's, as Settings' paths are.
    if (!c.model.empty()) c.model = resolve_path(c.model, "");
    // A zipped export is extracted into the workbench cache for the engine.
    if (c.opponent == Opponent::MODEL && !c.model.empty()) {
        c.model = model_file(c.model, &why);
        if (c.model.empty()) {
            report_error("The model could not be read", why, "");
            return false;
        }
    }
    PlayPaths p;
    p.engine = play_engine(c.opponent, &why);
    if (p.engine.empty()) {
        report_error("No engine for this opponent", why, "");
        return false;
    }
    p.workdir = engine_workdir_path(settings_);
    p.games_dir = default_games_dir();
    p.repo = repo_root();
    p.model_read.socket = socket_path(settings_);
    // Model's Read asks for the served policies, each on its export's spec (policy 0 when none is listed).
    for (const ServedPolicy &sp : served_policies(settings_.models))
        (sp.plan ? p.model_read.plan_policies : p.model_read.policies).push_back(sp.id);
    std::string err;
    if (!play_.start(c, p, &err)) {
        report_error("The game could not start", err, "$ " + p.engine + "\n");
        return false;
    }
    auto_left_ = 0;
    script_.clear();
    sideboard_phase_ = -1;
    sideboard_front_ = false;
    show_start_page(false);
    set_mode(Mode::PLAY);
    status("New game: " + c.deck + " vs " + c.opponent_deck + " (" + opponent_key(c.opponent) + "), seed " +
           std::to_string(c.seed) + "; the engine is dealing");
    return true;
}

bool App::choosing() const {
    return mode() == Mode::PLAY && play_.deciding() && play_.view().loaded() &&
           static_cast<long>(play_.view().cursor()) == play_.pending_index();
}

std::string App::play_state_text() const {
    std::string out;
    switch (play_.state()) {
        case PlaySession::State::NONE:
            return "No game";
        case PlaySession::State::RUNNING:
            out = !play_.view().loaded() ? "Starting the engine\xE2\x80\xA6"
                  : play_.deciding()     ? "Your decision"
                                         : "Opponent is thinking\xE2\x80\xA6";
            break;
        case PlaySession::State::FINISHED:
            out = "Match over";
            break;
        case PlaySession::State::FAILED:
            out = "Game ended: the engine failed";
            break;
        case PlaySession::State::STOPPED:
            out = "Game stopped";
            break;
    }
    if (play_.running() && play_.pass_mode() != PassMode::NONE)
        out += play_.pass_mode() == PassMode::SKIP_TURN ? " \xC2\xB7 F6" : " \xC2\xB7 F2";
    if (play_.concede_queued()) out += " \xC2\xB7 conceding";
    if (play_.model_read().thinking()) out += " \xC2\xB7 the model is reading\xE2\x80\xA6";
    return out;
}

bool App::play_reply(int row) {
    if (!choosing()) {
        status(play_.deciding() ? "An earlier decision: go to your decision (the toolbar's Latest) to choose"
                                : "Not your decision");
        return false;
    }
    std::string err;
    if (!play_.reply(row, &err)) {
        status(err);
        return false;
    }
    return true;
}

void App::play_pass(PassMode mode) {
    const char *label =
        action_info(mode == PassMode::SKIP_TURN ? Action::PLAY_SKIP_TURN : Action::PLAY_TO_END_OF_TURN).label;
    std::string why;
    if (!play_.pass(mode, settings_.stops, &why)) {
        status(std::string("No game loaded: ") + label);
        return;
    }
    if (play_.pass_mode() == mode)
        status(mode == PassMode::SKIP_TURN ? "F6: taking the first choice at every decision until the turn ends"
                                           : "F2: passing until the end of the turn");
}

void App::play_pass_priority() {
    if (!choosing()) {
        status(play_.deciding() ? "An earlier decision: go to your decision (the toolbar's Latest) to pass"
                                : "Not your decision");
        return;
    }
    const Match *m = play_.match();
    std::string err;
    const std::shared_ptr<const rmstate::DecodedFrame> f =
        m->frame(static_cast<size_t>(play_.pending_index()), play_.config().seat, &err);
    if (!f) {
        status("Your decision's frame does not read: " + err);
        return;
    }
    const PassFacts facts =
        read_pass_facts(agents::DecisionView(m->stream(play_.config().seat), *f, play_.config().seat));
    if (facts.pass_row < 0) {
        status("Nothing to pass: this decision is not a priority decision");
        return;
    }
    play_reply(facts.pass_row);
}

void App::open_concede(bool match) {
    if (!play_.running()) {
        status("No game to concede");
        return;
    }
    concede_.open(match);
}

void App::auto_play(long decisions, const std::string &until) {
    auto_left_ = decisions;
    auto_until_ = until;
    auto_rng_ = play_.config().seed * 0x2545F4914F6CDD1Dull + 7;
}

// Answers the pending decision with auto_play's rule, unless its condition holds there.
void App::step_auto_play() {
    if (!play_.deciding() || !choosing() || tools_.sideboard().sending() || table_.plan_sending()) return;
    if (!script_.empty()) {
        const int row = script_.front();
        script_.pop_front();
        play_reply(row);
        return;
    }
    if (auto_left_ == 0) return;
    const Match *m = play_.match();
    const size_t index = static_cast<size_t>(play_.pending_index());
    std::string err;
    const std::shared_ptr<const rmstate::DecodedFrame> f = m->frame(index, play_.config().seat, &err);
    if (!f) return;
    const agents::DecisionView v(m->stream(play_.config().seat), *f, play_.config().seat);
    if (auto_play_holds(auto_until_, v)) {
        auto_left_ = 0;
        status("Stopped at decision " + std::to_string(index + 1) + " (" + auto_until_ + ")");
        return;
    }
    const int rows = static_cast<int>(v.n());
    if (rows <= 0) return;
    if (play_reply(static_cast<int>(next_random(&auto_rng_) % static_cast<uint64_t>(rows))) && auto_left_ > 0)
        --auto_left_;
}

void App::poll_play() {
    play_.poll(settings_.stops);
    if (play_.running() && play_.view().loaded() && !play_dealt_)
        status(
            "The game has begun: click the Table's cards, or choose in Choices (a click, or \xE2\x86\x91 / "
            "\xE2\x86\x93 and Enter); " +
            shortcut(Action::PLAY_PASS) + " passes priority, " + shortcut(Action::PLAY_TO_END_OF_TURN) +
            " passes to the end of the turn, " + shortcut(Action::PLAY_SKIP_TURN) + " skips it");
    play_dealt_ = play_.view().loaded();
    for (const std::string &n : play_.take_notes()) status(n);
    std::string title, message, detail;
    if (play_.take_failure(&title, &message, &detail)) {
        auto_left_ = 0;
        status(title);
        report_error(title, message, detail);
    }
    if (play_.take_model_failure(&message))
        report_error("Model's Read stopped",
            "Model's Read could not go on, so your decisions are no longer evaluated; the game goes on without it.",
            message + "\n");
    if (play_.take_finished() && play_.match()) {
        const MatchSummary s = summarize_match(*play_.match(), play_.config().seat);
        add_recent(&settings_.recent, play_.log_path());
        status("Match over: " + s.title + (s.score.empty() ? "" : " " + s.score));
        game_over_.open(s);
    }
    tools_.sideboard().step(play_);
    follow_sideboarding();
    if (choosing() && play_.match()) {
        const int planned = table_.plan_reply(*play_.match(), play_.pending_index(), play_.config().seat);
        if (planned >= 0) play_reply(planned);
        const std::string plan_status = table_.take_status();
        if (!plan_status.empty()) status(plan_status);
    }
    step_auto_play();
}

// The Sideboard tool comes to the front when the human's sideboarding phase begins, the Table when
// the next game's first decision arrives.
void App::follow_sideboarding() {
    const Match *m = play_.match();
    if (!play_.deciding() || !m || mode() != Mode::PLAY) return;
    const DecisionInfo &d = m->decisions[static_cast<size_t>(play_.pending_index())];
    const int phase = d.sideboarding ? d.game : -1;
    if (d.sideboarding && phase != sideboard_phase_) {
        set_tool_open(Mode::PLAY, Tool::SIDEBOARD, true);
        focus_tool(Tool::SIDEBOARD);
        sideboard_front_ = true;
        status("Sideboarding before game " + std::to_string(d.game + 1) +
               ": plan your swaps in the Sideboard tool (or choose rows in Choices)");
    } else if (!d.sideboarding && sideboard_front_) {
        focus_tool(Tool::TABLE);
        sideboard_front_ = false;
    }
    sideboard_phase_ = phase;
}

void App::set_sideboard_spec(const std::string &spec) {
    sideboard_spec_ = spec;
}

// A --sideboard-plan spec, applied at the human's first sideboarding decision.
void App::apply_sideboard_spec() {
    if (sideboard_spec_.empty() || mode() != Mode::PLAY || !choosing() || tools_.sideboard().sending()) return;
    SideboardView &v = tools_.sideboard();
    v.set_choosing(true);
    v.update(tools_.data(), session());
    if (!v.model().seat_decides) return;
    std::string why;
    if (!v.apply_spec(sideboard_spec_, &why)) status("--sideboard-plan: " + why);
    sideboard_spec_.clear();
}

void App::draw_play_dialogs() {
    NewGameSettings g;
    if (new_game_.draw(&g)) start_game(g);
    bool match = false;
    if (concede_.draw(&match)) {
        play_.concede(match);
        if (!play_.concede_queued()) status(std::string("Conceded the ") + (match ? "match" : "game"));
    }
    switch (game_over_.draw()) {
        case GameOverDialog::Choice::OPEN_REPLAY:
            open_replay(game_over_.summary().log_path);
            break;
        case GameOverDialog::Choice::NEW_GAME:
            open_new_game();
            break;
        case GameOverDialog::Choice::NONE:
            break;
    }
}

void App::open_simulate() {
    simulate_dialog_.open(
        settings_.simulate, settings_, engine_override_.empty() ? engine_binary_path(settings_) : engine_override_);
}

bool App::start_simulation(const SimulateSettings &g) {
    settings_.simulate = g;
    SimConfig c;
    std::string why;
    if (!sim_config_from(g, &c, &why)) {
        report_error("The simulation could not start", why, "");
        return false;
    }
    SimPaths p;
    p.engine = engine_override_.empty() ? engine_binary_path(settings_) : engine_override_;
    p.workdir = engine_workdir_path(settings_);
    p.root = default_simulations_dir();
    p.repo = repo_root();
    std::string err;
    if (!simulation_.start(c, p, &err)) {
        report_error("The simulation could not start", err, "$ " + p.engine + "\n");
        return false;
    }
    sim_single_ = c.matches == 1;
    if (!sim_single_) sim_view_.open(p.root);
    status("Simulating " + sim_entrant_text(c.entrants[0]) + " vs " + sim_entrant_text(c.entrants[1]) + ": " +
           std::to_string(c.matches) + (c.matches == 1 ? " match" : " matches") + " in " + simulation_.dir());
    return true;
}

bool App::open_simulation(const std::string &dir) {
    std::string err;
    if (!simulation_.open(dir, &err)) {
        report_error("The simulation could not be opened", err, "");
        return false;
    }
    sim_single_ = false;
    sim_view_.open(default_simulations_dir());
    add_recent(&settings_.recent, simulation_.dir());
    status("Opened the simulation " + file_name(simulation_.dir()) + ": " + simulation_.progress_text());
    return true;
}

void App::show_simulations() {
    sim_view_.open(default_simulations_dir());
}

// A batch's end: one match opens in Replay (its failure in the error dialog); several say how it went.
void App::poll_simulation() {
    simulation_.poll();
    if (!simulation_.take_finished()) return;
    sim_view_.refresh();
    const std::vector<SimMatch> &ms = simulation_.matches();
    if (sim_single_ && ms.size() == 1) {
        sim_single_ = false;
        if (ms[0].state == SimState::FINISHED) {
            open_replay(ms[0].log);
        } else {
            run_simulation_request({SimulationRequest::Kind::FAILURE, "", 0});
        }
        return;
    }
    const SimTally t = tally_simulation(ms);
    status("Simulation done: " + std::to_string(t.wins[0]) + "-" + std::to_string(t.wins[1]) +
           (t.draws ? " (" + std::to_string(t.draws) + " drawn)" : "") +
           (t.failed ? ", " + std::to_string(t.failed) + " failed" : "") + " \xC2\xB7 " + simulation_.dir());
}

void App::draw_simulation() {
    SimulateSettings g;
    if (simulate_dialog_.draw(&g)) start_simulation(g);
    run_simulation_request(sim_view_.draw(simulation_));
}

void App::run_simulation_request(const SimulationRequest &r) {
    switch (r.kind) {
        case SimulationRequest::Kind::NONE:
            return;
        case SimulationRequest::Kind::OPEN_LOG:
            open_replay(r.path);
            return;
        case SimulationRequest::Kind::FAILURE: {
            if (r.match >= simulation_.matches().size()) return;
            const SimMatch &m = simulation_.matches()[r.match];
            std::string cmd;
            for (const std::string &a : simulation_.command(r.match)) cmd += (cmd.empty() ? "$ " : " ") + a;
            report_error("Match " + std::to_string(m.index + 1) + " failed",
                "The engine of match " + std::to_string(m.index + 1) + " (seed " + std::to_string(m.seed) +
                    ") failed: " + m.error + ". The other matches are not affected. Its stderr is " + m.stderr_path +
                    ".",
                (cmd.empty() ? "" : cmd + "\n") + simulation_.stderr_tail(r.match));
            return;
        }
        case SimulationRequest::Kind::NEW:
            open_simulate();
            return;
        case SimulationRequest::Kind::OPEN_PAST:
            open_simulation(r.path);
            return;
        case SimulationRequest::Kind::PICK:
            open_file_picker(PICK_SIMULATION);
            return;
        case SimulationRequest::Kind::CANCEL:
            simulation_.cancel();
            status("Simulation cancelled: " + simulation_.progress_text());
            return;
    }
}

// File → Recent Simulations: the simulations directory's newest, read as the menu opens.
void App::draw_recent_simulations() {
    if (!ImGui::BeginMenu("Recent Simulations")) return;
    if (ImGui::IsWindowAppearing()) recent_sims_ = list_simulations(default_simulations_dir(), RECENT_MAX);
    for (size_t i = 0; i < recent_sims_.size(); ++i) {
        ImGui::PushID(static_cast<int>(i));
        if (ImGui::MenuItem(recent_sims_[i].label.c_str())) open_simulation(recent_sims_[i].dir);
        ImGui::SetItemTooltip("%s", recent_sims_[i].dir.c_str());
        ImGui::PopID();
    }
    if (recent_sims_.empty()) ImGui::TextDisabled("No simulations yet");
    ImGui::EndMenu();
}

void App::open_save_picker() {
    const ReplaySession &s = session();
    const std::string log = mode() == Mode::PLAY ? play_.log_path() : s.loaded() ? s.match()->log_path : "";
    if (log.empty() || (mode() == Mode::PLAY && !play_.started())) {
        status("No game to save: start one (Game \xE2\x86\x92 New Game vs Model) or open a replay");
        return;
    }
    const char *home = std::getenv("HOME");
    picker_.open_save("Save Decision Log", PICK_SAVE_LOG, FileFilter::DECISION_LOGS, home ? home : repo_root(),
        file_name(log), settings_.recent);
}

bool App::save_log_to(const std::string &path, std::string *err) {
    const ReplaySession &s = session();
    const std::string log = mode() == Mode::PLAY ? play_.log_path() : s.loaded() ? s.match()->log_path : "";
    std::string bytes;
    if (log.empty() || !read_file(log, &bytes)) {
        *err = log.empty() ? "no decision log" : "cannot read " + log;
        return false;
    }
    if (!write_file_atomic(path, bytes, err)) return false;
    add_recent(&settings_.recent, path);
    return true;
}

bool App::open_replay(const std::string &log, const std::vector<std::string> &episodes) {
    if (loader_.busy()) {
        status("Still opening a game: wait, or cancel it in the status bar");
        return false;
    }
    LoadRequest req;
    req.log_path = log;
    req.episodes = episodes;
    opened_episodes_.clear();
    for (const std::string &e : episodes) opened_episodes_.push_back(absolute_path(e));
    req.engine = replay_engine();
    req.workdir = engine_workdir_path(settings_);
    req.cache_root = replay_cache_root();
    replay_.set_playing(false, ImGui::GetTime());
    load_started_ = ImGui::GetTime();
    loader_.start(req);
    show_start_page(false);
    set_mode(Mode::REPLAY);
    status("Opening " + file_name(log) + " …");
    return true;
}

bool App::open_episode(const std::string &path) {
    std::string err;
    const std::string log = absolute_path(log_for_episode(path, engine_workdir_path(settings_), &err));
    if (log.empty()) {
        report_error("No decision log for the episode",
            "The episode " + file_name(path) +
                " joins a replay of its decision log, which was not found: open the log with File → Open Replay "
                "first, or keep the episode beside it.",
            err + "\n");
        return false;
    }
    if (replay_.loaded() && replay_.match()->log_path == log && target_decision_ < 0)
        target_decision_ = static_cast<int>(replay_.cursor());
    return open_replay(log, {path});
}

void App::open_run(const std::string &dir) {
    run_browser_.open(absolute_path(dir));
    add_recent(&settings_.recent, absolute_path(dir));
    set_mode(Mode::REPLAY);
}

void App::open_episode_directory(const std::string &dir) {
    const std::string path = absolute_path(dir);
    episodes_.open(path, engine_workdir_path(settings_));
    settings_.episodes_dir = path;
    status("Indexing the episodes under " + path + " â¦");
}

void App::episode_rows_when_indexed(int select, int open) {
    episodes_select_ = select;
    episodes_open_ = open;
}

void App::show_episodes() {
    if (!episodes_.has_directory() && path_kind(settings_.episodes_dir) == PathKind::DIRECTORY) {
        open_episode_directory(settings_.episodes_dir);
        return;
    }
    episodes_.show();
}

// The Episodes window; a finished scan says what it found.
void App::draw_episodes() {
    if (episodes_.poll()) {
        const EpisodeIndex &x = episodes_.index();
        if (x.cancelled) {
            status("Indexing cancelled");
        } else {
            status("Indexed " + std::to_string(x.matches.size()) + " matches (" + std::to_string(x.episodes) +
                   " episodes) under " + x.root + " in " + seconds_text(x.seconds) +
                   (x.problems.empty() ? "" : ", " + std::to_string(x.problems.size()) + " files left out"));
        }
        if (episodes_select_ >= 0) episodes_.select(episodes_select_);
        if (episodes_open_ >= 0) run_episode_request(episodes_.activate(episodes_open_));
        episodes_select_ = episodes_open_ = -1;
    }
    const std::string opened = replay_.loaded() ? replay_.match()->log_path : std::string();
    run_episode_request(episodes_.draw(opened));
}

void App::run_episode_request(const EpisodeBrowserRequest &r) {
    switch (r.kind) {
        case EpisodeBrowserRequest::Kind::NONE:
            return;
        case EpisodeBrowserRequest::Kind::OPEN_MATCH:
            open_replay(r.path);
            return;
        case EpisodeBrowserRequest::Kind::NO_LOG:
            status("No decision log for " + r.path + ": its episodes join a replay of the log, which was not found");
            return;
        case EpisodeBrowserRequest::Kind::PICK:
            open_file_picker(PICK_EPISODES);
            return;
        case EpisodeBrowserRequest::Kind::RESCAN:
            open_episode_directory(episodes_.directory());
            return;
        case EpisodeBrowserRequest::Kind::PROBLEMS: {
            const size_t n = episodes_.index().problems.size();
            report_error("Files left out of the index",
                std::to_string(n) + (n == 1 ? " file" : " files") + " under " + episodes_.directory() +
                    " could not be indexed: not an episode or a decision log, cut short, or of another match than "
                    "the log beside it. The other matches are not affected.",
                episodes_.problems_text(200));
            return;
        }
    }
}

void App::open_file_picker(PickPurpose purpose) {
    std::string start = settings_.recent.empty() ? std::string() : parent_dir(settings_.recent.front());
    if (replay_.loaded()) start = parent_dir(replay_.match()->log_path);
    if (purpose == PICK_RUN) start = run_dir_path(settings_);
    if (purpose == PICK_SIMULATION) start = default_simulations_dir();
    if (purpose == PICK_EPISODES)
        start = settings_.episodes_dir.empty() ? run_dir_path(settings_) : parent_dir(settings_.episodes_dir);
    if (start.empty() || path_kind(start) != PathKind::DIRECTORY) start = repo_root();
    const char *titles[] = {"Open Replay", "Open Trajectory Episode", "Open Run Directory", "Save Decision Log",
        "Open Simulation", "Open Episode Directory"};
    const FileFilter filters[] = {FileFilter::DECISION_LOGS, FileFilter::EPISODES, FileFilter::DIRECTORIES,
        FileFilter::DECISION_LOGS, FileFilter::DIRECTORIES, FileFilter::DIRECTORIES};
    picker_.open(titles[purpose], purpose, filters[purpose], start, settings_.recent);
}

void App::pick_done(const std::string &path) {
    if (picker_.purpose() == PICK_SAVE_LOG) {
        std::string err;
        if (save_log_to(path, &err)) {
            status("Saved the decision log to " + path);
        } else {
            report_error("The decision log was not saved", "It could not be copied to " + path + ".", err + "\n");
        }
        return;
    }
    if (picker_.purpose() == PICK_EPISODES) {
        open_episode_directory(path);
        return;
    }
    if (picker_.purpose() == PICK_SIMULATION || file_exists(path + "/simulation.json")) {
        open_simulation(path);
        return;
    }
    if (path_kind(path) == PathKind::DIRECTORY) {
        open_run(path);
        return;
    }
    const bool episode = path.size() > 7 && path.compare(path.size() - 7, 7, ".rmtraj") == 0;
    if (episode) {
        open_episode(path);
    } else {
        open_replay(path);
    }
}

std::string App::load_phase(double *fraction) const {
    *fraction = -1;
    if (!loader_.busy()) return "";
    std::string phase;
    loader_.progress(&phase, fraction);
    return phase;
}

void App::set_load_target(int decision, int view, int plan_step) {
    target_decision_ = decision;
    target_view_ = view;
    target_plan_step_ = plan_step;
}

std::string App::replay_engine() const {
    return replay_engine_binary(engine_override_.empty() ? engine_binary_path(settings_) : engine_override_);
}

// Takes a finished load: the match into the session, or the error dialog.
void App::poll_loader() {
    if (!loader_.busy() || !loader_.finished()) return;
    LoadOutcome o;
    if (!loader_.take(&o)) return;
    install(&o);
}

void App::install(LoadOutcome *o) {
    const double took = ImGui::GetTime() - load_started_;
    load_notes_ = o->notes;
    if (o->status == LoadOutcome::Status::CANCELLED) {
        status("Opening cancelled");
        target_decision_ = target_view_ = target_plan_step_ = -1;
        return;
    }
    if (o->status == LoadOutcome::Status::FAILED) {
        status(o->title);
        report_error(o->title, o->message, o->detail);
        target_decision_ = target_view_ = target_plan_step_ = -1;
        return;
    }
    Match &m = *o->match;
    add_recent(&settings_.recent, m.log_path);
    for (const std::string &e : opened_episodes_) add_recent(&settings_.recent, e);
    std::string msg = "Loaded " + file_name(m.log_path) + ": " + std::to_string(m.decisions.size()) + " decisions";
    size_t games = 0;
    for (const GameSpan &g : m.games) games += g.sideboarding ? 0 : 1;
    if (m.bo3()) msg += ", " + std::to_string(games) + " games";
    msg += ", " + m.result.text + (o->replayed ? " (replayed in " + seconds_text(took) + ")" : " (from the cache)");
    if (!m.episode_files.empty())
        msg += "; " + std::to_string(m.episode_files.size()) + " episode" + (m.episode_files.size() == 1 ? "" : "s") +
               ", " + std::to_string(m.episode_steps.size()) + " decisions joined";
    if (m.plans.built)
        msg += "; " + std::to_string(m.plans.steps.size()) + " plan steps, " + std::to_string(m.plans.plans.size()) +
               " plans";
    else if (m.plans.present)
        msg += "; plans not read: " + m.plans.error;
    size_t cursor = target_decision_ >= 0 ? static_cast<size_t>(target_decision_) : 0;
    if (target_plan_step_ >= 0 && static_cast<size_t>(target_plan_step_) < m.plans.steps.size())
        cursor = m.plans.steps[static_cast<size_t>(target_plan_step_)].decision;
    replay_.set_match(std::move(o->match), cursor);
    if (target_view_ >= 0) replay_.set_view(target_view_);
    target_decision_ = target_view_ = target_plan_step_ = -1;
    status(msg);
    if (!o->title.empty()) report_error(o->title, o->message, o->detail);
    reevaluate_on_open();
}

bool App::open_reevaluate() {
    if (mode() != Mode::REPLAY || !replay_.loaded()) {
        status("Re-evaluate: open a replay in Replay first");
        return false;
    }
    reeval_dialog_.open(served_policies(settings_.models), settings_.models.reevaluate_on_open);
    return true;
}

void App::draw_reevaluate_dialog() {
    ReevalRequest r;
    bool on_open = settings_.models.reevaluate_on_open;
    std::vector<ReevaluateDialog::Series> series;
    if (const Match *m = replay_.match())
        for (int64_t id : reevaluated_series(*m)) {
            const std::map<int64_t, uint64_t> &v = tools_.data().values().versions;
            auto it = v.find(id);
            series.push_back({id, policy_label(id, it == v.end() ? 0 : it->second)});
        }
    const ReevaluateDialog::Choice c = reeval_dialog_.draw(&r, &on_open, series);
    settings_.models.reevaluate_on_open = on_open;
    if (c == ReevaluateDialog::Choice::REMOVE) remove_reevaluated(reeval_dialog_.removed());
    if (c == ReevaluateDialog::Choice::REEVALUATE) reevaluate(r, true);
    if (c == ReevaluateDialog::Choice::SETTINGS) open_settings(SettingsDialog::MODELS);
}

// The evaluator follows the settings: the socket, the engine that writes the cards file.
void App::configure_evaluator() {
    ReplayEvaluator::Config c;
    c.socket = socket_path(settings_);
    c.engine = replay_engine();
    c.workdir = engine_workdir_path(settings_);
    c.cards_path = workbench_cache_dir() + "/replay_evaluator/cards-" + std::to_string(getpid()) + ".rmst";
    evaluator_.configure(c);
}

bool App::plan_state_at(uint64_t serial, const featurize::FeatureSpec &spec, size_t index, int seat, bool before,
    featurize::PlanState *out, std::string *err) {
    const Match *m = session().match();
    if (!m || m->serial != serial) {
        *err = "the match is no longer open";
        return false;
    }
    const PlanRows rows = recorded_plan_rows(*m);
    if (plan_track_serial_ != serial || plan_track_.rows() != rows) {
        plan_track_.reset(rows);
        plan_track_serial_ = serial;
    }
    MatchPlanFrames frames(*m);
    const featurize::PlanState *ps = plan_track_.at(spec, &frames, index, seat, before, err);
    if (!ps) return false;
    *out = *ps;
    return true;
}

bool App::reevaluate(ReevalRequest r, bool asked) {
    Match *m = replay_.match();
    if (!m || m->live) {
        status("Re-evaluate: open a replay in Replay first");
        return false;
    }
    configure_evaluator();
    if (r.cache_root.empty()) r.cache_root = eval_cache_root();
    if (r.engine.empty()) r.engine = replay_engine();
    if (asked) r.use_server = true;
    reeval_asked_ = asked;
    reeval_.start(m, &evaluator_, r);
    if (reeval_.running()) {
        poll_reevaluation();
    } else {
        report_reevaluation();
    }
    return true;
}

// A running re-evaluation is cancelled first: it would merge the series again.
bool App::remove_reevaluated(int64_t id) {
    Match *m = replay_.match();
    if (!m || m->live) return false;
    const std::vector<int64_t> have = reevaluated_series(*m);
    if (std::find(have.begin(), have.end(), id) == have.end()) return false;
    if (reeval_.running()) reeval_.cancel();
    const size_t entries = remove_reevaluation(m, id);
    status("Removed " + policy_name(id) + ": its evaluations and " + std::to_string(entries) + " cache " +
           (entries == 1 ? "entry" : "entries"));
    return true;
}

// With the setting on: the served policies, both seats; the server asked only while it listens.
void App::reevaluate_on_open() {
    if (!settings_.models.reevaluate_on_open || !replay_.loaded()) return;
    ReevalRequest r;
    r.policies = served_policies(settings_.models);
    if (r.policies.empty()) return;
    r.use_server = socket_listening(socket_path(settings_));
    reevaluate(r, false);
}

void App::poll_reevaluation() {
    if (!reeval_.running()) return;
    reeval_.poll(replay_.match());
    if (!reeval_.running()) report_reevaluation();
}

// A re-evaluation's end: the status bar says what it did (after what it said, for one that opened with
// the replay); a failure opens the error dialog (one that opened with the replay only when a server was
// there to ask).
void App::report_reevaluation() {
    if (reeval_.state() == Reevaluation::State::IDLE) return;
    status(reeval_asked_ ? reeval_.summary() : status_ + " \xC2\xB7 " + reeval_.summary());
    if (reeval_.state() != Reevaluation::State::FAILED || (!reeval_asked_ && reeval_.no_server())) return;
    if (reeval_.no_server()) {
        report_error("No inference server",
            "Re-evaluation needs the inference server: none listens at the configured socket. Start it with "
            "Settings \xE2\x86\x92 Models \xE2\x86\x92 Start the server with the workbench (or rmserve --socket "
            "PATH --policy ID=MODEL), then re-evaluate.",
            reeval_.error() + "\n");
        return;
    }
    report_error("Re-evaluation failed",
        "The replay's decisions were not evaluated: the featurizer's inputs could not be made from the engine, or "
        "the inference server refused the connection (a policy it does not serve, or a model of other tables than "
        "the engine's: rmtrain retable <run>), went away or did not answer. The evaluations already shown stay.",
        reeval_.error() + "\n");
}

bool App::next_swing() {
    replay_.set_playing(false, ImGui::GetTime());
    if (!tools_.next_swing(replay_)) {
        status("No later swing");
        return false;
    }
    status("Next swing: decision " + std::to_string(replay_.cursor() + 1));
    return true;
}

std::string App::status_mode_text() const {
    if (mode() == Mode::PLAY) {
        if (!play_.started()) return "Play \xC2\xB7 no game";
        const PlayConfig &c = play_.config();
        return std::string("Play \xC2\xB7 you are ") + (c.seat == 0 ? "A" : "B") + " \xC2\xB7 vs " +
               opponent_key(c.opponent);
    }
    const Match *m = replay_.match();
    const int inferred = m ? m->inferred_seat() : -1;
    return std::string("Replay · view ") + view_name(replay_.view()) +
           (inferred < 0 ? "" : std::string(" · imported, seat ") + (inferred == VIEW_A ? "A" : "B") + " inferred");
}

void App::set_mode(Mode m) {
    if (settings_.mode == m) return;
    settings_.mode = m;
    status(std::string("Mode: ") + mode_title(m));
}

void App::request_preset(int index) {
    request_layout(presets()[static_cast<size_t>(index)].root, presets()[static_cast<size_t>(index)].name);
}

bool App::request_named_layout(const std::string &name) {
    const NamedLayouts &all = settings_.layouts[mode_index(mode())];
    const int i = find_named_layout(all, name);
    if (i < 0) return false;
    request_layout(all[static_cast<size_t>(i)].root, all[static_cast<size_t>(i)].name);
    return true;
}

SaveResult App::save_current_layout(const std::string &name, bool overwrite, std::string *why) {
    const int mi = mode_index(mode());
    return save_named_layout(&settings_.layouts[mi], name, capture_layout(mode(), settings_.tools[mi]), overwrite, why);
}

void App::request_layout(const LayoutNode &root, const std::string &label) {
    const int mi = mode_index(mode());
    pending_[mi] = true;
    pending_root_[mi] = root;
    show_start_page(false);
    status("Layout: " + label);
}

void App::begin_key_capture(Action a) {
    settings_dialog_.begin_key_capture(a);
}

std::string App::engine_health() const {
    return engine_found_ ? "Engine: found" : "Engine: missing";
}

std::string App::inference_health() const {
    const InferenceServer::State s = server_.state();
    if (s != InferenceServer::State::OFF && s != InferenceServer::State::EXTERNAL) return server_state_text(s);
    return socket_present_ ? "Inference: socket present" : "Inference: not connected";
}

// The server Settings → Models has the workbench start, in an interactive session: started, started
// again when its configuration changes or Restart server is pressed, stopped when the setting is
// turned off. A failure is reported once and not retried until the configuration or Restart changes.
void App::run_server() {
    const bool restart = settings_dialog_.take_server_restart();
    if (!persist_ || !settings_.models.start_server) {
        if (server_.state() != InferenceServer::State::OFF) server_.stop();
        settings_dialog_.set_server_status("", false);
        return;
    }
    const ServerConfig c = server_config();
    if (restart || server_.state() == InferenceServer::State::OFF || server_config_key(c) != server_.key()) {
        server_.start(c);
        if (server_.state() == InferenceServer::State::FAILED)
            report_error("The inference server did not start", server_.message(), server_.detail());
    } else if (server_.poll()) {
        report_error("The inference server stopped", server_.message(), server_.detail());
    }
    const InferenceServer::State s = server_.state();
    settings_dialog_.set_server_status(
        s == InferenceServer::State::FAILED ? server_.message() : std::string(server_state_text(s)).substr(11),
        s == InferenceServer::State::FAILED);
}

ServerConfig App::server_config() const {
    ServerConfig c;
    c.binary = parent_dir(absolute_path(engine_binary_path(settings_))) + "/rmserve";
    c.socket = socket_path(settings_);
    c.cwd = repo_root();
    c.log_dir = workbench_cache_dir() + "/rmserve";
    for (const PolicyEntry &p : settings_.models.policies) c.policies.push_back({p.id, policy_model_path(p)});
    return c;
}

// The configured engine binary and socket, looked at again when their paths change or a second
// has passed.
void App::check_health() {
    const std::string engine = engine_binary_path(settings_), socket = socket_path(settings_);
    const std::string key = engine + '\n' + socket;
    const double now = ImGui::GetTime();
    if (key == health_paths_ && health_checked_ >= 0 && now - health_checked_ < 1.0) return;
    health_paths_ = key;
    health_checked_ = now;
    engine_found_ = is_executable(engine);
    socket_present_ = !socket.empty() && path_kind(socket) == PathKind::SOCKET;
}

void App::set_tool_open(Mode m, Tool t, bool open) {
    settings_.tools[mode_index(m)][tool_index(t)] = open;
    if (open) dock_home_if_lost(m, t);
}

void App::set_font(const FontChoice &c) {
    settings_.font = sanitize_font_choice(c);
}

void App::set_theme(const std::string &id) {
    settings_.theme = find_theme(id) >= 0 ? id : DEFAULT_THEME;
}

void App::open_settings(SettingsDialog::Tab tab) {
    settings_dialog_.open(tab);
}

void App::report_error(const std::string &title, const std::string &message, const std::string &detail) {
    error_dialog_.open(title, message, detail);
}

void App::status(const std::string &message) {
    status_ = message;
}

// Esc closes menus and combo boxes (a modal dialog closes itself on Esc); the bound keys act
// outside text fields and popups.
void App::handle_keys() {
    if (ImGui::IsKeyPressed(ImGuiKey_Escape, false)) ImGui::ClosePopupsExceptModals();
    if (ImGui::GetIO().WantTextInput || ImGui::IsPopupOpen("", ImGuiPopupFlags_AnyPopupId)) return;
    for (int a = 0; a < ACTION_COUNT; ++a)
        if (chord_pressed(settings_.keys[a], action_info(static_cast<Action>(a)).repeat))
            run_action(static_cast<Action>(a));
}

void App::run_action(Action a) {
    const ActionInfo &info = action_info(a);
    if ((info.scope == Scope::REPLAY && mode() != Mode::REPLAY) || (info.scope == Scope::PLAY && mode() != Mode::PLAY))
        return;
    const bool nav =
        a == Action::REPLAY_FIRST || a == Action::REPLAY_PREV || a == Action::REPLAY_NEXT || a == Action::REPLAY_LAST;
    if (nav && !replay_.loaded()) {
        status(std::string("No game loaded: ") + info.label);
        return;
    }
    if (nav) replay_.set_playing(false, ImGui::GetTime());
    switch (a) {
        case Action::REPLAY_FIRST:
            replay_.first();
            break;
        case Action::REPLAY_PREV:
            replay_.step(-1);
            break;
        case Action::REPLAY_NEXT:
            replay_.step(1);
            break;
        case Action::REPLAY_LAST:
            replay_.last();
            break;
        case Action::PLAY_TO_END_OF_TURN:
            play_pass(PassMode::END_OF_TURN);
            break;
        case Action::PLAY_SKIP_TURN:
            play_pass(PassMode::SKIP_TURN);
            break;
        case Action::MAGNIFY:
            break;
        case Action::OPEN_SETTINGS:
            open_settings();
            break;
        case Action::OPEN_REPLAY:
            open_file_picker(PICK_REPLAY);
            break;
        case Action::SAVE_DECISION_LOG:
            open_save_picker();
            break;
        case Action::NEW_GAME:
            open_new_game();
            break;
        case Action::FIND_IN_LOG:
            not_built(info.label);
            break;
        case Action::OPEN_RUN:
            open_file_picker(PICK_RUN);
            break;
        case Action::START_PAGE:
            show_start_page(true);
            break;
        case Action::CLOSE:
            close_session();
            break;
        case Action::PLAY_PASS:
            play_pass_priority();
            break;
        case Action::REEVALUATE:
            open_reevaluate();
            break;
        case Action::EXPLAIN:
            explain();
            break;
        case Action::SIMULATE:
            open_simulate();
            break;
    }
}

void App::not_built(const char *item) {
    status(std::string("not built yet: ") + item);
}

std::string App::shortcut(Action a) const {
    return chord_label(settings_.keys[action_index(a)]);
}

void App::draw_menu_bar() {
    ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, ImVec2(9, 5));
    ImGui::PushStyleColor(ImGuiCol_HeaderHovered, tok().BTN);
    ImGui::PushStyleColor(ImGuiCol_Header, tok().BTN);
    const bool open = ImGui::BeginMainMenuBar();
    ImGui::PopStyleColor(2);
    ImGui::PopStyleVar();
    if (!open) return;
    const ImVec2 p = ImGui::GetCursorScreenPos();
    const float bar_h = ImGui::GetCurrentWindow()->MenuBarHeight;
    draw_icon(ImGui::GetWindowDrawList(), Icon::LOGO, ImVec2(p.x, ImGui::GetWindowPos().y + (bar_h - 18) / 2));
    ImGui::Dummy(ImVec2(18, 1));
    ImGui::SameLine(0, 4);
    ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, ImVec2(8, 5));
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0, 4));
    if (ImGui::BeginMenu("File")) {
        draw_file_menu();
        ImGui::EndMenu();
    }
    if (ImGui::BeginMenu("Edit")) {
        if (ImGui::MenuItem("Copy Board")) not_built("Copy Board");
        if (ImGui::MenuItem("Copy Decision")) not_built("Copy Decision");
        if (ImGui::MenuItem("Find in Log…", shortcut(Action::FIND_IN_LOG).c_str())) not_built("Find in Log");
        ImGui::Separator();
        if (ImGui::MenuItem("Settings…", shortcut(Action::OPEN_SETTINGS).c_str())) open_settings();
        ImGui::EndMenu();
    }
    if (ImGui::BeginMenu("View")) {
        draw_view_menu();
        ImGui::EndMenu();
    }
    if (ImGui::BeginMenu("Game")) {
        if (ImGui::MenuItem("New Game vs Model…", shortcut(Action::NEW_GAME).c_str())) open_new_game();
        if (ImGui::MenuItem("Sideboard…")) show_tool(Tool::SIDEBOARD);
        ImGui::Separator();
        if (ImGui::MenuItem("Concede Game", "-2", false, play_.running())) open_concede(false);
        if (ImGui::MenuItem("Concede Match", "-3", false, play_.running())) open_concede(true);
        ImGui::EndMenu();
    }
    if (ImGui::BeginMenu("Analysis")) {
        const bool can_reeval = mode() == Mode::REPLAY && replay_.loaded();
        if (ImGui::MenuItem("Re-evaluate\xE2\x80\xA6", shortcut(Action::REEVALUATE).c_str(), false, can_reeval))
            open_reevaluate();
        if (!can_reeval) ImGui::SetItemTooltip("Open a replay in Replay first");
        if (reeval_.running() && ImGui::MenuItem("Cancel Re-evaluation")) reeval_.cancel();
        if (ImGui::MenuItem(
                "Explain Decision (Attribution)", shortcut(Action::EXPLAIN).c_str(), false, session().loaded()))
            explain();
        if (attribution_.running() && ImGui::MenuItem("Cancel Attribution")) attribution_.cancel();
        if (ImGui::MenuItem("Tokens")) show_tool(Tool::TOKENS);
        if (ImGui::MenuItem("Compare Policies\xE2\x80\xA6")) show_tool(Tool::COMPARE);
        if (ImGui::MenuItem("Biggest Swings")) show_tool(Tool::SWINGS);
        if (ImGui::MenuItem("Models")) show_tool(Tool::MODELS);
        if (ImGui::MenuItem("Batch Over Episodes…")) not_built("Batch Over Episodes");
        ImGui::EndMenu();
    }
    if (ImGui::BeginMenu("Help")) {
        if (ImGui::MenuItem("About Robomage…")) not_built("About Robomage");
        ImGui::EndMenu();
    }
    ImGui::PopStyleVar(2);
    const char *title = "Robomage Workbench";
    const float title_x = (ImGui::GetWindowWidth() - ImGui::CalcTextSize(title).x) / 2;
    if (title_x > ImGui::GetCursorPosX() + 20) {
        ImGui::SetCursorPosX(title_x);
        ImGui::TextDisabled("%s", title);
    }
    ImGui::EndMainMenuBar();
}

void App::draw_file_menu() {
    if (ImGui::MenuItem("Start Page", shortcut(Action::START_PAGE).c_str(), start_shown_)) show_start_page(true);
    ImGui::Separator();
    if (ImGui::MenuItem("Open Replay (.rmlog)…", shortcut(Action::OPEN_REPLAY).c_str())) open_file_picker(PICK_REPLAY);
    if (ImGui::MenuItem("Open Trajectory Episode…")) open_file_picker(PICK_EPISODE);
    if (ImGui::MenuItem("Open Run Directory…", shortcut(Action::OPEN_RUN).c_str())) open_file_picker(PICK_RUN);
    if (ImGui::MenuItem("Open Episode Directory\xE2\x80\xA6")) open_file_picker(PICK_EPISODES);
    const bool has_episodes = episodes_.has_directory() || !settings_.episodes_dir.empty();
    if (ImGui::MenuItem("Episodes", nullptr, episodes_.is_open(), has_episodes)) show_episodes();
    ImGui::Separator();
    if (ImGui::MenuItem("Simulate Match\xE2\x80\xA6", shortcut(Action::SIMULATE).c_str())) open_simulate();
    if (ImGui::MenuItem("Simulations", nullptr, sim_view_.is_open())) show_simulations();
    if (ImGui::MenuItem("Open Simulation\xE2\x80\xA6")) open_file_picker(PICK_SIMULATION);
    draw_recent_simulations();
    ImGui::Separator();
    if (ImGui::BeginMenu("Open Recent", !settings_.recent.empty())) {
        for (size_t i = 0; i < settings_.recent.size(); ++i) {
            const std::string path = settings_.recent[i];
            ImGui::PushID(static_cast<int>(i));
            const bool exists = path_kind(path) != PathKind::MISSING;
            if (ImGui::MenuItem(file_name(path).c_str(), nullptr, false, exists)) pick_done(path);
            ImGui::SetItemTooltip("%s", path.c_str());
            ImGui::PopID();
        }
        ImGui::EndMenu();
    }
    if (ImGui::MenuItem("Save Decision Log…", shortcut(Action::SAVE_DECISION_LOG).c_str())) open_save_picker();
    const bool play = mode() == Mode::PLAY;
    if (ImGui::MenuItem(
            play ? "Close Game" : "Close Replay", shortcut(Action::CLOSE).c_str(), false, !play || !play_.running()))
        close_session();
    if (play && play_.running())
        ImGui::SetItemTooltip("The game is running: concede it first (Game \xE2\x86\x92 Concede)");
    ImGui::Separator();
    if (ImGui::MenuItem("Exit")) quit_ = true;
}

// View's item for tool `t`: a check mark while it is open; a click opens or closes it.
void App::view_menu_tool(Tool t) {
    const Mode m = mode();
    const bool open = settings_.tools[mode_index(m)][tool_index(t)];
    if (ImGui::MenuItem(tool_info(t).title, nullptr, open)) {
        set_tool_open(m, t, !open);
        show_start_page(false);
    }
}

void App::draw_view_menu() {
    const Mode m = mode();
    // Each section has its own ID scope: the Play preset and the Play mode share a label.
    ImGui::TextDisabled("Tools");
    ImGui::PushID("tools");
    for (int t = 0; t < FIRST_ZONE_TOOL; ++t) view_menu_tool(static_cast<Tool>(t));
    if (ImGui::BeginMenu("Zones")) {
        for (int t = FIRST_ZONE_TOOL; t < TOOL_COUNT; ++t) {
            if (t > FIRST_ZONE_TOOL && (t - FIRST_ZONE_TOOL) % ZONE_TOOLS_PER_SEAT == 0) ImGui::Separator();
            view_menu_tool(static_cast<Tool>(t));
        }
        ImGui::EndMenu();
    }
    ImGui::PopID();
    ImGui::Separator();
    ImGui::TextDisabled("Layout for %s", mode_title(m));
    ImGui::PushID("layout");
    const std::vector<Preset> &all = presets();
    for (size_t i = 0; i < all.size(); ++i)
        if (ImGui::MenuItem(all[i].name)) request_preset(static_cast<int>(i));
    const NamedLayouts &saved = settings_.layouts[mode_index(m)];
    if (!saved.empty()) {
        ImGui::Separator();
        ImGui::TextDisabled("Saved layouts");
        ImGui::PushID("saved");
        for (size_t i = 0; i < saved.size(); ++i) {
            ImGui::PushID(static_cast<int>(i));
            if (ImGui::MenuItem(saved[i].name.c_str())) request_named_layout(saved[i].name);
            ImGui::PopID();
        }
        ImGui::PopID();
    }
    ImGui::Separator();
    if (ImGui::MenuItem("Save Layout As…")) layout_dialogs_.open_save(m);
    if (ImGui::MenuItem("Manage Layouts…")) layout_dialogs_.open_manage(m);
    if (ImGui::MenuItem("Reset Layout")) request_preset(default_preset(m));
    ImGui::PopID();
    ImGui::Separator();
    ImGui::TextDisabled("Mode");
    ImGui::PushID("mode");
    if (ImGui::MenuItem("Play", nullptr, m == Mode::PLAY && !start_shown_)) {
        set_mode(Mode::PLAY);
        show_start_page(false);
    }
    if (ImGui::MenuItem("Replay", nullptr, m == Mode::REPLAY && !start_shown_)) {
        set_mode(Mode::REPLAY);
        show_start_page(false);
    }
    ImGui::PopID();
}

void App::draw_toolbar() {
    ImGuiViewport *vp = ImGui::GetMainViewport();
    const float height = ImGui::GetFrameHeight() + 9;
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(6, 4));
    ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, ImVec2(3, 4));
    ImGui::PushStyleVar(ImGuiStyleVar_WindowBorderSize, 0.0f);
    ImGui::PushStyleColor(ImGuiCol_WindowBg, tok().MENU);
    const ImGuiWindowFlags flags = ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse |
                                   ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoNavFocus;
    if (ImGui::BeginViewportSideBar("##rmwork.toolbar", vp, ImGuiDir_Up, height, flags)) {
        if (icon_button("##open", Icon::OPEN, "Open a replay (.rmlog)")) open_file_picker(PICK_REPLAY);
        ImGui::SameLine();
        if (icon_button("##save", Icon::SAVE, "Save decision log")) open_save_picker();
        toolbar_separator();
        const Segment modes[] = {{"Play", true, Icon::MODE_PLAY, "A live game against a model"},
            {"Replay", true, Icon::MODE_REPLAY, "A recorded game"}};
        int sel = mode() == Mode::PLAY ? 0 : 1;
        if (segmented("##mode", modes, 2, &sel)) {
            set_mode(sel == 0 ? Mode::PLAY : Mode::REPLAY);
            show_start_page(false);
        }
        ImGui::SameLine(0, 6);
        draw_game_combo();
        toolbar_separator();
        if (mode() == Mode::REPLAY) {
            draw_replay_nav();
        } else {
            draw_play_nav();
        }
        bottom_rule(tok().LINE);
    }
    ImGui::End();
    ImGui::PopStyleColor();
    ImGui::PopStyleVar(3);
}

// F2, F6, the newest decision, Concede…; each needs a running game.
void App::draw_play_nav() {
    const bool running = play_.running();
    ImGui::BeginDisabled(!running);
    const std::string f2 = shortcut(Action::PLAY_TO_END_OF_TURN) + " To end of turn";
    const std::string f6 = shortcut(Action::PLAY_SKIP_TURN) + " Skip turn";
    if (ImGui::Button(f2.c_str())) run_action(Action::PLAY_TO_END_OF_TURN);
    ImGui::SetItemTooltip("Pass to the end of the turn; stops if something goes on the stack");
    ImGui::SameLine();
    if (ImGui::Button(f6.c_str())) run_action(Action::PLAY_SKIP_TURN);
    ImGui::SetItemTooltip("Pass to the end of the turn no matter what; first choice at every decision");
    ImGui::EndDisabled();
    ImGui::SameLine();
    const bool behind = play_.view().loaded() && play_.view().cursor() + 1 < play_.view().count();
    if (icon_button("##latest", Icon::LAST, "Your newest decision (an earlier one is shown read-only)", behind))
        play_.view().last();
    ImGui::SameLine();
    ImGui::BeginDisabled(!running);
    if (ImGui::Button("Concede…")) open_concede(false);
    ImGui::SetItemTooltip("Concede (-2 game, -3 match)");
    ImGui::EndDisabled();
}

// The session's games and sideboarding phases (choosing one goes to its first decision).
void App::draw_game_combo() {
    const bool replay = mode() == Mode::REPLAY;
    ReplaySession &live = session();
    const std::string preview = replay && loader_.busy() ? "Opening…"
                                : live.loaded()          ? live.game_label()
                                : replay                 ? "No game loaded"
                                : play_.running()        ? "Starting…"
                                                         : "No game";
    ImGui::SetNextItemWidth(GAME_COMBO_EMS * ImGui::GetFontSize());
    ImGui::PushStyleColor(ImGuiCol_Button, tok().BTN_HOVER);
    if (open_game_combo_ && live.loaded()) {
        ImGui::OpenPopupEx(ImHashStr("##ComboPopup", 0, ImGui::GetID("##game")));
        open_game_combo_ = false;
    }
    if (ImGui::BeginCombo("##game", preview.c_str())) {
        if (!live.loaded()) {
            ImGui::TextDisabled(replay ? "No game loaded: File \xE2\x86\x92 Open Replay"
                                       : "No game: Game \xE2\x86\x92 New Game vs Model");
        } else {
            const Match &m = *live.match();
            const int cur = m.span_of(live.cursor());
            ImGui::TextDisabled("%s", m.title().c_str());
            for (size_t g = 0; g < m.games.size(); ++g) {
                const GameSpan &span = m.games[g];
                std::string label = span.label + "  (" + std::to_string(span.count) + " decisions";
                if (!span.sideboarding && static_cast<size_t>(span.game) < m.result.game_winners.size()) {
                    const int w = m.result.game_winners[static_cast<size_t>(span.game)];
                    label += w == 0 ? ", Player A wins" : w == 1 ? ", Player B wins" : ", a draw";
                }
                label += ")";
                ImGui::PushID(static_cast<int>(g));
                if (ImGui::Selectable(label.c_str(), static_cast<int>(g) == cur)) {
                    live.set_playing(false, ImGui::GetTime());
                    live.go_to(span.first);
                }
                ImGui::PopID();
            }
            ImGui::Separator();
            ImGui::TextDisabled("Result: %s", m.result.text.c_str());
        }
        ImGui::EndCombo();
    }
    ImGui::PopStyleColor();
    if (live.loaded()) ImGui::SetItemTooltip("%s", live.match()->log_path.c_str());
}

// First, previous, play / pause, next, last, next swing (enabled when the viewer sees a later
// swing); the viewer.
void App::draw_replay_nav() {
    const bool loaded = replay_.loaded();
    const double now = ImGui::GetTime();
    const std::string first = "First decision (" + shortcut(Action::REPLAY_FIRST) + ")";
    const std::string prev = "Previous decision (" + shortcut(Action::REPLAY_PREV) + ")";
    const std::string next = "Next decision (" + shortcut(Action::REPLAY_NEXT) + ")";
    const std::string last = "Last decision (" + shortcut(Action::REPLAY_LAST) + ")";
    if (icon_button("##first", Icon::FIRST, first.c_str(), loaded)) run_action(Action::REPLAY_FIRST);
    ImGui::SameLine();
    if (icon_button("##prev", Icon::PREV, prev.c_str(), loaded)) run_action(Action::REPLAY_PREV);
    ImGui::SameLine();
    const bool playing = replay_.playing();
    if (icon_button("##play", playing ? Icon::PAUSE : Icon::PLAY,
            playing ? "Pause" : "Play through, a decision at a time", loaded))
        replay_.set_playing(!playing, now);
    ImGui::SameLine();
    if (icon_button("##next", Icon::NEXT, next.c_str(), loaded)) run_action(Action::REPLAY_NEXT);
    ImGui::SameLine();
    if (icon_button("##last", Icon::LAST, last.c_str(), loaded)) run_action(Action::REPLAY_LAST);
    ImGui::SameLine();
    const bool swing = loaded && tools_.next_swing_target(replay_) >= 0;
    const char *swing_tip = !loaded ? "Next big swing"
                            : swing ? "Next big swing: the next of the Swings tool's rows after this decision"
                                    : "No later swing (they come from the episodes' evaluations the viewer sees)";
    if (icon_button("##swing", Icon::SWING, swing_tip, swing)) next_swing();
    ImGui::SameLine();
    toolbar_separator();
    ImGui::AlignTextToFramePadding();
    ImGui::TextDisabled("View");
    ImGui::SameLine(0, 6);
    const Match *m = replay_.match();
    const char *inferred_tip = " (imported game: this seat's hidden cards are inferred, partly invented)";
    const std::string tips[] = {
        std::string("Seat A's frames and its own log") + (m && m->view_inferred(VIEW_A) ? inferred_tip : ""),
        std::string("Seat B's frames and its own log") + (m && m->view_inferred(VIEW_B) ? inferred_tip : ""),
        std::string("The omniscient frames and the narrative") +
            (m && m->view_inferred(VIEW_OMNI) ? " (imported game: the inferred seat's hidden cards are partly invented)"
                                              : "")};
    const Segment views[] = {{"A", false, Icon::LOGO, tips[0].c_str()}, {"B", false, Icon::LOGO, tips[1].c_str()},
        {"Omni", false, Icon::LOGO, tips[2].c_str()}};
    int view = replay_.view();
    if (segmented("##view", views, 3, &view)) {
        replay_.set_view(view);
        status(std::string("View: ") + view_name(view));
    }
    draw_imported_mark();
}

void App::draw_imported_mark() {
    const Match *m = replay_.match();
    const int inferred = m ? m->inferred_seat() : -1;
    if (inferred < 0) return;
    const char seat = inferred == VIEW_A ? 'A' : 'B';
    const bool invented = m->view_inferred(replay_.view());
    const std::string text = invented ? std::string("IMPORTED \xC2\xB7 this view is partly invented (seat ") + seat +
                                            "'s hidden cards are inferred)"
                                      : std::string("IMPORTED \xC2\xB7 seat ") + seat + "'s hidden cards are inferred";
    ImGui::SameLine(0, 10);
    ImGui::AlignTextToFramePadding();
    ImGui::TextColored(ImGui::ColorConvertU32ToFloat4(invented ? tok().BAD : tok().DIM), "%s", text.c_str());
    ImGui::SetItemTooltip(
        "A recorded game (the log's FLAGS imported=%c): seat %c's hidden information was recorded, "
        "seat %c's (its hand and library) was inferred by the converter. The omniscient view and "
        "seat %c's own show those inferred cards.",
        seat == 'A' ? 'B' : 'A', seat == 'A' ? 'B' : 'A', seat, seat);
}

bool App::draw_progress(const std::string &phase, double fraction, float right_edge) {
    const float bar_w = PROGRESS_EMS * ImGui::GetFontSize();
    const float cancel_w = ImGui::CalcTextSize("Cancel").x + 10;
    const ImVec2 p = ImGui::GetCursorScreenPos();
    const float h = ImGui::GetTextLineHeight();
    const float text_end = right_edge - bar_w - cancel_w - 16;
    if (text_end > p.x) {
        ImGui::PushStyleColor(ImGuiCol_Text, tok().TEXT);
        ImGui::RenderTextEllipsis(
            ImGui::GetWindowDrawList(), p, ImVec2(text_end, p.y + h), text_end, phase.c_str(), nullptr, nullptr);
        ImGui::PopStyleColor();
    }
    ImGui::SetCursorScreenPos(ImVec2(std::max(p.x, text_end + 8), p.y));
    const float shown = fraction < 0 ? static_cast<float>(-ImGui::GetTime()) : static_cast<float>(fraction);
    ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, ImVec2(4, 0));
    ImGui::PushStyleColor(ImGuiCol_PlotHistogram, tok().ACCENT);
    ImGui::ProgressBar(shown, ImVec2(bar_w, h), fraction < 0 ? "" : nullptr);
    ImGui::PopStyleColor();
    ImGui::SameLine(0, 6);
    const bool cancel = ImGui::SmallButton("Cancel");
    ImGui::PopStyleVar();
    ImGui::SameLine(0, 10);
    return cancel;
}

void App::draw_status_bar() {
    ImGuiViewport *vp = ImGui::GetMainViewport();
    const float height = ImGui::GetTextLineHeight() + 7;
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(8, 3));
    ImGui::PushStyleVar(ImGuiStyleVar_WindowBorderSize, 0.0f);
    ImGui::PushStyleColor(ImGuiCol_WindowBg, tok().STATUS);
    const ImGuiWindowFlags flags = ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse |
                                   ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoNavFocus;
    if (ImGui::BeginViewportSideBar("##rmwork.status", vp, ImGuiDir_Down, height, flags)) {
        const ImGuiWindow *w = ImGui::GetCurrentWindow();
        ImGui::GetWindowDrawList()->AddLine(w->Pos, ImVec2(w->Pos.x + w->Size.x, w->Pos.y), tok().LINE);
        status_segment(status_mode_text().c_str());
        const ReplaySession &live = session();
        status_segment(live.decision_text().c_str());
        status_segment(live.turn_text().c_str());
        if (mode() == Mode::REPLAY) {
            status_segment(replay_.decider_text().c_str());
        } else {
            status_segment(play_state_text().c_str());
        }
        status_segment(tools_.status_value().c_str());
        const std::string engine_text = engine_health(), server_text = inference_health();
        const char *engine = engine_text.c_str();
        const char *server = server_text.c_str();
        const float right_w = ImGui::CalcTextSize(engine).x + ImGui::CalcTextSize(server).x + 12 * 2 + 21 + 2;
        const float progress_end = w->Pos.x + w->Size.x - 8 - right_w - 12;
        if (loader_.busy()) {
            double fraction = -1;
            const std::string phase = load_phase(&fraction);
            if (draw_progress(phase, fraction, progress_end)) cancel_load();
        } else if (simulation_.running()) {
            ImGui::PushID("simulation");
            if (draw_progress("Simulating: " + simulation_.progress_text(), simulation_.fraction(), progress_end))
                simulation_.cancel();
            ImGui::PopID();
        } else if (reeval_.running()) {
            ImGui::PushID("reeval");
            if (draw_progress(reeval_.phase(), reeval_.fraction(), progress_end)) reeval_.cancel();
            ImGui::PopID();
        } else if (attribution_.running() && !attribution_.phase().empty()) {
            ImGui::PushID("attribution");
            if (draw_progress(attribution_.phase(), attribution_.fraction(), progress_end)) attribution_.cancel();
            ImGui::PopID();
        } else if (slot_stats_.building()) {
            status_segment(slot_stats_.note().c_str());
        }
        const ImVec2 msg_pos = ImGui::GetCursorScreenPos();
        const float msg_end = w->Pos.x + w->Size.x - 8 - right_w - 12;
        if (msg_end > msg_pos.x) {
            ImGui::PushStyleColor(ImGuiCol_Text, tok().DIM);
            ImGui::RenderTextEllipsis(ImGui::GetWindowDrawList(), msg_pos,
                ImVec2(msg_end, msg_pos.y + ImGui::GetTextLineHeight()), msg_end, status_.c_str(), nullptr, nullptr);
            ImGui::PopStyleColor();
        }
        ImGui::SetCursorScreenPos(ImVec2(std::max(msg_pos.x, w->Pos.x + w->Size.x - 8 - right_w), msg_pos.y));
        health_indicator(engine, engine_found_ ? tok().GOOD : tok().BAD);
        ImGui::SameLine(0, 10);
        status_rule();
        health_indicator(server, socket_present_ ? tok().ACCENT : tok().DIM);
    }
    ImGui::End();
    ImGui::PopStyleColor();
    ImGui::PopStyleVar(2);
}

void App::draw_dock() {
    const Mode m = mode();
    const int mi = mode_index(m);
    ImGuiViewportP *vp = static_cast<ImGuiViewportP *>(ImGui::GetMainViewport());
    const ImRect area = vp->GetBuildWorkRect();
    const ImGuiID ds = dockspace_id(m);
    if (!layout_checked_[mi]) {
        layout_checked_[mi] = true;
        if (!ImGui::DockBuilderGetNode(ds) && !pending_[mi]) {
            pending_[mi] = true;
            pending_root_[mi] = presets()[static_cast<size_t>(default_preset(m))].root;
        }
    }
    if (pending_[mi]) {
        apply_layout(m, pending_root_[mi], area.GetSize(), &settings_.tools[mi]);
        submit_order_[mi] = layout_order(pending_root_[mi]);
        applied_root_[mi] = pending_root_[mi];
        tab_order_frames_[mi] = 3;
        pending_[mi] = false;
        rehome_[mi].fill(false);
        // A tool asked to the front (--tool) stays open whatever the layout opens.
        for (int t : focus_tools_) set_tool_open(m, static_cast<Tool>(t), true);
    } else if (tab_order_frames_[mi] > 0) {
        --tab_order_frames_[mi];
        order_layout_tabs(m, applied_root_[mi]);
    }
    ImGui::SetNextWindowPos(area.Min);
    ImGui::SetNextWindowSize(area.GetSize());
    ImGui::SetNextWindowViewport(vp->ID);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(3, 3));
    ImGui::PushStyleVar(ImGuiStyleVar_WindowBorderSize, 0.0f);
    ImGui::PushStyleColor(ImGuiCol_WindowBg, tok().BG);
    const ImGuiWindowFlags flags = ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoCollapse |
                                   ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoDocking |
                                   ImGuiWindowFlags_NoBringToFrontOnFocus | ImGuiWindowFlags_NoNavFocus |
                                   ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoScrollbar |
                                   ImGuiWindowFlags_NoScrollWithMouse;
    ImGui::Begin(dockspace_host_name(m), nullptr, flags);
    ImGui::PopStyleColor();
    ImGui::PopStyleVar(2);
    // The gaps between groups are the background until hovered (the splitters' colour).
    ImGui::PushStyleColor(ImGuiCol_Separator, tok().BG);
    ImGui::DockSpace(ds, ImVec2(0, 0), ImGuiDockNodeFlags_NoWindowMenuButton);
    ImGui::PopStyleColor();
    bool any = false;
    for (bool open : settings_.tools[mi]) any = any || open;
    if (!any) {
        const char *text = "Every tool is closed. Open one from the View menu, or pick a layout under View.";
        const ImVec2 size = ImGui::CalcTextSize(text);
        ImGui::GetWindowDrawList()->AddText(
            ImVec2(area.Min.x + (area.GetWidth() - size.x) / 2, area.Min.y + (area.GetHeight() - size.y) / 2),
            tok().BG_TEXT, text);
    }
    ImGui::End();
}

void App::draw_tools() {
    const int mi = mode_index(mode());
    ReplaySession &live = session();
    links_.set_context(live.generation());
    links_.new_frame();
    tools_.begin_frame(live, table_, links_);
    // A layout being built or its tabs ordered would undo a focus.
    const bool settled = !pending_[mi] && tab_order_frames_[mi] == 0;
    // A tool open in the settings that this dockspace has never held (a tool newer than the saved
    // layout) finds its home once.
    if (settled && !homed_[mi]) {
        homed_[mi] = true;
        for (int t = 0; t < TOOL_COUNT; ++t)
            if (settings_.tools[mi][t]) dock_home_if_lost(mode(), static_cast<Tool>(t));
    }
    for (Tool tool : submit_order_[mi]) {
        const int t = tool_index(tool);
        if (!settings_.tools[mi][t]) continue;
        if (rehome_[mi][t]) {
            rehome_[mi][t] = false;
            if (ImGuiDockNode *root = ImGui::DockBuilderGetNode(dockspace_id(mode()))) {
                ImGuiID home = first_leaf(root)->ID;
                // The Sideboard tool's home is the Table's tab group.
                const ImGuiWindow *table =
                    ImGui::FindWindowByID(ImHashStr(window_names_[mi][tool_index(Tool::TABLE)].c_str()));
                if (tool == Tool::SIDEBOARD && table && table->DockNode &&
                    ImGui::DockNodeGetRootNode(table->DockNode)->ID == root->ID)
                    home = table->DockNode->ID;
                ImGui::SetNextWindowDockID(home, ImGuiCond_Always);
            }
        }
        if (settled && std::find(focus_tools_.begin(), focus_tools_.end(), t) != focus_tools_.end())
            ImGui::SetNextWindowFocus();
        // A docked group has one close button, at the right of its tab strip; the tabs have none.
        ImGuiWindowClass tab_class;
        tab_class.TabItemFlagsOverrideSet = ImGuiTabItemFlags_NoCloseButton;
        ImGui::SetNextWindowClass(&tab_class);
        ImGuiWindowFlags flags = ImGuiWindowFlags_NoCollapse | ImGuiWindowFlags_NoFocusOnAppearing;
        if (tool == Tool::TABLE) flags |= ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse;
        ToolContext ctx;
        ctx.mode = mode();
        ctx.replay = &live;
        ctx.log = &game_log_;
        ctx.table = &table_;
        ctx.links = &links_;
        ctx.tools = &tools_;
        ctx.settings = &settings_;
        ctx.stops = &settings_.stops;
        double fraction = -1;
        ctx.loading = mode() == Mode::REPLAY                      ? load_phase(&fraction)
                      : play_.running() && !play_.view().loaded() ? "Starting the game: the engine is dealing"
                                                                  : "";
        ctx.new_game = &new_game_pressed_;
        ctx.choosing = choosing();
        ctx.tints = attr_tints_.on ? &attr_tints_ : nullptr;
        ctx.attr_layer = &attr_layer_;
        if (ImGui::Begin(window_names_[mi][t].c_str(), &settings_.tools[mi][t], flags)) {
            if (tool == Tool::MODELS)
                draw_models_tool();
            else if (tool == Tool::ATTRIBUTION)
                draw_attribution_tool();
            else if (tool == Tool::TOKENS)
                draw_tokens_tool();
            else if (tool == Tool::COMPARE)
                draw_compare_tool();
            else
                draw_tool_body(tool, ctx);
        }
        ImGui::End();
    }
    if (settled) focus_tools_.clear();
    if (live.loaded()) tools_.draw_windows(&links_, settings_.keys[action_index(Action::MAGNIFY)]);
    const int submitted = tools_.choices().take_submitted();
    if (submitted >= 0) play_reply(submitted);
    const int answered = table_.take_answer();
    if (answered >= 0) play_reply(answered);
    const std::string table_status = table_.take_status();
    if (!table_status.empty()) status(table_status);
}

void App::explain() {
    set_tool_open(mode(), Tool::ATTRIBUTION, true);
    focus_tool(Tool::ATTRIBUTION);
    explain_asked_ = true;
}

// Attribution follows the session: the decision and seat the tools show, the tool's choices, the server; its
// results polled, the focus following a Choices click, the tints of what the views show.
void App::update_attribution() {
    attribution_.poll();
    attr_tints_ = AttrTints();
    attr_current_ = false;
    attr_waiting_ = false;
    attr_no_menu_ = false;
    attr_seat_ = -1;
    // An Explain asked before the session has a decision waits for it.
    const bool asked = explain_asked_ || attr_view_.take_explain();
    explain_asked_ = asked;
    ReplaySession &s = session();
    if (!s.loaded() || !tools_.data().ok() || start_shown_) {
        tools_.tree().set_impact(nullptr);
        return;
    }
    explain_asked_ = false;
    const int mi = mode_index(mode());
    const bool open =
        settings_.tools[mi][tool_index(Tool::ATTRIBUTION)] || settings_.tools[mi][tool_index(Tool::TOKENS)];
    const Match &m = *s.match();
    const size_t index = s.cursor();
    if (index >= m.decisions.size()) {
        tools_.tree().set_impact(nullptr);
        return;
    }
    const DecisionInfo &d = m.decisions[index];
    const bool play = mode() == Mode::PLAY;
    const int seat = play ? play_.config().seat : s.view() == VIEW_OMNI ? d.decider : s.view();
    attr_seat_ = seat >= 0 && seat <= 1 ? seat : -1;
    attr_no_menu_ = attr_seat_ >= 0 && (d.decider != attr_seat_ || d.menu_rows <= 0);
    // Whether the attribution in hand is of this decision and seat.
    const std::string root = attr_cache_root_.empty() ? attr_cache_root() : attr_cache_root_;
    const AttrKey &k = attribution_.key();
    attr_current_ = attribution_.has_key() && attr_seat_ >= 0 && k.seat == attr_seat_ && k.game == d.game &&
                    k.sideboarding == d.sideboarding && k.decision == d.decision &&
                    k.dir == attr_cache_dir(root, m.log_hash, m.live, m.log_path);
    // What to start.
    const std::vector<ServedPolicy> served = served_policies(settings_.models);
    // The served policy Attribution explains with: the tool's choice, else the shown policy when it is a
    // served one's re-evaluation, else the first.
    const ServedPolicy *p = served.empty() ? nullptr : &served.front();
    {
        int64_t policy = attr_view_.policy();
        const int64_t shown = tools_.data().shown_policy();
        if (policy < 0 && is_reevaluated(shown)) policy = shown - REEVAL_ID_BASE;
        for (const ServedPolicy &sp : served)
            if (static_cast<int64_t>(sp.id) == policy) p = &sp;
    }
    // The spec the decision is read on: that policy's; with none served, the plan input's when the match
    // has plan steps. The plan step is attributed at a known plan point of the seat when the tool asks.
    attr_plan_ = p ? p->plan : m.plans.present || !m.log.plans.empty();
    attr_plan_rows_.clear();
    const std::vector<featurize::PlanCandidate> *cands =
        attr_plan_ && attr_seat_ >= 0 && d.decider == attr_seat_ ? plan_point_candidates(m, index) : nullptr;
    for (size_t r = 0; cands && r <= cands->size(); ++r)
        attr_plan_rows_.push_back(plan_row_text(m, attr_seat_, *cands, r));
    const bool plan_step = attr_view_.plan_step() && !attr_plan_rows_.empty();
    if (attr_seat_ >= 0 && p && !attr_no_menu_) {
        if (play && asked) attr_explain_index_ = static_cast<long>(index);
        bool want = play ? (attr_explain_index_ == static_cast<long>(index) ||
                               (attr_view_.auto_explain() && open && play_.deciding() &&
                                   play_.pending_index() == static_cast<long>(index)))
                         : open || asked;
        if (want && play) {
            // Model's Read's evaluation of the decision goes first.
            const ModelReader &mr = play_.model_read();
            const bool read =
                d.episode_step >= 0 && !m.episode_steps[static_cast<size_t>(d.episode_step)].policies.empty();
            attr_waiting_ = mr.state() == ModelReader::State::CONNECTING ||
                            (mr.state() == ModelReader::State::READY && (!read || mr.thinking()));
            want = !attr_waiting_;
        }
        const bool use_server = server_absent(socket_path(settings_)).empty();
        // What the attribution would be asked for: unchanged since the last frame, nothing to ask.
        const std::string sig =
            root + '\n' + std::to_string(m.log_hash) + '\n' + m.log_path + '\n' + std::to_string(index) + '\n' +
            std::to_string(attr_seat_) + '\n' + std::to_string(p->id) + '\n' + p->model + '\n' +
            (p->plan ? "plan" : "plain") + (plan_step ? " step" : "") + '\n' +
            std::to_string(static_cast<int>(attr_view_.baseline())) + '\n' +
            std::to_string(static_cast<int>(attr_view_.method())) + '\n' + (use_server ? "server" : "cache") + '\n' +
            std::to_string(attr_view_.baseline() != featurize::Baseline::NONE && !slot_stats_.building());
        if (want && !asked && sig == attr_request_) want = false;
        if (want) {
            attr_request_ = sig;
            configure_evaluator();
            Attribution::Request r;
            r.source = eval_source(m);
            r.match = &m;
            r.index = index;
            r.seat = attr_seat_;
            r.log_path = m.log_path;
            r.policy = p->id;
            r.model = p->model;
            r.method = attr_view_.method();
            r.plan = p->plan;
            if (r.plan) {
                const uint64_t serial = m.serial;
                const int seat_now = attr_seat_;
                r.plan_state = [this, serial, index, seat_now](const featurize::FeatureSpec &spec, bool before,
                                   featurize::PlanState *out, std::string *err) {
                    return plan_state_at(serial, spec, index, seat_now, before, out, err);
                };
            }
            r.plan_step = plan_step;
            r.plan_rows = static_cast<int>(attr_plan_rows_.size());
            r.plan_chosen = static_cast<int>(plan_step_chosen(m, index));
            r.cache_root = root;
            r.use_server = use_server;
            r.force = asked;
            if (attr_view_.baseline() != featurize::Baseline::NONE) {
                r.stats = slot_stats_.get(evaluator_.features(p->plan), replay_engine(), engine_workdir_path(settings_),
                    repo_root() + "/tests/corpus", workbench_cache_dir() + "/slot_stats");
                if (r.stats) r.baseline = attr_view_.baseline();
            }
            attribution_.start(&evaluator_, r);
            attr_current_ = true;
        }
    }
    // The next decision (Play) or another cursor or viewer (Replay) cancels the work of the one before.
    if (!attr_current_ && attribution_.running()) attribution_.cancel();
    if (!attr_current_) {
        tools_.tree().set_impact(nullptr);
        return;
    }
    // The focus: the menu row a Choices click or a Table menu link selected; the rival: a Shift+click.
    const LinkItem &sel = links_.selected();
    if (sel.kind == LinkItem::Kind::MENU_ROW && sel != attr_focus_link_)
        attribution_.set_focus(sel.row, attribution_.rival_choice());
    attr_focus_link_ = sel;
    const int rival = tools_.choices().take_rival();
    if (rival >= 0) attribution_.set_focus(attribution_.focus_choice(), rival);
    attribution_.set_scale_a(tools_.data().scale_a);
    if (!attr_expand_.empty() && !attribution_.running() && !attribution_.busy() && attribution_.base()) {
        // A token's row first (its cells), else any row; its parents opened too.
        int found = -1;
        for (int pass = 0; pass < 2 && found < 0; ++pass)
            for (size_t i = 0; i < attribution_.rows().size() && found < 0; ++i) {
                const AttrRow &row = attribution_.rows()[i];
                const featurize::Unit *u = attribution_.unit(row);
                if (u && row.expandable && !row.asked && u->label.find(attr_expand_.front()) != std::string::npos &&
                    (pass == 1 || u->kind == featurize::UnitKind::TOKEN))
                    found = static_cast<int>(i);
            }
        // The list scrolls to it, or to the first row of that label when none is left to expand.
        int shown = found;
        for (size_t i = 0; i < attribution_.rows().size() && shown < 0; ++i) {
            const featurize::Unit *u = attribution_.unit(attribution_.rows()[i]);
            if (u && u->label.find(attr_expand_.front()) != std::string::npos) shown = static_cast<int>(i);
        }
        if (shown >= 0) {
            for (int r = attribution_.rows()[static_cast<size_t>(shown)].parent; r >= 0;
                r = attribution_.rows()[static_cast<size_t>(r)].parent)
                attr_view_.open().insert(attribution_.rows()[static_cast<size_t>(r)].key);
            attr_view_.scroll_to(attribution_.rows()[static_cast<size_t>(shown)].key);
        }
        for (int r = found; r >= 0; r = attribution_.rows()[static_cast<size_t>(r)].parent)
            attr_view_.open().insert(attribution_.rows()[static_cast<size_t>(r)].key);
        if (found >= 0) attribution_.expand(found);
        attr_expand_.erase(attr_expand_.begin());
    }
    attr_tints_ = attribution_.tints(attr_view_.target(), tools_.data().frame().frame.get(), s.view());
    tools_.tree().set_impact(attr_tints_.on ? &attr_tints_ : nullptr);
}

void App::draw_attribution_tool() {
    AttributionContext c;
    c.mode = mode();
    c.att = &attribution_;
    c.data = session().loaded() ? &tools_.data() : nullptr;
    c.links = &links_;
    c.policies = served_policies(settings_.models);
    c.server = socket_present_;
    c.seat = attr_seat_;
    c.current = attr_current_;
    c.waiting = attr_waiting_;
    c.no_menu = attr_no_menu_;
    c.tints = attr_tints_.on ? &attr_tints_ : nullptr;
    c.layer = &attr_layer_;
    c.plan_rows = attr_plan_rows_;
    if (attr_view_.baseline() != featurize::Baseline::NONE &&
        attribution_.key().baseline == featurize::Baseline::NONE) {
        c.stats_missing = true;
        const std::string note = slot_stats_.note();
        c.stats_note = std::string("No slot statistics for the ") + featurize::baseline_name(attr_view_.baseline()) +
                       " baseline yet: the none baseline is used" + (note.empty() ? "" : " (" + note + ")");
    }
    attr_view_.draw(c);
}

// The Tokens tool reads the decision on the spec Attribution would (attr_plan_); with no evaluation through
// the server yet, the evaluator loads the featurizer's inputs alone.
void App::draw_tokens_tool() {
    TokensContext c;
    c.data = session().loaded() ? &tools_.data() : nullptr;
    c.seat = attr_seat_;
    c.plan_step = attr_view_.plan_step();
    if (c.data && c.data->ok() && attr_seat_ >= 0) {
        c.features = evaluator_.features(attr_plan_);
        if (!c.features) {
            configure_evaluator();
            const uint64_t id = evaluator_.load_features(attr_plan_);
            if (id) tokens_load_ = id;
            const EvalJobStatus st = evaluator_.status(tokens_load_);
            c.loading = !st.finished();
            if (st.state == EvalJobStatus::State::FAILED) c.load_error = st.error;
        }
        if (c.features && c.features->spec.plan.on()) {
            const Match &m = *session().match();
            const uint64_t serial = m.serial;
            const size_t index = session().cursor();
            const int seat = attr_seat_;
            c.plan_state = [this, serial, index, seat](const featurize::FeatureSpec &spec, bool before,
                               featurize::PlanState *out,
                               std::string *err) { return plan_state_at(serial, spec, index, seat, before, out, err); };
        }
    }
    c.att = attr_current_ ? &attribution_ : nullptr;
    c.tints = attr_tints_.on ? &attr_tints_ : nullptr;
    tokens_view_.draw(c);
}

void App::draw_compare_tool() {
    CompareContext c;
    c.mode = mode();
    c.session = &session();
    c.data = &tools_.data();
    c.links = &links_;
    c.settings = &settings_;
    c.engine = absolute_path(engine_override_.empty() ? engine_binary_path(settings_) : engine_override_);
    c.served = served_policies(settings_.models);
    c.reevaluating = reeval_.running();
    c.reeval_phase = reeval_.phase();
    c.reeval_fraction = reeval_.fraction();
    c.note = compare_note_;
    const CompareRequest r = compare_view_.draw(c);
    if (r.kind == CompareRequest::Kind::BRING_IN) compare_bring_in(r.models);
    if (r.kind == CompareRequest::Kind::SETTINGS) open_settings(SettingsDialog::MODELS);
}

bool App::compare_bring_in(const std::vector<std::string> &models) {
    const Match *m = replay_.match();
    if (mode() != Mode::REPLAY || !m || m->live) {
        status("Policy Compare: open a replay in Replay first");
        return false;
    }
    if (models.empty()) return false;
    std::vector<std::string> ids, unserved;
    for (const std::string &model : models) {
        const std::string id = serve_model(model);
        if (id.empty() || id.find_first_not_of("0123456789") != std::string::npos) {
            unserved.push_back(model + " (policy \"" + id + "\")");
            continue;
        }
        if (std::find(ids.begin(), ids.end(), id) == ids.end()) ids.push_back(id);
    }
    compare_pending_.clear();
    const std::vector<ServedPolicy> served = served_policies(settings_.models);
    for (const std::string &id : ids)
        for (const ServedPolicy &p : served)
            if (std::to_string(p.id) == id) compare_pending_.push_back(p);
    const std::string names = served_names(compare_pending_);
    compare_note_.clear();
    for (const std::string &u : unserved)
        compare_note_ +=
            (compare_note_.empty() ? "Not re-evaluated, served under an id that is not a number: " : ", ") + u;
    status(compare_pending_.empty() ? "Policy Compare: nothing to re-evaluate"
                                    : "Policy Compare: serving " + names +
                                          "; the replay is re-evaluated with them once the server serves them");
    return !compare_pending_.empty();
}

// A bring-in waits for the server the workbench runs to serve its policies (started again with them) and for a
// running re-evaluation to end, then re-evaluates the replay with them; an external server is asked as it is, and
// the tool says what it must serve.
void App::poll_compare() {
    if (!compare_queued_.empty() && !loader_.busy()) {
        const std::vector<std::string> models = std::move(compare_queued_);
        compare_queued_.clear();
        compare_bring_in(models);
    }
    if (compare_reeval_ && !reeval_.running()) {
        compare_reeval_ = false;
        compare_note_ = reeval_.state() == Reevaluation::State::DONE ? "" : compare_external_;
    }
    if (compare_pending_.empty()) return;
    const Match *m = replay_.match();
    if (mode() != Mode::REPLAY || !m || m->live) {
        compare_pending_.clear();
        compare_note_ = "The checkpoints were served, but no replay is open in Replay to re-evaluate.";
        return;
    }
    const std::string names = served_names(compare_pending_);
    const bool own = persist_ && settings_.models.start_server;
    const InferenceServer::State s = server_.state();
    if (own && s == InferenceServer::State::FAILED) {
        compare_pending_.clear();
        compare_note_ = "The inference server did not start with " + names + ": " + server_.message();
        return;
    }
    if (own && (server_.key() != server_config_key(server_config()) ||
                   (s != InferenceServer::State::RUNNING && s != InferenceServer::State::EXTERNAL))) {
        compare_note_ = "Waiting for the inference server to serve " + names + " (" +
                        std::string(server_state_text(s)).substr(11) + ")";
        return;
    }
    if (reeval_.running()) {
        compare_note_ = "Waiting for the running re-evaluation to finish before re-evaluating with " + names;
        return;
    }
    compare_external_.clear();
    if (!own || s == InferenceServer::State::EXTERNAL) {
        std::string line = "rmserve --socket " + socket_path(settings_);
        for (const ServedPolicy &p : served_policies(settings_.models))
            line += " --policy " + std::to_string(p.id) + "=" + p.model;
        compare_external_ =
            "The inference server at the socket was not started by the workbench, which cannot add policies to it: it "
            "must serve " +
            names + ". If it does not, restart it as: " + line;
    }
    ReevalRequest r;
    r.policies = compare_pending_;
    for (const ServedPolicy &p : compare_pending_) compare_view_.set_included(reevaluated_id(p.id), true);
    compare_view_.set_reference(reevaluated_id(compare_pending_.back().id));
    compare_pending_.clear();
    compare_note_ = compare_external_;
    compare_reeval_ = reevaluate(r, true);
}

// The Models tool's body, against the engine replays and games run with, and what it asks for.
void App::draw_models_tool() {
    ModelManagerContext c;
    c.settings = &settings_;
    c.engine = absolute_path(engine_override_.empty() ? engine_binary_path(settings_) : engine_override_);
    c.server_state = inference_health();
    c.server_bad = server_.state() == InferenceServer::State::FAILED;
    if (c.server_bad) c.server_error = server_.message();
    run_model_request(models_.draw(c));
}

void App::run_model_request(const ModelRequest &r) {
    switch (r.kind) {
        case ModelRequest::Kind::NONE:
            return;
        case ModelRequest::Kind::PLAY_AGAINST:
            open_new_game_with_model(r.path);
            return;
        case ModelRequest::Kind::SERVE:
            status("Serving " + r.path + " as policy " + serve_model(r.path));
            return;
        case ModelRequest::Kind::COPY_PATH:
            ImGui::SetClipboardText(r.path.c_str());
            status("Copied " + r.path);
            return;
        case ModelRequest::Kind::START_SERVER:
            settings_.models.start_server = true;
            return;
        case ModelRequest::Kind::RESTART_SERVER:
            restart_server();
            return;
        case ModelRequest::Kind::STOP_SERVER:
            settings_.models.start_server = false;
            return;
        case ModelRequest::Kind::SETTINGS:
            open_settings(SettingsDialog::MODELS);
            return;
    }
}

void App::open_new_game_with_model(const std::string &model) {
    NewGameSettings g = settings_.new_game;
    g.opponent = opponent_key(Opponent::MODEL);
    g.model = model;
    new_game_.open(g, settings_, engine_override_.empty() ? engine_binary_path(settings_) : engine_override_);
}

std::string App::serve_model(const std::string &model) {
    settings_.models.start_server = true;
    const std::string path = resolve_path(model, "");
    for (const PolicyEntry &p : settings_.models.policies)
        if (policy_model_path(p) == path) return p.id;
    const std::string id = next_policy_id(settings_.models);
    std::string why;
    add_policy(&settings_.models, id, model, &why);
    return id;
}

// A tool from the Game or Analysis menu: opened, brought to the front, the dockspace shown.
void App::show_tool(Tool t) {
    set_tool_open(mode(), t, true);
    focus_tool(t);
    show_start_page(false);
}

void App::show_start_page(bool on) {
    if (on == start_shown_) return;
    start_shown_ = on;
    if (!on) return;
    start_scanned_at_ = -1;
    start_status_at_ = -1;
    start_page_.invalidate();
    status("Start page: " + shortcut(Action::NEW_GAME) + " new game \xC2\xB7 " + shortcut(Action::OPEN_REPLAY) +
           " open a replay \xC2\xB7 a double-click on a recent row opens it");
}

StartScanRequest App::start_scan_request() const {
    StartScanRequest r;
    r.games_dir = default_games_dir();
    r.recent = settings_.recent;
    r.run_dir = run_dir_path(settings_);
    r.replay_engine = replay_engine();
    r.cache_root = replay_cache_root();
    r.live_log = play_.running() ? play_.log_path() : "";
    return r;
}

// A scan when the page is shown, every few seconds while it is, and when the recent list changes.
void App::refresh_start_page() {
    std::string recent;
    for (const std::string &r : settings_.recent) recent += r + '\n';
    const double now = ImGui::GetTime();
    if (start_scanned_at_ >= 0 && now - start_scanned_at_ < START_SCAN_S && recent == start_recent_) return;
    if (start_page_.scanning()) return;
    start_page_.refresh(start_scan_request());
    start_scanned_at_ = now;
    start_recent_ = recent;
}

std::vector<StartStatus> App::start_status() {
    const double now = ImGui::GetTime();
    if (start_status_at_ >= 0 && now - start_status_at_ < START_STATUS_S) return start_status_;
    start_status_at_ = now;
    const std::string engine = engine_override_.empty() ? engine_binary_path(settings_) : engine_override_;
    std::vector<StartStatus> out(4);
    out[0].block = engine_status(engine, engine_workdir_path(settings_));
    out[0].settings_tab = SettingsDialog::ENGINE;
    out[0].settings_label = "Settings \xE2\x86\x92 Engine";
    out[1].block = image_status(card_images_.cache_dir(), card_images_.status());
    out[1].settings_tab = SettingsDialog::PRINTINGS;
    out[1].settings_label = "Settings \xE2\x86\x92 Card Printings";
    const ModelReader &read = play_.model_read();
    const ModelReader::State rs = read.state();
    std::string read_state;
    if (rs != ModelReader::State::OFF) {
        read_state = read.status_text();
        if (!read.error().empty()) read_state += ": " + read.error();
    }
    out[2].block = inference_status(
        socket_path(settings_), settings_.models.policies.size(), engine, read_state, rs == ModelReader::State::FAILED);
    out[2].settings_tab = SettingsDialog::MODELS;
    out[2].settings_label = "Settings \xE2\x86\x92 Models";
    out[3].block = files_status(start_page_.data(), default_games_dir(), replay_cache_root());
    start_status_ = out;
    return out;
}

StartContext App::start_context() {
    StartContext c;
    c.actions = {
        {StartRequest::Kind::NEW_GAME, Icon::MODE_PLAY, "New Game\xE2\x80\xA6", shortcut(Action::NEW_GAME),
            "Your deck and seat; a model export, a server's policy, the scripted agent, explore or random; bo1 or "
            "bo3."},
        {StartRequest::Kind::SIMULATE, Icon::MODE_PLAY, "Simulate Match\xE2\x80\xA6", shortcut(Action::SIMULATE),
            "Agents on both seats (models, a served policy, scripted, explore, random): N matches, results, Replay."},
        {StartRequest::Kind::OPEN_REPLAY, Icon::MODE_REPLAY, "Open Replay\xE2\x80\xA6", shortcut(Action::OPEN_REPLAY),
            "A decision log (.rmlog); its episodes join when they lie beside it or in the run's episodes/."},
        {StartRequest::Kind::OPEN_EPISODE, Icon::OPEN, "Open Trajectory Episode\xE2\x80\xA6", "",
            "An .rmtraj with its decision log: \xCE\xBC, versions, evaluations, teacher labels."},
        {StartRequest::Kind::PICK_RUN, Icon::OPEN, "Open Run\xE2\x80\xA6", shortcut(Action::OPEN_RUN),
            "A training run (runs/<name>): its decision logs by purpose, with their episodes."},
        {StartRequest::Kind::PICK_EPISODES, Icon::OPEN, "Open Episodes\xE2\x80\xA6", "",
            "A directory of recorded matches: decks, agents, results, statistics; a row opens in Replay."},
    };
    c.keys = {
        {shortcut(Action::PLAY_PASS), "pass priority"},
        {shortcut(Action::PLAY_TO_END_OF_TURN), "to the end of the turn (stops on the stack)"},
        {shortcut(Action::PLAY_SKIP_TURN), "skip the turn"},
        {shortcut(Action::MAGNIFY), "hold: magnify the card under the mouse"},
        {shortcut(Action::REPLAY_PREV) + " " + shortcut(Action::REPLAY_NEXT), "previous / next decision (Replay)"},
        {shortcut(Action::OPEN_SETTINGS), "Settings"},
        {shortcut(Action::START_PAGE), "this page"},
        {shortcut(Action::CLOSE), "close the game or replay"},
    };
    c.status = start_status();
    c.games_dir = default_games_dir();
    c.show_at_start = &settings_.start_page;
    return c;
}

// The page over the work area, where the mode's dockspace would be.
void App::draw_start_page() {
    refresh_start_page();
    ImGuiViewportP *vp = static_cast<ImGuiViewportP *>(ImGui::GetMainViewport());
    const ImRect area = vp->GetBuildWorkRect();
    ImGui::SetNextWindowPos(area.Min);
    ImGui::SetNextWindowSize(area.GetSize());
    ImGui::SetNextWindowViewport(vp->ID);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(10, 6));
    ImGui::PushStyleVar(ImGuiStyleVar_WindowBorderSize, 0.0f);
    ImGui::PushStyleColor(ImGuiCol_WindowBg, tok().PANEL);
    const ImGuiWindowFlags flags = ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoCollapse |
                                   ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoDocking |
                                   ImGuiWindowFlags_NoBringToFrontOnFocus | ImGuiWindowFlags_NoSavedSettings |
                                   ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse;
    ImGui::Begin(START_PAGE_WINDOW, nullptr, flags);
    ImGui::PopStyleColor();
    ImGui::PopStyleVar(2);
    const StartRequest r = start_page_.draw(start_context());
    ImGui::End();
    if (r.kind != StartRequest::Kind::NONE) run_start_request(r);
}

void App::run_start_request(const StartRequest &r) {
    switch (r.kind) {
        case StartRequest::Kind::NONE:
            break;
        case StartRequest::Kind::NEW_GAME:
            open_new_game();
            break;
        case StartRequest::Kind::SIMULATE:
            open_simulate();
            break;
        case StartRequest::Kind::OPEN_REPLAY:
            open_file_picker(PICK_REPLAY);
            break;
        case StartRequest::Kind::OPEN_EPISODE:
            open_file_picker(PICK_EPISODE);
            break;
        case StartRequest::Kind::PICK_RUN:
            open_file_picker(PICK_RUN);
            break;
        case StartRequest::Kind::PICK_EPISODES:
            open_file_picker(PICK_EPISODES);
            break;
        case StartRequest::Kind::OPEN_LOG:
            open_replay(r.path);
            break;
        case StartRequest::Kind::OPEN_RUN:
            open_run(r.path);
            break;
        case StartRequest::Kind::SETTINGS:
            open_settings(static_cast<SettingsDialog::Tab>(r.settings_tab));
            break;
        case StartRequest::Kind::HIDE:
            show_start_page(false);
            status(std::string("The ") + mode_title(mode()) + " layout; File \xE2\x86\x92 Start Page (" +
                   shortcut(Action::START_PAGE) + ") shows the start page again");
            break;
    }
}

bool App::close_session() {
    std::string closed;
    if (mode() == Mode::PLAY) {
        if (play_.running()) {
            status("The game is running: concede it first (Game \xE2\x86\x92 Concede), then close it");
            return false;
        }
        if (play_.started()) closed = "Closed the game; its decision log stays in the games directory";
        play_.close_game();
        auto_left_ = 0;
    } else {
        if (loader_.busy()) cancel_load();
        reeval_.cancel();
        if (replay_.loaded()) closed = "Closed the replay";
        replay_.clear();
    }
    if (settings_.start_page) show_start_page(true);
    if (!closed.empty()) status(closed);
    return true;
}

// A tool reopened with no home in the mode's dockspace (never docked, or its node is gone) is
// docked into the dockspace's first tab group at its next Begin; a tool the user floated stays
// floating.
void App::dock_home_if_lost(Mode m, Tool t) {
    const ImGuiID id = ImHashStr(window_names_[mode_index(m)][tool_index(t)].c_str());
    bool known = false;
    ImGuiID dock = 0;
    if (const ImGuiWindow *w = ImGui::FindWindowByID(id)) {
        known = true;
        dock = w->DockId;
    } else if (const ImGuiWindowSettings *s = ImGui::FindWindowSettingsByID(id)) {
        known = true;
        dock = s->DockId;
    }
    if (known && dock == 0) return;
    ImGuiDockNode *node = dock ? ImGui::DockBuilderGetNode(dock) : nullptr;
    if (node && ImGui::DockNodeGetRootNode(node)->ID == dockspace_id(m)) return;
    rehome_[mode_index(m)][tool_index(t)] = true;
}

void App::save_if_changed() {
    const std::string json = settings_to_json(settings_);
    if (json == saved_json_) return;
    saved_json_ = json;
    if (!persist_) return;
    std::string err;
    if (!save_settings(paths_.settings, settings_, &err)) status("Could not save settings: " + err);
}

// The first leaf under `node` that holds a window, else the first leaf.
ImGuiDockNode *App::first_leaf(ImGuiDockNode *node) {
    if (node->IsLeafNode()) return node;
    for (ImGuiDockNode *child : node->ChildNodes) {
        if (!child) continue;
        ImGuiDockNode *leaf = first_leaf(child);
        if (!leaf->Windows.empty()) return leaf;
    }
    return node->ChildNodes[0] ? first_leaf(node->ChildNodes[0]) : node;
}

// One status bar field and the rule after it.
void App::status_segment(const char *text) {
    ImGui::TextUnformatted(text);
    ImGui::SameLine(0, 10);
    status_rule();
}

// A vertical rule between status bar fields, then the next field's spacing.
void App::status_rule() {
    const ImVec2 p = ImGui::GetCursorScreenPos();
    const float h = ImGui::GetTextLineHeight();
    ImGui::GetWindowDrawList()->AddLine(ImVec2(p.x, p.y - 1), ImVec2(p.x, p.y + h + 1), tok().LINE);
    ImGui::Dummy(ImVec2(1, h));
    ImGui::SameLine(0, 10);
}

// A connection indicator: a dot and its label.
void App::health_indicator(const char *label, ImU32 dot) {
    const ImVec2 p = ImGui::GetCursorScreenPos();
    const float h = ImGui::GetTextLineHeight();
    ImGui::GetWindowDrawList()->AddCircleFilled(ImVec2(p.x + 4, p.y + h / 2), 3.5f, dot);
    ImGui::Dummy(ImVec2(12, h));
    ImGui::SameLine(0, 0);
    ImGui::TextUnformatted(label);
}

// A one-pixel line along the bottom of the current window.
void App::bottom_rule(ImU32 color) {
    const ImGuiWindow *w = ImGui::GetCurrentWindow();
    ImGui::GetWindowDrawList()->AddLine(
        ImVec2(w->Pos.x, w->Pos.y + w->Size.y - 1), ImVec2(w->Pos.x + w->Size.x, w->Pos.y + w->Size.y - 1), color);
}

}  // namespace rmwork
