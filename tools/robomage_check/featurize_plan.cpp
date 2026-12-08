#include "featurize_plan.h"

#include <algorithm>
#include <cmath>
#include <map>
#include <set>

#include "../../src/featurize/featurizer.h"
#include "../../src/featurize/frame_stream.h"
#include "../../src/featurize/perturb.h"
#include "../../src/featurize/rmtb.h"
#include "corpus.h"
#include "proc.h"
#include "traj.h"
#include "util.h"

using featurize::Featurization;
using featurize::PlanState;
using featurize::Tensors;
using namespace rmcheck;
using Row = std::vector<rmstate::Value>;

namespace {

const size_t MAX_FAILS = 20;
// Every this many seat decisions of the corpus game, the row-order check (plan steps: every one).
const size_t SAMPLE_EVERY = 4;

// The sculpted games' hands: seat A holds two Islands in play and a hand whose Instants and Flash
// card are the candidates when the seat can pay for them (three mana with the land drop: Force of
// Will is left out), Ponder a sorcery and Murktide Regent neither.
const char *const HAND_A = "Island,Brainstorm,Counterspell,Force of Will,Ponder,Orcish Bowmasters,Murktide Regent";
const char *const BATTLEFIELD_A = "Island,Island";
const char *const LIBRARY_A = "Island,Island,Island,Island,Island,Island,Island,Island";
const char *const HAND_B = "Mountain,Lightning Bolt";
const char *const LIBRARY_B = "Mountain,Mountain,Mountain,Mountain,Mountain,Mountain,Mountain,Mountain";
const char *const MAX_DECISIONS = "60";
// The corpus game replayed (two decks of instants and flash cards; the corpus's first game when it is
// gone).
const char *const CORPUS_GAME = "lg_bug__ur_tempo";

// A sculpted game where seat A's frames at seat B's decisions show what A's own frames do not: a
// plan made at A's first plan point (reserving `reserve`) is still in force at a later decision of
// A's own, though a frame of A at one of B's decisions in between, observed, would end it.
struct SkippedCase {
        const char *name, *what, *reserve, *play;
        std::vector<std::string> setup;  // the engine's setup flags
};

// The reserved Brazen Borrower cast in B's turn and returned to A's hand by B's Petty Theft before
// A decides again (on the battlefield only in A's frames at B's decisions: its handle followed
// across them); A's precombat main phase of turn 3 seen only in A's frames at B's decisions (A has
// nothing to do there), A's next decision in B's turn 4.
const SkippedCase SKIPPED_CASES[] = {
    {"bounced", "the reserved Brazen Borrower cast and bounced back in B's turn", "Brazen Borrower",
        "A:keep,B:keep,B:cast:Grizzly Bears,A:cast:Brazen Borrower,B:cast:Petty Theft,B:target:Brazen Borrower@opp",
        {"--battlefield-a", "Island,Island,Island", "--battlefield-b", "Island,Island,Mountain,Forest", "--hand-a",
            "Island,Brazen Borrower,Grizzly Bears", "--library-a", "Grizzly Bears", "--hand-b",
            "Grizzly Bears,Brazen Borrower", "--library-b", "Grizzly Bears"}},
    {"next_main", "A's next precombat main phase seen only at B's decisions", "Counterspell",
        "A:keep,B:keep,A:land:Island,B:land:Mountain,B:land:Forest,B:cast:Grizzly Bears",
        {"--battlefield-a", "Island,Island", "--battlefield-b", "Mountain", "--hand-a",
            "Island,Counterspell,Force of Will,Force of Will,Force of Will,Force of Will,Force of Will", "--library-a",
            "Force of Will", "--hand-b",
            "Lightning Bolt,Mountain,Grizzly Bears,Grizzly Bears,Grizzly Bears,Grizzly Bears,Grizzly Bears",
            "--library-b", "Grizzly Bears,Forest,Grizzly Bears"}},
};
const char *const SKIPPED_MAX_DECISIONS = "40";

// What the corpus pass found.
struct CorpusPass {
        std::vector<std::string> fails;
        std::vector<int> seat;         // per seat decision (a seat frame with a menu), in dump order
        std::vector<Tensors> none;     // its tensors under plan states that make no plan
        std::vector<Tensors> first_a;  // seat A's under the first-candidate policy
        size_t decisions = 0, points = 0, in_force = 0, sampled = 0;
        std::map<featurize::PlanEnd, size_t> ends;
};

}  // namespace

static void add(std::vector<std::string> *fails, const std::string &m);
static float slog(int32_t m);
static size_t menu_rows(const featurize::FeatureSpec &spec, const rmstate::DecodedFrame &state);
static int64_t first_token(const Tensors &t, int32_t type);
static uint64_t object_handle_at(
    const featurize::FeatureSpec &spec, const rmstate::DecodedFrame &state, const Tensors &t, int64_t tok);
static std::string check_spec(const Options &opt, const Featurization &on, const Featurization &off,
    const std::string &cards, const std::string &text);
static std::string check_planned(const Featurization &on, const rmstate::DecodedFrame &state, const PlanState &plan,
    const Tensors &t, const Tensors &off_t);
static std::string check_plan_step(
    const Featurization &on, const rmstate::DecodedFrame &state, const PlanState &plan, const Tensors &t);
static void corpus_pass(const Options &opt, const Featurization &on, const Featurization &off, const std::string &dump,
    CorpusPass *out, std::string *err);
static void corpus_game(const Options &opt, Report &rep, const Featurization &on, const Featurization &off,
    const std::string &cards, const std::string &text);
static bool run_sculpted(const Options &opt, const std::string &dump, const std::string &play,
    const std::vector<std::string> &extra, bool capped, ProcResult *out);
static bool seat_a_frames(
    const Featurization &on, const std::string &dump, std::vector<rmstate::DecodedFrame> *out, std::string *err);
static std::string card_name(const Featurization &on, int64_t card);
static int64_t card_id(const Featurization &on, const std::string &name);
static size_t candidate_row(const Featurization &on, const PlanState &plan, const std::string &name);
static Row *self_player_row(const featurize::FeatureSpec &spec, rmstate::DecodedFrame *state);
static int64_t menu_card(const featurize::FeatureSpec &spec, const rmstate::DecodedFrame &state, const Row &menu_row);
static void rewrite_checks(const Featurization &on, const rmstate::DecodedFrame &point,
    const rmstate::DecodedFrame &next, const PlanState &made, std::vector<std::string> *fails);
static void sculpted_hold(const Options &opt, Report &rep, const Featurization &on);
static void sculpted_cast(const Options &opt, Report &rep, const Featurization &on);
static bool annotate_log(const std::string &rmlog, size_t reply, const std::string &plan_line, std::string *out);
static void sculpted_skipped(const Options &opt, Report &rep, const Featurization &on, const SkippedCase &c,
    const std::string &cards, const std::string &text);

static void add(std::vector<std::string> *fails, const std::string &m) {
    if (fails->size() < MAX_FAILS) fails->push_back(m);
}

// The reserve_margin slot's value of margin m (sign·log1p|m|).
static float slog(int32_t m) {
    const double d = static_cast<double>(m);
    return static_cast<float>(d < 0 ? -std::log1p(-d) : std::log1p(d));
}

static size_t menu_rows(const featurize::FeatureSpec &spec, const rmstate::DecodedFrame &state) {
    const rmstate::DecodedTable *m = state.table(spec.types[static_cast<size_t>(spec.menu_type)].table);
    return m ? m->rows.size() : 0;
}

// The first token of `type` (-1: none).
static int64_t first_token(const Tensors &t, int32_t type) {
    for (size_t i = 0; i < t.n(); ++i)
        if (t.tok_type[i] == type) return static_cast<int64_t>(i);
    return -1;
}

// The handle of the object row token `tok` is (0: not an object token).
static uint64_t object_handle_at(
    const featurize::FeatureSpec &spec, const rmstate::DecodedFrame &state, const Tensors &t, int64_t tok) {
    const int64_t base = first_token(t, spec.object_type);
    if (base < 0 || tok < base || t.tok_type[static_cast<size_t>(tok)] != spec.object_type) return 0;
    const rmstate::DecodedTable *objects = state.table(spec.plan.object_table);
    const size_t row = static_cast<size_t>(tok - base);
    if (!objects || row >= objects->rows.size()) return 0;
    return objects->rows[row][static_cast<size_t>(spec.plan.obj_handle)].bits;
}

// "" when the specs and rmfeat's agree with the plan input's rules.
static std::string check_spec(const Options &opt, const Featurization &on, const Featurization &off,
    const std::string &cards, const std::string &text) {
    if (off.spec.plan.on() || off.spec.json.find("\"plan\"") != std::string::npos ||
        off.spec.json.find("reserve_margin") != std::string::npos)
        return "the spec built without options has the plan input";
    for (const featurize::TokenType &t : off.spec.types)
        if (t.kind == featurize::TypeKind::PLAN) return "the spec built without options has a plan type";
    if (!on.spec.plan.on() || on.spec.hash == off.spec.hash) return "the plan spec has the off spec's hash";
    if (on.spec.layout_hash != off.spec.layout_hash) return "the plan spec has another layout_hash";
    if (on.spec.types.size() < 2 || on.spec.types[static_cast<size_t>(on.spec.plan.plan_type)].name != "plan" ||
        on.spec.types[static_cast<size_t>(on.spec.plan.option_type)].name != "plan_option")
        return "the plan spec lacks the plan and plan_option types";
    for (size_t i = 0; i < off.spec.types.size(); ++i)
        if (on.spec.types[i].name != off.spec.types[i].name) return "the plan spec reorders the off spec's types";
    const featurize::TokenType &menu = on.spec.types[static_cast<size_t>(on.spec.menu_type)];
    if (menu.numeric.empty() || menu.numeric.back().name != "reserve_margin" ||
        on.spec.overrides.back().column != "reserve_margin")
        return "the plan spec's menu lacks reserve_margin, or the overrides do not list it";
    if (on.spec.json.find(",\"plan\":{") == std::string::npos) return "the plan spec has no plan key";
    ProcSpec spec;
    spec.argv = {opt.rmfeat, "--spec", "--cards", cards, "--text-table", text, "--plan"};
    const ProcResult r = run_process(spec);
    if (!r.ok() || r.out != on.spec.json + "\n") return "rmfeat --spec --plan differs (" + r.status_text() + ")";
    return "";
}

// "" when `t`, a seat decision featurized under `plan`, has the plan token exactly while a plan is
// in force (one plan.card relation to the reserved card's object), each menu token's reserve_margin
// the plan's, and is otherwise `off_t` (the decision without the option).
static std::string check_planned(const Featurization &on, const rmstate::DecodedFrame &state, const PlanState &plan,
    const Tensors &t, const Tensors &off_t) {
    const featurize::FeatureSpec &spec = on.spec;
    const featurize::PlanInput &p = spec.plan;
    const std::string shapes = featurize::tensor_problems(spec, on.tables, t, menu_rows(spec, state));
    if (!shapes.empty()) return shapes;
    const size_t plans = static_cast<size_t>(std::count(t.tok_type.begin(), t.tok_type.end(), p.plan_type));
    if (plans != (plan.in_force() ? 1u : 0u)) return "the plan token is not there exactly while a plan is in force";
    if (std::count(t.tok_type.begin(), t.tok_type.end(), p.option_type) != 0)
        return "plan_option tokens off a plan step";
    const size_t n = off_t.n();
    if (t.n() != n + plans || t.a() != off_t.a() || t.act_tok != off_t.act_tok) return "the token counts";
    if (!std::equal(off_t.tok_type.begin(), off_t.tok_type.end(), t.tok_type.begin()) ||
        !std::equal(off_t.tok_cat.begin(), off_t.tok_cat.end(), t.tok_cat.begin()) ||
        !std::equal(off_t.tok_card.begin(), off_t.tok_card.end(), t.tok_card.begin()) ||
        !std::equal(off_t.tok_ability.begin(), off_t.tok_ability.end(), t.tok_ability.begin()))
        return "the off tokens differ";
    const std::vector<int32_t> margins = featurize::reserve_margins(spec, on.tables, state, plan);
    const int64_t menu = first_token(t, spec.menu_type);
    for (size_t i = 0; i < n * spec.F; ++i) {
        const size_t tok = i / spec.F;
        const bool margin = i % spec.F == p.margin_slot && menu >= 0 && tok >= static_cast<size_t>(menu) &&
                            tok < static_cast<size_t>(menu) + margins.size();
        const float want = margin ? slog(margins[tok - static_cast<size_t>(menu)]) : off_t.tok_num[i];
        if (t.tok_num[i] != want) return margin ? "a menu token's reserve_margin" : "tok_num of the off tokens";
    }
    if (!plan.in_force()) {
        for (const int32_t m : margins)
            if (m != 0) return "a reserve margin without a plan";
        return t.rel == off_t.rel ? "" : "the relations";
    }
    if (t.r() != off_t.r() + 1 || !std::equal(off_t.rel.begin(), off_t.rel.end(), t.rel.begin()))
        return "the plan token's relation is not the one relation added";
    const int64_t src = t.rel[3 * off_t.r()], dst = t.rel[3 * off_t.r() + 1], ty = t.rel[3 * off_t.r() + 2];
    if (src != static_cast<int64_t>(n) || ty != p.card_relation ||
        object_handle_at(spec, state, t, dst) != plan.handle())
        return "the plan.card relation is not to the reserved card's object";
    const float *num = &t.tok_num[n * spec.F];
    if (num[p.own_turn_slot] != 0.0f && num[p.own_turn_slot] != 1.0f) return "the plan token's own_turn";
    const featurize::DecisionKey now = featurize::decision_key(spec, state);
    const float age = static_cast<float>(std::log1p(static_cast<double>(now.decision - plan.made_at().decision)));
    if (num[p.age_slot] != age) return "the plan token's age";
    if (t.tok_cat[n * spec.C + p.kind_col] != p.kind_offset + 1 + p.reserve_index) return "the plan token's kind";
    return "";
}

// "" when `t` is a well-formed plan step of `plan`'s plan point: within the spec, no menu or plan
// token, act_tok the plan_option rows (row 0 none, each candidate RESERVE with its plan_option.card
// relation to the candidate's object).
static std::string check_plan_step(
    const Featurization &on, const rmstate::DecodedFrame &state, const PlanState &plan, const Tensors &t) {
    const featurize::FeatureSpec &spec = on.spec;
    const featurize::PlanInput &p = spec.plan;
    const size_t rows = plan.candidates().size() + 1;
    const std::string shapes = featurize::tensor_problems(spec, on.tables, t, rows);
    if (!shapes.empty()) return "plan step: " + shapes;
    if (first_token(t, spec.menu_type) >= 0 || first_token(t, p.plan_type) >= 0)
        return "plan step: a menu or plan token";
    for (size_t a = 0; a < rows; ++a) {
        const size_t tok = static_cast<size_t>(t.act_tok[a]);
        if (t.tok_type[tok] != p.option_type) return "plan step: act_tok is not a plan_option token";
        const int64_t want = p.option_kind_offset + (a == 0 ? 0 : 1 + p.reserve_index);
        if (t.tok_cat[tok * spec.C + p.option_kind_col] != want) return "plan step: a row's kind";
        size_t links = 0;
        for (size_t r = 0; r < t.r(); ++r) {
            if (t.rel[3 * r] != static_cast<int64_t>(tok)) continue;
            ++links;
            if (t.rel[3 * r + 2] != p.option_relation ||
                object_handle_at(spec, state, t, t.rel[3 * r + 1]) != plan.candidates()[a - 1].handle)
                return "plan step: a row's relation is not to its candidate's object";
        }
        if (links != (a == 0 ? 0u : 1u)) return "plan step: a row has not its one relation";
    }
    const featurize::DecisionKey k = featurize::decision_key(spec, state);
    if (t.game != k.game || t.decision != k.decision) return "plan step: the decision key";
    return "";
}

// Every seat frame of the dump (observed at the seat's decisions, else skipped): plan states making
// no plan (each decision against the off tensors), and plan states reserving the first candidate at
// each plan point (the checks of check_planned and check_plan_step, determinism, sampled row-order
// checks).
static void corpus_pass(const Options &opt, const Featurization &on, const Featurization &off, const std::string &dump,
    CorpusPass *out, std::string *err) {
    (void)opt;
    PlanState none[2], first[2];
    featurize::read_stream(
        dump,
        [&](const featurize::ViewerFrames &v, const rmstate::DecodedFrame &state, std::string *e) {
            const uint8_t viewer = state.header.viewer;
            if (viewer > 1) return true;
            PlanState &plan = first[viewer];
            if (menu_rows(on.spec, state) == 0) {
                none[viewer].skip(on.spec, state);
                plan.skip(on.spec, state);
                return true;
            }
            none[viewer].observe(on.spec, state);
            plan.observe(on.spec, state);
            if (plan.ended() != featurize::PlanEnd::NONE) ++out->ends[plan.ended()];
            const std::string at = "decision " + std::to_string(state.header.viewer) + "/" +
                                   std::to_string(featurize::decision_key(on.spec, state).decision) + ": ";
            if (none[viewer].in_force()) add(&out->fails, at + "a plan without set_plan");
            if (plan.plan_point()) {
                ++out->points;
                Tensors step;
                if (!featurize::featurize_plan_step(on.spec, on.tables, state, nullptr, plan, &step, e)) return false;
                const std::string s = check_plan_step(on, state, plan, step);
                if (!s.empty()) add(&out->fails, at + s);
                const std::string r = check_permuted(on, v.schema, state, step, 7u, &plan, true);
                if (!r.empty()) add(&out->fails, at + "plan step: " + r);
                for (const featurize::PlanCandidate &c : plan.candidates())
                    if (c.mana_value > featurize::seat_mana(on.spec, state, true))
                        add(&out->fails, at + "a candidate the seat cannot pay for");
                if (!plan.set_plan(1, e)) return false;
            }
            ++out->decisions;
            Tensors off_t, none_t, t, again;
            if (!featurize::featurize_seat(off.spec, off.tables, state, &off_t, e) ||
                !featurize::featurize_seat(on.spec, on.tables, state, nullptr, &none[viewer], &none_t, e) ||
                !featurize::featurize_seat(on.spec, on.tables, state, nullptr, &plan, &t, e) ||
                !featurize::featurize_seat(on.spec, on.tables, state, nullptr, &plan, &again, e))
                return false;
            if (!featurize::same_tensors(off_t, none_t))
                add(&out->fails, at + "without a plan the tensors are not off's");
            if (!featurize::same_tensors(t, again)) add(&out->fails, at + "featurizing twice gives other tensors");
            const std::string c = check_planned(on, state, plan, t, off_t);
            if (!c.empty()) add(&out->fails, at + c);
            if (plan.in_force()) ++out->in_force;
            if (out->decisions % SAMPLE_EVERY == 0) {
                ++out->sampled;
                const std::string r =
                    check_permuted(on, v.schema, state, t, static_cast<uint32_t>(out->decisions), &plan, false);
                if (!r.empty()) add(&out->fails, at + r);
            }
            out->seat.push_back(viewer);
            out->none.push_back(none_t);
            if (viewer == 0) out->first_a.push_back(t);
            return true;
        },
        err);
}

// One corpus game replayed with a dump and the plan input's episodes; corpus_pass's checks, the
// episodes (no plan made) and rmfeat --plan --plan-policy first.
static void corpus_game(const Options &opt, Report &rep, const Featurization &on, const Featurization &off,
    const std::string &cards, const std::string &text) {
    const std::vector<std::string> names = corpus_names(opt);
    if (names.empty()) {
        rep.error("featurize", "plan: no corpus game");
        return;
    }
    const std::string game = std::find(names.begin(), names.end(), CORPUS_GAME) != names.end() ? CORPUS_GAME : names[0];
    const std::string dir = path_join(opt.out("featurize"), "plan");
    const std::string dump = path_join(dir, "game.rms"), eps_dir = path_join(dir, "episodes");
    make_dirs(eps_dir);
    ProcSpec spec;
    spec.argv = {opt.binary, "--replay", corpus_log(opt, game), "--machine", "--rmstate-dump", dump, "--trajectory-out",
        eps_dir, "--feature-plan"};
    spec.cwd = opt.bin_dir;
    spec.timeout_s = 900;
    const ProcResult pr = run_process(spec);
    if (!pr.ok()) {
        rep.error("featurize", "plan: replay " + game + " " + pr.status_text());
        return;
    }
    CorpusPass pass;
    std::string err;
    corpus_pass(opt, on, off, dump, &pass, &err);
    std::vector<std::string> &fails = pass.fails;
    if (!err.empty()) add(&fails, err);
    if (pass.points == 0 || pass.in_force == 0) add(&fails, game + " has no plan point or no decision under a plan");
    std::vector<EpisodeFile> eps;
    if (!read_episodes(eps_dir, &eps, &err)) add(&fails, err);
    size_t d = 0;
    for (const EpisodeFile &e : eps)
        for (const featurize::EpisodeStep &s : e.ep.steps) {
            if (d >= pass.none.size() || pass.seat[d] != s.seat) {
                add(&fails, e.name + ": the steps are not the dump's seat decisions");
                break;
            }
            const std::string diff = compare_tensors(s.tensors, pass.none[d++]);
            if (!diff.empty()) add(&fails, e.name + ": the episode's " + diff + " differs from the dump's");
        }
    if (d != pass.none.size()) add(&fails, "the episodes hold " + std::to_string(d) + " of the dump's steps");
    const std::string out = path_join(dir, "tensors_A.rmtb");
    spec = ProcSpec();
    spec.argv = {opt.rmfeat, "--featurize", dump, "--viewer", "A", "--out", out, "--cards", cards, "--text-table", text,
        "--plan", "--plan-policy", "first"};
    const ProcResult r = run_process(spec);
    std::string bytes;
    read_file(out, &bytes);
    if (!r.ok() || bytes != featurize::rmtb_encode(featurize::tensors_file(on.spec, pass.first_a)))
        add(&fails, "rmfeat --featurize --plan --plan-policy first differs from the in-process tensors (" +
                        r.status_text() + ")");
    for (const std::string &m : fails) rep.error("featurize", "plan: " + m);
    if (fails.empty()) {
        std::string ends;
        for (const auto &kv : pass.ends)
            ends += std::string(ends.empty() ? "" : ", ") + featurize::plan_end_name(kv.first) + " " +
                    std::to_string(kv.second);
        rep.info("OK   plan: spec " + featurize::hex16(on.spec.hash) + "; " + game + ": " +
                 std::to_string(pass.decisions) + " seat decisions, " + std::to_string(pass.points) + " plan points, " +
                 std::to_string(pass.in_force) + " under a plan (ends: " + ends + "), " + std::to_string(pass.sampled) +
                 " row-order checks; the episodes and rmfeat's the same");
        remove_tree(dir);
    }
}

// A sculpted game (the HAND_A … setup, --play `play`), with a dump unless `dump` is "", stopped
// after MAX_DECISIONS with `capped` (else played to its end, the libraries' 15 cards bounding it);
// false when the engine fails.
static bool run_sculpted(const Options &opt, const std::string &dump, const std::string &play,
    const std::vector<std::string> &extra, bool capped, ProcResult *out) {
    ProcSpec spec;
    spec.argv = {opt.binary, "--game-seed", "1", "--hand-a", HAND_A, "--battlefield-a", BATTLEFIELD_A, "--library-a",
        LIBRARY_A, "--hand-b", HAND_B, "--library-b", LIBRARY_B, "--play", play};
    if (capped) spec.argv.insert(spec.argv.end(), {"--max-decisions", MAX_DECISIONS});
    if (!dump.empty()) spec.argv.insert(spec.argv.end(), {"--rmstate-dump", dump});
    spec.argv.insert(spec.argv.end(), extra.begin(), extra.end());
    spec.cwd = opt.bin_dir;
    spec.timeout_s = 300;
    *out = run_process(spec);
    return out->ok();
}

// Seat A's STATE frames of a dump (its decisions' and the others), copied, their tables bound to the
// plan featurizer's schema.
static bool seat_a_frames(
    const Featurization &on, const std::string &dump, std::vector<rmstate::DecodedFrame> *out, std::string *err) {
    return featurize::read_stream(
        dump,
        [&](const featurize::ViewerFrames &, const rmstate::DecodedFrame &state, std::string *e) {
            if (state.header.viewer != static_cast<uint8_t>(rmstate::Viewer::A)) return true;
            out->push_back(state);
            for (rmstate::DecodedTable &t : out->back().tables) {
                t.def = on.source.schema.find_table(t.id);
                if (!t.def) {
                    *e = "a dumped table the cards file's schema lacks";
                    return false;
                }
            }
            return true;
        },
        err);
}

static std::string card_name(const Featurization &on, int64_t card) {
    return card >= 0 && static_cast<size_t>(card) < on.tables.names.size() ? on.tables.names[static_cast<size_t>(card)]
                                                                           : "?";
}

static int64_t card_id(const Featurization &on, const std::string &name) {
    for (size_t i = 0; i < on.tables.names.size(); ++i)
        if (on.tables.names[i] == name) return static_cast<int64_t>(i);
    return -1;
}

// The plan step row reserving `name` (0: none such).
static size_t candidate_row(const Featurization &on, const PlanState &plan, const std::string &name) {
    const int64_t id = card_id(on, name);
    for (size_t k = 0; k < plan.candidates().size(); ++k)
        if (plan.candidates()[k].card == id) return k + 1;
    return 0;
}

static Row *self_player_row(const featurize::FeatureSpec &spec, rmstate::DecodedFrame *state) {
    for (rmstate::DecodedTable &t : state->tables)
        if (t.id == spec.plan.player_table)
            for (Row &r : t.rows)
                if (r[static_cast<size_t>(spec.plan.player_rel)].bits == 1) return &r;
    return nullptr;
}

// The vocab id of the object a menu row's source names (-1: none).
static int64_t menu_card(const featurize::FeatureSpec &spec, const rmstate::DecodedFrame &state, const Row &menu_row) {
    const featurize::PlanInput &p = spec.plan;
    const rmstate::DecodedTable *objects = state.table(p.object_table);
    const uint64_t source = menu_row[static_cast<size_t>(p.menu_source)].bits;
    if (!objects || source == 0) return -1;
    for (const Row &r : objects->rows)
        if (r[static_cast<size_t>(p.obj_handle)].bits == source)
            return rmstate::value_is_all_ones(r[static_cast<size_t>(p.obj_card)], p.obj_card_storage)
                       ? -1
                       : static_cast<int64_t>(r[static_cast<size_t>(p.obj_card)].bits);
    return -1;
}

// On rewritten copies of the frame after the plan point (`next`) with the plan state `made` (the
// plan just made at `point`): the reserved card's handle replaced, with an old → new event_card link
// (followed: still in force, the plan token on the new handle's object) and without (LEFT_HAND); the
// game number raised (GAME_BOUNDARY); and at the plan point the seat's potential_total raised to 9
// and lowered to 0 (Brainstorm's cast row clipped to 3, -3 from below).
static void rewrite_checks(const Featurization &on, const rmstate::DecodedFrame &point,
    const rmstate::DecodedFrame &next, const PlanState &made, std::vector<std::string> *fails) {
    const featurize::FeatureSpec &spec = on.spec;
    const featurize::PlanInput &p = spec.plan;
    const uint64_t old_handle = made.handle(), new_handle = 0x7FFFFF00u;
    for (int link = 0; link < 2; ++link) {
        rmstate::DecodedFrame f = next;
        for (rmstate::DecodedTable &t : f.tables)
            if (t.id == p.object_table)
                for (Row &r : t.rows)
                    if (r[static_cast<size_t>(p.obj_handle)].bits == old_handle)
                        r[static_cast<size_t>(p.obj_handle)].bits = new_handle;
        if (link) {
            rmstate::DecodedTable *cards = nullptr;
            for (rmstate::DecodedTable &t : f.tables)
                if (t.id == p.card_table) cards = &t;
            if (!cards) {
                f.tables.emplace_back();
                cards = &f.tables.back();
                cards->id = p.card_table;
                cards->def = on.source.schema.find_table(p.card_table);
            }
            Row row(cards->def->columns.size());
            row[static_cast<size_t>(p.card_before)].bits = old_handle;
            row[static_cast<size_t>(p.card_after)].bits = new_handle;
            cards->rows.push_back(row);
        }
        PlanState s = made;
        s.observe(spec, f);
        if (link && (s.ended() != featurize::PlanEnd::NONE || s.handle() != new_handle)) {
            add(fails, "rewrite: the reserved card's handle not followed through its old → new link");
        } else if (link) {
            Tensors t;
            std::string err;
            if (!featurize::featurize_seat(spec, on.tables, f, nullptr, &s, &t, &err)) {
                add(fails, "rewrite: " + err);
            } else {
                bool found = false;
                for (size_t r = 0; r < t.r(); ++r)
                    if (t.rel[3 * r + 2] == p.card_relation &&
                        object_handle_at(spec, f, t, t.rel[3 * r + 1]) == new_handle)
                        found = true;
                if (!found) add(fails, "rewrite: the plan token not related to the followed handle's object");
            }
        }
        if (!link && s.ended() != featurize::PlanEnd::LEFT_HAND)
            add(fails, "rewrite: a reserved card's handle gone without a link did not end the plan (left_hand)");
    }
    rmstate::DecodedFrame g = next;
    for (rmstate::DecodedTable &t : g.tables)
        if (t.id == spec.types[static_cast<size_t>(spec.header_type)].table)
            ++t.rows[0][static_cast<size_t>(spec.header_game)].bits;
    PlanState s = made;
    s.observe(spec, g);
    if (s.ended() != featurize::PlanEnd::GAME_BOUNDARY || s.in_force())
        add(fails, "rewrite: a frame of the next game did not end the plan (game_boundary)");
    const rmstate::DecodedTable *menu = point.table(p.menu_table);
    const int64_t brainstorm = card_id(on, "Brainstorm");
    for (const uint64_t potential : {9u, 0u}) {
        rmstate::DecodedFrame f = point;
        Row *self = self_player_row(spec, &f);
        if (!self || !menu) {
            add(fails, "rewrite: the plan point has no self player row or menu");
            return;
        }
        (*self)[static_cast<size_t>(p.player_potential)].bits = potential;
        const std::vector<int32_t> m = featurize::reserve_margins(spec, on.tables, f, made);
        const int32_t want = potential == 9 ? featurize::RESERVE_MARGIN_CLIP : -featurize::RESERVE_MARGIN_CLIP;
        bool seen = false;
        for (size_t i = 0; i < menu->rows.size(); ++i)
            if (menu->rows[i][static_cast<size_t>(p.menu_category)].bits == p.cat_cast &&
                menu_card(spec, point, menu->rows[i]) == brainstorm) {
                seen = true;
                if (m[i] != want)
                    add(fails, "rewrite: potential_total " + std::to_string(potential) + ": Brainstorm's margin " +
                                   std::to_string(m[i]) + ", not " + std::to_string(want));
            }
        if (!seen) add(fails, "rewrite: the plan point offers no Brainstorm cast row");
    }
}

// The sculpted game played with passes: A's first plan point (the candidates, Counterspell reserved,
// the margins of its menu, the plan step), the plan in force at A's decisions until its next turn's
// precombat main phase (NEXT_MAIN, a plan point again), rewrite_checks, the refusals, and
// --selfcheck-featurize --feature-plan.
static void sculpted_hold(const Options &opt, Report &rep, const Featurization &on) {
    const featurize::FeatureSpec &spec = on.spec;
    const featurize::PlanInput &p = spec.plan;
    const std::string dir = path_join(opt.out("featurize"), "plan_hold");
    const std::string dump = path_join(dir, "game.rms");
    make_dirs(dir);
    std::vector<std::string> fails;
    ProcResult pr;
    std::vector<rmstate::DecodedFrame> frames;
    std::string err;
    if (!run_sculpted(opt, dump, "A:keep,B:keep", {}, true, &pr) || !seat_a_frames(on, dump, &frames, &err)) {
        rep.error("featurize", "plan: the sculpted game: " + (err.empty() ? pr.status_text() : err));
        return;
    }
    PlanState plan, made;
    size_t point = frames.size(), next = frames.size(), held = 0, ended_at = frames.size();
    for (size_t i = 0; i < frames.size(); ++i) {
        const rmstate::DecodedFrame &f = frames[i];
        if (menu_rows(spec, f) == 0) {
            plan.skip(spec, f);
            continue;
        }
        plan.observe(spec, f);
        if (point < frames.size() && next == frames.size()) next = i;
        if (point < frames.size() && ended_at == frames.size()) {
            if (plan.ended() == featurize::PlanEnd::NEXT_MAIN) {
                ended_at = i;
                if (!plan.plan_point()) add(&fails, "the frame that ended the plan at the next main is no plan point");
            } else if (plan.ended() != featurize::PlanEnd::NONE) {
                add(&fails, std::string("the plan ended early: ") + featurize::plan_end_name(plan.ended()));
                ended_at = i;
            } else {
                ++held;
                Tensors t, off_like;
                PlanState none;
                none.observe(spec, f);
                if (!featurize::featurize_seat(spec, on.tables, f, nullptr, &plan, &t, &err) ||
                    !featurize::featurize_seat(spec, on.tables, f, nullptr, &none, &off_like, &err)) {
                    add(&fails, err);
                } else {
                    const std::string c = check_planned(on, f, plan, t, off_like);
                    if (!c.empty()) add(&fails, "frame " + std::to_string(i) + ": " + c);
                }
            }
        }
        if (!plan.plan_point() || point < frames.size()) continue;
        point = i;
        std::set<std::string> names;
        for (const featurize::PlanCandidate &c : plan.candidates()) names.insert(card_name(on, c.card));
        const std::set<std::string> want = {"Brainstorm", "Counterspell", "Orcish Bowmasters"};
        if (names != want) add(&fails, "the candidates are not Brainstorm, Counterspell and Orcish Bowmasters");
        Tensors step;
        if (!featurize::featurize_plan_step(spec, on.tables, f, nullptr, plan, &step, &err)) {
            add(&fails, "plan step: " + err);
        } else {
            const std::string s = check_plan_step(on, f, plan, step);
            if (!s.empty()) add(&fails, s);
            const std::string r = check_permuted(on, on.source.schema, f, step, 3u, &plan, true);
            if (!r.empty()) add(&fails, "plan step: " + r);
        }
        const size_t row = candidate_row(on, plan, "Counterspell");
        if (row == 0 || !plan.set_plan(row, &err)) {
            add(&fails, "reserving Counterspell: " + err);
            break;
        }
        made = plan;
        std::string again;
        if (plan.set_plan(0, &again)) add(&fails, "a second set_plan at the same plan point was accepted");
        // The margins at the plan point itself: the casts of Brainstorm and Ponder (mana value 1) leave
        // 2 - 1 - 2 = -1; passing and the land play spend none.
        const std::vector<int32_t> m = featurize::reserve_margins(spec, on.tables, f, plan);
        const rmstate::DecodedTable *menu = f.table(p.menu_table);
        for (size_t r = 0; r < menu->rows.size(); ++r) {
            const bool cast = menu->rows[r][static_cast<size_t>(p.menu_category)].bits == p.cat_cast;
            const std::string name = card_name(on, menu_card(spec, f, menu->rows[r]));
            const int32_t want_m = cast && (name == "Brainstorm" || name == "Ponder") ? -1 : 0;
            if (cast && name != "Brainstorm" && name != "Ponder")
                add(&fails, "the plan point offers an unexpected cast: " + name);
            if (m[r] != want_m)
                add(&fails, "menu row " + std::to_string(r) + " (" + name + "): margin " + std::to_string(m[r]) +
                                ", not " + std::to_string(want_m));
        }
        Tensors t;
        if (!featurize::featurize_seat(spec, on.tables, f, nullptr, &plan, &t, &err)) {
            add(&fails, err);
        } else {
            const std::string r = check_permuted(on, on.source.schema, f, t, 5u, &plan, false);
            if (!r.empty()) add(&fails, r);
        }
    }
    if (point >= frames.size()) add(&fails, "the sculpted game has no plan point");
    if (ended_at >= frames.size()) add(&fails, "the plan did not end at the seat's next precombat main phase");
    if (next < frames.size()) {
        rewrite_checks(on, frames[point], frames[next], made, &fails);
        // Refusals: the actor entry point without the plan state; a plan step off a plan point.
        Tensors t;
        if (featurize::featurize_seat(spec, on.tables, frames[next], nullptr, nullptr, &t, &err))
            add(&fails, "featurize_seat featurized a plan spec without the plan state");
        PlanState s = made;
        s.observe(spec, frames[next]);
        if (!s.plan_point() && featurize::featurize_plan_step(spec, on.tables, frames[next], nullptr, s, &t, &err))
            add(&fails, "featurize_plan_step featurized a frame that is no plan point");
        if (!s.plan_point() && s.set_plan(1, &err)) add(&fails, "set_plan accepted a frame that is no plan point");
    }
    ProcResult sc;
    if (!run_sculpted(opt, "", "A:keep,B:keep", {"--selfcheck-featurize", "--feature-plan"}, false, &sc)) {
        add(&fails, "--selfcheck-featurize --feature-plan: " + sc.status_text());
    } else {
        const std::string all = sc.out + sc.err;
        const size_t at = all.find("SELFCHECK-FEATURIZE:");
        const std::string line = at == std::string::npos ? "" : all.substr(at, all.find('\n', at) - at);
        if (line.empty() || !contains(line, "errors=0") || contains(line, "plan_steps=0") ||
            !contains(line, "plan_steps=") || contains(all, "ERROR:"))
            add(&fails, "--selfcheck-featurize --feature-plan: " + (line.empty() ? "no summary" : line));
    }
    for (const std::string &m : fails) rep.error("featurize", "plan (sculpted, held): " + m);
    if (fails.empty()) {
        rep.info(
            "OK   plan: sculpted: candidates Brainstorm, Counterspell, Orcish Bowmasters (Force of Will "
            "unaffordable); Counterspell reserved, margins -1 on the casts; held over " +
            std::to_string(held) +
            " decisions, ended at the next precombat main; handle followed, game boundary, clip, refusals; "
            "--selfcheck-featurize --feature-plan clean");
        remove_tree(dir);
    }
}

// The sculpted game with Brainstorm reserved at A's first plan point and cast there: the plan ends
// (LEFT_HAND) at A's next decision.
static void sculpted_cast(const Options &opt, Report &rep, const Featurization &on) {
    const featurize::FeatureSpec &spec = on.spec;
    const std::string dir = path_join(opt.out("featurize"), "plan_cast");
    const std::string dump = path_join(dir, "game.rms");
    make_dirs(dir);
    std::vector<std::string> fails;
    ProcResult pr;
    std::vector<rmstate::DecodedFrame> frames;
    std::string err;
    if (!run_sculpted(opt, dump, "A:keep,B:keep,A:pass,A:pass,A:cast:Brainstorm", {}, true, &pr) ||
        !seat_a_frames(on, dump, &frames, &err)) {
        rep.error("featurize", "plan: the sculpted cast game: " + (err.empty() ? pr.status_text() : err));
        return;
    }
    PlanState plan;
    size_t point = frames.size(), next = frames.size();
    for (size_t i = 0; i < frames.size(); ++i) {
        if (menu_rows(spec, frames[i]) == 0) {
            plan.skip(spec, frames[i]);
            continue;
        }
        plan.observe(spec, frames[i]);
        if (point == frames.size() && plan.plan_point()) {
            point = i;
            const size_t row = candidate_row(on, plan, "Brainstorm");
            if (row == 0 || !plan.set_plan(row, &err)) add(&fails, "reserving Brainstorm: " + err);
        } else if (point < frames.size() && next == frames.size()) {
            next = i;
            if (plan.ended() != featurize::PlanEnd::LEFT_HAND || plan.in_force())
                add(&fails, std::string("casting the reserved card did not end the plan (left_hand): ") +
                                featurize::plan_end_name(plan.ended()));
        }
    }
    if (next >= frames.size()) add(&fails, "no plan point followed by a decision of the seat");
    for (const std::string &m : fails) rep.error("featurize", "plan (sculpted, cast): " + m);
    if (fails.empty()) {
        rep.info("OK   plan: sculpted: the reserved Brainstorm cast ends the plan (left_hand)");
        remove_tree(dir);
    }
}

// The decision log `rmlog` with `plan_line` before its `reply`-th reply (1-based) into `out`; false
// when it has fewer.
static bool annotate_log(const std::string &rmlog, size_t reply, const std::string &plan_line, std::string *out) {
    std::string text;
    if (!read_file(rmlog, &text)) return false;
    bool in_decisions = false, added = false;
    size_t replies = 0;
    for (const std::string &line : split_lines(text)) {
        const bool is_reply = in_decisions && !line.empty() && (line[0] == '-' || (line[0] >= '0' && line[0] <= '9'));
        if (is_reply && ++replies == reply) {
            *out += plan_line + "\n";
            added = true;
        }
        if (line == "DECISIONS") in_decisions = true;
        *out += line + "\n";
    }
    return added;
}

// A SkippedCase: the game played with a decision log and a dump; its plan point found from A's own
// decisions and the plan reserving `reserve` written into the log as a plan annotation; the A frames
// at B's decisions shown to end that plan when observed (a PlanState fed every frame of A) where the
// engine's does not; the annotated log replayed with --feature-plan (the engine's episodes, A's plan
// kept from its own frames) and rmfeat --plan --plan-policy log: over its dump (every frame of A,
// those at B's decisions skipped): every decision of A the same tensors.
static void sculpted_skipped(const Options &opt, Report &rep, const Featurization &on, const SkippedCase &c,
    const std::string &cards, const std::string &text) {
    const featurize::FeatureSpec &spec = on.spec;
    const std::string dir = path_join(opt.out("featurize"), std::string("plan_skipped_") + c.name);
    remove_tree(dir);
    const std::string dump = path_join(dir, "game.rms"), rmlog = path_join(dir, "game.rmlog");
    const std::string annotated = path_join(dir, "annotated.rmlog"), replay_dump = path_join(dir, "replay.rms");
    const std::string eps_dir = path_join(dir, "episodes"), tensors = path_join(dir, "tensors_A.rmtb");
    make_dirs(eps_dir);
    const std::string where = std::string("plan (sculpted, ") + c.name + "): ";
    ProcSpec spec_run;
    spec_run.argv = {opt.binary, "--game-seed", "1", "--max-decisions", SKIPPED_MAX_DECISIONS, "--play", c.play,
        "--decision-log", rmlog, "--rmstate-dump", dump};
    spec_run.argv.insert(spec_run.argv.end(), c.setup.begin(), c.setup.end());
    spec_run.cwd = opt.bin_dir;
    spec_run.timeout_s = 300;
    const ProcResult pr = run_process(spec_run);
    std::vector<rmstate::DecodedFrame> frames;
    std::string err;
    if (!pr.ok() || contains(pr.out + pr.err, "SCRIPT INCOMPLETE") || !seat_a_frames(on, dump, &frames, &err)) {
        rep.error("featurize", where + "the game: " + (err.empty() ? pr.status_text() : err));
        return;
    }
    std::vector<std::string> fails;
    // A's plan from its own decisions (the engine's) and from every frame of A (the frames of B's
    // decisions observed too), the same plan made at the same plan point.
    PlanState own, every;
    size_t point = frames.size(), diverged = 0;
    std::string plan_line, edited;
    for (size_t i = 0; i < frames.size(); ++i) {
        const rmstate::DecodedFrame &f = frames[i];
        every.observe(spec, f);
        if (menu_rows(spec, f) == 0) {
            own.skip(spec, f);
            continue;
        }
        own.observe(spec, f);
        if (point < frames.size()) {
            if (own.in_force() != every.in_force()) ++diverged;
            continue;
        }
        if (!own.plan_point()) continue;
        point = i;
        const size_t row = candidate_row(on, own, c.reserve);
        if (row == 0 || !every.plan_point() || !own.set_plan(row, &err) || !every.set_plan(row, &err)) {
            add(&fails, std::string("reserving ") + c.reserve + " at A's first plan point: " + err);
            break;
        }
        const featurize::DecisionKey k = own.observed();
        plan_line = "PLAN A " + std::to_string(k.game) + " " + std::to_string(k.sideboarding ? 1 : 0) + " " +
                    std::to_string(k.decision) + " " + std::to_string(row) + " " + std::to_string(own.card());
        // Seat A's frames of the dump are one per decision, so this is the decision's reply.
        if (!annotate_log(rmlog, i + 1, plan_line, &edited))
            add(&fails, "the decision log has no reply " + std::to_string(i + 1));
    }
    if (point >= frames.size()) add(&fails, "A has no plan point");
    if (fails.empty() && diverged == 0)
        add(&fails,
            "no decision of A where A's frames at B's decisions, observed, would end the plan: the case "
            "no longer shows what it checks");
    if (fails.empty() && !write_file(annotated, edited)) add(&fails, "cannot write " + annotated);
    if (!fails.empty()) {
        for (const std::string &m : fails) rep.error("featurize", where + m);
        return;
    }
    ProcSpec replay;
    replay.argv = {opt.binary, "--replay", annotated, "--feature-plan", "--rmstate-dump", replay_dump,
        "--trajectory-out", eps_dir};
    replay.cwd = opt.bin_dir;
    replay.timeout_s = 300;
    replay.merge_stderr = true;
    const ProcResult rr = run_process(replay);
    write_file(path_join(dir, "replay.txt"), rr.out);
    ProcSpec feat;
    feat.argv = {opt.rmfeat, "--featurize", replay_dump, "--viewer", "A", "--out", tensors, "--cards", cards,
        "--text-table", text, "--plan", "--plan-policy", "log:" + annotated};
    const ProcResult fr = rr.ok() ? run_process(feat) : ProcResult();
    std::vector<EpisodeFile> eps;
    size_t checked = 0, plan_steps = 0, in_force = 0;
    if (!rr.ok()) {
        add(&fails,
            "the annotated log's --replay --feature-plan " + rr.status_text() + " (see " + dir + "/replay.txt)");
    } else if (!fr.ok()) {
        add(&fails, "rmfeat --featurize --plan --plan-policy log: " + fr.status_text() + ": " + fr.err);
    } else if (!read_episodes(eps_dir, &eps, &err)) {
        add(&fails, err);
    } else {
        for (const EpisodeFile &e : eps)
            for (const featurize::EpisodeStep &st : e.ep.steps) {
                if (st.seat != 0) continue;
                plan_steps += st.plan_step ? 1 : 0;
                in_force += !st.plan_step && st.plan_card >= 0 ? 1 : 0;
            }
        if (plan_steps != 1) add(&fails, "the episodes hold " + std::to_string(plan_steps) + " plan steps of A, not 1");
        for (const std::string &m : check_against_dump(eps, 0, tensors, &checked))
            add(&fails, "rmfeat's tensors are not the engine's: " + m);
    }
    for (const std::string &m : fails) rep.error("featurize", where + m);
    if (fails.empty()) {
        rep.info("OK   plan: sculpted: " + std::string(c.what) +
                 ": A's frames at B's decisions, observed, would end the plan early at " + std::to_string(diverged) +
                 " of A's decisions; rmfeat over the dump the engine's episodes at all " + std::to_string(checked) +
                 " decisions of A (" + std::to_string(in_force) + " under the plan)");
        remove_tree(dir);
    }
}

namespace rmcheck {

void featurize_plan_part(const Options &opt, Report &rep, const Featurization &off, const std::string &cards) {
    const std::string text = path_join(opt.bin_dir, "resources/embeddings/oracle_text.rmtb");
    Featurization on;
    on.options.plan = true;
    std::string err;
    if (!on.load(cards, text, "", &err)) {
        rep.error("featurize", "plan: the featurizer's inputs: " + err);
        return;
    }
    const std::string s = check_spec(opt, on, off, cards, text);
    if (!s.empty()) {
        rep.error("featurize", "plan: " + s);
        return;
    }
    corpus_game(opt, rep, on, off, cards, text);
    sculpted_hold(opt, rep, on);
    sculpted_cast(opt, rep, on);
    for (const SkippedCase &c : SKIPPED_CASES) sculpted_skipped(opt, rep, on, c, cards, text);
}

}  // namespace rmcheck
