#include "plans.h"

#include <unistd.h>

#include <algorithm>
#include <map>
#include <tuple>

#include "attribution.h"
#include "eval_connection.h"

namespace {

using PlanKey = std::tuple<int, int, bool, int64_t>;  // seat, game, sideboarding, decision

// A plan line to add to a log: at the end of its decision's lines, in `order` among those added there.
struct AddedLine {
        int decision = 0;
        int order = 0;  // 0 an end, 1 a plan made
        std::string text;
        int seat = 0;
};

const char *const MADE_MARK = " plans to keep mana for ";
const char *const ENDED_MARK = "'s plan for ";

}  // namespace

static const char *seat_word(int seat);
static void mark_narrative(rmwork::Match *m, bool *any);
static void add_lines(std::vector<rmwork::LogLine> *log, std::vector<AddedLine> lines);
static void add_plan_lines(rmwork::Match *m, bool omniscient);
static int line_seat(const std::string &text);

static const char *seat_word(int seat) {
    return seat == 1 ? "Player B" : "Player A";
}

// The seat a narrative plan line names ("Player A plans …", "Player B's plan …"), -1 when it is none.
static int line_seat(const std::string &text) {
    if (text.compare(0, 8, "Player A") != 0 && text.compare(0, 8, "Player B") != 0) return -1;
    const std::string rest = text.substr(8);
    if (rest.compare(0, std::char_traits<char>::length(MADE_MARK), MADE_MARK) != 0 &&
        rest.compare(0, std::char_traits<char>::length(ENDED_MARK), ENDED_MARK) != 0)
        return -1;
    return text[7] == 'B' ? 1 : 0;
}

// Marks the narrative's plan lines (the omniscient log) as PLAN lines; `any` says whether it has one.
static void mark_narrative(rmwork::Match *m, bool *any) {
    *any = false;
    for (rmwork::LogLine &l : m->logs[rmwork::VIEW_OMNI]) {
        if (l.kind != rmwork::LogLine::Kind::EVENT) continue;
        const int seat = line_seat(l.text);
        if (seat < 0) continue;
        l.kind = rmwork::LogLine::Kind::PLAN;
        l.seat = seat;
        *any = true;
    }
}

// Inserts `lines` into `log` (sorted by decision), each after its decision's existing lines.
static void add_lines(std::vector<rmwork::LogLine> *log, std::vector<AddedLine> lines) {
    if (lines.empty()) return;
    std::stable_sort(lines.begin(), lines.end(), [](const AddedLine &a, const AddedLine &b) {
        return a.decision != b.decision ? a.decision < b.decision : a.order < b.order;
    });
    std::vector<rmwork::LogLine> out;
    out.reserve(log->size() + lines.size());
    size_t k = 0;
    for (const rmwork::LogLine &l : *log) {
        while (k < lines.size() && lines[k].decision < l.decision) {
            out.push_back({lines[k].text, lines[k].decision, rmwork::LogLine::Kind::PLAN, lines[k].seat});
            ++k;
        }
        out.push_back(l);
    }
    for (; k < lines.size(); ++k)
        out.push_back({lines[k].text, lines[k].decision, rmwork::LogLine::Kind::PLAN, lines[k].seat});
    *log = std::move(out);
}

// Each seat's log gets its own plans' lines; the omniscient log every plan's when `omniscient`.
static void add_plan_lines(rmwork::Match *m, bool omniscient) {
    std::array<std::vector<AddedLine>, 2> per_seat;
    for (const rmwork::PlanInfo &p : m->plans.plans) {
        per_seat[static_cast<size_t>(p.seat)].push_back(
            {static_cast<int>(p.made_at), 1, rmwork::plan_made_line(*m, p), p.seat});
        const long end = rmwork::plan_end_decision(*m, p);
        if (end >= 0 && p.outcome != featurize::PlanOutcome::NONE)
            per_seat[static_cast<size_t>(p.seat)].push_back(
                {static_cast<int>(end), 0, rmwork::plan_ended_line(*m, p), p.seat});
    }
    if (omniscient) {
        std::vector<AddedLine> all = per_seat[0];
        all.insert(all.end(), per_seat[1].begin(), per_seat[1].end());
        add_lines(&m->logs[rmwork::VIEW_OMNI], all);
    }
    for (int s = 0; s < 2; ++s) add_lines(&m->logs[static_cast<size_t>(s)], per_seat[static_cast<size_t>(s)]);
}

namespace rmwork {

bool load_plan_features(const std::string &engine, const std::string &workdir, const std::string &cards_path,
    featurize::Featurization *out, std::string *err) {
    out->options.plan = true;
    const bool ok = load_engine_features(engine, workdir, cards_path, nullptr, out, err);
    unlink(cards_path.c_str());
    unlink((cards_path + ".err").c_str());
    return ok;
}

std::string plan_card_name(const Match &m, int seat, int64_t card) {
    if (card < 0) return "#" + std::to_string(card);
    const std::string n = m.stream(seat == 1 ? VIEW_B : VIEW_A).cards().name(static_cast<int>(card));
    return n.empty() ? "#" + std::to_string(card) : n;
}

std::string plan_outcome_text(const PlanInfo &p) {
    switch (p.outcome) {
        case featurize::PlanOutcome::CAST_END_STEP:
            return "cast at the opponent's end step";
        case featurize::PlanOutcome::CAST_RESPONSE:
            return "cast in response, in the opponent's turn";
        case featurize::PlanOutcome::CAST_OWN_TURN:
            return "cast on its own turn";
        case featurize::PlanOutcome::LEFT_HAND:
            return "the card left the hand";
        case featurize::PlanOutcome::DROPPED:
            return p.end == featurize::PlanEnd::NEXT_MAIN ? "dropped at the next main phase"
                                                          : "dropped at the game's end";
        case featurize::PlanOutcome::NONE:
            break;
    }
    return "";
}

std::string plan_made_line(const Match &m, const PlanInfo &p) {
    return std::string(seat_word(p.seat)) + MADE_MARK + plan_card_name(m, p.seat, p.card) + ".";
}

std::string plan_ended_line(const Match &m, const PlanInfo &p) {
    return std::string(seat_word(p.seat)) + ENDED_MARK + plan_card_name(m, p.seat, p.card) +
           " ends: " + plan_outcome_text(p) + ".";
}

long plan_end_decision(const Match &m, const PlanInfo &p) {
    if (p.ended_at < 0) return p.outcome == featurize::PlanOutcome::NONE ? -1 : static_cast<long>(m.decisions.size()) - 1;
    if (p.end == featurize::PlanEnd::GAME_BOUNDARY && p.ended_at > 0) return p.ended_at - 1;
    return p.ended_at;
}

std::string plan_in_force_text(const Match &m, size_t index, int seat) {
    const DecisionPlans *d = m.plans.of(index);
    if (!d || seat < 0 || seat > 1) return "";
    const int k = d->in_force[static_cast<size_t>(seat)];
    if (k < 0) return "";
    const PlanInfo &p = m.plans.plans[static_cast<size_t>(k)];
    std::string out = "Plan in force: " + plan_card_name(m, seat, p.card);
    if (p.made_at == index) return out + ", made at this decision";
    return out + ", since decision " + std::to_string(p.made_at + 1) + " (turn " +
           std::to_string(m.decisions[p.made_at].turn + 1) + ")";
}

std::string plan_row_text(const Match &m, const PlanStepInfo &s, size_t row) {
    if (row == 0) return "No plan";
    if (row > s.candidates.size()) return "Reserve (row " + std::to_string(row) + ")";
    return "Reserve " + plan_card_name(m, s.seat, s.candidates[row - 1].card);
}

std::string plan_row_text(
    const Match &m, int seat, const std::vector<featurize::PlanCandidate> &candidates, size_t row) {
    if (row == 0) return "No plan";
    if (row > candidates.size()) return "Reserve (row " + std::to_string(row) + ")";
    return "Reserve " + plan_card_name(m, seat, candidates[row - 1].card);
}

PlanRows recorded_plan_rows(const Match &m) {
    PlanRows rows;
    if (m.plans.built) {
        for (const PlanStepInfo &s : m.plans.steps)
            if (s.applied && s.seat >= 0 && s.seat <= 1) rows[static_cast<size_t>(s.seat)][s.decision] = s.row;
        return rows;
    }
    if (m.log.plans.empty() && m.plans.episode_steps.empty()) return rows;
    std::map<PlanKey, size_t> at;
    for (size_t i = 0; i < m.decisions.size(); ++i) {
        const DecisionInfo &d = m.decisions[i];
        at[PlanKey(d.decider, d.game, d.sideboarding, d.decision)] = i;
    }
    for (const EpisodePlanStep &e : m.plans.episode_steps) {
        const auto it = at.find(PlanKey(e.seat, e.game, e.sideboarding, e.decision));
        if (it != at.end() && e.seat >= 0 && e.seat <= 1) rows[static_cast<size_t>(e.seat)][it->second] = e.chosen;
    }
    for (const RmlogPlan &a : m.log.plans) {
        const auto it = at.find(PlanKey(a.seat, a.game, a.sideboarding, a.decision));
        if (it != at.end() && a.seat >= 0 && a.seat <= 1) rows[static_cast<size_t>(a.seat)][it->second] = a.row;
    }
    return rows;
}

const std::vector<featurize::PlanCandidate> *plan_point_candidates(const Match &m, size_t index) {
    const DecisionPlans *d = m.plans.of(index);
    if (d && d->step >= 0) {
        const PlanStepInfo &s = m.plans.steps[static_cast<size_t>(d->step)];
        // A step recorded at no plan point has no rows.
        if (s.applied || !s.candidates.empty()) return &s.candidates;
    }
    const PlanPointEvals *p = m.plans.point(index);
    return p ? &p->candidates : nullptr;
}

std::vector<const featurize::PolicyEvalRecord *> plan_step_records(const Match &m, size_t index) {
    std::vector<const featurize::PolicyEvalRecord *> out;
    const std::vector<featurize::PlanCandidate> *c = plan_point_candidates(m, index);
    if (!c) return out;
    const size_t rows = c->size() + 1;
    const DecisionPlans *d = m.plans.of(index);
    if (d && d->step >= 0) {
        const PlanStepInfo &s = m.plans.steps[static_cast<size_t>(d->step)];
        if (s.episode_step >= 0)
            for (const featurize::PolicyEvalRecord &r :
                m.plans.episode_steps[static_cast<size_t>(s.episode_step)].policies)
                if (r.log_pi.size() == rows) out.push_back(&r);
    }
    if (const PlanPointEvals *p = m.plans.point(index))
        for (const featurize::PolicyEvalRecord &r : p->policies)
            if (r.log_pi.size() == rows) out.push_back(&r);
    return out;
}

int64_t plan_step_chosen(const Match &m, size_t index) {
    const DecisionPlans *d = m.plans.of(index);
    return d && d->step >= 0 ? m.plans.steps[static_cast<size_t>(d->step)].row : -1;
}

void merge_plan_evaluation(Match *m, size_t index, int seat, const std::vector<featurize::PlanCandidate> &candidates,
    int64_t id, const featurize::PolicyEvalRecord &record) {
    PlanPointEvals &p = m->plans.points[index];
    p.seat = seat;
    p.candidates = candidates;
    featurize::PolicyEvalRecord r = record;
    r.id = id;
    auto it = std::find_if(
        p.policies.begin(), p.policies.end(), [id](const featurize::PolicyEvalRecord &x) { return x.id == id; });
    if (it != p.policies.end()) {
        *it = std::move(r);
    } else {
        auto at = std::find_if(
            p.policies.begin(), p.policies.end(), [id](const featurize::PolicyEvalRecord &x) { return x.id > id; });
        p.policies.insert(at, std::move(r));
    }
    ++m->evaluations_changed;
}

DecisionPlanView decision_plan_view(const Match &m, size_t index, int view) {
    DecisionPlanView out;
    if (index >= m.decisions.size()) return out;
    const int decider = m.decisions[index].decider;
    const bool sees_decision = view == VIEW_OMNI || view == decider;
    const DecisionPlans *d = m.plans.of(index);
    if (sees_decision) {
        if (d && d->step >= 0) {
            out.step = &m.plans.steps[static_cast<size_t>(d->step)];
            out.seat = out.step->seat;
            if (out.step->episode_step >= 0)
                out.episode = &m.plans.episode_steps[static_cast<size_t>(out.step->episode_step)];
        }
        out.point = m.plans.point(index);
        if (out.point && out.seat < 0) out.seat = out.point->seat;
        if (const std::vector<featurize::PlanCandidate> *c = plan_point_candidates(m, index)) {
            for (size_t r = 0; r <= c->size(); ++r) out.step_rows.push_back(plan_row_text(m, out.seat, *c, r));
            out.records = plan_step_records(m, index);
        } else if (out.step) {
            out.step_rows.push_back(plan_row_text(m, *out.step, 0));
        }
    }
    if (!d) return out;
    for (int s = 0; s < 2; ++s)
        if (view == VIEW_OMNI || view == s) out.in_force[static_cast<size_t>(s)] = plan_in_force_text(m, index, s);
    if (sees_decision && decider >= 0 && d->in_force[static_cast<size_t>(decider)] >= 0) {
        out.margins = d->margins;
        out.spend = d->spend;
    }
    return out;
}

void mark_table_plans(const Match &m, size_t index, int view, TableModel *model) {
    const DecisionPlans *d = m.plans.of(index);
    if (!d || view < 0 || view >= VIEW_COUNT) return;
    for (int s = 0; s < 2; ++s) {
        const uint64_t h = d->reserved[static_cast<size_t>(view)][static_cast<size_t>(s)];
        const int i = h ? model->find(h) : -1;
        if (i >= 0 && model->objects[static_cast<size_t>(i)].in_hand)
            model->objects[static_cast<size_t>(i)].reserved = true;
    }
    const DecisionPlanView v = decision_plan_view(m, index, view);
    for (size_t r = 0; r < model->menu.size(); ++r) {
        if (!v.breaks(r)) continue;
        const int i = model->menu[r].source ? model->find(model->menu[r].source) : -1;
        if (i >= 0) model->objects[static_cast<size_t>(i)].breaks_plan = true;
    }
}

std::string margin_text(int32_t margin) {
    if (margin < 0) return "\xE2\x88\x92" + std::to_string(-margin);
    return margin > 0 ? "+" + std::to_string(margin) : "0";
}

bool build_match_plans(Match *m, const featurize::Featurization &f, std::string *err) {
    MatchPlans &P = m->plans;
    P.steps.clear();
    P.plans.clear();
    P.at.clear();
    P.problems.clear();
    P.built = false;
    P.error.clear();
    const featurize::FeatureSpec &spec = f.spec;
    const auto fail = [&P, err](const std::string &why) {
        P.error = why;
        *err = why;
        return false;
    };
    if (!spec.plan.on()) return fail("the featurizer's inputs have no plan input");
    for (int v = 0; v < 2; ++v)
        if (m->stream(v).schema().hash != f.source.schema.hash)
            return fail("the engine's schema is not the replay's (another engine binary wrote the frames)");
    std::map<PlanKey, size_t> annotations, episode;
    for (size_t i = 0; i < m->log.plans.size(); ++i) {
        const RmlogPlan &a = m->log.plans[i];
        annotations[PlanKey(a.seat, a.game, a.sideboarding, a.decision)] = i;
    }
    for (size_t i = 0; i < P.episode_steps.size(); ++i) {
        const EpisodePlanStep &e = P.episode_steps[i];
        episode[PlanKey(e.seat, e.game, e.sideboarding, e.decision)] = i;
    }
    const size_t n = m->decisions.size();
    P.at.assign(n, DecisionPlans());
    std::array<featurize::PlanState, 2> state;
    std::array<int, 2> current{{-1, -1}};
    size_t used_annotations = 0, used_episode = 0;
    for (size_t i = 0; i < n; ++i) {
        const DecisionInfo &d = m->decisions[i];
        DecisionPlans &at = P.at[i];
        std::array<std::shared_ptr<const rmstate::DecodedFrame>, 2> frames;
        for (int s = 0; s < 2; ++s) {
            std::string why;
            frames[static_cast<size_t>(s)] = m->frame(i, s, &why);
            if (!frames[static_cast<size_t>(s)])
                return fail("decision " + std::to_string(i + 1) + ", " + view_name(s) + ": " + why);
            const rmstate::DecodedFrame &frame = *frames[static_cast<size_t>(s)];
            featurize::PlanState &ps = state[static_cast<size_t>(s)];
            int &cur = current[static_cast<size_t>(s)];
            if (s != d.decider) {
                ps.skip(spec, frame);
                at.in_force[static_cast<size_t>(s)] = cur;
                continue;
            }
            ps.observe(spec, frame);
            if (ps.outcome() != featurize::PlanOutcome::NONE && cur >= 0) {
                PlanInfo &p = P.plans[static_cast<size_t>(cur)];
                p.ended_at = static_cast<long>(i);
                p.outcome = ps.outcome();
                p.end = ps.ended();
                cur = -1;
            }
            const PlanKey key(s, d.game, d.sideboarding, d.decision);
            const auto a = annotations.find(key);
            const auto e = episode.find(key);
            if (a != annotations.end() || e != episode.end()) {
                const std::string where = std::string(seat_word(s)) + " at decision " + std::to_string(i + 1);
                PlanStepInfo step;
                step.seat = s;
                step.decision = i;
                step.from_log = a != annotations.end();
                if (step.from_log) ++used_annotations;
                if (e != episode.end()) {
                    step.episode_step = static_cast<int>(e->second);
                    ++used_episode;
                }
                const RmlogPlan *ann = step.from_log ? &m->log.plans[a->second] : nullptr;
                const EpisodePlanStep *ep = e != episode.end() ? &P.episode_steps[e->second] : nullptr;
                step.row = ann ? ann->row : ep->chosen;
                if (ann && ep && ann->row != ep->chosen)
                    P.problems.push_back(where + ": the log's plan annotation chose row " + std::to_string(ann->row) +
                                         ", the episode's plan step row " + std::to_string(ep->chosen));
                if (!ps.plan_point()) {
                    P.problems.push_back(where + ": a plan step at no plan point of the seat");
                } else {
                    step.candidates = ps.candidates();
                    const bool fits = step.row >= 0 && static_cast<size_t>(step.row) <= step.candidates.size();
                    step.card = fits && step.row > 0 ? step.candidates[static_cast<size_t>(step.row) - 1].card : -1;
                    std::string why;
                    if (!fits) {
                        P.problems.push_back(where + ": row " + std::to_string(step.row) + " of a plan step with " +
                                             std::to_string(step.candidates.size() + 1) + " rows");
                    } else if (ann && ann->card != step.card) {
                        P.problems.push_back(where + ": the annotation names card " + std::to_string(ann->card) +
                                             ", the plan step's row " + std::to_string(step.card));
                    } else if (!ps.set_plan(static_cast<size_t>(step.row), &why)) {
                        P.problems.push_back(where + ": " + why);
                    } else {
                        step.applied = true;
                    }
                    if (step.applied && step.row > 0) {
                        PlanInfo p;
                        p.seat = s;
                        p.step = static_cast<int>(P.steps.size());
                        p.made_at = i;
                        p.card = ps.card();
                        p.mana_value = ps.mana_value();
                        step.plan = static_cast<int>(P.plans.size());
                        cur = step.plan;
                        P.plans.push_back(p);
                    }
                }
                at.step = static_cast<int>(P.steps.size());
                P.steps.push_back(std::move(step));
            }
            if (ps.in_force()) {
                at.margins = featurize::reserve_margins(spec, f.tables, frame, ps);
                at.spend = featurize::menu_row_mana(spec, f.tables, frame);
            }
            if (d.reply >= 0) ps.note_reply(spec, frame, d.reply);
            at.in_force[static_cast<size_t>(s)] = cur;
        }
        for (int s = 0; s < 2; ++s) {
            const featurize::PlanState &ps = state[static_cast<size_t>(s)];
            if (!ps.in_force()) continue;
            at.reserved[static_cast<size_t>(s)][static_cast<size_t>(s)] = ps.handle();
            std::string why;
            const auto omni = m->frame(i, VIEW_OMNI, &why);
            if (!omni) return fail("decision " + std::to_string(i + 1) + ", omniscient: " + why);
            const std::map<uint64_t, uint64_t> handles = map_handles(*frames[static_cast<size_t>(s)], *omni);
            const auto h = handles.find(ps.handle());
            if (h != handles.end()) at.reserved[VIEW_OMNI][static_cast<size_t>(s)] = h->second;
        }
    }
    // A plan in force at the match's end ended with it (its last game's end).
    for (int s = 0; s < 2; ++s) {
        const int cur = current[static_cast<size_t>(s)];
        if (cur < 0 || m->live || m->stopped) continue;
        PlanInfo &p = P.plans[static_cast<size_t>(cur)];
        p.outcome = state[static_cast<size_t>(s)].end_game();
        p.end = featurize::PlanEnd::GAME_BOUNDARY;
    }
    if (used_annotations < m->log.plans.size())
        P.problems.push_back(std::to_string(m->log.plans.size() - used_annotations) +
                             " of the log's plan annotations name no decision of their seat in the replay");
    if (used_episode < P.episode_steps.size())
        P.problems.push_back(std::to_string(P.episode_steps.size() - used_episode) +
                             " of the episodes' plan steps name no decision of their seat in the replay");
    P.present = true;
    P.built = true;
    bool narrated = false;
    mark_narrative(m, &narrated);
    add_plan_lines(m, !narrated);
    return true;
}

}  // namespace rmwork
