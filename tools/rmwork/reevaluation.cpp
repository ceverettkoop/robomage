#include "reevaluation.h"

#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>

#include "model_read.h"
#include "model_spec.h"
#include "plans.h"

static std::string seats_text(const std::array<bool, 2> &seats);

// "A, B", "A", "B".
static std::string seats_text(const std::array<bool, 2> &seats) {
    if (seats[0] && seats[1]) return "A, B";
    return seats[0] ? "A" : "B";
}

namespace rmwork {

std::vector<ServedPolicy> served_policies(const ModelSettings &m) {
    std::vector<ServedPolicy> out;
    for (const PolicyEntry &p : m.policies) {
        const std::vector<uint32_t> ids = model_read_policies({p.id});
        // model_read_policies gives policy 0 for an id that is not a number: keep only real ones.
        if (p.id != std::to_string(ids[0])) continue;
        bool seen = false;
        for (const ServedPolicy &q : out) seen = seen || q.id == ids[0];
        if (seen) continue;
        const std::string model = policy_model_path(p);
        out.push_back({ids[0], model, model_spec(model) == ModelSpec::PLAN});
    }
    return out;
}

void merge_evaluations(
    Match *m, int64_t id, const std::vector<std::pair<size_t, featurize::PolicyEvalRecord>> &records) {
    for (const std::pair<size_t, featurize::PolicyEvalRecord> &rec : records) {
        if (rec.first >= m->decisions.size()) continue;
        DecisionInfo &d = m->decisions[rec.first];
        if (d.episode_step < 0 || static_cast<size_t>(d.episode_step) >= m->episode_steps.size()) {
            EpisodeStepInfo e;
            e.file = REEVAL_STEP_FILE;
            e.seat = d.decider;
            // The log's -1 is the menu's last row (a declaration's confirm); a concession or no reply is none.
            e.chosen = d.reply >= 0 ? d.reply : d.reply == -1 && d.menu_rows > 0 ? d.menu_rows - 1 : -1;
            m->episode_steps.push_back(std::move(e));
            d.episode_step = static_cast<int>(m->episode_steps.size()) - 1;
        }
        std::vector<featurize::PolicyEvalRecord> &ps = m->episode_steps[static_cast<size_t>(d.episode_step)].policies;
        featurize::PolicyEvalRecord r = rec.second;
        r.id = id;
        auto it = std::find_if(ps.begin(), ps.end(), [id](const featurize::PolicyEvalRecord &x) { return x.id == id; });
        if (it != ps.end()) {
            *it = std::move(r);
        } else {
            // After the recorded ones, the re-evaluated ones in id order.
            auto at = std::find_if(ps.begin(), ps.end(),
                [id](const featurize::PolicyEvalRecord &x) { return is_reevaluated(x.id) && x.id > id; });
            ps.insert(at, std::move(r));
        }
    }
    ++m->evaluations_changed;
}

std::vector<int64_t> reevaluated_series(const Match &m) {
    std::vector<int64_t> out;
    const auto add = [&out](const std::vector<featurize::PolicyEvalRecord> &ps) {
        for (const featurize::PolicyEvalRecord &r : ps)
            if (is_reevaluated(r.id) && std::find(out.begin(), out.end(), r.id) == out.end()) out.push_back(r.id);
    };
    for (const EpisodeStepInfo &e : m.episode_steps) add(e.policies);
    for (const std::pair<const size_t, PlanPointEvals> &p : m.plans.points) add(p.second.policies);
    std::sort(out.begin(), out.end());
    return out;
}

size_t remove_reevaluation(Match *m, int64_t id) {
    const auto drop = [id](std::vector<featurize::PolicyEvalRecord> *ps) {
        ps->erase(
            std::remove_if(ps->begin(), ps->end(), [id](const featurize::PolicyEvalRecord &r) { return r.id == id; }),
            ps->end());
    };
    for (DecisionInfo &d : m->decisions) {
        if (d.episode_step < 0 || static_cast<size_t>(d.episode_step) >= m->episode_steps.size()) continue;
        EpisodeStepInfo &e = m->episode_steps[static_cast<size_t>(d.episode_step)];
        drop(&e.policies);
        if (e.policies.empty() && e.file == REEVAL_STEP_FILE) d.episode_step = -1;
    }
    for (auto it = m->plans.points.begin(); it != m->plans.points.end();) {
        drop(&it->second.policies);
        it = it->second.policies.empty() ? m->plans.points.erase(it) : std::next(it);
    }
    size_t removed = 0;
    const auto entries = m->reeval_entries.find(id);
    if (entries != m->reeval_entries.end()) {
        for (const std::string &path : entries->second) removed += unlink(path.c_str()) == 0 ? 1 : 0;
        m->reeval_entries.erase(entries);
    }
    ++m->evaluations_changed;
    return removed;
}

std::string reevaluation_report(const Match &m) {
    struct Diff {
            std::array<size_t, 2> n{{0, 0}}, steps{{0, 0}};
            double dv = 0, dpi = 0, step_dv = 0, step_dpi = 0;
    };
    std::map<std::pair<int64_t, int64_t>, Diff> pairs;  // (re-evaluated, recorded)
    std::map<int64_t, uint64_t> versions;
    const auto compare = [](const featurize::PolicyEvalRecord &a, const featurize::PolicyEvalRecord &b, double *dv,
                             double *dpi) {
        *dv = std::max(*dv, std::fabs(static_cast<double>(a.value) - b.value));
        for (size_t k = 0; k < a.log_pi.size(); ++k)
            if (a.log_pi[k] > -30 || b.log_pi[k] > -30)
                *dpi = std::max(*dpi, std::fabs(static_cast<double>(a.log_pi[k]) - b.log_pi[k]));
    };
    for (size_t i = 0; i < m.decisions.size(); ++i) {
        const DecisionInfo &d = m.decisions[i];
        if (d.decider < 0 || d.decider > 1) continue;
        const size_t seat = static_cast<size_t>(d.decider);
        if (d.episode_step >= 0 && static_cast<size_t>(d.episode_step) < m.episode_steps.size()) {
            const std::vector<featurize::PolicyEvalRecord> &ps =
                m.episode_steps[static_cast<size_t>(d.episode_step)].policies;
            for (const featurize::PolicyEvalRecord &re : ps) {
                versions[re.id] = re.version;
                if (!is_reevaluated(re.id)) continue;
                for (const featurize::PolicyEvalRecord &rec : ps) {
                    if (is_reevaluated(rec.id) || rec.log_pi.size() != re.log_pi.size()) continue;
                    Diff &x = pairs[{re.id, rec.id}];
                    ++x.n[seat];
                    compare(re, rec, &x.dv, &x.dpi);
                }
            }
        }
        const std::vector<const featurize::PolicyEvalRecord *> steps = plan_step_records(m, i);
        for (const featurize::PolicyEvalRecord *re : steps) {
            versions[re->id] = re->version;
            if (!is_reevaluated(re->id)) continue;
            for (const featurize::PolicyEvalRecord *rec : steps) {
                if (is_reevaluated(rec->id)) continue;
                Diff &x = pairs[{re->id, rec->id}];
                ++x.steps[seat];
                compare(*re, *rec, &x.step_dv, &x.step_dpi);
            }
        }
    }
    std::string out = "REEVAL: " + m.log_path + "\n";
    size_t decisions[2] = {0, 0};
    for (const DecisionInfo &d : m.decisions)
        if (d.decider == 0 || d.decider == 1) ++decisions[d.decider];
    out += "decisions: A " + std::to_string(decisions[0]) + ", B " + std::to_string(decisions[1]) +
           "; plan steps recorded " + std::to_string(m.plans.steps.size()) + ", plan points evaluated " +
           std::to_string(m.plans.points.size()) + "\n";
    double worst = 0;
    char buf[320];
    for (const auto &kv : pairs) {
        const Diff &x = kv.second;
        std::snprintf(buf, sizeof buf,
            "%s vs %s: decisions A %zu B %zu max|dV| %.3g max|dlogpi| %.3g; plan steps A %zu B %zu max|dV| %.3g "
            "max|dlogpi| %.3g\n",
            policy_label(kv.first.first, versions[kv.first.first]).c_str(),
            policy_label(kv.first.second, versions[kv.first.second]).c_str(), x.n[0], x.n[1], x.dv, x.dpi, x.steps[0],
            x.steps[1], x.step_dv, x.step_dpi);
        out += buf;
        worst = std::max(std::max(worst, std::max(x.dv, x.dpi)), std::max(x.step_dv, x.step_dpi));
    }
    if (pairs.empty()) out += "no decision evaluated by both a recorded and a re-evaluated policy\n";
    std::snprintf(buf, sizeof buf, "REEVAL-MAX %.3g\n", worst);
    return out + buf;
}

Reevaluation::~Reevaluation() {
    cancel();
}

// A cache entry's (or a returned job's) evaluations merged into `m` as policy `p`'s series.
void Reevaluation::merge_entry(Match *m, const ServedPolicy &p, const CachedEvals &c, const std::string &path) {
    const int64_t id = reevaluated_id(p.id);
    std::vector<std::pair<size_t, featurize::PolicyEvalRecord>> recs;
    recs.reserve(c.decisions.size());
    for (const CachedDecision &d : c.decisions) {
        featurize::PolicyEvalRecord rec;
        rec.version = c.version;
        rec.value = d.value;
        rec.log_pi = d.log_pi;
        recs.emplace_back(d.index, std::move(rec));
    }
    merge_evaluations(m, id, recs);
    for (const CachedPlanPoint &pt : c.points) {
        featurize::PolicyEvalRecord rec;
        rec.version = c.version;
        rec.value = pt.value;
        rec.log_pi = pt.log_pi;
        merge_plan_evaluation(m, pt.index, c.seat, pt.candidates, id, rec);
    }
    std::vector<std::string> &entries = m->reeval_entries[id];
    if (!path.empty() && std::find(entries.begin(), entries.end(), path) == entries.end()) entries.push_back(path);
}

void Reevaluation::start(Match *m, ReplayEvaluator *ev, const ReevalRequest &r) {
    cancel();
    ev_ = ev;
    match_ = m;
    dump_ = m->dump_path;
    req_ = r;
    if (req_.cache_root.empty()) req_.cache_root = eval_cache_root();
    engine_ = engine_identity_text(req_.engine.empty() ? m->engine : req_.engine);
    error_.clear();
    no_server_ = false;
    jobs_.clear();
    verify_.clear();
    cached_.clear();
    merged_.clear();
    versions_.clear();
    notes_.clear();
    source_ = m->live ? nullptr : eval_source(*m);
    if (!source_ || req_.policies.empty() || (!req_.seats[0] && !req_.seats[1])) {
        error_ = !source_                ? "Play's live game is re-evaluated once it is opened in Replay"
                 : req_.policies.empty() ? "no served policy to re-evaluate with (Settings \xE2\x86\x92 Models)"
                                         : "no seat to re-evaluate";
        state_ = State::FAILED;
        return;
    }
    plans_hash_ = plan_rows_hash(source_->plan_rows);
    // Per seat and spec (0 plain, 1 the plan input's) the policies the cache lacks.
    std::array<std::array<std::vector<ServedPolicy>, 2>, 2> missing;
    for (const ServedPolicy &p : req_.policies) {
        const std::string identity = model_identity(p.model);
        for (int seat = 0; seat < 2; ++seat) {
            if (!req_.seats[static_cast<size_t>(seat)]) continue;
            CachedEvals c;
            std::string why;
            const std::string path = eval_cache_path(req_.cache_root, m->log_hash, identity, engine_, p.plan, seat);
            if (!read_eval_cache(path, &c, &why) || c.identity != identity || c.engine != engine_ || c.plan != p.plan ||
                (p.plan && c.plans_hash != plans_hash_) || !eval_cache_fits(c, *m, seat, &why)) {
                missing[static_cast<size_t>(seat)][p.plan ? 1 : 0].push_back(p);
                continue;
            }
            merge_entry(m, p, c, path);
            cached_[{p.id, seat}] = c.version;
            merged_[{p.id, seat}] = true;
            versions_[p.id] = c.version;
        }
    }
    state_ = State::RUNNING;
    if (!req_.use_server) {
        size_t n = 0;
        for (const auto &seat : missing) n += seat[0].size() + seat[1].size();
        if (n) notes_.push_back(std::to_string(n) + " not in the cache (no server to evaluate them)");
        end(State::DONE);
        return;
    }
    // A handshake per spec (first) to compare the versions the server serves with the cached entries'.
    for (int plan = 0; plan < 2 && !cached_.empty(); ++plan) {
        EvalJob job;
        job.source = source_;
        job.priority = req_.priority + 1;
        job.plan = plan == 1;
        Verify v;
        for (const ServedPolicy &p : req_.policies)
            if (p.plan == job.plan && (cached_.count({p.id, 0}) || cached_.count({p.id, 1}))) {
                job.policies.push_back(p.id);
                v.policies.push_back(p);
            }
        if (v.policies.empty()) continue;
        v.id = ev_->submit(std::move(job));
        verify_.push_back(std::move(v));
    }
    for (int seat = 0; seat < 2; ++seat)
        for (int plan = 0; plan < 2; ++plan)
            if (!missing[static_cast<size_t>(seat)][static_cast<size_t>(plan)].empty())
                submit_seat(seat, plan == 1, missing[static_cast<size_t>(seat)][static_cast<size_t>(plan)]);
}

void Reevaluation::submit_seat(int seat, bool plan, const std::vector<ServedPolicy> &policies) {
    SeatJob j;
    j.seat = seat;
    j.plan = plan;
    j.policies = policies;
    j.records.resize(policies.size());
    j.points.resize(policies.size());
    EvalJob job;
    job.source = source_;
    job.priority = req_.priority;
    job.plan = plan;
    for (const ServedPolicy &p : policies) job.policies.push_back(p.id);
    for (size_t i = 0; i < match_->decisions.size(); ++i) {
        if (match_->decisions[i].decider != seat) continue;
        // The plan step comes before its decision, as the agent took it.
        if (plan) job.items.push_back({i, seat, nullptr, EvalWhat::PLAN_POINT});
        job.items.push_back({i, seat, nullptr, EvalWhat::DECISION});
        ++j.total;
    }
    j.items = job.items.size();
    j.id = ev_->submit(std::move(job));
    jobs_.push_back(std::move(j));
}

bool Reevaluation::verifying() const {
    for (const Verify &v : verify_)
        if (v.id) return true;
    return false;
}

void Reevaluation::poll(Match *m) {
    if (state_ != State::RUNNING) return;
    if (m != match_ || !m || m->dump_path != dump_) {
        cancel();
        return;
    }
    // A check that returns may add seat jobs (the stale entries'): taken by index.
    for (size_t i = 0; i < verify_.size(); ++i)
        if (verify_[i].id) finish_verify(&verify_[i]);
    bool all = !verifying();
    for (size_t k = 0; k < jobs_.size(); ++k) {
        SeatJob &j = jobs_[k];
        if (!j.id) continue;
        for (EvalResult &r : ev_->take(j.id)) {
            if (r.skipped) continue;
            for (size_t p = 0; p < r.policies.size() && p < j.records.size(); ++p) {
                if (r.what == EvalWhat::DECISION)
                    j.records[p].emplace_back(r.decision, std::move(r.policies[p]));
                else
                    j.points[p].push_back({r.decision, r.candidates, std::move(r.policies[p])});
            }
        }
        const EvalJobStatus st = ev_->status(j.id);
        if (st.state == EvalJobStatus::State::FAILED) {
            error_ = st.error;
            no_server_ = st.no_server;
            end(State::FAILED);
            return;
        }
        if (st.state == EvalJobStatus::State::CANCELLED) {
            end(State::CANCELLED);
            return;
        }
        if (st.state != EvalJobStatus::State::DONE) {
            all = false;
            continue;
        }
        ev_->forget(j.id);
        j.id = 0;
        finish_seat(m, &j);
    }
    if (all) end(State::DONE);
}

// A seat job that returned whole: per policy its entry written and its records merged.
void Reevaluation::finish_seat(Match *m, SeatJob *j) {
    for (size_t p = 0; p < j->policies.size(); ++p) {
        const std::vector<std::pair<size_t, featurize::PolicyEvalRecord>> &recs = j->records[p];
        if (recs.size() != j->total) continue;
        const ServedPolicy &sp = j->policies[p];
        CachedEvals c;
        c.log_hash = m->log_hash;
        c.identity = model_identity(sp.model);
        c.engine = engine_;
        c.plan = j->plan;
        c.plans_hash = j->plan ? plans_hash_ : 0;
        c.seat = j->seat;
        c.policy = sp.id;
        c.version = recs.empty() ? 0 : recs.front().second.version;
        for (const std::pair<size_t, featurize::PolicyEvalRecord> &r : recs) {
            const DecisionInfo &d = m->decisions[r.first];
            CachedDecision cd;
            cd.index = static_cast<uint32_t>(r.first);
            cd.game = d.game;
            cd.sideboarding = d.sideboarding;
            cd.decision = d.decision;
            cd.value = r.second.value;
            cd.log_pi = r.second.log_pi;
            c.decisions.push_back(std::move(cd));
        }
        for (const PointRecord &r : j->points[p]) {
            CachedPlanPoint pt;
            pt.index = static_cast<uint32_t>(r.index);
            pt.candidates = r.candidates;
            pt.value = r.record.value;
            pt.log_pi = r.record.log_pi;
            c.points.push_back(std::move(pt));
        }
        std::string path = eval_cache_path(req_.cache_root, m->log_hash, c.identity, engine_, j->plan, j->seat);
        std::string err;
        if (write_eval_cache(path, c, &err)) {
            prune_eval_cache(req_.cache_root, EVAL_CACHE_MAX_BYTES, path);
        } else {
            notes_.push_back("not cached: " + err);
            path.clear();
        }
        merge_entry(m, sp, c, path);
        merged_[{sp.id, j->seat}] = false;
        versions_[sp.id] = c.version;
    }
}

// A version check, once returned: the cached entries of a version the server no longer serves are
// evaluated again. A check that could not be made leaves the cache's results standing.
void Reevaluation::finish_verify(Verify *v) {
    const EvalJobStatus st = ev_->status(v->id);
    if (!st.finished()) return;
    ev_->forget(v->id);
    v->id = 0;
    if (st.state == EvalJobStatus::State::FAILED) {
        if (!st.no_server) notes_.push_back("the cached versions were not checked: " + st.error);
        return;
    }
    const std::vector<ServedPolicy> policies = v->policies;
    const bool plan = !policies.empty() && policies.front().plan;
    std::array<std::vector<ServedPolicy>, 2> stale;
    for (size_t p = 0; p < policies.size() && p < st.versions.size(); ++p)
        for (int seat = 0; seat < 2; ++seat) {
            auto it = cached_.find({policies[p].id, seat});
            if (it != cached_.end() && it->second != st.versions[p])
                stale[static_cast<size_t>(seat)].push_back(policies[p]);
        }
    for (int seat = 0; seat < 2; ++seat)
        if (!stale[static_cast<size_t>(seat)].empty()) submit_seat(seat, plan, stale[static_cast<size_t>(seat)]);
}

void Reevaluation::end(State s) {
    for (SeatJob &j : jobs_)
        if (j.id) {
            ev_->forget(j.id);
            j.id = 0;
        }
    for (Verify &v : verify_) {
        if (v.id) ev_->forget(v.id);
        v.id = 0;
    }
    state_ = s;
}

void Reevaluation::cancel() {
    if (state_ == State::RUNNING) end(State::CANCELLED);
}

// The seat's decisions the job has evaluated (a plan job's items: a plan point item per decision too).
size_t Reevaluation::decisions_done(const SeatJob &j) const {
    if (!j.id || !j.items) return j.total;
    return ev_->status(j.id).done * j.total / j.items;
}

double Reevaluation::fraction() const {
    if (state_ != State::RUNNING || verifying()) return -1;
    size_t done = 0, total = 0;
    for (const SeatJob &j : jobs_) {
        total += j.total;
        done += decisions_done(j);
    }
    return total ? static_cast<double>(done) / static_cast<double>(total) : -1;
}

std::string Reevaluation::phase() const {
    if (state_ != State::RUNNING) return "";
    if (verifying()) return "Re-evaluation: checking the cached versions";
    size_t done = 0, total = 0;
    for (const SeatJob &j : jobs_) {
        total += j.total;
        done += decisions_done(j);
    }
    return "Re-evaluating: " + std::to_string(done) + " of " + std::to_string(total) + " decisions";
}

std::string Reevaluation::summary() const {
    std::string pols;
    for (const ServedPolicy &p : req_.policies) {
        auto v = versions_.find(p.id);
        if (v == versions_.end()) continue;
        pols += (pols.empty() ? "" : ", ") + policy_label(reevaluated_id(p.id), v->second);
    }
    size_t cached = 0, evaluated = 0;
    for (const auto &kv : merged_) (kv.second ? cached : evaluated) += 1;
    std::string out;
    switch (state_) {
        case State::IDLE:
            return "";
        case State::RUNNING:
            return phase();
        case State::DONE:
            out = pols.empty()
                      ? std::string("Re-evaluation: nothing to evaluate")
                      : "Re-evaluated with " + pols + " (" + seats_text(req_.seats) + "): " + std::to_string(cached) +
                            " from the cache, " + std::to_string(evaluated) + " evaluated";
            break;
        case State::CANCELLED:
            out = "Re-evaluation cancelled" +
                  (cached ? " (" + std::to_string(cached) + " from the cache)" : std::string());
            break;
        case State::FAILED:
            out = "Re-evaluation failed: " + error_;
            break;
    }
    for (const std::string &n : notes_) out += "; " + n;
    return out;
}

}  // namespace rmwork
