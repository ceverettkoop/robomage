#include "replay_evaluator.h"

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <list>

#include "../../src/actor/remote_evaluator.h"
#include "../../src/agents/seat_frames.h"
#include "../../src/inference/protocol.h"
#include "eval_connection.h"
#include "files.h"
#include "plans.h"

namespace {

// How many featurized decisions the thread keeps.
const size_t TENSOR_LRU = 8;

}  // namespace

static bool read_at(int fd, const rmwork::FrameRef &ref, std::string *out, std::string *err);

// A frame's payload from the dump (pread, so it needs no seek).
static bool read_at(int fd, const rmwork::FrameRef &ref, std::string *out, std::string *err) {
    out->assign(ref.size, '\0');
    size_t done = 0;
    while (done < ref.size) {
        const ssize_t n = pread(fd, &(*out)[done], ref.size - done, static_cast<off_t>(ref.offset + done));
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) {
            *err = n < 0 ? std::string(std::strerror(errno)) : std::string("the dump is truncated");
            return false;
        }
        done += static_cast<size_t>(n);
    }
    return true;
}

namespace rmwork {

// A submitted job and its progress (shared by the UI and the thread; guarded by the evaluator's mutex
// but for `job`, which nobody changes after submit).
struct ReplayEvaluator::JobState {
        uint64_t id = 0;
        EvalJob job;
        EvalJobStatus status;
        size_t next = 0;  // the next item to send
        bool cancel = false;
        std::vector<EvalResult> results;  // not taken yet
};

// What only the thread touches: the featurizer's inputs, the connection, the open source with its plan
// walk, the LRU.
struct ReplayEvaluator::Thread : public PlanFrames {
        // What a kept featurization is of.
        struct Key {
                size_t decision = 0;
                int seat = 0;
                bool plan = false, step = false;
                bool operator==(const Key &o) const {
                    return decision == o.decision && seat == o.seat && plan == o.plan && step == o.step;
                }
        };
        // Per spec (0 plain, 1 the plan input's), shared with the clients (features()).
        std::array<std::shared_ptr<featurize::Featurization>, 2> features;
        std::string features_key;    // engine + workdir they were loaded for
        bool cards_written = false;  // the engine wrote the cards file for `features_key`
        std::unique_ptr<actor::Evaluator> evaluator;
        std::vector<uint32_t> conn_policies;
        unsigned conn_gen = 0;
        bool conn_plan = false;
        std::shared_ptr<const EvalSource> source;
        int fd = -1;
        std::array<std::unique_ptr<agents::SeatStream>, 2> streams;
        PlanTrack track;  // the seats' plan states over `source`
        std::list<std::pair<Key, std::shared_ptr<const featurize::Tensors>>> lru;  // most recent first

        ~Thread() override { close_source(); }
        // A fresh connection for `policies` on spec `plan` (the old one closed); false with `err`.
        bool connect(
            const Config &c, unsigned gen, const std::vector<uint32_t> &policies, bool plan, std::string *err) {
            evaluator.reset();
            evaluator = connect_server(c.socket, policies, c.timeout_s, c.client, *features[plan ? 1 : 0], err);
            if (!evaluator) return false;
            conn_policies = policies;
            conn_gen = gen;
            conn_plan = plan;
            return true;
        }
        void close_source() {
            if (fd >= 0) close(fd);
            fd = -1;
            source.reset();
            lru.clear();
            streams[0].reset();
            streams[1].reset();
            track.reset(PlanRows());
        }
        // `s` opened: its dump and each seat's stream fed its once-per-match frames. A source of the
        // open one's dump and plans (its frames those of the open one, and more) keeps what is open.
        bool open_source(const std::shared_ptr<const EvalSource> &s, std::string *err) {
            if (source == s && fd >= 0) return true;
            if (source && fd >= 0 && continues(*source, *s)) {
                source = s;
                return true;
            }
            close_source();
            fd = ::open(s->dump_path.c_str(), O_RDONLY | O_CLOEXEC);
            if (fd < 0) {
                *err = "cannot open " + s->dump_path + ": " + std::strerror(errno);
                return false;
            }
            for (int seat = 0; seat < 2; ++seat) {
                streams[static_cast<size_t>(seat)].reset(new agents::SeatStream());
                for (const FrameRef &ref : s->match_frames[static_cast<size_t>(seat)]) {
                    std::string payload, why;
                    if (!read_at(fd, ref, &payload, &why) ||
                        !streams[static_cast<size_t>(seat)]->feed_match_frame(payload, &why)) {
                        *err = std::string(seat == 0 ? "seat A" : "seat B") + "'s once-per-match frame: " + why;
                        close_source();
                        return false;
                    }
                }
            }
            source = s;
            track.reset(s->plan_rows);
            return true;
        }

        // PlanFrames: the open source's seat frames.
        size_t decisions() const override { return source->frames.size(); }
        int decider(size_t i) const override { return i < source->deciders.size() ? source->deciders[i] : -1; }
        bool has(size_t i, int seat) const override { return source->frames[i][static_cast<size_t>(seat)].valid(); }
        std::shared_ptr<const rmstate::DecodedFrame> frame(size_t i, int seat, std::string *err) override {
            std::string payload;
            std::shared_ptr<rmstate::DecodedFrame> f(new rmstate::DecodedFrame());
            if (!read_at(fd, source->frames[i][static_cast<size_t>(seat)], &payload, err) ||
                !streams[static_cast<size_t>(seat)]->decode_state(payload, f.get(), err))
                return nullptr;
            return f;
        }

        // `item`'s tensors in its seat's own frame on spec `plan`, featurized or from the LRU; a plan
        // step's candidates in `cands`. `*skipped`: a PLAN_POINT item at no plan point (nullptr, no error).
        std::shared_ptr<const featurize::Tensors> tensors(const EvalItem &item, bool plan, bool *skipped,
            std::vector<featurize::PlanCandidate> *cands, size_t *featurized, std::string *err) {
            *skipped = false;
            const size_t decision = item.decision;
            const int seat = item.seat;
            const std::string where =
                "decision " + std::to_string(decision + 1) + " (" + (seat == 0 ? "seat A" : "seat B") + "'s frame): ";
            if (decision >= source->frames.size() || seat < 0 || seat > 1) {
                *err = "no decision " + std::to_string(decision + 1) + " of seat " + std::to_string(seat);
                return nullptr;
            }
            if (!source->frames[decision][static_cast<size_t>(seat)].valid()) {
                *err = "decision " + std::to_string(decision + 1) + " has no frame of " +
                       (seat == 0 ? "seat A" : "seat B");
                return nullptr;
            }
            const bool step = item.what != EvalWhat::DECISION;
            const featurize::Featurization &f = *features[plan ? 1 : 0];
            const featurize::PlanState *ps = nullptr;
            if (step && !plan) {
                if (item.what == EvalWhat::PLAN_POINT) {
                    *skipped = true;
                } else {
                    *err = where + "a plan step needs a policy on the plan input's spec";
                }
                return nullptr;
            }
            if (plan) {
                ps = track.at(f.spec, this, decision, seat, step, err);
                if (!ps) {
                    *err = where + *err;
                    return nullptr;
                }
                if (step && !ps->plan_point()) {
                    if (item.what == EvalWhat::PLAN_POINT) {
                        *skipped = true;
                    } else {
                        *err = where + "no plan point of the seat";
                    }
                    return nullptr;
                }
                if (step) *cands = ps->candidates();
            }
            const Key key{decision, seat, plan, step};
            for (auto it = lru.begin(); it != lru.end(); ++it) {
                if (!(it->first == key)) continue;
                lru.splice(lru.begin(), lru, it);
                return lru.front().second;
            }
            std::shared_ptr<featurize::Tensors> t(new featurize::Tensors());
            const std::shared_ptr<const rmstate::DecodedFrame> state = frame(decision, seat, err);
            const bool ok =
                state && (step ? featurize::featurize_plan_step(f.spec, f.tables, *state, nullptr, *ps, t.get(), err)
                             : plan ? featurize::featurize_seat(f.spec, f.tables, *state, nullptr, ps, t.get(), err)
                                    : featurize::featurize_seat(f.spec, f.tables, *state, t.get(), err));
            if (!ok) {
                *err = where + *err;
                return nullptr;
            }
            ++*featurized;
            lru.emplace_front(key, t);
            if (lru.size() > TENSOR_LRU) lru.pop_back();
            return t;
        }

    private:
        // Whether `next` is `open`'s match with the same recorded plans and at least its frames.
        static bool continues(const EvalSource &open, const EvalSource &next) {
            if (open.dump_path != next.dump_path || open.log_hash != next.log_hash ||
                open.plan_rows != next.plan_rows || open.frames.size() > next.frames.size() ||
                open.deciders.size() > next.deciders.size())
                return false;
            for (int seat = 0; seat < 2; ++seat) {
                const std::vector<FrameRef> &a = open.match_frames[static_cast<size_t>(seat)],
                                            &b = next.match_frames[static_cast<size_t>(seat)];
                if (a.size() != b.size()) return false;
                for (size_t i = 0; i < a.size(); ++i)
                    if (a[i].offset != b[i].offset || a[i].size != b[i].size) return false;
            }
            for (size_t i = 0; i < open.frames.size(); ++i)
                for (size_t seat = 0; seat < 2; ++seat)
                    if (open.frames[i][seat].offset != next.frames[i][seat].offset ||
                        open.frames[i][seat].size != next.frames[i][seat].size)
                        return false;
            for (size_t i = 0; i < open.deciders.size(); ++i)
                if (open.deciders[i] != next.deciders[i]) return false;
            return true;
        }
};

std::shared_ptr<const EvalSource> eval_source(const Match &m) {
    std::shared_ptr<EvalSource> s(new EvalSource());
    s->dump_path = m.dump_path;
    s->log_hash = m.log_hash;
    for (const std::pair<int, FrameRef> &f : m.match_frames())
        if (f.first == VIEW_A || f.first == VIEW_B) s->match_frames[static_cast<size_t>(f.first)].push_back(f.second);
    s->frames.reserve(m.decisions.size());
    s->deciders.reserve(m.decisions.size());
    for (const DecisionInfo &d : m.decisions) {
        s->frames.push_back({{d.frames[VIEW_A], d.frames[VIEW_B]}});
        s->deciders.push_back(static_cast<int8_t>(d.decider));
    }
    s->plan_rows = recorded_plan_rows(m);
    return s;
}

ReplayEvaluator::ReplayEvaluator() = default;

ReplayEvaluator::~ReplayEvaluator() {
    stop();
}

void ReplayEvaluator::configure(const Config &c) {
    std::lock_guard<std::mutex> lock(mu_);
    const bool same = c.socket == config_.socket && c.engine == config_.engine && c.workdir == config_.workdir &&
                      c.cards_path == config_.cards_path && c.timeout_s == config_.timeout_s &&
                      c.batch_cap == config_.batch_cap && c.client == config_.client;
    if (same) return;
    config_ = c;
    ++config_gen_;
}

uint64_t ReplayEvaluator::submit(EvalJob job) {
    std::shared_ptr<JobState> j(new JobState());
    {
        std::lock_guard<std::mutex> lock(mu_);
        j->id = next_id_++;
        j->status.state = EvalJobStatus::State::QUEUED;
        j->status.total = job.items.size();
        j->job = std::move(job);
        jobs_[j->id] = j;
    }
    if (!thread_.joinable()) {
        stop_.store(false);
        t_.reset(new Thread());
        thread_ = std::thread([this] { run(); });
    }
    cv_.notify_all();
    return j->id;
}

void ReplayEvaluator::cancel(uint64_t job) {
    std::lock_guard<std::mutex> lock(mu_);
    auto it = jobs_.find(job);
    if (it == jobs_.end() || it->second->status.finished()) return;
    JobState &j = *it->second;
    j.cancel = true;
    if (j.status.state == EvalJobStatus::State::QUEUED) j.status.state = EvalJobStatus::State::CANCELLED;
}

EvalJobStatus ReplayEvaluator::status(uint64_t job) const {
    std::lock_guard<std::mutex> lock(mu_);
    auto it = jobs_.find(job);
    return it == jobs_.end() ? EvalJobStatus() : it->second->status;
}

std::vector<EvalResult> ReplayEvaluator::take(uint64_t job) {
    std::lock_guard<std::mutex> lock(mu_);
    std::vector<EvalResult> out;
    auto it = jobs_.find(job);
    if (it != jobs_.end()) out.swap(it->second->results);
    return out;
}

void ReplayEvaluator::forget(uint64_t job) {
    std::lock_guard<std::mutex> lock(mu_);
    auto it = jobs_.find(job);
    if (it == jobs_.end()) return;
    it->second->cancel = true;
    jobs_.erase(it);
}

bool ReplayEvaluator::busy() const {
    std::lock_guard<std::mutex> lock(mu_);
    for (const auto &kv : jobs_)
        if (!kv.second->status.finished()) return true;
    return false;
}

std::shared_ptr<const featurize::Featurization> ReplayEvaluator::features(bool plan) const {
    std::lock_guard<std::mutex> lock(mu_);
    return features_[plan ? 1 : 0];
}

uint64_t ReplayEvaluator::load_features(bool plan) {
    const size_t i = plan ? 1 : 0;
    {
        std::lock_guard<std::mutex> lock(mu_);
        if (features_[i]) return 0;
        const auto it = jobs_.find(load_jobs_[i]);
        if (it != jobs_.end() && !it->second->status.finished()) return load_jobs_[i];
    }
    EvalJob job;
    job.plan = plan;
    job.load_only = true;
    const uint64_t id = submit(std::move(job));
    std::lock_guard<std::mutex> lock(mu_);
    load_jobs_[i] = id;
    return id;
}

ReplayEvaluator::Stats ReplayEvaluator::stats() const {
    std::lock_guard<std::mutex> lock(mu_);
    return stats_;
}

void ReplayEvaluator::stop() {
    stop_.store(true);
    cv_.notify_all();
    if (thread_.joinable()) thread_.join();
    t_.reset();
    std::lock_guard<std::mutex> lock(mu_);
    for (auto &kv : jobs_) {
        EvalJobStatus &s = kv.second->status;
        if (!s.finished()) s.state = EvalJobStatus::State::CANCELLED;
    }
}

// The unfinished job of the highest priority (the earliest of equals), nullptr when none; called
// with the mutex held.
std::shared_ptr<ReplayEvaluator::JobState> ReplayEvaluator::next_job() {
    std::shared_ptr<JobState> best;
    for (const auto &kv : jobs_) {
        const std::shared_ptr<JobState> &j = kv.second;
        if (j->status.finished()) continue;
        if (!best || j->job.priority > best->job.priority) best = j;
    }
    return best;
}

void ReplayEvaluator::run() {
    while (true) {
        std::shared_ptr<JobState> j;
        {
            std::unique_lock<std::mutex> lock(mu_);
            cv_.wait(lock, [this, &j] {
                if (stop_.load()) return true;
                j = next_job();
                return j != nullptr;
            });
            if (stop_.load()) return;
            if (j->cancel) {
                j->status.state = EvalJobStatus::State::CANCELLED;
                continue;
            }
            j->status.state = EvalJobStatus::State::RUNNING;
        }
        step(j);
    }
}

void ReplayEvaluator::fail(const std::shared_ptr<JobState> &j, const std::string &why, bool no_server) {
    std::lock_guard<std::mutex> lock(mu_);
    j->status.state = EvalJobStatus::State::FAILED;
    j->status.error = why;
    j->status.no_server = no_server;
}

void ReplayEvaluator::step(const std::shared_ptr<JobState> &j) {
    Thread &t = *t_;
    Config c;
    unsigned gen = 0;
    {
        std::lock_guard<std::mutex> lock(mu_);
        c = config_;
        gen = config_gen_;
    }
    const EvalJob &job = j->job;
    std::string err;
    if (!job.load_only && (!job.source || job.policies.empty())) {
        fail(j, !job.source ? "no match to evaluate" : "no policy to evaluate with", false);
        return;
    }
    if (!job.load_only) {
        const std::string absent = server_absent(c.socket);
        if (!absent.empty()) {
            t.evaluator.reset();
            fail(j, absent, true);
            return;
        }
    }
    // A rebuilt engine may have other tables: its modification time is part of the key.
    const std::string features_key = c.engine + '\n' + std::to_string(file_stamp(c.engine).mtime_ns) + '\n' + c.workdir;
    const size_t fi = job.plan ? 1 : 0;
    if (t.features_key != features_key) {
        t.evaluator.reset();
        t.close_source();
        t.features = {};
        t.cards_written = false;
        t.features_key = features_key;
        std::lock_guard<std::mutex> lock(mu_);
        features_ = {};
    }
    if (!t.features[fi]) {
        t.evaluator.reset();
        std::shared_ptr<featurize::Featurization> f(new featurize::Featurization());
        f->options.plan = job.plan;
        // The engine writes the cards file once; the other spec's inputs are read from it.
        bool ok = t.cards_written && load_cards_features(c.cards_path, c.workdir, f.get(), &err);
        if (!ok) {
            f.reset(new featurize::Featurization());
            f->options.plan = job.plan;
            ok = load_engine_features(c.engine, c.workdir, c.cards_path, &stop_, f.get(), &err);
            t.cards_written = t.cards_written || ok;
        }
        if (!ok) {
            if (!stop_.load()) fail(j, err, false);
            return;
        }
        t.features[fi] = f;
        std::lock_guard<std::mutex> lock(mu_);
        features_[fi] = f;
    }
    if (job.load_only) {
        std::lock_guard<std::mutex> lock(mu_);
        j->status.state = EvalJobStatus::State::DONE;
        return;
    }
    // A job of no items asks what the server serves now: always a fresh handshake.
    bool fresh = false;
    if (!t.evaluator || t.conn_policies != job.policies || t.conn_gen != gen || t.conn_plan != job.plan ||
        job.items.empty()) {
        if (!t.connect(c, gen, job.policies, job.plan, &err)) {
            // A handshake names one spec: a policy served on the other spec than the job's is refused by
            // its spec_hash (docs/featurizer.md §3.8).
            if (err.find("spec_hash") != std::string::npos)
                err += job.plan ? " (the decisions were featurized on the plan input's spec, as the policy's "
                                  "tables say it is: the served export is on another spec)"
                                : " (the decisions were featurized on the plain spec: a policy on the plan input's "
                                  "spec is told by its export's tables' spec.json, which this one's do not say or "
                                  "which were not found beside it)";
            fail(j, err, false);
            return;
        }
        fresh = true;
    }
    const actor::ModelInfo &info = t.evaluator->info();
    {
        std::lock_guard<std::mutex> lock(mu_);
        j->status.versions = info.welcome_versions;
        stats_.max_batch = static_cast<size_t>(info.max_batch);
        if (job.items.empty()) {
            j->status.state = EvalJobStatus::State::DONE;
            return;
        }
    }
    if (!t.open_source(job.source, &err)) {
        fail(j, err, false);
        return;
    }
    size_t limit = std::max<size_t>(1, c.batch_cap);
    if (info.max_batch > 0) limit = std::min<size_t>(limit, static_cast<size_t>(info.max_batch));
    const size_t area = actor::RemoteOptions().request_bytes;
    const featurize::FeatureSpec &spec = t.features[fi]->spec;
    const inference::Dims dims = {static_cast<uint32_t>(spec.F), static_cast<uint32_t>(spec.C),
        static_cast<uint32_t>(spec.K), static_cast<uint32_t>(spec.Q)};
    // The batch: the job's next items, featurized (and changed), while they fit; skipped ones pass by.
    size_t first = 0;
    {
        std::lock_guard<std::mutex> lock(mu_);
        first = j->next;
    }
    struct Taken {
            size_t item = 0;
            bool skipped = false;
            std::vector<featurize::PlanCandidate> candidates;
    };
    std::vector<Taken> taken;
    std::vector<std::shared_ptr<const featurize::Tensors>> held;
    std::vector<const featurize::Tensors *> batch;
    size_t featurized = 0;
    size_t k = first;
    while (k < job.items.size() && batch.size() < limit) {
        const EvalItem &item = job.items[k];
        Taken tk;
        tk.item = k;
        std::shared_ptr<const featurize::Tensors> base =
            t.tensors(item, job.plan, &tk.skipped, &tk.candidates, &featurized, &err);
        if (tk.skipped) {
            taken.push_back(std::move(tk));
            ++k;
            continue;
        }
        if (!base) {
            fail(j, err, false);
            return;
        }
        std::shared_ptr<const featurize::Tensors> use = base;
        if (item.change) {
            std::shared_ptr<featurize::Tensors> changed(new featurize::Tensors(*base));
            if (!item.change(changed.get(), &err)) {
                fail(j, "decision " + std::to_string(item.decision + 1) + ": the change: " + err, false);
                return;
            }
            use = changed;
        }
        batch.push_back(use.get());
        if (batch.size() > 1 && inference::request_size(dims, job.policies.size(), batch) > area) {
            batch.pop_back();
            break;
        }
        held.push_back(use);
        taken.push_back(std::move(tk));
        ++k;
    }
    std::vector<actor::Evaluation> evals;
    if (!batch.empty()) {
        bool ok = t.evaluator->evaluate(batch, &evals, &err) && evals.size() == batch.size();
        // A connection kept from an earlier job may be to a server since restarted: connect once more.
        if (!ok && !fresh && t.connect(c, gen, job.policies, job.plan, &err))
            ok = t.evaluator->evaluate(batch, &evals, &err) && evals.size() == batch.size();
        if (!ok) {
            t.evaluator.reset();
            fail(j, err.empty() ? "the server's answer has another number of decisions" : err, false);
            return;
        }
    }
    std::vector<EvalResult> results;
    size_t b = 0;
    for (Taken &tk : taken) {
        const EvalItem &item = job.items[tk.item];
        EvalResult r;
        r.item = tk.item;
        r.decision = item.decision;
        r.seat = item.seat;
        r.what = item.what == EvalWhat::DECISION ? EvalWhat::DECISION : EvalWhat::PLAN_STEP;
        r.skipped = tk.skipped;
        r.candidates = std::move(tk.candidates);
        if (!tk.skipped) {
            const actor::Evaluation &ev = evals[b++];
            for (size_t p = 0; p < ev.policies.size(); ++p) {
                const actor::PolicyEval &pe = ev.policies[p];
                featurize::PolicyEvalRecord rec;
                rec.id = p < job.policies.size() ? static_cast<int64_t>(job.policies[p]) : static_cast<int64_t>(p);
                rec.version = pe.version;
                rec.value = pe.value;
                rec.log_pi = pe.log_pi;
                r.policies.push_back(std::move(rec));
            }
        }
        results.push_back(std::move(r));
    }
    std::lock_guard<std::mutex> lock(mu_);
    stats_.requests += batch.empty() ? 0 : 1;
    stats_.decisions += batch.size();
    stats_.largest = std::max(stats_.largest, batch.size());
    stats_.featurized += featurized;
    for (EvalResult &r : results) j->results.push_back(std::move(r));
    j->next = k;
    j->status.done = k;
    if (j->cancel) {
        j->status.state = EvalJobStatus::State::CANCELLED;
    } else if (k >= job.items.size()) {
        j->status.state = EvalJobStatus::State::DONE;
    }
}

}  // namespace rmwork
