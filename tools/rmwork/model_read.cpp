#include "model_read.h"

#include <cstdlib>

#include "../../src/agents/seat_frames.h"
#include "../../src/featurize/featurizer.h"
#include "../../src/featurize/setup.h"
#include "eval_connection.h"

static bool evaluate(actor::Evaluator &evaluator, const std::vector<uint32_t> &policies, const featurize::Tensors &t,
    std::vector<featurize::PolicyEvalRecord> *out, std::string *err);

// `t` evaluated on a connection, as records of its policies (`policies`, in its order) appended to `out`.
static bool evaluate(actor::Evaluator &evaluator, const std::vector<uint32_t> &policies, const featurize::Tensors &t,
    std::vector<featurize::PolicyEvalRecord> *out, std::string *err) {
    std::vector<actor::Evaluation> evals;
    if (!evaluator.evaluate({&t}, &evals, err)) return false;
    if (evals.size() != 1) {
        *err = "the server's answer has another number of decisions";
        return false;
    }
    for (size_t p = 0; p < evals[0].policies.size(); ++p) {
        const actor::PolicyEval &pe = evals[0].policies[p];
        featurize::PolicyEvalRecord rec;
        rec.id = p < policies.size() ? static_cast<int64_t>(policies[p]) : static_cast<int64_t>(p);
        rec.version = pe.version;
        rec.value = pe.value;
        rec.log_pi = pe.log_pi;
        out->push_back(std::move(rec));
    }
    return true;
}

namespace rmwork {

// What the thread owns: per spec the featurizer's inputs and the connection, the seat's stream and its
// plan state.
struct ModelReader::Impl {
        struct Lane {
                bool plan = false;
                std::vector<uint32_t> policies;
                featurize::Featurization features;
                std::unique_ptr<actor::Evaluator> evaluator;
        };
        std::vector<std::unique_ptr<Lane>> lanes;  // the plain policies', then the plan policies'
        agents::SeatStream stream;
        featurize::PlanState plan;
        featurize::Tensors tensors;
};

std::vector<uint32_t> model_read_policies(const std::vector<std::string> &ids) {
    std::vector<uint32_t> out;
    for (const std::string &id : ids) {
        if (id.empty() || id.size() > 10 || id.find_first_not_of("0123456789") != std::string::npos) continue;
        const unsigned long long v = std::strtoull(id.c_str(), nullptr, 10);
        if (v > 0xFFFFFFFFull) continue;
        const uint32_t p = static_cast<uint32_t>(v);
        bool seen = false;
        for (uint32_t q : out) seen = seen || q == p;
        if (!seen) out.push_back(p);
    }
    if (out.empty()) out.push_back(0);
    return out;
}

ModelReader::ModelReader() = default;

ModelReader::~ModelReader() {
    stop();
}

void ModelReader::start(const ModelReadConfig &c) {
    stop();
    config_ = c;
    if (config_.policies.empty() && config_.plan_policies.empty()) config_.policies.push_back(0);
    {
        std::lock_guard<std::mutex> lock(mu_);
        queue_.clear();
        results_.clear();
        error_.clear();
    }
    stop_.store(false);
    state_.store(State::CONNECTING);
    thread_ = std::thread([this] { run(); });
}

void ModelReader::feed(const std::string &payload, long decision) {
    const State s = state_.load();
    if (s != State::CONNECTING && s != State::READY) return;
    std::lock_guard<std::mutex> lock(mu_);
    queue_.push_back({payload, decision});
    cv_.notify_one();
}

void ModelReader::stop() {
    stop_.store(true);
    cv_.notify_all();
    if (thread_.joinable()) thread_.join();
    impl_.reset();
    const State s = state_.load();
    if (s == State::CONNECTING || s == State::READY) state_.store(State::OFF);
}

bool ModelReader::thinking() const {
    if (busy_.load()) return true;
    std::lock_guard<std::mutex> lock(mu_);
    for (const Item &i : queue_)
        if (i.decision >= 0) return true;
    return false;
}

std::string ModelReader::error() const {
    std::lock_guard<std::mutex> lock(mu_);
    return error_;
}

std::vector<ModelReadResult> ModelReader::take() {
    std::lock_guard<std::mutex> lock(mu_);
    std::vector<ModelReadResult> out;
    out.swap(results_);
    return out;
}

std::string ModelReader::status_text() const {
    switch (state_.load()) {
        case State::OFF:
            return "Model's Read: off";
        case State::CONNECTING:
            return "Model's Read: connecting";
        case State::READY:
            return "Model's Read: connected";
        case State::NOT_CONNECTED:
            return "Model's Read: not connected";
        case State::FAILED:
            return "Model's Read: failed";
    }
    return "";
}

void ModelReader::fail(State s, const std::string &why) {
    {
        std::lock_guard<std::mutex> lock(mu_);
        error_ = why;
        queue_.clear();
    }
    state_.store(s);
}

// The cards file from the engine, the featurizer's inputs, the server's handshake. `no_server`:
// nothing listens at the socket.
bool ModelReader::connect(std::string *why, bool *no_server) {
    *no_server = false;
    const std::string absent = server_absent(config_.socket);
    if (!absent.empty()) {
        *no_server = true;
        *why = absent;
        return false;
    }
    impl_.reset(new Impl());
    for (int plan = 0; plan < 2; ++plan) {
        const std::vector<uint32_t> &ids = plan ? config_.plan_policies : config_.policies;
        if (ids.empty()) continue;
        std::unique_ptr<Impl::Lane> lane(new Impl::Lane());
        lane->plan = plan == 1;
        lane->policies = ids;
        lane->features.options.plan = lane->plan;
        // The engine writes the cards file once; a second spec's inputs are read from it.
        if (impl_->lanes.empty() ? !load_engine_features(config_.engine, config_.workdir, config_.cards_path, &stop_,
                                       &lane->features, why)
                                 : !load_cards_features(config_.cards_path, config_.workdir, &lane->features, why))
            return false;
        lane->evaluator =
            connect_server(config_.socket, ids, config_.timeout_s, "rmwork Model's Read", lane->features, why);
        if (!lane->evaluator) {
            if (why->find("spec_hash") != std::string::npos)
                *why += lane->plan ? " (asked on the plan input's spec, as the policy's tables say it is)"
                                   : " (asked on the plain spec: the policy's tables do not say it has the plan input)";
            return false;
        }
        impl_->lanes.push_back(std::move(lane));
    }
    return !impl_->lanes.empty();
}

void ModelReader::run() {
    std::string why;
    bool no_server = false;
    if (!connect(&why, &no_server)) {
        if (!stop_.load()) fail(no_server ? State::NOT_CONNECTED : State::FAILED, why);
        return;
    }
    state_.store(State::READY);
    while (true) {
        Item item;
        {
            std::unique_lock<std::mutex> lock(mu_);
            cv_.wait(lock, [this] { return stop_.load() || !queue_.empty(); });
            if (stop_.load()) return;
            item = std::move(queue_.front());
            queue_.pop_front();
            busy_.store(item.decision >= 0);
        }
        Impl &im = *impl_;
        std::string err;
        const uint8_t kind = item.payload.size() > 6 ? static_cast<uint8_t>(item.payload[6]) : 0;
        if (kind != static_cast<uint8_t>(rmstate::FrameKind::STATE)) {
            if (!im.stream.feed_match_frame(item.payload, &err)) {
                busy_.store(false);
                fail(State::FAILED, "a once-per-match frame: " + err);
                return;
            }
            continue;
        }
        if (item.decision < 0) continue;
        rmstate::DecodedFrame frame;
        ModelReadResult r;
        r.decision = static_cast<size_t>(item.decision);
        bool ok = im.stream.decode_state(item.payload, &frame, &err);
        for (size_t l = 0; ok && l < im.lanes.size(); ++l) {
            Impl::Lane &lane = *im.lanes[l];
            const featurize::FeatureSpec &spec = lane.features.spec;
            if (!lane.plan) {
                ok = featurize::featurize_seat(spec, lane.features.tables, frame, &im.tensors, &err) &&
                     evaluate(*lane.evaluator, lane.policies, im.tensors, &r.policies, &err);
                continue;
            }
            // The plan step first, as an agent takes it; the human makes no plan, so none is set.
            im.plan.observe(spec, frame);
            if (im.plan.plan_point()) {
                r.plan_candidates = im.plan.candidates();
                ok = featurize::featurize_plan_step(
                         spec, lane.features.tables, frame, nullptr, im.plan, &im.tensors, &err) &&
                     evaluate(*lane.evaluator, lane.policies, im.tensors, &r.plan_policies, &err);
            }
            ok = ok &&
                 featurize::featurize_seat(spec, lane.features.tables, frame, nullptr, &im.plan, &im.tensors, &err) &&
                 evaluate(*lane.evaluator, lane.policies, im.tensors, &r.policies, &err);
        }
        if (!ok) {
            busy_.store(false);
            fail(State::FAILED, "decision " + std::to_string(item.decision + 1) + ": " + err);
            return;
        }
        std::lock_guard<std::mutex> lock(mu_);
        results_.push_back(std::move(r));
        busy_.store(false);
    }
}

}  // namespace rmwork
