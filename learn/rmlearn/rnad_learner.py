"""The R-NaD learner (phases B3–B5, docs/rmtrain.md §6): the update of OpenSpiel's
``RNaDSolver`` (``rnad.py`` at 8156646cdef0c753162fc6b68a11d57cce642f95, ``loss`` and
``update_parameters``) over the network, its state, the iteration boundary and the pushes to
the inference server.

    cfg = RNaDConfig(entropy_schedule_sizes=(10_000,), chunk_len=32)
    learner = RNaDLearner.from_bc_checkpoint("bc/final.pt", tables, cfg, device="cuda")
    learner.add_hook(ServerLink(server, push_every=50))      # pushes now, every 50 steps, at boundaries
    eps, dropped = trainable_episodes(window.take_fresh(64, require_mu=True))
    batch = replay.TrajectoryBatch(eps, chunk_len=cfg.chunk_len, policies=cfg.reg_policy_ids)
    metrics = learner.step(batch)
    torch.save(learner.state_dict(), "ckpt/learner.pt")       # everything an exact resume needs
    learner = RNaDLearner.from_state_dict(torch.load(...), tables, device="cuda")

**State.** The current network ``model`` (an ``RMNet``, trained), the target network ``target``
(``params_target``: an average of ``model`` at rate ``target_network_avg``), the two
regularisation policies ``regs[0]`` = π_m,reg (the reference's ``params_prev``) and ``regs[1]`` =
π_m−1,reg (``params_prev_``), each a frozen network with a version and a smoothing ε; the Adam
state; ``learner_steps``, ``reg_updates`` (m), the served policy version, the fp16 loss scale and
the torch generators' states.

**One step** (``step``), the reference's ``loss`` + ``update_parameters``:

1. α and the boundary flag from the Δm schedule (``EntropySchedule`` over ``learner_steps``).
2. Per regularisation policy, each step's log π: the actor recorded it (``batch.evals[p]`` for p in
   ``reg_policy_ids``, matched by *version*, so a step recorded under π_m,reg at id 1 is still used
   after a boundary moves that policy to π_m−1,reg); else recomputed here from the frozen network
   (``stale_reg="recompute"``) or the whole game dropped (``"drop"``); both counted. From α = 1 on
   π_m−1,reg's weight 1 − α is 0 and only π_m,reg is read (``_reg_slots``): π_m−1,reg is neither
   recomputed nor mixed in. The frozen networks' forwards (no gradient, ``_frozen_forwards``) run in
   one pass over the whole step, before the chunks: the step's rows trained on, sorted by token count
   across the step and grouped by ``forward_tokens`` and ``attention_budget``, each group expanded
   once (``row_inputs``) for the target network's value (the v-trace bootstrap) and each
   regularisation network's log π on the group's rows that need it.
3. The chunks, last to first: the current network's forward with gradient on the chunk's valid
   steps (logits, value; in forwards bounded by ``forward_tokens`` and ``attention_budget``, each
   checkpointed when together they pass ``checkpoint_tokens`` or ``attention_budget``, so a chunk
   of long decisions holds one forward's activations at a time), the target network's value and the
   regularisation log π from step 2's pass; the reward transform
   ``log π − (α·log π_m,reg + (1 − α)·log π_m−1,reg)``; per player v-trace carried across chunks;
   the critic loss and NeuRD normalised over the whole batch's steps; backward.
4. Adam (b1 0, b2 0.999, ε 1e-8, eps_root 0), scaled by −lr, each update clipped to
   ±``clip_gradient`` (the reference's ``optax.chain(scale_by_adam, scale(-lr), clip)``); the target
   network moved toward the new parameters; at a boundary π_m−1,reg ← π_m,reg and π_m,reg ← the
   target network (the reference's ``lax.cond(update_target_net, ...)``); ``hooks``.

**The value diagnostic.** ``value_mse_first_sight``: the seat value head's mean squared error to the
deciding seat's game result over the batch's valid steps, read from step 3's forward, before the
update (the batch's games are fresh, so the network has not trained on them). Every
``value_after_every`` learner steps (0: never) one more forward of the updated network over the same
steps, without gradient, gives ``value_mse_after`` and ``value_mse_gap`` (first sight − after). A gap
that widens over a run is the value head fitting the games it trains on rather than generalising.

**Smoothed regularisation (B3).** π_0,reg is the behaviour-cloned network mixed with
uniform-over-legal: ``(1 − ε)·π + ε/n`` with ``reg_eps`` (``reg_eps_sideboarding`` at sideboarding
steps). The smoothing is **learner-side**: the server serves every regularisation policy's raw
network, the actors record its raw log π, and the learner applies the policy's (ε, ε_sb) to the
recorded or recomputed log π with the step's ``sideboarding`` flag (``model.smoothed_log_policy``).
Nothing on the server or in the tensors has to know which decisions are sideboarding. Later
regularisation policies (target networks) have ε = 0.

**The server** (``ServerLink``): id ``current_id`` (0) serves ``model`` at version
``learner_steps`` (pushed at attach and every ``push_every`` steps), ids ``reg_policy_ids`` (1, 2)
serve π_m,reg and π_m−1,reg's raw networks at their versions (at attach and at each boundary). A
regularisation policy's version is the learner step at which it was frozen (π_0,reg:
``initial_reg_version``, 0), so versions never repeat.

**Omniscient critic** (``ModelConfig.omniscient_critic``, an A/B flag): the batch's ``omni``
inputs feed the critic, whose value (the target network's, for v-trace; the current network's, for
the critic loss) replaces the seat value head's; the seat value head is still regressed to the same
v-trace targets (``critic_trains_value_head``) so the exported policy's value stays meaningful.

**Pointer links** (``ModelConfig.pointer_links``) are part of the network's shape: ``from_bc_checkpoint``
with ``model_cfg`` turning them on starts from the widened network (``model.widen_pointer_links``), and
the target and regularisation networks, ``state_dict`` / ``from_state_dict`` and the saved fixed
points carry the flag with the network. The **plan input** (``ModelConfig.plan_input``) is carried the
same way (``model.widen_plan_input``).

**Plan steps** (the plan input, docs/plan_input_plan.md §6) are steps like any other: their μ, legal
rows and chosen row are the plan step's, their reward 0, and the next step of the same seat is the
decision they precede, so v-trace bootstraps through them, NeuRD and the value loss train them, the
regularisation policies, their smoothing (``reg_eps``; a plan step is never a sideboarding step) and
the fine-tuning projection apply to them as to a decision. ``decisions`` (the metrics and totals)
counts them. When a batch holds any, the metrics have a ``plan`` block: ``steps``, ``reserve_share``
(the share of them choosing a card, row > 0), ``entropy`` (π's mean entropy at them) and ``loss_nerd``
(their part of ``loss_nerd``).

**Steps without μ** cannot be trained on (v-trace's importance ratios divide by μ(a)):
``trainable_episodes`` raises or drops them, and ``step`` raises if one reaches it.

**The batch** is ``replay.TrajectoryBatch`` (full games time-major, ``[T, G]``, T a multiple of
``chunk_len``); ``step`` reads only its ``valid``, ``seat``, ``legal``, ``mu``, ``has_mu``,
``chosen``, ``reward``, ``sideboarding``, ``plan_step`` (optional), ``policy_version``, ``evals[p]`` (``present``, ``version``,
``log_pi``), ``G``, ``T``, ``A``, ``chunk_len``, ``chunks``, ``omniscient``, ``flat``,
``chunk_inputs(c, viewer)``, ``row_sizes(viewer)`` and ``row_inputs(rows, viewer)``.
``trainable_episodes`` keeps the games R-NaD can train on (counts per reason): an ``end_reason`` in
``drop_end_reasons`` (default ``cap``, ``quit``: a truncated game's 0 / 0 is not its value) is
dropped, a step without μ raises (``missing_mu="error"``; self-play steps all carry one) or drops
the game (``"drop"``), and a step whose reply is no menu row (a concession sentinel; the batch's
``chosen`` −1) drops it.

**Differences from the reference** (and rnad.py's list, which this module inherits):

1. *Regularisation log π from the trajectory.* The reference recomputes ``log_pi_prev`` and
   ``log_pi_prev_`` with the frozen networks every step; here the inference server's evaluations,
   recorded by the actor, are used when their versions match (step 2), and only the rest are
   recomputed (π_m−1,reg's only while α < 1). Equal up to float (and the server's precision). The
   recomputing forwards and the target network's are grouped over the whole step's rows, not per
   chunk, so their padding differs from the current network's (equal up to float).
2. *Irregular seats and variable games.* Batches are full games padded to the longest (T rounded
   up to ``chunk_len``) and scanned chunk by chunk (rnad.py difference 2); the seat sequence is
   whatever the engine asked, which the reference's per-step ``player_id`` already allows.
3. *The value head is ``tanh``* (the model's, shared with behaviour cloning and the exports), where
   the reference's is linear; the v-trace targets of the transformed game can leave [−1, 1] by the
   accumulated η·KL terms. ``value_activation="linear"`` reads the head before its tanh.
4. *Adam ε* is 1e-8 (DeepNash's supplement, the plan); the reference's ``AdamConfig`` writes
   ``10e-8`` (= 1e-7).
5. *Fine-tuning discretisation* defaults to 16 steps (the plan and the nn: agent's ``disc=16``),
   the reference's to 32; the rounding is the engine's (rnad.py difference 3).
6. *Schedule changes.* The schedule is the reference's ``EntropySchedule``, a function of
   ``learner_steps`` (so a changed ``entropy_schedule_sizes`` reinterprets the run's position).
"""

import copy
import math
import time
from dataclasses import asdict, dataclass, field

import numpy as np
import torch
import torch.nn.functional as Fn
from torch.utils.checkpoint import checkpoint

from . import rnad as R
from . import spec as S
from .replay import spec_accepted
from .batch import INPUTS, attention_cells, forward_groups, padded
from .model import (DIRECT_PARAMS, KEEP_WEIGHT, ModelConfig, RMNet, appended_positions, checkpoint_state,
                    inherit_values, load_checkpoint, smoothed_log_policy, widen_plan_input, widen_pointer_links)


@dataclass
class RNaDConfig:
    # The reward transform's weight η.
    eta: float = 0.2
    # Adam, as the reference's optax chain (scale_by_adam, scale(-lr), clip).
    learning_rate: float = 5e-5
    adam_b1: float = 0.0
    adam_b2: float = 0.999
    adam_eps: float = 1e-8
    clip_gradient: float = 10_000.0
    # The rate at which the target network follows the current one.
    target_network_avg: float = 0.001
    # Δm: iteration sizes and their repeats (the last size repeats forever).
    entropy_schedule_sizes: tuple = (10_000,)
    entropy_schedule_repeats: tuple = (1,)
    # NeuRD's logit threshold β and advantage clip; v-trace's c̄ and ρ̄ (the reference passes ρ̄ = ∞).
    nerd_beta: float = 2.0
    nerd_clip: float = 10_000.0
    c_vtrace: float = 1.0
    rho_vtrace: float = math.inf
    # Fine-tuning (B5): from this learner step on (negative: never) the merged policy is projected.
    finetune_from_learner_steps: int = -1
    finetune_threshold: float = 0.03
    finetune_discretization: int = 16
    # Time steps per chunk (the backward unit; memory ~ chunk_len × games); the forwards inside a
    # chunk (and the frozen networks' forwards, over the whole step's rows) take rows of similar token
    # counts, at most `forward_tokens` padded tokens and `attention_budget` attention cells (rows ×
    # padded tokens², per head and layer) each. A chunk
    # whose forwards hold more than `checkpoint_tokens` padded tokens or `attention_budget` cells
    # together checkpoints each forward: its activations are recomputed in the backward, one forward
    # at a time (the same gradients, one more forward).
    chunk_len: int = 32
    forward_tokens: int = 65536
    attention_budget: int = 1 << 26
    checkpoint_tokens: int = 200000
    # π_0,reg's smoothing (B3) and the served ids of the regularisation policies.
    reg_eps: float = 0.1
    reg_eps_sideboarding: float = 0.25
    reg_policy_ids: tuple = (1, 2)
    initial_reg_version: int = 0
    # Steps whose recorded regularisation versions are not the learner's: "recompute" or "drop".
    stale_reg: str = "recompute"
    value_activation: str = "tanh"
    critic_trains_value_head: bool = True
    # Forward precision ("fp32", "fp16" with dynamic loss scaling, "bf16"); the loss math is fp32.
    precision: str = "fp32"
    loss_scale_init: float = 2.0 ** 15
    loss_scale_period: int = 1000
    # Learner steps between the value diagnostic's after-update forwards (0: never).
    value_after_every: int = 10

    def to_dict(self):
        d = asdict(self)
        d["rho_vtrace"] = None if math.isinf(self.rho_vtrace) else self.rho_vtrace
        return d

    @classmethod
    def from_dict(cls, d):
        d = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        if d.get("rho_vtrace", 0) is None:
            d["rho_vtrace"] = math.inf
        for k in ("entropy_schedule_sizes", "entropy_schedule_repeats", "reg_policy_ids"):
            if k in d:
                d[k] = tuple(d[k])
        return cls(**d)


@dataclass
class RegPolicy:
    """A frozen regularisation policy: its network, version and smoothing (ε, ε at sideboarding)."""
    model: RMNet
    version: int
    eps: float = 0.0
    eps_sideboarding: float = 0.0

    def smoothed(self):
        return self.eps > 0 or self.eps_sideboarding > 0


def _frozen(model):
    m = copy.deepcopy(model)
    m.eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


class _Adam:
    """optax.chain(scale_by_adam(b1, b2, eps, eps_root=0), scale(-lr), clip(clip)) over a parameter
    list (torch._foreach ops)."""

    def __init__(self, params, lr, b1, b2, eps, clip):
        self.params = params
        self.lr, self.b1, self.b2, self.eps, self.clip = lr, b1, b2, eps, clip
        self.t = 0
        self.m = [torch.zeros_like(p) for p in params]
        self.v = [torch.zeros_like(p) for p in params]

    @torch.no_grad()
    def step(self, grads):
        self.t += 1
        torch._foreach_mul_(self.m, self.b1)
        torch._foreach_add_(self.m, grads, alpha=1.0 - self.b1)
        torch._foreach_mul_(self.v, self.b2)
        torch._foreach_addcmul_(self.v, grads, grads, value=1.0 - self.b2)
        bc1 = 1.0 - self.b1 ** self.t
        bc2 = 1.0 - self.b2 ** self.t
        den = torch._foreach_div(self.v, bc2)
        torch._foreach_sqrt_(den)
        torch._foreach_add_(den, self.eps)
        upd = torch._foreach_div(self.m, den)
        torch._foreach_mul_(upd, -self.lr / bc1)
        torch._foreach_clamp_min_(upd, -self.clip)
        torch._foreach_clamp_max_(upd, self.clip)
        torch._foreach_add_(self.params, upd)
        return torch.stack([u.abs().max() for u in upd]).max() if upd else torch.zeros(())

    def state_dict(self):
        return {"t": self.t, "m": [x.detach().cpu().clone() for x in self.m],
                "v": [x.detach().cpu().clone() for x in self.v]}

    def load_state_dict(self, sd):
        self.t = int(sd["t"])
        for dst, src in zip(self.m, sd["m"]):
            dst.copy_(src)
        for dst, src in zip(self.v, sd["v"]):
            dst.copy_(src)


class ServerLink:
    """Pushes the learner's policies to an ``InferenceServer`` (server.py): the current network at
    id ``current_id`` on attach and every ``push_every`` learner steps, the regularisation policies'
    raw networks at ``reg_policy_ids`` on attach and at each iteration boundary (with the current
    network). ``server`` needs only ``set_policy(pid, policy, version)``."""

    def __init__(self, server, current_id=0, push_every=100):
        self.server = server
        self.current_id = current_id
        self.push_every = push_every
        self.pushes = 0
        self.current_at = None

    def push_current(self, learner):
        if self.current_at == learner.learner_steps:
            return                                  # already served at this step
        self.current_at = learner.learner_steps
        self.server.set_policy(self.current_id, learner.model, learner.learner_steps)
        learner.policy_version = learner.learner_steps
        self.pushes += 1

    def push_regs(self, learner):
        for pid, reg in zip(learner.cfg.reg_policy_ids, learner.regs):
            self.server.set_policy(pid, reg.model, reg.version)
            self.pushes += 1

    def __call__(self, learner, event):
        if event in ("attach", "iteration"):
            self.push_regs(learner)
            self.push_current(learner)
        elif event == "step" and self.push_every > 0 and learner.learner_steps % self.push_every == 0:
            self.push_current(learner)


class RNaDLearner:
    """See the module docstring."""

    def __init__(self, model, cfg=None, device="cpu", regs=None):
        self.cfg = cfg = cfg or RNaDConfig()
        if cfg.stale_reg not in ("recompute", "drop"):
            raise ValueError("stale_reg is 'recompute' or 'drop'")
        if cfg.value_activation not in ("tanh", "linear"):
            raise ValueError("value_activation is 'tanh' or 'linear'")
        if cfg.precision not in ("fp32", "fp16", "bf16"):
            raise ValueError("precision is fp32, fp16 or bf16")
        if len(cfg.reg_policy_ids) != 2:
            raise ValueError("reg_policy_ids names the two regularisation policies' server ids")
        self.device = torch.device(device)
        self.model = model.to(self.device)
        self.model.train()
        self.target = _frozen(self.model)
        if regs is None:
            r0 = RegPolicy(_frozen(self.model), cfg.initial_reg_version, cfg.reg_eps, cfg.reg_eps_sideboarding)
            regs = [r0, r0]
        self.regs = regs
        for r in self.regs:
            r.model.to(self.device)
        self.schedule = R.EntropySchedule(sizes=cfg.entropy_schedule_sizes, repeats=cfg.entropy_schedule_repeats)
        self.finetune = R.FineTuning(cfg.finetune_from_learner_steps, cfg.finetune_threshold,
                                     cfg.finetune_discretization)
        self.params = [p for _, p in self.model.named_parameters()]
        self.target_params = [p for _, p in self.target.named_parameters()]
        self.opt = _Adam(self.params, cfg.learning_rate, cfg.adam_b1, cfg.adam_b2, cfg.adam_eps, cfg.clip_gradient)
        self.learner_steps = 0
        self.reg_updates = 0
        self.policy_version = 0
        self.loss_scale = cfg.loss_scale_init if cfg.precision == "fp16" else 1.0
        self.good_steps = 0
        self.totals = {"steps_skipped": 0, "reg_recorded": 0, "reg_recomputed": 0, "games_dropped_stale": 0,
                       "decisions": 0, "games": 0}
        self.hooks = []

    # ── construction ──────────────────────────────────────────────────────────────────────

    @classmethod
    def from_bc_checkpoint(cls, path, tables, cfg=None, device="cpu", model_cfg=None):
        """B3: the network = the behaviour-cloned policy (and its value head); π_0,reg = π_−1,reg =
        that policy smoothed (``reg_eps``, ``reg_eps_sideboarding``). `model_cfg` overrides the
        checkpoint's config fields that do not change the parameters' shapes (e.g. id_dropout); a
        critic absent from the checkpoint starts from its initialisation; ``pointer_links`` on over a
        checkpoint without it widens the pointer head with zero link columns (model.widen_pointer_links:
        the same function to start from), off over a checkpoint with it is refused; ``plan_input`` the
        same (model.widen_plan_input: the plan input's positions zero, its key bias closed)."""
        model = load_checkpoint(path, tables) if model_cfg is None else _load_with_config(path, tables, model_cfg)
        return cls(model, cfg, device)

    @classmethod
    def from_state_dict(cls, sd, tables, device="cpu"):
        """A learner rebuilt from ``state_dict()`` (over `tables`, with which the state's manifest must
        be compatible: spec.check_compatible; the enum values appended since start as their earlier
        values in every network and in Adam's moments, model.checkpoint_state)."""
        S.require_compatible(sd["hashes"], tables, "learner state")
        model = RMNet(ModelConfig.from_dict(sd["model_config"]), tables)
        learner = cls(model, RNaDConfig.from_dict(sd["config"]), device)
        sd = _direct_block_added(sd, model)
        learner.load_state_dict(_inherited_learner_state(sd, appended_positions(sd["hashes"], tables), model))
        return learner

    def configure(self, **changes):
        """Changes config fields mid-run (``rmtrain set``: learning_rate, eta, the schedule, the
        fine-tuning, the regularisation smoothing of later seeds, ...), updating what depends on them.
        A changed schedule is read at the current learner step (the reference's EntropySchedule is a
        function of the step), so it can move α and the next boundary."""
        unknown = set(changes) - set(RNaDConfig.__dataclass_fields__)
        if unknown:
            raise ValueError("configure: no config field %s" % ", ".join(sorted(unknown)))
        d = self.cfg.to_dict()
        d.update(changes)
        cfg = RNaDConfig.from_dict(d)
        self.cfg = cfg
        self.opt.lr, self.opt.b1, self.opt.b2, self.opt.eps, self.opt.clip = (
            cfg.learning_rate, cfg.adam_b1, cfg.adam_b2, cfg.adam_eps, cfg.clip_gradient)
        self.schedule = R.EntropySchedule(sizes=cfg.entropy_schedule_sizes, repeats=cfg.entropy_schedule_repeats)
        self.finetune = R.FineTuning(cfg.finetune_from_learner_steps, cfg.finetune_threshold,
                                     cfg.finetune_discretization)
        return cfg

    def add_hook(self, hook):
        """`hook(learner, event)` is called with "attach" now, "iteration" after each boundary (the
        regularisation policies moved) and "step" after every step (after "iteration")."""
        self.hooks.append(hook)
        hook(self, "attach")

    def _fire(self, event):
        for h in self.hooks:
            h(self, event)

    # ── state ─────────────────────────────────────────────────────────────────────────────

    def state_dict(self):
        """Everything an exact resume needs (tensors on the CPU; torch.save-able)."""
        def sd(m):
            return {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
        regs = []
        for i, r in enumerate(self.regs):
            shared = next((j for j in range(i) if self.regs[j] is r), None)
            regs.append({"same_as": shared} if shared is not None else
                        {"state": sd(r.model), "version": r.version, "eps": r.eps,
                         "eps_sideboarding": r.eps_sideboarding})
        rng = {"torch": torch.get_rng_state()}
        if self.device.type == "cuda":
            rng["cuda"] = torch.cuda.get_rng_state(self.device)
        return {"format": 1, "reference": R.REFERENCE, "config": self.cfg.to_dict(),
                "model_config": self.model.cfg.to_dict(), "hashes": dict(self.model.hashes),
                "model": sd(self.model), "target": sd(self.target), "regs": regs, "adam": self.opt.state_dict(),
                "learner_steps": self.learner_steps, "reg_updates": self.reg_updates,
                "policy_version": self.policy_version, "loss_scale": self.loss_scale,
                "good_steps": self.good_steps, "totals": dict(self.totals), "rng": rng}

    def load_state_dict(self, sd):
        """Restores ``state_dict()`` into this learner (same architecture), the global torch
        generators included (the id-dropout draws come from them)."""
        self.model.load_state_dict(sd["model"])
        self.target.load_state_dict(sd["target"])
        regs = []
        for r in sd["regs"]:
            if r.get("same_as") is not None:
                regs.append(regs[r["same_as"]])
                continue
            m = _frozen(self.model)
            m.load_state_dict(r["state"])
            regs.append(RegPolicy(m.to(self.device), int(r["version"]), float(r["eps"]),
                                  float(r["eps_sideboarding"])))
        self.regs = regs
        self.opt.load_state_dict(sd["adam"])
        self.learner_steps = int(sd["learner_steps"])
        self.reg_updates = int(sd["reg_updates"])
        self.policy_version = int(sd["policy_version"])
        self.loss_scale = float(sd["loss_scale"])
        self.good_steps = int(sd["good_steps"])
        self.totals = dict(sd["totals"])
        torch.set_rng_state(sd["rng"]["torch"])
        if "cuda" in sd["rng"] and self.device.type == "cuda":
            torch.cuda.set_rng_state(sd["rng"]["cuda"], self.device)

    # ── the step ──────────────────────────────────────────────────────────────────────────

    def _autocast(self):
        if self.cfg.precision == "fp32":
            return torch.autocast(device_type=self.device.type, enabled=False)
        return torch.autocast(device_type=self.device.type,
                              dtype=torch.float16 if self.cfg.precision == "fp16" else torch.bfloat16)

    def _inputs(self, x):
        return [torch.from_numpy(x[k]).to(self.device, non_blocking=True) for k in INPUTS]

    def _value(self, model, out, critic):
        """The value the learner trains / bootstraps from: the critic's when `critic`, else the seat
        head's (before its tanh under value_activation="linear")."""
        if critic:
            return out["critic_value_raw"] if self.cfg.value_activation == "linear" else out["critic_value"]
        if self.cfg.value_activation == "linear":
            return model.value.fc2(Fn.gelu(model.value.fc1(out["summary"]))).squeeze(-1)
        return out["value"]

    def _forward(self, model, inputs, omni, seat_rows):
        """The model's outputs (+ ``critic_value_raw`` under value_activation="linear")."""
        out = model(*inputs, omni=omni, seat=seat_rows, aux=False)
        if omni is not None and self.cfg.value_activation == "linear":
            c = model.critic
            o = omni
            extra = model.cards.gather(o[3], o[4], model.cfg.id_dropout) + c.seat_emb(seat_rows).unsqueeze(1)
            xo = c.encoder(o[0], o[1], o[2], o[5], o[6], o[7], extra)
            g = c.summary(xo, o[5])
            out["critic_value_raw"] = c.value.fc2(Fn.gelu(c.value.fc1(g))).squeeze(-1)
        return out

    def _reg_log_pi(self, batch, k, valid):
        """Regularisation policy k's recorded log π [T, G, A] (on the device) and where it is known
        among the `valid` steps ([T, G] numpy)."""
        reg = self.regs[k]
        T, G, A = batch.T, batch.G, batch.A
        lp = torch.zeros(T, G, A, device=self.device)
        known = np.zeros((T, G), np.bool_)
        for pid in self.cfg.reg_policy_ids:
            ev = batch.evals.get(pid) if hasattr(batch, "evals") else None
            if ev is None:
                continue
            hit = ev["present"] & (ev["version"] == reg.version) & ~known
            if hit.any():
                hit_t = torch.from_numpy(hit).to(self.device)
                lp = torch.where(hit_t.unsqueeze(-1), torch.from_numpy(ev["log_pi"]).to(self.device), lp)
                known |= hit
        return lp, known & valid

    def _smooth(self, reg, lp, legal, sideboarding):
        """The reference convention (0 at illegal rows) of reg's smoothed log π, from its raw log π."""
        if not reg.smoothed():
            return torch.where(legal, lp, torch.zeros_like(lp))
        shape = lp.shape
        a = shape[-1]
        x = torch.where(legal, lp, torch.full_like(lp, -float("inf"))).reshape(-1, a)
        s = smoothed_log_policy(x, legal.reshape(-1, a), reg.eps, sideboarding.reshape(-1), reg.eps_sideboarding)
        return torch.where(legal, s.reshape(shape), torch.zeros_like(lp))

    def step(self, batch):
        """One learner step on `batch` (a ``replay.TrajectoryBatch`` or an object with its names);
        returns a metrics dict."""
        cfg = self.cfg
        t_start = time.time()
        alpha, update_target_net = self.schedule(self.learner_steps)
        finetune_on = self.finetune.enabled(self.learner_steps)
        info = self.accumulate_gradients(batch, alpha, finetune_on)
        G, T = batch.G, batch.T
        sums, n_valid, dropped_games = info["sums"], info["decisions"], info["games_dropped_stale"]
        recorded, recomputed = info["reg_recorded"], info["reg_recomputed"]
        scale = self.loss_scale
        # The update.
        grads = [p.grad if p.grad is not None else torch.zeros_like(p) for p in self.params]
        skipped = False
        if scale != 1.0:
            torch._foreach_mul_(grads, 1.0 / scale)
        norms = torch.stack(torch._foreach_norm(grads))
        grad_norm = float(torch.linalg.vector_norm(norms))
        finite = math.isfinite(grad_norm)
        if not finite:
            if cfg.precision != "fp16":
                raise FloatingPointError("R-NaD step %d: non-finite gradients" % self.learner_steps)
            skipped = True
            self.loss_scale = max(self.loss_scale / 2.0, 1.0)
            self.good_steps = 0
            self.totals["steps_skipped"] += 1
        update_max = 0.0
        boundary = False
        if not skipped:
            update_max = float(self.opt.step(grads))
            with torch.no_grad():
                torch._foreach_lerp_(self.target_params, self.params, cfg.target_network_avg)
            if cfg.precision == "fp16":
                self.good_steps += 1
                if self.good_steps % cfg.loss_scale_period == 0:
                    self.loss_scale = min(self.loss_scale * 2.0, 2.0 ** 24)
            self.learner_steps += 1
            if update_target_net:
                self._iteration_boundary()
                boundary = True
        value_after = None
        if not skipped and cfg.value_after_every > 0 and self.learner_steps % cfg.value_after_every == 0:
            value_after = self.value_mse(batch, info["valid"])
        for p in self.params:
            p.grad = None
        self.totals["reg_recorded"] += recorded
        self.totals["reg_recomputed"] += recomputed
        self.totals["games_dropped_stale"] += dropped_games
        self.totals["decisions"] += n_valid
        self.totals["games"] += G - dropped_games
        sums = {k: float(v) for k, v in sums.items()}
        nv = max(n_valid, 1)
        pv = batch.policy_version[batch.valid]
        metrics = {"learner_steps": self.learner_steps, "reg_updates": self.reg_updates, "alpha": alpha,
                   "boundary": boundary, "finetune": finetune_on, "skipped": skipped,
                   "loss": sums["loss_v"] + sums["loss_nerd"] + sums["loss_value_head"],
                   "loss_v": sums["loss_v"], "loss_nerd": sums["loss_nerd"],
                   "loss_value_head": sums["loss_value_head"], "kl_reg": sums["kl_reg"] / nv,
                   "value_mse_first_sight": sums["value_se"] / nv,
                   "entropy": sums["entropy"] / nv, "adv_abs": sums["adv_abs"] / nv,
                   "v_target": sums["v_target"] / nv, "ratio_pi_mu": sums["ratio"] / nv,
                   "grad_norm": grad_norm, "update_max": update_max, "loss_scale": self.loss_scale,
                   "decisions": n_valid, "games": G - dropped_games, "T": T,
                   "reg_recorded": recorded, "reg_recomputed": recomputed, "games_dropped_stale": dropped_games,
                   "policy_lag": float(self.learner_steps - pv.mean()) if len(pv) and (pv >= 0).all() else -1.0,
                   "seconds": time.time() - t_start}
        if sums["plan_steps"] > 0:
            n_plan = sums["plan_steps"]
            metrics["plan"] = {"steps": int(n_plan), "reserve_share": sums["plan_reserves"] / n_plan,
                               "entropy": sums["plan_entropy"] / n_plan, "loss_nerd": sums["plan_loss_nerd"]}
        if value_after is not None:
            metrics["value_mse_after"] = value_after
            metrics["value_mse_gap"] = metrics["value_mse_first_sight"] - value_after
        if not skipped:
            if boundary:
                self._fire("iteration")
            self._fire("step")
        return metrics

    def accumulate_gradients(self, batch, alpha, finetune_on=False):
        """The reference's loss on `batch` with mixing weight `alpha`, back-propagated chunk by chunk
        into the parameters' ``.grad`` (scaled by the loss scale; cleared first). Returns ``sums``
        (per-batch sums of the losses and diagnostics, tensors), ``decisions``, ``reg_recorded``,
        ``reg_recomputed`` (over the slots ``_reg_slots(alpha)`` reads), ``games_dropped_stale`` and
        ``valid`` (the steps trained on, [T, G])."""
        cfg = self.cfg
        dev = self.device
        T, G, A, L = batch.T, batch.G, batch.A, batch.chunk_len
        nt = lambda a: torch.from_numpy(np.ascontiguousarray(a)).to(dev)  # noqa: E731
        valid = nt(batch.valid)
        if bool((valid & ~nt(batch.has_mu)).any()):
            raise ValueError("R-NaD step: a valid step has no behaviour distribution (filter_episodes drops "
                             "or refuses such episodes)")
        seat = nt(batch.seat)
        legal = nt(batch.legal)
        mu = nt(batch.mu)
        chosen = nt(batch.chosen)
        reward = nt(batch.reward)
        sideboarding = nt(batch.sideboarding)
        plan_step = nt(getattr(batch, "plan_step", np.zeros(batch.valid.shape, np.bool_)))
        outcome = _deciding_seat_result(reward, seat)
        if bool(((chosen < 0) & valid).any()):
            raise ValueError("R-NaD step: a valid step without a chosen menu row")
        # Invalid steps get a dummy one-row menu (the reference's dummy state), so no NaN arises.
        inv = ~valid
        row0 = torch.zeros(A, dtype=torch.bool, device=dev)
        row0[0] = True
        legal = torch.where(inv.unsqueeze(-1), row0, legal)
        mu = torch.where(inv.unsqueeze(-1), row0.float(), mu)
        chosen = torch.where(inv, torch.zeros_like(chosen), chosen)
        actions_oh = Fn.one_hot(chosen, A).float()
        if bool((((actions_oh * mu).sum(-1) <= 0) & valid).any()):
            raise ValueError("R-NaD step: a chosen row with μ = 0")
        # Regularisation policies: recorded where the version matches, else recompute or drop (the
        # masks in numpy, so the frozen forwards' row selection needs no device synchronisation).
        valid_np = np.asarray(batch.valid, np.bool_)
        reg_lp, reg_known = [], []
        for k in range(2):
            lp, known = self._reg_log_pi(batch, k, valid_np)
            reg_lp.append(lp)
            reg_known.append(known)
        missing = valid_np & ~(reg_known[0] & reg_known[1])
        dropped_games = 0
        if cfg.stale_reg == "drop" and missing.any():
            keep = ~missing.any(0)
            dropped_games = int((~keep).sum())
            valid_np = valid_np & keep[None, :]
        valid = nt(valid_np)
        slots = _reg_slots(alpha)
        need = {k: valid_np & ~reg_known[k] for k in slots} if cfg.stale_reg == "recompute" else {}
        recomputed = int(sum(int(m.sum()) for m in need.values()))
        recorded = int(sum(int((valid_np & reg_known[k]).sum()) for k in range(2)))
        n_player = [(valid & (seat == p)).sum().float() for p in range(2)]
        n_valid = int(valid_np.sum())
        critic = self.model.critic is not None
        if critic and not getattr(batch, "omniscient", False):
            raise ValueError("R-NaD step: the omniscient critic needs a batch with the omniscient inputs")
        # The batch's cards are seen from now on, in the current network and in the target network
        # that follows it (each copies its own unknown-card vector into a newly seen card's id row, so
        # neither's outputs move); the regularisation policies keep the mask they were frozen with.
        ids = batch.card_ids(critic)
        self.model.cards.mark_seen(ids)
        self.target.cards.mark_seen(ids)
        # The frozen networks' forwards, over the whole step's rows at once: the target's value (the
        # v-trace bootstrap) and the regularisation log π not recorded.
        vt_all = self._frozen_forwards(batch, valid_np, need, seat, critic, reg_lp)
        if len(slots) == 2 and 1 in need and self.regs[1] is self.regs[0]:
            # π_0,reg in both slots: the rows slot 0 recomputed are slot 1's too.
            reg_lp[1] = torch.where(nt(need[1]).unsqueeze(-1), reg_lp[0], reg_lp[1])
        carry = [None, None]
        sums = {k: torch.zeros((), device=dev) for k in ("loss_v", "loss_nerd", "loss_value_head", "kl_reg",
                                                         "entropy", "adv_abs", "v_target", "ratio",
                                                         "value_se", "plan_steps", "plan_reserves",
                                                         "plan_entropy", "plan_loss_nerd")}
        for p in self.params:
            p.grad = None
        scale = self.loss_scale
        for c in range(batch.chunks - 1, -1, -1):
            t0, t1 = c * L, (c + 1) * L
            sl = slice(t0, t1)
            x, flat = batch.chunk_inputs(c)
            idx = torch.from_numpy(np.asarray(flat, np.int64) - t0 * G).to(dev)
            logits = torch.zeros(L * G, A, device=dev)
            v = torch.zeros(L * G, device=dev)
            vt = vt_all[t0 * G:t1 * G]
            v_head = None
            lps = [reg_lp[k][sl] for k in slots]
            if x is not None:
                xo = batch.chunk_inputs(c, viewer="omni")[0] if critic else None
                seat_chunk = seat[sl].reshape(-1)
                parts = {"logits": [], "v": [], "v_head": [], "value": [], "rows": []}
                groups = list(_row_groups(x, xo, cfg.forward_tokens, cfg.attention_budget))
                ckpt = _checkpointed(groups, cfg)
                for rows, xg, xog in groups:
                    inputs = self._inputs(xg)
                    rows_t = idx[torch.from_numpy(rows).to(dev)]
                    seat_rows = seat_chunk[rows_t]
                    omni = self._inputs(xog)[:8] if critic else None
                    with self._autocast():
                        if ckpt:
                            out = checkpoint(self._forward, self.model, inputs, omni, seat_rows, use_reentrant=False)
                        else:
                            out = self._forward(self.model, inputs, omni, seat_rows)
                    parts["rows"].append(rows_t)
                    parts["logits"].append(out["logits"].float())
                    parts["v"].append(self._value(self.model, out, critic).float())
                    parts["value"].append(out["value"].float().detach())
                    if critic and cfg.critic_trains_value_head:
                        parts["v_head"].append(self._value(self.model, out, False).float())
                rows_all = torch.cat(parts["rows"])
                logits = logits.index_copy(0, rows_all, torch.cat(parts["logits"]))
                v = v.index_copy(0, rows_all, torch.cat(parts["v"]))
                if parts["v_head"]:
                    v_head = torch.zeros(L * G, device=dev).index_copy(0, rows_all, torch.cat(parts["v_head"]))
                with torch.no_grad():
                    se = (torch.cat(parts["value"]) - outcome[sl].reshape(-1)[rows_all]) ** 2
                    sums["value_se"] += (se * valid[sl].reshape(-1)[rows_all].float()).sum()
            logits = logits.view(L, G, A)
            v = v.view(L, G, 1)
            vt = vt.view(L, G, 1)
            lg, val_c, seat_c = legal[sl], valid[sl], seat[sl]
            logits = torch.where(lg, logits, torch.zeros_like(logits))
            lps = [self._smooth(self.regs[k], lps[k], lg, sideboarding[sl]) for k in slots]
            pi = R.legal_policy(logits, lg)
            log_pi = R.legal_log_policy(logits, lg)
            pi_d = pi.detach()
            policy_pprocessed = self.finetune.post_process_policy(pi_d, lg) if finetune_on else pi_d
            log_policy_reg = (log_pi - _reg_mix(alpha, lps)).detach()
            v_targets, has_played, q = [], [], []
            for p in range(2):
                vt_p, hp_p, q_p, carry[p] = R.v_trace(
                    vt, val_c, seat_c, mu[sl], policy_pprocessed, log_policy_reg,
                    R._player_others(seat_c, val_c, p), actions_oh[sl], reward[sl, :, p], p,
                    eta=cfg.eta, lambda_=1.0, c=cfg.c_vtrace, rho=cfg.rho_vtrace, carry=carry[p])
                v_targets.append(vt_p)
                has_played.append(hp_p)
                q.append(q_p)
            loss_v = R.get_loss_v([v] * 2, v_targets, has_played, normalization=n_player)
            is_vector = torch.ones_like(val_c, dtype=torch.float32).unsqueeze(-1)
            loss_nerd = R.get_loss_nerd([logits] * 2, [pi_d] * 2, q, val_c, seat_c, lg, [is_vector] * 2,
                                        clip=cfg.nerd_clip, threshold=cfg.nerd_beta, normalization=n_player)
            loss = loss_v + loss_nerd
            if v_head is not None:
                lvh = R.get_loss_v([v_head.view(L, G, 1)] * 2, v_targets, has_played, normalization=n_player)
                loss = loss + lvh
                sums["loss_value_head"] += lvh.detach()
            if x is not None and loss.requires_grad:
                (loss * scale).backward()
            with torch.no_grad():
                vf = val_c.float()
                sums["loss_v"] += loss_v.detach()
                sums["loss_nerd"] += loss_nerd.detach()
                kl = (pi_d * (log_pi.detach() - _reg_mix(alpha, lps))).sum(-1)
                sums["kl_reg"] += (kl * vf).sum()
                sums["entropy"] += (-(pi_d * log_pi.detach()).sum(-1) * vf).sum()
                own = [torch.where(seat_c == p, 1.0, 0.0) * vf for p in range(2)]
                adv = sum((q[p] - (pi_d * q[p]).sum(-1, keepdim=True)).abs().sum(-1) * own[p] for p in range(2))
                sums["adv_abs"] += adv.sum()
                sums["v_target"] += sum((v_targets[p].squeeze(-1) * own[p]).sum() for p in range(2))
                sums["ratio"] += (((actions_oh[sl] * pi_d).sum(-1) / (actions_oh[sl] * mu[sl]).sum(-1)) * vf).sum()
                plan_c = val_c & plan_step[sl]
                if bool(plan_c.any()):
                    pf = plan_c.float()
                    sums["plan_steps"] += pf.sum()
                    sums["plan_reserves"] += ((chosen[sl] > 0).float() * pf).sum()
                    sums["plan_entropy"] += (-(pi_d * log_pi.detach()).sum(-1) * pf).sum()
                    sums["plan_loss_nerd"] += R.get_loss_nerd(
                        [logits.detach()] * 2, [pi_d] * 2, q, plan_c, seat_c, lg, [is_vector] * 2,
                        clip=cfg.nerd_clip, threshold=cfg.nerd_beta, normalization=n_player)
        return {"sums": sums, "decisions": n_valid, "reg_recorded": recorded, "reg_recomputed": recomputed,
                "games_dropped_stale": dropped_games, "valid": valid}

    def value_mse(self, batch, valid=None):
        """The current network's seat value head: its mean squared error to the deciding seat's game
        result over `batch`'s steps in `valid` ([T, G] tensor; default the batch's valid steps), one
        forward per chunk without gradient in the network's training mode (as the step's forward).
        Its id-dropout draws come from forked generators, so the training's random stream is unchanged."""
        cfg = self.cfg
        dev = self.device
        G, L = batch.G, batch.chunk_len
        nt = lambda a: torch.from_numpy(np.ascontiguousarray(a)).to(dev)  # noqa: E731
        if valid is None:
            valid = nt(batch.valid)
        outcome = _deciding_seat_result(nt(batch.reward), nt(batch.seat))
        cuda = [dev.index if dev.index is not None else torch.cuda.current_device()] if dev.type == "cuda" else []
        se = torch.zeros((), device=dev)
        with torch.random.fork_rng(devices=cuda), torch.no_grad():
            for c in range(batch.chunks):
                x, flat = batch.chunk_inputs(c)
                if x is None:
                    continue
                t0 = c * L
                idx = torch.from_numpy(np.asarray(flat, np.int64) - t0 * G).to(dev)
                val_c = valid[t0:t0 + L].reshape(-1).float()
                out_c = outcome[t0:t0 + L].reshape(-1)
                for rows, xg, _ in _row_groups(x, None, cfg.forward_tokens, cfg.attention_budget):
                    rows_t = idx[torch.from_numpy(rows).to(dev)]
                    with self._autocast():
                        v = self.model(*self._inputs(xg), aux=False)["value"].float()
                    se += ((v - out_c[rows_t]) ** 2 * val_c[rows_t]).sum()
        return float(se) / max(int(valid.sum()), 1)

    @torch.no_grad()
    def _frozen_forwards(self, batch, valid, need, seat, critic, reg_lp):
        """The frozen networks' no-grad forwards over the step's rows trained on (`valid`, [T, G] numpy),
        independent of the chunks: the rows sorted by token count across the whole step and cut into
        forwards by ``forward_tokens`` and ``attention_budget`` (``_size_groups``), each group expanded
        on its own (``batch.row_inputs``) and moved to the device once. Per group the target network's
        value (the omniscient critic's with `critic`), and each regularisation slot k in `need` ({k:
        [T, G] numpy, the rows whose log π was not recorded}; slot 1 skipped while it shares slot 0's
        network) forwarded on its rows of the group, its raw log π written into `reg_lp[k]` [T, G, A]
        (0 at illegal rows). Returns the target's value per flat step t·G + g ([T·G]; 0 at steps not
        trained on)."""
        cfg = self.cfg
        dev = self.device
        T, G, A = batch.T, batch.G, batch.A
        vt = torch.zeros(T * G, device=dev)
        flat = np.asarray(batch.flat, np.int64)
        rows = np.nonzero(valid.reshape(-1)[flat])[0]
        if not len(rows):
            return vt
        n = batch.row_sizes()["n"][rows]
        no = batch.row_sizes("omni")["n"][rows] if critic else None
        fwd = [(k, need[k].reshape(-1)) for k in sorted(need) if not (k == 1 and self.regs[1] is self.regs[0])]
        for g in _size_groups(n, no, cfg.forward_tokens, cfg.attention_budget):
            items = rows[g]
            flat_g = flat[items]
            inputs = self._inputs(batch.row_inputs(items))
            flat_t = torch.from_numpy(flat_g).to(dev)
            omni = self._inputs(batch.row_inputs(items, viewer="omni"))[:8] if critic else None
            with self._autocast():
                tout = self._forward(self.target, inputs, omni, seat.reshape(-1)[flat_t])
            vt[flat_t] = self._value(self.target, tout, critic).float()
            for k, need_k in fwd:
                sel = need_k[flat_g]
                if not sel.any():
                    continue
                if sel.all():               # nothing recorded (local actors): the group's inputs as they are
                    sub, at = inputs, flat_t
                else:
                    pick = torch.from_numpy(np.nonzero(sel)[0]).to(dev)
                    sub, at = [t.index_select(0, pick) for t in inputs], flat_t[pick]
                with self._autocast():
                    rl = self.regs[k].model(*sub, aux=False)["logits"].float()
                rl = torch.log_softmax(rl.masked_fill(~sub[9], -float("inf")), -1)
                reg_lp[k].view(T * G, A)[at] = torch.where(sub[9], rl, torch.zeros_like(rl))
        return vt

    def _iteration_boundary(self):
        """π_m−1,reg ← π_m,reg; π_m,reg ← the target network (unsmoothed), version = the learner step."""
        new = RegPolicy(_frozen(self.target), self.learner_steps, 0.0, 0.0)
        self.regs = [new, self.regs[0]]
        self.reg_updates += 1


def _reg_slots(alpha):
    """The regularisation slots the reward transform reads at mixing weight `alpha`: slot 0
    (π_m,reg) alone from α = 1 on, where slot 1's (π_m−1,reg's) weight 1 − α is 0."""
    return (0,) if alpha >= 1.0 else (0, 1)


def _reg_mix(alpha, lps):
    """α·log π_m,reg + (1 − α)·log π_m−1,reg from `lps`, the log π of ``_reg_slots(alpha)``; from
    α = 1 on, slot 0's log π itself."""
    return lps[0] if alpha >= 1.0 else alpha * lps[0] + (1 - alpha) * lps[1]


def _deciding_seat_result(reward, seat):
    """[T, G]: each step's deciding seat's game result (the batch's rewards summed over time: each
    seat's result sits on its game's last step)."""
    result = reward.sum(0)                                          # [G, 2]
    return torch.where(seat == 0, result[:, 0].unsqueeze(0), result[:, 1].unsqueeze(0))


def trainable_episodes(eps, missing_mu="error", drop_end_reasons=("cap", "quit"), spec_hash=None):
    """(the episodes R-NaD trains on, {reason: count dropped}); see the module docstring. `eps` are
    ``episodes.Episode``s; `spec_hash` (when given) a hash or a set of them (replay.spec_accepted)."""
    if missing_mu not in ("error", "drop"):
        raise ValueError("missing_mu is 'error' or 'drop'")
    kept, dropped = [], {}

    def drop(reason):
        dropped[reason] = dropped.get(reason, 0) + 1

    for ep in eps:
        end = ep.attrs.get("end_reason", "")
        if spec_hash is not None and not spec_accepted(ep, spec_hash):
            drop("spec")
        elif ep.steps == 0:
            drop("empty")
        elif end in drop_end_reasons:
            drop("end_" + end)
        elif not bool(np.asarray(ep.has_mu).all()):
            if missing_mu == "error":
                raise ValueError("%s: %d of %d steps carry no behaviour distribution (R-NaD needs μ at every "
                                 "step; missing_mu='drop' drops such games)"
                                 % (getattr(ep, "path", None) or "episode", int((np.asarray(ep.has_mu) == 0).sum()),
                                    ep.steps))
            drop("no_mu")
        elif bool((np.asarray(ep.chosen) < 0).any()):
            drop("no_row_chosen")
        else:
            kept.append(ep)
    return kept, dropped


TOKEN_KEYS = ("tok_type", "tok_num", "tok_cat", "tok_card", "tok_ability", "tok_mask")


def _trim(x, rows, n, r):
    """Rows `rows` of a padded input dict, its token dimension cut to n and its relations to r."""
    out = {}
    for k, a in x.items():
        if k in TOKEN_KEYS:
            out[k] = a[rows, :n]
        elif k in ("rel", "rel_mask"):
            out[k] = a[rows, :r]
        elif k in ("act_tok", "act_mask"):
            out[k] = a[rows]
    return out


def _size_groups(n, no, max_tokens, max_attention=0):
    """Rows of token counts `n` (and omniscient counts `no`, or None; a row's size is the larger)
    sorted by size and cut into forwards (``batch.forward_groups``): grouped while rows × padded
    tokens stays within `max_tokens` and rows × padded tokens² within `max_attention` (0: no limit).
    A list of row index arrays."""
    key = np.maximum(n, no) if no is not None else n
    order = np.argsort(key, kind="stable")
    return forward_groups(key, order, max_tokens=max_tokens, max_attention=max_attention)


def _row_groups(x, xo, max_tokens, max_attention=0):
    """A chunk's padded inputs (and the omniscient ones, or None) split into forwards of rows of
    similar token counts (``_size_groups``), each group padded only to its own largest decision
    (attention is quadratic in the padded length, and a chunk's decisions vary several-fold).
    Yields (rows, inputs, omni inputs)."""
    n = x["tok_mask"].sum(1)
    r = x["rel_mask"].sum(1)
    no = xo["tok_mask"].sum(1) if xo is not None else n
    ro = xo["rel_mask"].sum(1) if xo is not None else r
    for rows in _size_groups(n, no if xo is not None else None, max_tokens, max_attention):
        xg = _trim(x, rows, padded(int(n[rows].max())), padded(int(r[rows].max())))
        xog = _trim(xo, rows, padded(int(no[rows].max())), padded(int(ro[rows].max()))) if xo is not None else None
        yield rows, xg, xog


def _checkpointed(groups, cfg):
    """Whether a chunk's forwards (`_row_groups`, the seat's inputs and the omniscient critic's) are
    checkpointed: more than ``checkpoint_tokens`` padded tokens or ``attention_budget`` attention
    cells together."""
    tokens = cells = 0
    for _, xg, xog in groups:
        for x in (xg, xog) if xog is not None else (xg,):
            b, n = x["tok_type"].shape
            tokens += b * n
            cells += attention_cells(b, n)
    return tokens > cfg.checkpoint_tokens or cells > cfg.attention_budget


def _inherited_learner_state(sd, positions, model):
    """A learner ``state_dict()`` with `positions` (model.appended_positions) inherited in the online,
    target and regularisation networks and in Adam's moments (in `model`'s parameter order)."""
    if not positions:
        return sd
    names = [k for k, _ in model.named_parameters()]

    def moments(xs):
        by_name = inherit_values(dict(zip(names, xs)), positions, moments=True)
        return [by_name[k] for k in names]

    regs = [r if "state" not in r else dict(r, state=inherit_values(r["state"], positions)) for r in sd["regs"]]
    adam = dict(sd["adam"], m=moments(sd["adam"]["m"]), v=moments(sd["adam"]["v"]))
    return dict(sd, model=inherit_values(sd["model"], positions), target=inherit_values(sd["target"], positions),
                regs=regs, adam=adam)


def _direct_block_added(sd, model):
    """A learner ``state_dict()`` of a plan-input network without the pointer head's direct block, for
    `model` (which has it): Adam's moments get zero entries for the block's parameters at their place in
    `model`'s parameter order, in place of the moment of a keep strength (``pointer.keep_weight``) when
    the state holds one (the networks' own states take the block fresh, the keep rule installed at that
    strength, when loaded: model.PointerHead). Other states as they are."""
    names = [k for k, _ in model.named_parameters()]
    if DIRECT_PARAMS[0] not in names or DIRECT_PARAMS[0] in sd["model"]:
        return sd
    keep = KEEP_WEIGHT in sd["model"]
    if len(sd["adam"]["m"]) != len(names) - len(DIRECT_PARAMS) + (1 if keep else 0):
        return sd
    i = names.index(DIRECT_PARAMS[0])
    params = dict(model.named_parameters())
    zeros = [torch.zeros(params[k].shape) for k in DIRECT_PARAMS]

    def added(xs):
        return list(xs[:i]) + [z.clone() for z in zeros] + list(xs[i + (1 if keep else 0):])
    return dict(sd, adam=dict(sd["adam"], m=added(sd["adam"]["m"]), v=added(sd["adam"]["v"])))


def _load_with_config(path, tables, model_cfg):
    data = torch.load(path, map_location="cpu", weights_only=True)
    sd = checkpoint_state(data["hashes"], data["state_dict"], tables, path)
    cfg = ModelConfig.from_dict({**data["config"], **(model_cfg if isinstance(model_cfg, dict) else
                                                      model_cfg.to_dict())})
    sd = widen_pointer_links(sd, data["config"], cfg, path)
    sd = widen_plan_input(sd, data["config"], cfg, tables.spec, path)
    model = RMNet(cfg, tables)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    bad = [k for k in missing if not k.startswith("critic.")] + list(unexpected)
    if bad:
        raise ValueError("%s: the checkpoint does not fit the model config: %s" % (path, bad[:5]))
    return model
