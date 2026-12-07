"""The learner's network on the network contract (docs/featurizer.md §6).

    cfg = ModelConfig(d=256, layers=4)
    model = RMNet(cfg, tables)                     # tables: spec.load_tables(...)
    out = model(*inputs)                            # dict: logits [B,A], value [B], summary, aux_*
    out = model(*inputs, omni=omni_inputs, seat=seat)   # + critic_value (cfg.omniscient_critic)
    policy = model.inference_module(version=3)     # InferencePolicy: the contract's forward only

**Inputs** are the contract's ten padded tensors (docs/featurizer.md §6; ``batch.pad``):
``tok_type, tok_num, tok_cat, tok_card, tok_ability, tok_mask, rel, rel_mask, act_tok, act_mask``.

**Architecture.** A token is the sum of
- its numeric slots through one linear map over the spec's ``G`` columns (each type's slots scattered
  into its own block of the layout registry, so the map is per type without a per-token weight
  gather);
- its type's embedding and the sum of its categorical slots' embeddings (one table over the global
  categorical id space, id 0 the pad);
- per card slot the card's row (frozen card-table and text-table rows projected, plus a learned
  card-id embedding; during training the id part is replaced, with probability ``id_dropout`` per
  slot, by a learned unknown-card vector; a card no training batch has held, ``card_seen``, reads
  that vector in place of its id row everywhere, so an unseen card plays the path id-dropout
  trains) plus a per-slot vector;
- per ability slot the ability row (frozen ability-table row projected, its parts' projections
  averaged in) plus a per-slot vector.
An entity transformer (pre-LayerNorm, ``layers`` blocks) whose attention adds, per head and layer,
a learned bias for each relation type at (src, dst) and another at (dst, src), scatter-added into
the attention scores; padded tokens are masked as keys. A summary ``g`` (the masked mean and an
attention pool of the real tokens, mixed by an MLP) conditions a pointer head over the menu rows'
tokens (an MLP of the row's token, ``g`` and their product; padded rows -1e9) and the value head
(an MLP of ``g``, tanh).

**Pointer links** (``pointer_links``): the pointer head also reads, per menu row, the final state of
the token its ``menu.source`` relation points to (``src``: the object the row acts with) and of the
token the decision's ``pending.source`` relation points to (``ctx``: the object the decision is
for, the same for every row), each zero when the relation is absent, and their product: its first
layer reads ``[row, g, row·g, src, ctx, src·ctx]``. The link tokens come from ``rel`` /
``rel_mask`` inside the model (``link_tokens``: one scatter and one reduction over the relations,
then two gathers), with the two relation type ids resolved by name from the spec when the model is
built, so the contract's ten inputs are unchanged. ``widen_pointer_links`` turns a network without
the links into one with them computing the same logits and value (the link columns of the head's
first layer zero), the path a run with the flag takes from a checkpoint without it.

**The direct block** (with ``plan_input``): the pointer head adds to every menu row's logit the output
of a small MLP (``direct_fc1``: ``DIRECT_FEATURES`` → ``DIRECT_UNITS``, ReLU, ``direct_fc2``: → 1) over
the row's **raw inputs** (``PointerHead.direct_inputs``): numbers read from the featurized tensors by
fixed index code before any learned weight (the row's mana shortfall and surplus under the plan in
force, the plan token's slots, whether the row acts with the reserved card or is a pass, the turn's
step, whose turn it is, the stack's size and its top object's controller), so encoder drift cannot
silence what it computes, while every one of its weights trains like any other. Every plan feature is
exactly 0 when no plan is in force. Its fresh initialisation (``direct_fresh``: ``direct_fc2`` zero)
adds exactly 0 at every row; ``install_keep`` writes the keep rule into one unit (a row's logit gains
``w ×`` its mana shortfall on the seat's own turn, but at the reserved card's own rows), and
``install_rule`` the hold, release and respond rules into one unit each, exact conjunctions of the raw
inputs (``DIRECT_CONJUNCTIONS``: a row's logit gains ``w`` where the rule's condition holds, exactly 0
elsewhere and at every row of a decision with no plan in force). A plan-input
checkpoint without the block loads with it fresh, or, when it holds a keep strength
``pointer.keep_weight`` (a scalar), with the keep rule installed at that strength
(``PointerHead._load_from_state_dict``).

**Auxiliary heads** (training only, never exported) predict the learner targets from ``g``: the
opponent's hand as a distribution over card ids and each seat's library tops (``library_depth``
positions) as card ids. The card-id heads score
the same card rows the tokens read (a dot product), so they shape the card representation (all but
the unknown-card vector, which they read detached).

**Omniscient critic** (``omniscient_critic``; the plan's open issue 1): a second encoder of the
same design over the omniscient featurization of the same decision, with the deciding seat's
embedding added to every token (the omniscient frame is A-relative), and its own value head
(``critic_value``). It shares the card and ability rows with the policy.

**Cost on the GPU** (the RX 6700 XT, rocBLAS; profiled): a token's
card, ability and slot parts are one ``embedding_bag`` over a per-batch table (``token_table``: per
card slot every card's row plus the slot's vector; under id-dropout a second copy with the
unknown-card vector), its categorical and type parts another (bag gradients rather than one sorted
embedding gradient per table); every layer's relation biases are one gather; with gradients the
scores are one GEMM onto the additive bias (key mask + relation biases), without them (inference, the
R-NaD target network) the key mask rides an extra q·k column (padded to a width of 16) and the
relation biases are added in place; the softmax stays in the scores' precision; the token-wise
linear maps (``Linear``) compute their weight gradient in the orientation rocBLAS tiles well and the
width-1 maps are products and sums; the pointer links add no pass over the scores, only the relation
scatter, two gathers of the final states and a wider first layer in the head. All of it is the same
function as the plain formulation.

Export-friendly: no control flow that depends on the data; gathers, scatter-adds and masks only.
``InferencePolicy`` holds the card and ability rows folded into a buffer (constants of the weights;
each row once, the slot vectors added at lookup) and the four metadata strings; ``export.py`` writes it as TorchScript and AOTInductor ``.pt2``.
"""

import copy
import math
from dataclasses import asdict, dataclass
from typing import Final, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as Fn

from . import spec as S

NEG = -1e9


@dataclass
class ModelConfig:
    d: int = 192              # token width
    heads: int = 4
    layers: int = 4
    ff_mult: int = 4          # feed-forward width = ff_mult * d
    id_dropout: float = 0.1   # probability a card slot's id embedding is replaced by the unknown-card vector
    #                           (the path unseen cards read; docs/rmtrain.md §1.1, a training lever)
    aux_heads: bool = True    # hidden-information heads (training only)
    omniscient_critic: bool = False
    critic_layers: int = 2    # the omniscient critic's encoder depth
    pointer_links: bool = False   # the pointer head reads each row's menu.source and the decision's
    #                               pending.source tokens' final states (PointerHead)
    plan_input: bool = False      # the plan input's tokens (docs/featurizer.md §3.8; tables exported with
    #                               rmfeat --plan): a learned key bias per plan type, layer and head
    #                               (Encoder.plan_key_bias), the plan types out of the summary, the
    #                               pointer head's direct block (PointerHead.direct_fc1 / direct_fc2)

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d):
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


# ── blocks ────────────────────────────────────────────────────────────────────────────────────

class _LinearFn(torch.autograd.Function):
    """y = x Wᵀ + b, its weight gradient computed as whichever of (gᵀ x) and (xᵀ g)ᵀ has the narrow
    side first: rocBLAS picks a tiny-tile kernel for the other orientation when the token count (the
    summed dimension) is large, several times slower. Autocast's casts are made here, once."""

    @staticmethod
    def forward(ctx, x, weight, bias):
        dev = x.device.type
        if torch.is_autocast_enabled(dev):
            dt = torch.get_autocast_dtype(dev)
            x, weight = x.to(dt), weight.to(dt)
            bias = bias.to(dt) if bias is not None else None
        ctx.save_for_backward(x, weight)
        ctx.has_bias = bias is not None
        with torch.autocast(dev, enabled=False):
            return Fn.linear(x, weight, bias)

    @staticmethod
    def backward(ctx, g):
        x, w = ctx.saved_tensors
        g2 = g.reshape(-1, g.shape[-1]).to(x.dtype)
        gx = gw = gb = None
        if ctx.needs_input_grad[0]:
            gx = torch.mm(g2, w).view(x.shape)
        if ctx.needs_input_grad[1]:
            x2 = x.reshape(-1, x.shape[-1])
            gw = torch.mm(x2.t(), g2).t() if w.shape[0] >= w.shape[1] else torch.mm(g2.t(), x2)
        if ctx.has_bias and ctx.needs_input_grad[2]:
            gb = g2.sum(0)
        return gx, gw, gb


class Linear(nn.Linear):
    """``nn.Linear`` (same parameters) whose training-mode backward is ``_LinearFn``'s."""

    def forward(self, x):
        if self.training and not torch.jit.is_scripting():
            return self._train_forward(x)
        return Fn.linear(x, self.weight, self.bias)

    @torch.jit.unused
    def _train_forward(self, x):
        return _LinearFn.apply(x, self.weight, self.bias)


class Layer(nn.Module):
    """A pre-LayerNorm transformer block with per-head relation biases."""

    def __init__(self, d: int, heads: int, ff: int, n_rel: int):
        super().__init__()
        self.heads = heads
        self.dh = d // heads
        self.scale = 1.0 / math.sqrt(self.dh)
        self.ext = (self.dh + 16) // 16 * 16     # the head width plus the key-mask column, padded
        self.n_rel = n_rel
        self.ln1 = nn.LayerNorm(d)
        self.ln2 = nn.LayerNorm(d)
        self.qkv = Linear(d, 3 * d)
        self.out = Linear(d, d)
        self.ff1 = Linear(d, ff)
        self.ff2 = Linear(ff, d)
        # Per relation type a bias per head at (src, dst) (rows 0..n_rel-1) and at (dst, src) (rows n_rel..).
        self.rel_bias = nn.Embedding(2 * max(n_rel, 1), heads)
        nn.init.zeros_(self.rel_bias.weight)

    def forward(self, x, rel_idx, rel_vals, key_bias):
        """`rel_idx` [B, 2R]: the flat score cell (row · N + column) of each relation's bias;
        `rel_vals` [B, 2R, H]: this layer's bias there (0 for a padded relation); `key_bias`
        [B, 1, 1, N] (or per head [B, H, 1, N]): 0 at a real key, MASK at a padded one (plus, with the
        plan input, the plan types' key bias)."""
        b, n, d = x.shape
        h = self.heads
        dh = self.dh
        qkv = self.qkv(self.ln1(x)).view(b, n, 3, h, dh).permute(2, 0, 3, 1, 4)
        r2 = rel_idx.shape[1]
        if torch.is_grad_enabled():
            # Heads folded into the GEMM batch; the scores as one GEMM onto the additive bias (in the
            # scores' precision): the key mask broadcast with the relation biases scatter-added at
            # their cells (into a copy, not a view, so autograd records no slice copy).
            qkv = qkv.reshape(3, b * h, n, dh)
            q, k, v = qkv[0], qkv[1], qkv[2]
            bias = key_bias.to(q.dtype).expand(b, h, n, n).reshape(b * h, n * n)
            bias.scatter_add_(1, rel_idx.repeat_interleave(h, 0),
                              rel_vals.to(q.dtype).permute(0, 2, 1).reshape(b * h, r2))
            att = torch.baddbmm(bias.view(b * h, n, n), q, k.transpose(1, 2), alpha=self.scale)
            # In the scores' precision (the kernel accumulates in f32), not autocast's f32 copy.
            att = torch._softmax(att, -1, False)
            y = torch.bmm(att, v).view(b, h, n, dh)
        else:
            # Without gradients (inference, exports) no pass over the scores but the GEMM's: the key
            # mask through one more q·k dimension (1 · the key's mask value; zero columns pad the width
            # to a multiple of 16, which rocBLAS tiles well), the relation biases added in place.
            q, k, v = qkv[0], qkv[1], qkv[2]
            pad = torch.zeros(b, h, n, self.ext - dh - 1, dtype=q.dtype, device=q.device)
            qa = torch.cat([q * self.scale, torch.ones_like(q[:, :, :, :1]), pad], -1)
            ka = torch.cat([k, key_bias.to(k.dtype).reshape(b, -1, n, 1).expand(b, h, n, 1), pad], -1)
            att = torch.matmul(qa, ka.transpose(-1, -2))
            att.view(b, h, n * n).scatter_add_(2, rel_idx.unsqueeze(1).expand(b, h, r2),
                                               rel_vals.to(att.dtype).permute(0, 2, 1))
            att = torch._softmax(att, -1, False)
            y = torch.matmul(att, v)
        y = y.transpose(1, 2).reshape(b, n, d)
        x = x + self.out(y)
        return x + self.ff2(Fn.gelu(self.ff1(self.ln2(x))))


class TokenEmbed(nn.Module):
    """A token's numeric, type and categorical parts (the card and ability parts come gathered)."""

    def __init__(self, spec, d: int):
        super().__init__()
        offsets, counts = spec.numeric_layout()
        self.G = int(spec.G)
        self.F = spec.F
        self.cat_size = int(spec.categorical_size)
        self.register_buffer("num_offset", torch.tensor(offsets, dtype=torch.int64), persistent=False)
        self.register_buffer("num_count", torch.tensor(counts, dtype=torch.int64), persistent=False)
        self.register_buffer("slot", torch.arange(spec.F, dtype=torch.int64), persistent=False)
        self.num_proj = Linear(self.G, d, bias=False)
        self.type_emb = nn.Embedding(spec.n_types, d)
        self.cat_emb = nn.Embedding(spec.categorical_size, d, padding_idx=0)
        nn.init.normal_(self.num_proj.weight, std=1.0 / math.sqrt(8.0))
        nn.init.normal_(self.type_emb.weight, std=0.5)
        nn.init.normal_(self.cat_emb.weight, std=0.5)
        with torch.no_grad():
            self.cat_emb.weight[0].zero_()

    def forward(self, tok_type, tok_num, tok_cat):
        b, n = tok_type.shape
        # Each token's numeric slots scattered into its type's columns of a [B, N, G + 1] row (the
        # last column takes the slots a type does not use, always 0, and is dropped).
        col = self.num_offset[tok_type].unsqueeze(-1) + self.slot
        used = self.slot < self.num_count[tok_type].unsqueeze(-1)
        col = torch.where(used, col, torch.full_like(col, self.G))
        dense = torch.zeros(b, n, self.G + 1, dtype=tok_num.dtype, device=tok_num.device)
        dense = dense.scatter_add(2, col, tok_num)
        x = self.num_proj(dense[:, :, :self.G])
        # The categorical slots' rows and the type's row in one bag (id 0, the pad, skipped).
        table = torch.cat([self.cat_emb.weight, self.type_emb.weight], 0)
        idx = torch.cat([tok_cat, (tok_type + self.cat_size).unsqueeze(-1)], 2).view(b * n, -1)
        return x + Fn.embedding_bag(idx, table, mode="sum", padding_idx=0).view(b, n, -1)


KEY_MASK = -30000.0     # a padded key's score bias: its attention weight is exactly 0
PLAN_KEY_CLOSED = KEY_MASK   # widen_plan_input's plan key bias: the plan tokens attended to by no token


class Encoder(nn.Module):
    """Token embedding + the entity transformer: [B, N, d] token states.

    **The plan input** (`plan_types`: the spec's plan and plan-option type ids; ``ModelConfig.plan_input``):
    ``plan_key_bias`` [len(plan_types), layers, heads] is added, per layer and head, to the attention
    score of every key of a plan type (0 at initialisation: attended like any token), and the plan types
    are left out of the summary (``summary_mask``). At ``PLAN_KEY_CLOSED`` (``widen_plan_input``) a plan
    token's attention weight is exactly 0 in every row, so no other token's state, the summary or the
    value depend on it: a network widened from one without the plan input computes, at every decision,
    what it computed without the plan tokens. A closed key gets no gradient (its weight is 0), so only
    an edit opens it."""

    def __init__(self, spec, d: int, heads: int, layers: int, ff: int, plan_types: Tuple[int, ...] = ()):
        super().__init__()
        self.embed = TokenEmbed(spec, d)
        self.n_rel = spec.n_rel
        self.heads = heads
        self.layers = nn.ModuleList([Layer(d, heads, ff, spec.n_rel) for _ in range(layers)])
        self.ln_f = nn.LayerNorm(d)
        self.plan_on = len(plan_types) > 0
        slot = torch.full((spec.n_types,), -1, dtype=torch.int64)
        for i, t in enumerate(plan_types):
            slot[int(t)] = i
        # Per token type id its plan type's row of plan_key_bias, -1 for any other type.
        self.register_buffer("plan_slot", slot, persistent=False)
        if self.plan_on:
            self.plan_key_bias = nn.Parameter(torch.zeros(len(plan_types), layers, heads))
        else:
            self.register_buffer("plan_key_bias", torch.zeros(0, layers, heads), persistent=False)

    def key_biases(self, tok_type, tok_mask, dtype: torch.dtype = torch.float32) -> List[torch.Tensor]:
        """Per layer the additive key bias of its attention scores: [B, 1, 1, N] (``KEY_MASK`` at a
        padded key, 0 at a real one), or with the plan input [B, H, 1, N] (plus a plan type's
        ``plan_key_bias`` at its tokens)."""
        b, n = tok_type.shape
        key_bias = ((~tok_mask).to(dtype) * -30000.0).view(b, 1, 1, n)      # KEY_MASK
        out: List[torch.Tensor] = []
        if not self.plan_on:
            for _ in self.layers:
                out.append(key_bias)
            return out
        slot = self.plan_slot[tok_type]                                        # [B, N]
        rows = torch.cat([self.plan_key_bias, torch.zeros_like(self.plan_key_bias[:1])], 0)
        per = rows.to(dtype)[torch.where(slot >= 0, slot, torch.full_like(slot, rows.shape[0] - 1))]   # [B, N, L, H]
        i = 0
        for _ in self.layers:
            out.append(key_bias + per[:, :, i, :].permute(0, 2, 1).unsqueeze(2))
            i += 1
        return out

    def summary_mask(self, tok_type, tok_mask):
        """The tokens the summary pools: the real ones, but for the plan types with the plan input."""
        if not self.plan_on:
            return tok_mask
        return tok_mask & (self.plan_slot[tok_type] < 0)

    def forward(self, tok_type, tok_num, tok_cat, tok_mask, rel, rel_mask, extra):
        """`extra` [B, N, d]: the gathered card and ability parts (plus anything else per token)."""
        x = self.embed(tok_type, tok_num, tok_cat) + extra
        x = x * tok_mask.to(x.dtype).unsqueeze(-1)
        b, n = tok_type.shape
        src = rel[:, :, 0]
        dst = rel[:, :, 1]
        rel_type = rel[:, :, 2]
        # Each relation's bias row at (src, dst) and its reverse row at (dst, src), every layer's at
        # once from the layers' bias tables side by side (zero for a padded relation).
        rel_idx = torch.cat([src * n + dst, dst * n + src], 1)
        rows = torch.cat([rel_type, rel_type + self.n_rel], 1)
        tables: List[torch.Tensor] = []
        for layer in self.layers:
            tables.append(layer.rel_bias.weight)
        rel_vals = Fn.embedding(rows, torch.cat(tables, 1)) * rel_mask.repeat(1, 2).unsqueeze(-1).to(x.dtype)
        key_bias = self.key_biases(tok_type, tok_mask, x.dtype)
        h = self.heads
        i = 0
        for layer in self.layers:
            x = layer(x, rel_idx, rel_vals[:, :, i * h:(i + 1) * h], key_bias[i])
            i += 1
        return self.ln_f(x)


class Summary(nn.Module):
    """g [B, d]: the masked mean and an attention pool of the real tokens, mixed by an MLP."""

    def __init__(self, d: int):
        super().__init__()
        self.score = nn.Linear(d, 1)
        self.mix = Linear(2 * d, d)

    def forward(self, x, tok_mask):
        w = tok_mask.to(x.dtype).unsqueeze(-1)
        mean = (x * w).sum(1) / w.sum(1).clamp(min=1.0)
        # The width-1 linear maps as products and sums (a GEMM with one output column tiles badly).
        s = (x * self.score.weight[0].to(x.dtype)).sum(-1, keepdim=True) + self.score.bias + (1.0 - w) * -1e9
        pool = (torch.softmax(s, dim=1) * x).sum(1)
        return Fn.gelu(self.mix(torch.cat([mean, pool], -1)))


class PointerHead(nn.Module):
    """Logits [B, A] over the menu rows' tokens, conditioned on g; padded rows NEG.

    A row's first layer (``fc1``) reads ``[row, g, row·g]``: the row token's final state, the summary
    and their product. With `links` (the spec's ``menu.source`` and ``pending.source`` relation type
    ids, ``link_relation_types``; ``ModelConfig.pointer_links``) it reads ``[row, g, row·g, src, ctx,
    src·ctx]``: ``src`` the final state of the token the row's ``menu.source`` relation points to,
    ``ctx`` that of the token the decision's ``pending.source`` relation points to (the same for every
    row), each zero where there is none (``link_tokens``, ``linked_states``). The three link blocks
    follow the first three in ``fc1``'s columns, so a head without links is the head with links whose
    link columns are zero (``widen_pointer_links``).

    With `direct` (``direct_slots``: where the raw inputs sit in the spec; ``ModelConfig.plan_input``)
    every row's logit gains the direct block's output (``direct_term``; the module docstring):
    ``direct_fc1`` [``DIRECT_UNITS``, len(``DIRECT_FEATURES``)] over the row's raw inputs
    (``direct_inputs``), ReLU, ``direct_fc2`` [1, ``DIRECT_UNITS``], computed in f32. A new head has
    the fresh block (``direct_fresh``: output 0 at every row); a state without the block loads with it
    fresh, a state with a keep strength ``keep_weight`` (a scalar) with the keep rule installed at it
    (``install_keep``)."""

    direct_on: Final[bool]

    def __init__(self, d: int, links: Tuple[int, int] = (-1, -1), direct: dict = None):
        super().__init__()
        self.links = links[0] >= 0
        self.row_rel = int(links[0])
        self.ctx_rel = int(links[1])
        self.fc1 = Linear((6 if self.links else 3) * d, d)
        self.fc2 = nn.Linear(d, 1)
        self.direct_on = direct is not None
        s = direct if direct is not None else {k: -1 for k in DIRECT_SLOT_KEYS}
        self.d_menu_type, self.d_margin, self.d_category_col, self.d_pass_id = (
            int(s["menu_type"]), int(s["margin"]), int(s["category_col"]), int(s["pass_id"]))
        self.d_plan_type, self.d_own, self.d_age = int(s["plan_type"]), int(s["own_turn"]), int(s["age"])
        self.d_source_rel, self.d_card_rel = int(s["source_rel"]), int(s["card_rel"])
        self.d_turn_type, self.d_step_col, self.d_active_col, self.d_self_id = (
            int(s["turn_type"]), int(s["step_col"]), int(s["active_col"]), int(s["self_id"]))
        self.d_stack_type, self.d_pos, self.d_pos_none, self.d_controller_col, self.d_opp_id = (
            int(s["stack_type"]), int(s["pos"]), int(s["pos_none"]), int(s["controller_col"]), int(s["opp_id"]))
        # The categorical ids of DIRECT_STEPS' values in the turn token's step slot.
        steps = [int(s["step_first"]) + i for i in s["step_index"]] if direct is not None else []
        self.register_buffer("d_step_ids", torch.tensor(steps, dtype=torch.int64), persistent=False)
        if self.direct_on:
            fresh = direct_fresh()
            self.direct_fc1 = nn.Linear(len(DIRECT_FEATURES), DIRECT_UNITS)
            self.direct_fc2 = nn.Linear(DIRECT_UNITS, 1)
            with torch.no_grad():
                for k, v in fresh.items():
                    self.get_parameter(k).copy_(v)

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys,
                              error_msgs):
        # A plan-input state without the direct block: the block fresh, with the keep rule installed at
        # the state's keep strength when it holds one.
        if self.direct_on and prefix + "direct_fc1.weight" not in state_dict:
            keep = state_dict.pop(prefix + "keep_weight", None)
            for k, v in direct_state(keep).items():
                state_dict[prefix + k] = v
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys,
                                      error_msgs)

    def direct_inputs(self, tok_type, tok_num, tok_cat, tok_mask, act_tok, act_mask, rel, rel_mask):
        """[B, A, len(DIRECT_FEATURES)] f32: per menu row its raw inputs, in ``DIRECT_FEATURES``' order
        (that list's comments say what each is); 0 at padded rows."""
        b, a = act_tok.shape
        n = tok_type.shape[1]
        row_type = tok_type.gather(1, act_tok)
        menu = ((row_type == self.d_menu_type) & act_mask).float()
        plan_tok = (tok_type == self.d_plan_type) & tok_mask
        plan = plan_tok.any(1).float()                                                        # [B]
        own = (tok_num[:, :, self.d_own].float() * plan_tok.float()).amax(1)
        age = (tok_num[:, :, self.d_age].float() * plan_tok.float()).amax(1)
        v = tok_num[:, :, self.d_margin].gather(1, act_tok).float()
        on_plan = menu * plan.unsqueeze(1)
        short = torch.expm1(torch.relu(-v)) * on_plan
        surplus = torch.expm1(torch.relu(v)) * on_plan
        src, reserved = link_tokens(act_tok, act_mask, rel, rel_mask, n, self.d_source_rel, self.d_card_rel)
        casts = ((src >= 0) & (src == reserved.unsqueeze(1))).float() * plan.unsqueeze(1)
        is_pass = (tok_cat[:, :, self.d_category_col].gather(1, act_tok) == self.d_pass_id).float() * menu
        turn_tok = (tok_type == self.d_turn_type) & tok_mask
        step = ((tok_cat[:, :, self.d_step_col].unsqueeze(-1) == self.d_step_ids) &
                turn_tok.unsqueeze(-1)).any(1).float()                                        # [B, steps]
        active = ((tok_cat[:, :, self.d_active_col] == self.d_self_id) & turn_tok).any(1).float()
        stack_tok = (tok_type == self.d_stack_type) & tok_mask
        size = stack_tok.sum(1).float()
        top_opp = (stack_tok & (tok_num[:, :, self.d_pos] == 0) & (tok_num[:, :, self.d_pos_none] == 0) &
                   (tok_cat[:, :, self.d_controller_col] == self.d_opp_id)).any(1).float()
        per_row = torch.stack([short, surplus, casts, is_pass], -1)                          # [B, A, 4]
        per_dec = torch.cat([torch.stack([plan, own * plan, age * plan], -1), step,
                             torch.stack([active, (size == 0).float(), torch.log1p(size), top_opp], -1)], -1)
        out = torch.cat([per_row[:, :, :2], per_dec[:, :3].unsqueeze(1).expand(b, a, 3), per_row[:, :, 2:],
                         per_dec[:, 3:].unsqueeze(1).expand(b, a, per_dec.shape[1] - 3)], -1)
        return out * act_mask.float().unsqueeze(-1)

    def direct_term(self, tok_type, tok_num, tok_cat, tok_mask, act_tok, act_mask, rel, rel_mask):
        """[B, A] f32: the direct block's output at each row (the hidden units ``direct_hidden``); zeros
        in a head without the block."""
        if not self.direct_on:
            return torch.zeros(act_tok.shape, dtype=torch.float32, device=act_tok.device)
        h = self.direct_hidden(tok_type, tok_num, tok_cat, tok_mask, act_tok, act_mask, rel, rel_mask)
        return (h * self.direct_fc2.weight[0].float()).sum(-1) + self.direct_fc2.bias.float()

    def direct_hidden(self, tok_type, tok_num, tok_cat, tok_mask, act_tok, act_mask, rel, rel_mask):
        """[B, A, DIRECT_UNITS] f32: the direct block's hidden units (ReLU of ``direct_fc1``) at each row,
        computed with elementwise products so autocast keeps them in f32."""
        return self.direct_units(self.direct_inputs(tok_type, tok_num, tok_cat, tok_mask, act_tok, act_mask, rel,
                                                    rel_mask))

    def direct_units(self, f):
        """[..., DIRECT_UNITS] f32: the direct block's hidden units over raw inputs `f`
        ([..., len(``DIRECT_FEATURES``)])."""
        pre = (f.unsqueeze(-2) * self.direct_fc1.weight.float()).sum(-1) + self.direct_fc1.bias.float()
        return torch.relu(pre)

    def forward(self, x, g, act_tok, act_mask, rel, rel_mask, tok_type, tok_num, tok_cat, tok_mask):
        b, a = act_tok.shape
        d = x.shape[2]
        acts = x.gather(1, act_tok.unsqueeze(-1).expand(b, a, d))
        ge = g.unsqueeze(1).expand(b, a, d)
        parts = [acts, ge, acts * ge]
        if self.links:
            row, ctx = link_tokens(act_tok, act_mask, rel, rel_mask, x.shape[1], self.row_rel, self.ctx_rel)
            src = linked_states(x, row)
            cx = linked_states(x, ctx.unsqueeze(1)).expand(b, a, d)
            parts.append(src)
            parts.append(cx)
            parts.append(src * cx)
        hid = Fn.gelu(self.fc1(torch.cat(parts, -1)))
        logits = (hid * self.fc2.weight[0].to(hid.dtype)).sum(-1, dtype=torch.float32) + self.fc2.bias.float()
        if self.direct_on:
            logits = logits + self.direct_term(tok_type, tok_num, tok_cat, tok_mask, act_tok, act_mask, rel, rel_mask)
        return torch.where(act_mask, logits, torch.full_like(logits, -1e9))


# The direct block's raw inputs, in its first layer's column order (PointerHead.direct_inputs). Each is
# a plain number per menu row, read by fixed index code from the featurized tensors:
DIRECT_STEPS = ("UNTAP", "UPKEEP", "DRAW", "FIRST_MAIN", "BEGIN_COMBAT", "DECLARE_ATTACKERS", "DECLARE_BLOCKERS",
                "FIRST_STRIKE_DAMAGE", "COMBAT_DAMAGE", "END_OF_COMBAT", "SECOND_MAIN", "END_STEP", "CLEANUP")
DIRECT_FEATURES = (
    "shortfall",       # expm1(relu(-menu.reserve_margin)): the row's mana shortfall under the plan, margin points
    "surplus",         # expm1(relu(+menu.reserve_margin)): the mana the row leaves beyond the reserve
    "plan",            # 1 when a plan is in force (a plan token)
    "plan_own_turn",   # the plan token's own_turn slot
    "plan_age",        # the plan token's age slot (log1p of the decisions since the plan was made)
    "casts_reserved",  # the row's menu.source is the token plan.card points to: it acts with the reserved card
    "pass",            # the row's menu.category is PASS_PRIORITY
) + tuple("step:" + s for s in DIRECT_STEPS) + (   # the turn token's step, one-hot
    "own_turn",        # the turn token's active_rel is the seat
    "stack_empty",     # no stack token
    "stack_size",      # log1p of the number of stack tokens
    "stack_top_opp",   # the top stack object (pos 0) is the opponent's (controller_rel)
)
# The plan features: exactly 0 at every row of a decision with no plan in force.
DIRECT_PLAN_FEATURES = ("shortfall", "surplus", "plan", "plan_own_turn", "plan_age", "casts_reserved")
DIRECT_UNITS = 16
DIRECT_SLOT_KEYS = ("menu_type", "margin", "category_col", "pass_id", "plan_type", "own_turn", "age", "source_rel",
                    "card_rel", "turn_type", "step_col", "step_first", "step_index", "active_col", "self_id",
                    "stack_type", "pos", "pos_none", "controller_col", "opp_id")
DIRECT_SEED = 0x5eed
# The keep rule's unit (install_keep) and its gate margin, above any shortfall (the margin is clipped
# to ±3, docs/featurizer.md §3.8).
KEEP_UNIT = 0
KEEP_GATE = 8.0
# The conjunction rules (install_rule): per rule its unit, the raw inputs that must be 1 and those that
# must be 0. Every one includes casts_reserved, so each is exactly 0 with no plan in force.
DIRECT_CONJUNCTIONS = {
    "hold": (1, ("plan_own_turn", "casts_reserved", "stack_empty"), ()),      # own turn, empty stack
    "release": (2, ("casts_reserved", "step:END_STEP"), ("own_turn",)),       # the opponent's end step
    "respond": (3, ("casts_reserved", "stack_top_opp"), ()),                  # over an opponent's object
}
DIRECT_RULE_UNITS = dict({"keep": KEEP_UNIT}, **{k: v[0] for k, v in DIRECT_CONJUNCTIONS.items()})


def direct_fresh():
    """The direct block's fresh initialisation ({``direct_fc1.weight``, ``direct_fc1.bias``,
    ``direct_fc2.weight``, ``direct_fc2.bias``}, f32 on the CPU): ``direct_fc1`` drawn as ``nn.Linear``
    draws it (uniform within ±1/√fan-in) from a generator seeded with ``DIRECT_SEED``, so every network
    (a learner's model, target and regularisation networks) starts with the same one; ``direct_fc2``
    zero, so the block adds exactly 0 at every row."""
    gen = torch.Generator().manual_seed(DIRECT_SEED)
    f, k = len(DIRECT_FEATURES), DIRECT_UNITS
    bound = 1.0 / math.sqrt(f)
    return {"direct_fc1.weight": (torch.rand(k, f, generator=gen) * 2 - 1) * bound,
            "direct_fc1.bias": (torch.rand(k, generator=gen) * 2 - 1) * bound,
            "direct_fc2.weight": torch.zeros(1, k), "direct_fc2.bias": torch.zeros(1)}


def direct_state(keep=None):
    """The direct block's four tensors for a plan-input state without them: fresh (``direct_fresh``), the
    keep rule installed at `keep` (a keep strength, ``pointer.keep_weight``'s value) when given."""
    block = direct_fresh()
    if keep is not None:
        install_keep(block, float(keep))
    return block


def direct_rule_pattern(name: str):
    """({raw input: first-layer weight}, bias) of rule `name`'s unit as its installer writes it (the inputs
    not named 0): ``keep`` (``install_keep``) or a conjunction of ``DIRECT_CONJUNCTIONS``: +1 on each input
    that must be 1, −1 on each that must be 0, bias 1 − (the number that must be 1). Over inputs in {0, 1}
    a conjunction's pre-activation is an integer, 1 exactly where the condition holds and at most 0
    elsewhere, so its ReLU is the condition's indicator."""
    if name == "keep":
        return {"shortfall": 1.0, "plan_own_turn": KEEP_GATE, "casts_reserved": -KEEP_GATE}, -KEEP_GATE
    _, pos, neg = DIRECT_CONJUNCTIONS[name]
    return dict({k: 1.0 for k in pos}, **{k: -1.0 for k in neg}), 1.0 - len(pos)


def install_direct_unit(block, unit: int, row: dict, bias: float, weight: float):
    """Writes one hidden unit of `block` (a dict of the direct block's four tensors by ``direct_fc*`` name,
    changed in place): its ``direct_fc1`` row `row` ({raw input: weight}, the others 0), its bias `bias`,
    its output weight `weight`."""
    names = DIRECT_FEATURES
    w1 = torch.zeros(len(names), dtype=block["direct_fc1.weight"].dtype)
    for k, v in row.items():
        w1[names.index(k)] = float(v)
    with torch.no_grad():
        block["direct_fc1.weight"][unit] = w1.to(block["direct_fc1.weight"].device)
        block["direct_fc1.bias"][unit] = float(bias)
        block["direct_fc2.weight"][0, unit] = float(weight)
    return block


def install_keep(block, weight: float, unit: int = KEEP_UNIT):
    """Writes the keep rule at strength `weight` into hidden unit `unit` of `block` (``install_direct_unit``):
    the unit is relu(shortfall − G·(1 − plan_own_turn) − G·casts_reserved), G = ``KEEP_GATE``, its output
    weight `weight`. The row's logit gains `weight` × its mana shortfall on the seat's own turn while a plan
    is in force, 0 at the reserved card's own rows (its margin counts the card's mana twice) and at every
    row of a decision without a plan."""
    row, bias = direct_rule_pattern("keep")
    return install_direct_unit(block, unit, row, bias, weight)


def install_rule(block, name: str, weight: float):
    """Writes conjunction rule `name` of ``DIRECT_CONJUNCTIONS`` at strength `weight` into its unit of
    `block` (``direct_rule_pattern``, ``install_direct_unit``): a row's logit gains `weight` where the
    rule's condition holds and exactly 0 elsewhere, at every row of a decision without a plan included.
    hold: the row acts with the reserved card on the seat's own turn with an empty stack; release: it acts
    with it in the opponent's end step; respond: it acts with it while the stack's top object is the
    opponent's."""
    row, bias = direct_rule_pattern(name)
    return install_direct_unit(block, DIRECT_CONJUNCTIONS[name][0], row, bias, weight)


def direct_block(head):
    """{name: parameter} of `head`'s (a PointerHead with the block) direct block, as ``install_keep``
    takes it."""
    return {"direct_fc1.weight": head.direct_fc1.weight, "direct_fc1.bias": head.direct_fc1.bias,
            "direct_fc2.weight": head.direct_fc2.weight, "direct_fc2.bias": head.direct_fc2.bias}


def direct_slots(spec):
    """Where the direct block's raw inputs sit in `spec` (a plan spec), by name: the menu type, its
    ``reserve_margin`` slot and ``category`` categorical column with PASS_PRIORITY's id; the plan type,
    its ``own_turn`` and ``age`` slots; the menu.source and plan.card relation type ids; the turn type,
    its ``step`` column with the step enum's first value id and ``DIRECT_STEPS``' indices in it, its
    ``active_rel`` column with the self id; the stack type, its ``pos`` and ``pos:none`` slots, its
    ``controller_rel`` column with the opponent id. ValueError when the spec has no plan input or any of
    them is missing."""
    if not spec.plan:
        raise ValueError("plan_input: the spec has no plan input (export the tables with rmfeat --plan)")

    def typ(name):
        if name not in spec.type_ids:
            raise ValueError("plan_input: the spec has no %s token type" % name)
        return spec.type_by_id[spec.type_ids[name]]

    def num(t, slot):
        at = [s["at"] for s in t["numeric"] if s["name"] == slot]
        if len(at) != 1:
            raise ValueError("plan_input: the spec's %s type has no single %s slot" % (t["name"], slot))
        return int(at[0])

    def cat(t, slot):
        c = [s for s in t["categorical"] if s["name"] == slot]
        if len(c) != 1:
            raise ValueError("plan_input: the spec's %s type has no single %s categorical slot" % (t["name"], slot))
        return int(c[0]["col"]), int(c[0]["offset"]) + 1      # the column, its first value's id

    def value(enum, v):
        vals = spec.enum_values(enum) or []
        if v not in vals:
            raise ValueError("plan_input: the spec's %s enum has no %s" % (enum, v))
        return vals.index(v)

    rels = {}
    for r in spec.doc.get("relation_types", []):
        rels.setdefault((r["table"], r["column"]), []).append(int(r["id"]))

    def rel(table, column):
        if len(rels.get((table, column), [])) != 1:
            raise ValueError("plan_input: the spec has no single %s.%s relation type" % (table, column))
        return rels[(table, column)][0]

    m = spec.plan["margin"]
    menu, plan = typ(m["type"]), typ(spec.plan["plan_type"])
    turn, stack = typ("turn"), typ("stack")
    category_col, category_first = cat(menu, "category")
    step_col, step_first = cat(turn, "step")
    active_col, rel_first = cat(turn, "active_rel")
    controller_col, ctl_first = cat(stack, "controller_rel")
    # A player-rel slot's values: none, self, opponent (docs/featurizer.md §3.2).
    return {"menu_type": int(menu["id"]), "margin": num(menu, m["slot"]), "category_col": category_col,
            "pass_id": category_first + value("action_category", "PASS_PRIORITY"),
            "plan_type": int(plan["id"]), "own_turn": num(plan, "own_turn"), "age": num(plan, "age"),
            "source_rel": rel(m["type"], "source"), "card_rel": rel(spec.plan["plan_type"], "card"),
            "turn_type": int(turn["id"]), "step_col": step_col, "step_first": step_first,
            "step_index": [value("step", s) for s in DIRECT_STEPS], "active_col": active_col,
            "self_id": rel_first + 1, "stack_type": int(stack["id"]), "pos": num(stack, "pos"),
            "pos_none": num(stack, "pos:none"), "controller_col": controller_col, "opp_id": ctl_first + 2}


def link_tokens(act_tok, act_mask, rel, rel_mask, n: int, row_rel: int, ctx_rel: int):
    """(row [B, A], ctx [B]): per menu row the token its relation of type `row_rel` (``menu.source``)
    points to, and per decision the token a relation of type `ctx_rel` (``pending.source``) points to;
    -1 where there is none, at padded rows (`act_mask` false) and from padded relations (`rel_mask`
    false). `rel` rows are (src token, dst token, type); `n` the padded token count. Per token the
    largest linked token + 1 is scattered (an ``amax`` over a zero row: a token has at most one such
    relation, the largest kept otherwise), then gathered at the rows' tokens; ``ctx`` is the largest
    over the decision's relations."""
    b = act_tok.shape[0]
    src, dst, typ = rel[:, :, 0], rel[:, :, 1], rel[:, :, 2]
    zero = torch.zeros_like(dst)
    to = dst + 1
    on_row = rel_mask & (typ == row_rel)
    per_tok = torch.zeros(b, n, dtype=dst.dtype, device=dst.device).scatter_reduce(
        1, torch.where(on_row, src, zero), torch.where(on_row, to, zero), "amax")
    row = torch.where(act_mask, per_tok.gather(1, act_tok), torch.zeros_like(act_tok)) - 1
    ctx = torch.where(rel_mask & (typ == ctx_rel), to, zero).amax(1) - 1
    return row, ctx


def linked_states(x, idx):
    """[B, M, d]: the rows of `x` [B, N, d] at the token indices `idx` [B, M], zero where `idx` is -1."""
    b, m = idx.shape
    d = x.shape[2]
    got = x.gather(1, idx.clamp(min=0).unsqueeze(-1).expand(b, m, d))
    return got * (idx >= 0).to(x.dtype).unsqueeze(-1)


LINK_RELATIONS = (("menu", "source"), ("pending", "source"))


def link_relation_types(spec):
    """(menu.source, pending.source): the spec's relation type ids of ``LINK_RELATIONS``, by
    (table, column) from ``relation_types``; ValueError when either is missing or ambiguous."""
    ids = {}
    for r in spec.doc.get("relation_types", []):
        ids.setdefault((r["table"], r["column"]), []).append(int(r["id"]))
    bad = ["%s.%s" % k for k in LINK_RELATIONS if len(ids.get(k, [])) != 1]
    if bad:
        raise ValueError("pointer_links: the spec has no single %s relation type" % " / ".join(bad))
    return ids[LINK_RELATIONS[0]][0], ids[LINK_RELATIONS[1]][0]


def plan_types(spec):
    """(plan, plan_option): the spec's plan input token type ids (docs/featurizer.md §3.8), by name from
    its ``plan`` key; ValueError when the spec has none (tables exported without ``rmfeat --plan``)."""
    if not spec.plan_types:
        raise ValueError("plan_input: the spec has no plan input (export the tables with rmfeat --plan)")
    return spec.plan_types


class ValueHead(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.fc1 = nn.Linear(d, d)
        self.fc2 = nn.Linear(d, 1)

    def forward(self, g):
        return torch.tanh(self.fc2(Fn.gelu(self.fc1(g)))).squeeze(-1)


def gather_tokens(card_idx, tok_card, tok_ability, table, card_rows: int, n_abilities: int):
    """[B, N, d]: per token the sum over its present card slots of the card's row plus the slot's
    vector, and over its present ability slots of the ability's row plus the slot's vector, as one
    bag over `table` (``CardRows.token_table``: per card slot `card_rows` rows, then per ability slot
    `n_abilities` rows, a zero row last). `card_idx` is each card slot's row (`tok_card`, or a
    substitute row), read where `tok_card` ≥ 0; a -1 slot adds nothing."""
    b, n, k = tok_card.shape
    q = tok_ability.shape[2]
    pad = table.shape[0] - 1
    card_off = torch.arange(k, dtype=tok_card.dtype, device=tok_card.device) * card_rows
    ability_off = torch.arange(q, dtype=tok_ability.dtype, device=tok_ability.device) * n_abilities + k * card_rows
    idx = torch.cat([torch.where(tok_card >= 0, card_idx + card_off, torch.full_like(tok_card, pad)),
                     torch.where(tok_ability >= 0, tok_ability + ability_off, torch.full_like(tok_ability, pad))], 2)
    return Fn.embedding_bag(idx.view(b * n, -1), table, mode="sum", padding_idx=pad).view(b, n, -1)


# ── the learner's model ──────────────────────────────────────────────────────────────────────

class CardRows(nn.Module):
    """The frozen card / text / ability / part tables and their learned projections.

    **Seen cards** (docs/rmtrain.md §1.1). ``card_seen`` [n_cards] (bool, saved in the
    state_dict) marks the card ids some training batch has held (``mark_seen``, called by the
    training loops on each batch before its forward). A seen card's id part is its ``card_id`` row;
    an unseen card's is ``unknown_id``, the vector id-dropout trains, in the training rows, the aux
    heads' rows and the exports' folded rows alike. A card's first marking copies ``unknown_id`` into
    its id row, so it goes on from the path it played unseen; until then its row is zero (never
    read). A state_dict without ``card_seen`` (a network made before the mask) is refused: such a
    network read every id row as a card's, and its rows do not tell which cards it trained on (the aux
    heads' softmax moved all of them), so neither "all seen" nor "none seen" is its function;
    ``set_seen`` (the migration, docs/rmtrain.md §1.2) or ``load_checkpoint(seen=...)`` states its seen set."""

    def __init__(self, tables, d: int):
        super().__init__()
        t = tables
        self.n_cards = t.card.shape[0]          # N_CARD_TYPES + 1; the last row is the none row
        self.n_abilities = t.ability.shape[0]   # + 1 zero row for -1
        self.register_buffer("card_table", torch.from_numpy(t.card.copy()), persistent=False)
        self.register_buffer("text_table", torch.from_numpy(t.text.copy()), persistent=False)
        self.register_buffer("ability_table", torch.from_numpy(t.ability.copy()), persistent=False)
        self.register_buffer("part_table", torch.from_numpy(t.part.copy()), persistent=False)
        self.register_buffer("part_ability", torch.from_numpy(t.part_ability.copy()), persistent=False)
        real = torch.ones(self.n_cards, 1)
        real[-1] = 0.0
        self.register_buffer("card_real", real, persistent=False)
        part_n = torch.zeros(self.n_abilities, 1).index_add(0, self.part_ability, torch.ones(t.part.shape[0], 1))
        self.register_buffer("part_n", part_n.clamp(min=1.0), persistent=False)
        self.card_proj = nn.Linear(t.card.shape[1], d)
        self.text_proj = nn.Linear(t.text.shape[1], d)
        self.card_id = nn.Embedding(self.n_cards, d)
        nn.init.zeros_(self.card_id.weight)
        self.unknown_id = nn.Parameter(torch.zeros(d))
        self.register_buffer("card_seen", torch.zeros(self.n_cards, dtype=torch.bool))
        self.ability_proj = nn.Linear(t.ability.shape[1], d)
        self.part_proj = nn.Linear(t.part.shape[1], d)
        self.card_slot = nn.Parameter(torch.randn(max(t.spec.K, 1), d) * 0.1)
        self.ability_slot = nn.Parameter(torch.randn(max(t.spec.Q, 1), d) * 0.1)

    def card_feature_rows(self):
        """[n_cards, d]: the tables' projection per card id (the none row 0), no id embedding."""
        return (self.card_proj(self.card_table) + self.text_proj(self.text_table)) * self.card_real

    def card_id_rows(self, train_unknown: bool = True):
        """[n_cards, d]: per card id its id part — its ``card_id`` row when seen, else ``unknown_id``
        (detached unless `train_unknown`) — the none row 0. (A blend by a fresh float copy of the mask,
        not a ``where`` on the buffer, so marking after a forward never invalidates that forward's
        backward.)"""
        seen = self.card_seen.unsqueeze(1).to(self.card_id.weight.dtype)
        unknown = self.unknown_id if train_unknown else self.unknown_id.detach()
        return (self.card_id.weight * seen + unknown * (1.0 - seen)) * self.card_real

    def card_rows(self, train_unknown: bool = True):
        """[n_cards, d]: the full per-card row (features + id part, ``card_id_rows``), the none row 0."""
        return self.card_feature_rows() + self.card_id_rows(train_unknown)

    @torch.no_grad()
    def mark_seen(self, card_ids):
        """Marks every card id in `card_ids` (a tensor or array of any shape; negative entries, the
        absent slots, skipped) seen. A newly seen card's id row is set to ``unknown_id``, so its row is
        unchanged at the marking and trains from there. No host synchronisation."""
        ids = torch.as_tensor(card_ids, device=self.card_seen.device).reshape(-1).long()
        ids = torch.where(ids >= 0, ids, torch.full_like(ids, self.n_cards - 1))
        hit = torch.zeros_like(self.card_seen).index_fill_(0, ids, True)
        hit[-1] = False                                         # the none row is never a card
        w = self.card_id.weight
        new = (hit & ~self.card_seen).unsqueeze(1)
        w.copy_(torch.where(new, self.unknown_id.to(w.dtype).expand_as(w), w))
        self.card_seen.logical_or_(hit)

    @torch.no_grad()
    def set_seen(self, card_ids):
        """Sets the seen mask to exactly the ids in `card_ids` (any iterable or array of ids) and zeroes
        every other card's id row (never read; a later first marking sets it). For a network trained
        before the mask existed: the ids its training actually saw (the migration, docs/rmtrain.md §1.2)."""
        ids = torch.as_tensor(list(card_ids) if not torch.is_tensor(card_ids) else card_ids,
                              dtype=torch.int64).reshape(-1)
        if ids.numel() and (int(ids.min()) < 0 or int(ids.max()) >= self.n_cards - 1):
            raise ValueError("set_seen: card ids lie in [0, %d)" % (self.n_cards - 1))
        mask = torch.zeros(self.n_cards, dtype=torch.bool)
        mask[ids] = True
        self.card_seen.copy_(mask.to(self.card_seen.device))
        w = self.card_id.weight
        w.mul_(self.card_seen.unsqueeze(1).to(w.dtype))

    def seen_ids(self):
        """The seen card ids, ascending (a list)."""
        return torch.nonzero(self.card_seen).squeeze(1).cpu().tolist()

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys,
                              error_msgs):
        if prefix + "card_seen" not in state_dict:
            error_msgs.append("%scard_seen is missing: the network predates the seen-card mask "
                              "(docs/open_vocab_plan.md S4), and its card_id rows do not tell which cards it saw; "
                              "migrate it (S5) or state the ids its training saw (load_checkpoint(seen=...), "
                              "CardRows.set_seen)" % prefix)
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys,
                                      error_msgs)

    def ability_rows(self):
        """[n_abilities + 1, d]: per ability row its projection plus its parts' mean; a zero row last."""
        parts = self.part_proj(self.part_table)
        d = parts.shape[1]
        part_sum = torch.zeros(self.n_abilities, d, dtype=parts.dtype, device=parts.device)
        part_sum = part_sum.index_add(0, self.part_ability, parts)
        rows = self.ability_proj(self.ability_table) + part_sum / self.part_n
        return torch.cat([rows, torch.zeros(1, d, dtype=rows.dtype, device=rows.device)], 0)

    def token_table(self, dropout_rows: bool = False):
        """[rows, d] f32, ``gather_tokens``' table: per card slot the card rows (``card_rows``: an
        unseen card's with the unknown-card vector) plus the slot's vector (with `dropout_rows` followed
        by the same with the unknown-card vector in place of every id part), per ability slot the
        ability rows plus the slot's vector, and a zero row."""
        feat = self.card_feature_rows().float()
        cards = feat + self.card_id_rows()
        if dropout_rows:
            cards = torch.cat([cards, feat + self.unknown_id], 0)
        d = feat.shape[1]
        abilities = self.ability_rows()[:-1].float()
        return torch.cat([(cards.unsqueeze(0) + self.card_slot.unsqueeze(1)).reshape(-1, d),
                          (abilities.unsqueeze(0) + self.ability_slot.unsqueeze(1)).reshape(-1, d),
                          torch.zeros(1, d, dtype=feat.dtype, device=feat.device)], 0)

    def gather(self, tok_card, tok_ability, id_dropout: float):
        """[B, N, d]: each token's card and ability parts; id-dropout when training (a dropped slot
        reads its card's unknown-id row)."""
        drop_on = self.training and id_dropout > 0
        card_idx = tok_card
        if drop_on:
            drop = (torch.rand(tok_card.shape, device=tok_card.device) < id_dropout) & (tok_card >= 0)
            card_idx = tok_card + drop.to(tok_card.dtype) * self.n_cards
        card_rows = 2 * self.n_cards if drop_on else self.n_cards
        return gather_tokens(card_idx, tok_card, tok_ability, self.token_table(drop_on), card_rows, self.n_abilities)


class Critic(nn.Module):
    """The omniscient critic: its own encoder over the omniscient featurization, the deciding seat's
    embedding on every token, a summary and a value head."""

    def __init__(self, spec, cfg):
        super().__init__()
        self.encoder = Encoder(spec, cfg.d, cfg.heads, cfg.critic_layers, cfg.ff_mult * cfg.d)
        self.seat_emb = nn.Embedding(2, cfg.d)
        self.summary = Summary(cfg.d)
        self.value = ValueHead(cfg.d)

    def forward(self, cards, id_dropout: float, tok_type, tok_num, tok_cat, tok_card, tok_ability, tok_mask, rel,
                rel_mask, seat):
        extra = cards.gather(tok_card, tok_ability, id_dropout) + self.seat_emb(seat).unsqueeze(1)
        x = self.encoder(tok_type, tok_num, tok_cat, tok_mask, rel, rel_mask, extra)
        return self.value(self.summary(x, tok_mask))


class RMNet(nn.Module):
    """The learner's model: policy logits, value, auxiliary heads and the optional omniscient critic."""

    def __init__(self, cfg, tables):
        super().__init__()
        spec = tables.spec
        self.cfg = cfg
        self.spec = spec
        self.hashes = dict(tables.hashes)
        d = cfg.d
        if d % cfg.heads:
            raise ValueError("d %d is not a multiple of heads %d" % (d, cfg.heads))
        self.cards = CardRows(tables, d)
        self.encoder = Encoder(spec, d, cfg.heads, cfg.layers, cfg.ff_mult * d,
                               plan_types(spec) if cfg.plan_input else ())
        self.summary = Summary(d)
        self.pointer = PointerHead(d, link_relation_types(spec) if cfg.pointer_links else (-1, -1),
                                   direct_slots(spec) if cfg.plan_input else None)
        self.value = ValueHead(d)
        if cfg.aux_heads:
            self.aux_hand = nn.Linear(d, d)
            self.aux_library = nn.Linear(d, 2 * spec.library_depth * d)
        self.critic = Critic(spec, cfg) if cfg.omniscient_critic else None

    def forward(self, tok_type, tok_num, tok_cat, tok_card, tok_ability, tok_mask, rel, rel_mask, act_tok, act_mask,
                omni=None, seat=None, aux=True):
        """A dict: `logits` [B, A], `value` [B], `summary` [B, d]; with aux heads (and `aux`)
        `aux_hand` [B, n_cards], `aux_own_library`, `aux_opp_library` [B, depth, n_cards] (logits;
        the none row NEG); with the critic and `omni` (the omniscient featurization's ten inputs)
        and `seat` [B] (0 = A), `critic_value` [B]. ``aux=False`` skips the aux heads (R-NaD reads
        none of them)."""
        extra = self.cards.gather(tok_card, tok_ability, self.cfg.id_dropout)
        x = self.encoder(tok_type, tok_num, tok_cat, tok_mask, rel, rel_mask, extra)
        g = self.summary(x, self.encoder.summary_mask(tok_type, tok_mask))
        out = {"logits": self.pointer(x, g, act_tok, act_mask, rel, rel_mask, tok_type, tok_num, tok_cat, tok_mask),
               "value": self.value(g), "summary": g}
        if self.cfg.aux_heads and aux:
            out.update(self.aux(g))
        if self.critic is not None and omni is not None:
            o = list(omni)
            out["critic_value"] = self.critic(self.cards, self.cfg.id_dropout, o[0], o[1], o[2], o[3], o[4], o[5],
                                              o[6], o[7], seat)
        return out

    def aux(self, g):
        # Every id is a candidate, so the unseen ones' rows (unknown_id each) would train the unknown-card
        # vector toward "unlikely" from hundreds of unseen and empty ids: it enters detached here, and
        # only the tokens' path (id-dropout) shapes it.
        rows = self.cards.card_rows(train_unknown=False)            # [n_cards, d]
        none = torch.zeros(rows.shape[0], dtype=torch.float32, device=g.device)   # f32: -1e9 is -inf in f16
        none[-1] = NEG
        b, d = g.shape
        depth = self.spec.library_depth
        lib = self.aux_library(g).view(b, 2, depth, d)
        lib_logits = torch.matmul(lib, rows.t()) / math.sqrt(d) + none
        return {"aux_hand": torch.matmul(self.aux_hand(g), rows.t()) / math.sqrt(d) + none,
                "aux_own_library": lib_logits[:, 0], "aux_opp_library": lib_logits[:, 1]}

    def inference_module(self, version=0):
        """The contract's forward only (InferencePolicy, CPU, eval), the card and ability rows folded."""
        return InferencePolicy(self, version)

    def param_count(self, trainable_only=True):
        return sum(p.numel() for p in self.parameters() if p.requires_grad or not trainable_only)


def aux_losses(out, targets):
    """Per auxiliary head its mean loss over the decisions that have a target (`targets` from
    batch.Targets.batch, on the outputs' device): cross-entropy for each library position (-1
    skipped), the hand as a distribution over card ids (empty hands skipped)."""
    losses = {}
    hand = targets["opp_hand"]
    n = hand.sum(-1)
    lp = Fn.log_softmax(out["aux_hand"].float(), -1)
    per = -(hand * lp).sum(-1) / n.clamp(min=1.0)
    losses["hand"] = (per * (n > 0)).sum() / (n > 0).sum().clamp(min=1)
    for key in ("own_library", "opp_library"):
        lg = out["aux_" + key]
        t = targets[key]
        losses[key] = Fn.cross_entropy(lg.reshape(-1, lg.shape[-1]).float(), t.reshape(-1), ignore_index=-1) \
            if (t >= 0).any() else lg.sum() * 0
    return losses


def masked_log_softmax(logits, act_mask):
    """log π over each decision's real menu rows; -inf at padded rows."""
    lg = torch.where(act_mask, logits, torch.full_like(logits, -float("inf")))
    return torch.log_softmax(lg, dim=-1)


def smoothed_log_policy(logits, act_mask, eps, sideboarding=None, eps_sideboarding=None):
    """log of (1 - ε)·π + ε·uniform-over-legal (R-NaD's smoothed π_0,reg, phase B3), -inf at padded
    rows. `eps` a float or a [B] tensor; with `sideboarding` [B] (bool) and `eps_sideboarding`, the
    sideboarding decisions take that ε instead. An ε of 0 gives the raw log π; the padded rows are
    taken out before the mix, so its gradient stays finite there too."""
    logp = masked_log_softmax(logits.float(), act_mask).masked_fill(~act_mask, 0.0)
    b = logits.shape[0]
    e = torch.as_tensor(eps, dtype=logp.dtype, device=logp.device).expand(b).clone()
    if sideboarding is not None and eps_sideboarding is not None:
        e = torch.where(sideboarding.to(torch.bool), torch.as_tensor(eps_sideboarding, dtype=e.dtype,
                                                                      device=e.device), e)
    e = e.unsqueeze(-1)
    n_legal = act_mask.sum(-1, keepdim=True).to(logp.dtype)
    out = torch.logaddexp(torch.log1p(-e) + logp, torch.log(e) - torch.log(n_legal))
    return torch.where(act_mask, out, torch.full_like(out, -float("inf")))


# ── the exported policy ──────────────────────────────────────────────────────────────────────

class InferencePolicy(nn.Module):
    """forward(ten contract inputs) -> (logits [B, A], value [B]); the card and ability rows folded
    into one buffer (``folded_rows``). Carries spec_hash, vocab_hash, text_model, layout_hash, vocab
    (the vocab manifest's JSON text) and policy_version as string attributes (what export.py writes
    into each format's metadata; also tables_digest): the model manifest of the tables it was folded from, which an
    export must match exactly (spec.check_compatible, exact).

    ``folded_rows`` holds each card's row once, each distinct ability row once (every ability
    address no ability has — no features, no parts — shares one row: they project alike) and the
    per-slot vectors, not a copy of the rows per slot as the training model's ``token_table``: a
    token's card slot k adds its card's row and slot vector k, an ability slot its row (through
    ``ability_index``) and its slot vector, as one bag (``gather_folded``). The same function as the
    training model's, the sums in another order."""

    def __init__(self, model, version=0):
        super().__init__()
        self.spec_hash = str(model.hashes["spec_hash"])
        self.vocab_hash = str(model.hashes["vocab_hash"])
        self.text_model = str(model.hashes["text_model"])
        self.layout_hash = str(model.hashes.get("layout_hash", ""))
        self.tables_digest = str(model.hashes.get("tables_digest", ""))
        self.vocab = S.vocab_text(model.hashes.get("vocab", []))
        self.policy_version = str(int(version))
        self.F, self.C, self.K, self.Q = int(model.spec.F), int(model.spec.C), int(model.spec.K), int(model.spec.Q)
        src = model
        self.encoder = copy.deepcopy(src.encoder).cpu().float()
        self.summary = copy.deepcopy(src.summary).cpu().float()
        self.pointer = copy.deepcopy(src.pointer).cpu().float()
        self.value = copy.deepcopy(src.value).cpu().float()
        cards = src.cards
        with torch.no_grad():
            was = cards.training
            cards.eval()
            folded, ability_index = _fold_rows(cards)
            cards.train(was)
        self.register_buffer("folded_rows", folded)
        self.register_buffer("ability_index", ability_index)
        self.n_cards = int(cards.n_cards)
        self.n_abilities = int(cards.n_abilities)
        self.slot_at = int(folded.shape[0] - 1 - self.K - self.Q)
        self.none_card = int(cards.n_cards - 1)
        self.none_ability = int(cards.n_abilities)
        self.eval()

    def forward(self, tok_type, tok_num, tok_cat, tok_card, tok_ability, tok_mask, rel, rel_mask, act_tok,
                act_mask):
        extra = gather_folded(tok_card, tok_ability, self.folded_rows, self.ability_index, self.slot_at, self.K)
        x = self.encoder(tok_type, tok_num, tok_cat, tok_mask, rel, rel_mask, extra)
        g = self.summary(x, self.encoder.summary_mask(tok_type, tok_mask))
        return (self.pointer(x, g, act_tok, act_mask, rel, rel_mask, tok_type, tok_num, tok_cat, tok_mask),
                self.value(g))


def _fold_rows(cards):
    """(``folded_rows`` [n_cards + distinct ability rows + K + Q + 1, d] f32 on the CPU: the card
    rows (``card_rows``: an unseen card's features plus ``unknown_id``), the distinct ability rows,
    the card slots' and the ability slots' vectors, a zero row; ``ability_index`` [n_abilities] i64: per ability row its row in ``folded_rows``)."""
    card_rows = cards.card_rows().detach().float().cpu()
    ability_rows = cards.ability_rows()[:-1].detach().float().cpu()
    has_parts = torch.zeros(cards.n_abilities, dtype=torch.bool)
    has_parts[cards.part_ability.cpu()] = True
    used = (cards.ability_table.cpu() != 0).any(1) | has_parts
    keep = torch.nonzero(used).squeeze(1)
    empty = torch.nonzero(~used).squeeze(1)
    if empty.numel():
        keep = torch.cat([keep, empty[:1]])
    position = torch.full((cards.n_abilities,), keep.numel() - 1, dtype=torch.int64)
    position[keep] = torch.arange(keep.numel(), dtype=torch.int64)
    d = card_rows.shape[1]
    folded = torch.cat([card_rows, ability_rows[keep], cards.card_slot.detach().float().cpu(),
                        cards.ability_slot.detach().float().cpu(), torch.zeros(1, d)], 0).clone()
    return folded, position + card_rows.shape[0]


def gather_folded(tok_card, tok_ability, table, ability_index, slot_at: int, n_card_slots: int):
    """[B, N, d]: ``gather_tokens``' sums over ``InferencePolicy.folded_rows``: per present card slot
    k the card's row and the slot vector at `slot_at` + k, per present ability slot q the ability's
    row (`ability_index`) and the slot vector at `slot_at` + `n_card_slots` + q; a -1 slot adds
    nothing (the zero row last is the bag's padding)."""
    b, n, k = tok_card.shape
    q = tok_ability.shape[2]
    pad = table.shape[0] - 1
    card_slot = torch.arange(k, dtype=tok_card.dtype, device=tok_card.device) + slot_at
    ability_slot = torch.arange(q, dtype=tok_ability.dtype, device=tok_ability.device) + slot_at + n_card_slots
    c_on, a_on = tok_card >= 0, tok_ability >= 0
    padded = torch.full_like(tok_card, pad)
    cards = torch.stack([torch.where(c_on, tok_card, padded),
                         torch.where(c_on, card_slot.expand(b, n, k), padded)], 3).view(b, n, 2 * k)
    padded = torch.full_like(tok_ability, pad)
    rows = ability_index[tok_ability.clamp(min=0)]
    abilities = torch.stack([torch.where(a_on, rows, padded),
                             torch.where(a_on, ability_slot.expand(b, n, q), padded)], 3).view(b, n, 2 * q)
    idx = torch.cat([cards, abilities], 2)
    return Fn.embedding_bag(idx.view(b * n, -1), table, mode="sum", padding_idx=pad).view(b, n, -1)


# The layout-indexed parameters an appended enum value's positions live in (a critic's too): rows or
# columns, and the kind of position (spec.inherited_positions).
INHERIT_PARAMS = {
    "encoder.embed.cat_emb.weight": ("rows", "categorical"),
    "encoder.embed.num_proj.weight": ("cols", "numeric"),
    "cards.card_proj.weight": ("cols", "card"),
    "cards.ability_proj.weight": ("cols", "ability"),
    "cards.part_proj.weight": ("cols", "part"),
}


def appended_positions(hashes, tables):
    """spec.inherited_positions of a network trained on manifest `hashes` over `tables`: {} unless both
    carry a layout registry."""
    held, now = S.manifest_of(hashes).get("registry"), tables.hashes.get("registry")
    if not held or not now:
        return {}
    return S.inherited_positions(S.registry_enum_values(held), now)


def inherit_values(tensors, positions, moments=False):
    """`tensors` ({parameter name: tensor}: a state_dict, or with `moments` an optimizer's moments by
    parameter name) with every appended value's positions copied from its earlier value's and, unless
    `moments`, the rows a rule's other tokens read shifted (`positions`, ``appended_positions``): a new
    dict, the tensors it changes cloned."""
    out = dict(tensors)
    if not positions:
        return out
    for name, t in tensors.items():
        how = INHERIT_PARAMS.get(name[len("critic."):] if name.startswith("critic.") else name)
        pairs = positions.get(how[1]) if how else None
        shifts = positions.get(how[1] + "_shift") if how and not moments else None
        if not pairs and not shifts:
            continue
        idx = lambda xs: torch.tensor(xs, dtype=torch.int64, device=t.device)  # noqa: E731
        src = t if how[0] == "rows" else t.t()
        dst = src.clone()
        if pairs:
            dst[idx([d for _, d in pairs])] = src[idx([s for s, _ in pairs])]
        if shifts:
            dst[idx([d for d, _, _ in shifts])] += (src[idx([p for _, p, _ in shifts])] -
                                                    src[idx([m for _, _, m in shifts])])
        out[name] = dst if how[0] == "rows" else dst.t().contiguous()
    return out


def checkpoint_state(hashes, sd, tables, what):
    """`sd`, a state_dict trained on manifest `hashes`, ready for an RMNet over `tables`: the manifest
    checked (spec.require_compatible: ValueError naming `what`), then the enum values the registry
    appended since inherited (spec.INHERITED_VALUES)."""
    S.require_compatible(hashes, tables, what)
    return inherit_values(sd, appended_positions(hashes, tables))


POINTER_FC1 = "pointer.fc1.weight"


def widen_pointer_links(sd, held, cfg, what):
    """`sd`, the state_dict of a network of config `held` (a ``ModelConfig`` or its dict: a checkpoint's
    ``config``), for an RMNet of config `cfg` (the same kinds): with ``pointer_links`` off in `held`
    and on in `cfg`, ``pointer.fc1.weight`` [d, 3d] widened to [d, 6d] by zero columns for the link
    blocks, so the network computes the narrow one's logits and value and its gradients reach the
    new columns; the same flag in both, `sd` as it is; on in `held` and off in `cfg` refused
    (ValueError naming `what`: the link columns cannot be dropped without changing the function).
    A new dict, the widened tensor new."""
    def links(c):
        return bool((c if isinstance(c, dict) else c.to_dict()).get("pointer_links", False))
    if links(held) == links(cfg):
        return sd
    if links(held):
        raise ValueError("%s: its network reads the pointer links (model.pointer_links on); a model without them "
                         "cannot hold it" % what)
    w = sd[POINTER_FC1]
    return dict(sd, **{POINTER_FC1: torch.cat([w, torch.zeros_like(w)], 1)})


PLAN_KEY_BIAS = "encoder.plan_key_bias"
KEEP_WEIGHT = "pointer.keep_weight"            # a keep strength, migrated into the direct block on load
DIRECT_PARAMS = tuple("pointer." + k for k in ("direct_fc1.weight", "direct_fc1.bias", "direct_fc2.weight",
                                               "direct_fc2.bias"))


def widen_plan_input(sd, held, cfg, spec, what):
    """`sd`, the state_dict of a network of config `held` (a ``ModelConfig`` or its dict), for an RMNet
    of config `cfg` over `spec` (a plan spec): with ``plan_input`` off in `held` and on in `cfg`, the
    plan input's learned positions (``spec.plan_positions``: the plan and plan-option types' embedding
    rows, their categorical slots' rows and numeric columns, the menu's ``reserve_margin`` column of the
    numeric projection, every layer's relation-bias rows of plan.card and plan_option.card both ways)
    set to zero, the pointer head's direct block added fresh (``direct_fresh``: it adds 0) and
    ``encoder.plan_key_bias`` added at ``PLAN_KEY_CLOSED``: the network computes the source's logits and value at every engine decision, a plan in force or not, and is uniform over a
    plan step's rows (Encoder's docstring). The same flag in both, `sd` as it is; on in `held` and off
    in `cfg` refused (ValueError naming `what`). A new dict, the changed tensors new."""
    def on(c):
        return bool((c if isinstance(c, dict) else c.to_dict()).get("plan_input", False))
    if on(held) == on(cfg):
        return sd
    if on(held):
        raise ValueError("%s: its network reads the plan input (model.plan_input on); a model without it cannot "
                         "hold it" % what)
    c = cfg if isinstance(cfg, dict) else cfg.to_dict()
    pos = spec.plan_positions()
    out = dict(sd)

    def zeroed(name, rows=None, cols=None):
        t = out[name].clone()
        if rows is not None:
            t[torch.tensor(rows, dtype=torch.int64)] = 0
        if cols is not None:
            t[:, torch.tensor(cols, dtype=torch.int64)] = 0
        out[name] = t

    zeroed("encoder.embed.type_emb.weight", rows=pos["types"])
    zeroed("encoder.embed.cat_emb.weight", rows=[i for a, b in pos["categorical"] for i in range(a, b)])
    zeroed("encoder.embed.num_proj.weight", cols=pos["numeric"])
    for i in range(int(c["layers"])):
        zeroed("encoder.layers.%d.rel_bias.weight" % i,
               rows=[r for x in pos["relations"] for r in (x, x + int(spec.n_rel))])
    out[PLAN_KEY_BIAS] = torch.full((len(pos["types"]), int(c["layers"]), int(c["heads"])), PLAN_KEY_CLOSED)
    out.update({"pointer." + k: v for k, v in direct_fresh().items()})
    return out


def save_checkpoint(model, path, extra=None):
    """Saves `model`'s config, hashes and state_dict (and `extra`) to `path` (torch.save)."""
    import os
    data = {"config": model.cfg.to_dict(), "hashes": dict(model.hashes),
            "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()}}
    if extra:
        data["extra"] = extra
    tmp = path + ".tmp"
    torch.save(data, tmp)
    os.replace(tmp, path)


def load_checkpoint(path, tables, seen=None):
    """The RMNet a save_checkpoint file holds, built over `tables` (the checkpoint's manifest must be
    compatible with theirs, spec.check_compatible: the vocab may have grown). The model carries the
    tables' manifest from then on, and the enum values appended since start as their earlier values
    (``checkpoint_state``). A file without ``cards.card_seen`` (made before the seen-card mask)
    is refused unless `seen` gives the card ids its training saw (``CardRows.set_seen``); `seen` is
    refused for a file that has the mask."""
    data = torch.load(path, map_location="cpu", weights_only=True)
    sd = checkpoint_state(data["hashes"], data["state_dict"], tables, path)
    model = RMNet(ModelConfig.from_dict(data["config"]), tables)
    if seen is not None:
        if "cards.card_seen" in sd:
            raise ValueError("%s carries its seen-card mask; seen= is for a checkpoint without one" % path)
        sd["cards.card_seen"] = model.cards.card_seen
    model.load_state_dict(sd)
    if seen is not None:
        model.cards.set_seen(seen)
    return model
