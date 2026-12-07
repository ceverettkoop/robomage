"""The encoder's forward written out by hand, exposing what the module keeps inside: each layer's input
state, its ``ln1`` output, its queries and keys per head, its attention logits and weights.

    t = inputs(x)                                   # x: lab's / episodes.expand's padded numpy batch
    out = forward(net, t, keep=("u", "logits_att"), layers=(1,))
    out["u"][1]            # [B, N, d] layer 1's ln1 output
    out["x"], out["logits"], out["value"]

`bias` ({layer: [B, H, N, N] or [B, 1, N, N]}) is added to that layer's attention logits after the relation
biases (a read-only experiment; the module has no such input). ``check(net, t)`` compares this forward with
the module's on the same batch."""
import torch
import torch.nn.functional as Fn

from rmlearn import episodes as E

INPUTS = E.INPUTS


def inputs(x, keep=None):
    """The ten contract tensors of the padded numpy batch `x` (rows `keep` when given) as torch tensors."""
    if keep is None:
        return {k: torch.from_numpy(x[k]) for k in INPUTS}
    return {k: torch.from_numpy(x[k][keep].copy()) for k in INPUTS}


def _relations(enc, t):
    b, n = t["tok_type"].shape
    rel = t["rel"]
    src, dst, rt = rel[:, :, 0], rel[:, :, 1], rel[:, :, 2]
    rel_idx = torch.cat([src * n + dst, dst * n + src], 1)
    rows = torch.cat([rt, rt + enc.n_rel], 1)
    rm2 = t["rel_mask"].repeat(1, 2).unsqueeze(-1).float()
    key_bias = enc.key_biases(t["tok_type"], t["tok_mask"], torch.float32)     # per layer
    return rel_idx, rows, rm2, key_bias


def layer_qkv(layer, h):
    """(u, q, k, v) of one layer at input state `h` [B, N, d]: u its ln1 output, q / k / v [B, H, N, dh]."""
    b, n, d = h.shape
    u = layer.ln1(h)
    qkv = layer.qkv(u).view(b, n, 3, layer.heads, layer.dh).permute(2, 0, 3, 1, 4)
    return u, qkv[0], qkv[1], qkv[2]


@torch.no_grad()
def forward(net, t, bias=None, keep=(), layers=None):
    """The network by hand. `keep`: any of "h" (layer input states), "u", "q", "k", "logits_att"
    (attention logits after the key mask and relation biases), "att" (weights), each a dict by layer
    (`layers`: which, default all). Always returns `x` (the encoder's final states), `g`, `logits`,
    `value`."""
    enc = net.encoder
    b, n = t["tok_type"].shape
    mask = t["tok_mask"]
    h = enc.embed(t["tok_type"], t["tok_num"], t["tok_cat"]) + net.cards.gather(t["tok_card"], t["tok_ability"], 0.0)
    h = h * mask.float().unsqueeze(-1)
    rel_idx, rows, rm2, key_bias = _relations(enc, t)
    out = {k: {} for k in keep}
    for li, layer in enumerate(enc.layers):
        H = layer.heads
        want = layers is None or li in layers
        u, q, k, v = layer_qkv(layer, h)
        att = torch.matmul(q, k.transpose(-1, -2)) * layer.scale + key_bias[li]
        rv = Fn.embedding(rows, layer.rel_bias.weight) * rm2
        att.view(b, H, n * n).scatter_add_(2, rel_idx.unsqueeze(1).expand(b, H, -1), rv.permute(0, 2, 1))
        if bias is not None and li in bias:
            att = att + bias[li]
        if want:
            for name, val in (("h", h), ("u", u), ("q", q), ("k", k), ("logits_att", att)):
                if name in out:
                    out[name][li] = val
        att = torch.softmax(att, -1)
        if want and "att" in out:
            out["att"][li] = att
        h = h + layer.out(torch.matmul(att, v).transpose(1, 2).reshape(b, n, -1))
        h = h + layer.ff2(Fn.gelu(layer.ff1(layer.ln2(h))))
    x = enc.ln_f(h)
    g = net.summary(x, enc.summary_mask(t["tok_type"], mask))
    out["x"] = x
    out["g"] = g
    out["logits"] = net.pointer(x, g, t["act_tok"], t["act_mask"], t["rel"], t["rel_mask"], t["tok_type"],
                                t["tok_num"], t["tok_cat"], mask)
    out["value"] = net.value(g)
    return out


@torch.no_grad()
def module_forward(net, t):
    """(encoder final states, logits, value) from the module's own forward (``net(...)``), the encoder's
    output captured by a forward hook."""
    got = {}
    hook = net.encoder.register_forward_hook(lambda m, i, o: got.__setitem__("x", o))
    try:
        out = net(*[t[k] for k in INPUTS], aux=False)
    finally:
        hook.remove()
    return got["x"], out["logits"], out["value"]


@torch.no_grad()
def check(net, t):
    """Max |difference| between this forward and the module's: (final states, real logits, value)."""
    mine = forward(net, t)
    x, lg, val = module_forward(net, t)
    m = t["act_mask"]
    real = t["tok_mask"]
    return (float((mine["x"] - x)[real].abs().max()), float((mine["logits"] - lg)[m].abs().max()),
            float((mine["value"] - val).abs().max()))
