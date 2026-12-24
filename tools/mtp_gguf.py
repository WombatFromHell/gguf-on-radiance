"""A llama.cpp-spelled MTP draft head GGUF -> the skeleton tensors and recipe rules the MTP head
path reads (arch/qwen4exp_gguf, `mtp.*` / `blk.<last>.` engine names, Hugging Face checkpoints).

    import mtp_gguf; mtp_gguf.config(g), mtp_gguf.tensors(g), mtp_gguf.recipe(g)

Block tensors (q4_K, q6_K, iq4_nl, q8_0 ...) become BF16 holes with a `ggufimport` rule, so the
planes are the GGUF's own, bit for bit. Floats become real bf16 data. The head's norm gains are
the GGUF's, copied unchanged: a GGUF stores the gain, not gain - 1 (drafter.add_one is for donors
that store the other half).

The head's own `output.weight` and `token_embd.weight` are unused: the plugin aliases the trunk's
lm_head as the draft head (MtpHcBlock, mtp_draft_head_q2).

Guesses, printed on every run because nothing in the GGUF states them:
  * `nextn.eh_proj` [hidden+embedding, hidden] is HF's mtp.fc_hidden then mtp.fc_embedding, side by
    side along the input dim; a conversion that swapped them would draft from the wrong projection;
  * the head wants one fused indexer projection, the GGUF stores q_proj and k_proj apart, so the
    rows are concatenated q then k.
"""
import struct

import gguflib

FLOATS = ("f32", "f16", "bf16")
# Suffixes under the layer the GGUF spells the head after (layer_of): one tensor per expert,
# stacked along dim 2 while the checkpoint holds them one by one.
STACKED = ("ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight",
           "nextn.eh_proj.weight")
# The MTP head declares no weight for the indexer's key projection, so it has nowhere to land; an
# The head declares one fused indexer projection (q rows then k rows, 640 on this checkpoint);
# llama.cpp stores the two apart, so both GGUF tensors import into the one hole. Dequantising it
# instead would give the head 512 rows and the declare would refuse it.
INDEXER = ("indexer.q_proj.weight", "indexer.k_proj.weight")
INDEXER_TARGET = "mtp.layers.0.self_attn.indexer.index_qk_proj.weight"

def layer_of(g):
    """The layer prefix the head GGUF spells itself after, "blk.<n>."."""
    return next(n.rsplit(".", 2)[0] + "." for n in sorted(g.tensors)
                if n.endswith("ffn_gate_inp.weight"))

# GGUF tensor -> checkpoint name, the shape being the GGUF's dims reversed.
CKPT = {
    "attn_q.weight": "mtp.layers.0.self_attn.q_proj.weight",
    "attn_k.weight": "mtp.layers.0.self_attn.k_proj.weight",
    "attn_v.weight": "mtp.layers.0.self_attn.v_proj.weight",
    "attn_output.weight": "mtp.layers.0.self_attn.o_proj.weight",
    "attn_q_norm.weight": "mtp.layers.0.self_attn.q_norm.weight",
    "attn_k_norm.weight": "mtp.layers.0.self_attn.k_norm.weight",
    "indexer.q_norm.weight": "mtp.layers.0.self_attn.indexer.q_layernorm.weight",
    "indexer.k_norm.weight": "mtp.layers.0.self_attn.indexer.k_layernorm.weight",
    "ffn_gate_inp.weight": "mtp.layers.0.mlp.gate.weight",
    "ffn_gate_inp_shexp.weight": "mtp.layers.0.mlp.shared_expert_gate.weight",
    "ffn_gate_shexp.weight": "mtp.layers.0.mlp.shared_expert.gate_proj.weight",
    "ffn_up_shexp.weight": "mtp.layers.0.mlp.shared_expert.up_proj.weight",
    "ffn_down_shexp.weight": "mtp.layers.0.mlp.shared_expert.down_proj.weight",
    "hc_attn_norm.weight": "mtp.layers.0.attn_hyper_connection.hc_norm.weight",
    "hc_attn_down.weight": "mtp.layers.0.attn_hyper_connection.input_mix_weight_down.weight",
    "hc_attn_up.weight": "mtp.layers.0.attn_hyper_connection.input_mix_weight_up.weight",
    "hc_attn_inject.weight": "mtp.layers.0.attn_hyper_connection.block_inject_weight.weight",
    "hc_ffn_norm.weight": "mtp.layers.0.mlp_hyper_connection.hc_norm.weight",
    "hc_ffn_down.weight": "mtp.layers.0.mlp_hyper_connection.input_mix_weight_down.weight",
    "hc_ffn_up.weight": "mtp.layers.0.mlp_hyper_connection.input_mix_weight_up.weight",
    "hc_ffn_inject.weight": "mtp.layers.0.mlp_hyper_connection.block_inject_weight.weight",
    "nextn.hc_head_norm.weight": "mtp.hyper_connection_mixer.hc_norm.weight",
    "nextn.hc_head_down.weight": "mtp.hyper_connection_mixer.input_mix_weight_down.weight",
    "nextn.hc_head_up.weight": "mtp.hyper_connection_mixer.input_mix_weight_up.weight",
    "nextn.hnorm.weight": "mtp.pre_fc_norm_hidden.weight",
    "nextn.enorm.weight": "mtp.pre_fc_norm_embedding.weight",
}
SKIP = ("output.weight", "token_embd.weight")
# The head's hyper-connections read both mixing matrices as bf16 (or both as E4M3 rows), so these
# arrive as dequantised bf16 data rather than as i8 planes a q8_0 import would hand over -- which
# rad_block_mtp_hc.h refuses at declare.
BF16 = ("hc_attn_down.weight", "hc_attn_up.weight", "hc_attn_inject.weight",
        "hc_ffn_down.weight", "hc_ffn_up.weight", "hc_ffn_inject.weight",
        "nextn.hc_head_down.weight", "nextn.hc_head_up.weight")
GUESSES = ("nextn.eh_proj.weight (hidden columns then embedding columns)",
           "blk.48.indexer.{q,k}_proj.weight (q rows then k rows)")


def _dims(t):
    return list(reversed(t.ne[:2]))



def _unmapped(g):
    """Every head tensor that is neither mapped nor skipped nor stacked."""
    l = layer_of(g)
    known = {l + s for s in CKPT} | set(SKIP) | {l + s for s in STACKED + INDEXER}
    return sorted(set(g.tensors) - known)


def config(g):
    n_expert = g.tensors[layer_of(g) + "ffn_gate_inp.weight"].ne[1]
    return {"mtp_num_hidden_layers": 1, "mtp_num_experts": n_expert,
            "mtp_use_dedicated_embeddings": 0}


def tensors(g):
    """(name, "BF16", dims, nbytes, data or None for a hole), as drafter.tensors."""
    l = layer_of(g)
    for name in sorted(g.tensors):
        if name in SKIP or name.startswith(tuple(l + s for s in STACKED + INDEXER)):
            continue
        t = g.tensors[name]
        kind = gguflib.TYPES[t.type][0]
        tail = name[len(l):]
        if kind in FLOATS:
            data = to_bf16(g.data(name), kind)
        elif kind == "q8_0" and tail in BF16:
            data = dequant_q8(g.data(name))
        elif tail in BF16:
            raise ValueError(f"{name}: {kind} cannot become a bf16 hyper-connection matrix")
        else:
            data = None
        yield CKPT[tail], "BF16", _dims(t), 2 * _count(t), data
    for part in ("gate", "up", "down"):
        src = g.tensors[f"{l}ffn_{part}_exps.weight"]
        dims = [src.ne[1], src.ne[0]]
        for e in range(src.ne[2]):
            yield (f"mtp.layers.0.mlp.experts.{e}.{part}_proj.weight", "BF16", dims,
                   2 * dims[0] * dims[1], None)
    # One fused hole; the rule's pieces fill it in q-then-k order.
    q, k = (g.tensors[l + s] for s in INDEXER)
    yield (INDEXER_TARGET, "BF16", [q.ne[1] + k.ne[1], q.ne[0]],
           2 * (q.ne[1] + k.ne[1]) * q.ne[0], None)
    # The fused fc: the GGUF holds one eh_proj whose input dim is hidden then embedding, so each
    # half is a column slice. The head reads both as bf16 or both as E4M3 rows, so these are real
    # bf16 data (dequantised), not holes -- a block type here would be refused at declare.
    eh = g.tensors[l + "nextn.eh_proj.weight"]
    half, rows = eh.ne[0] // 2, eh.ne[1]
    raw = g.data(l + "nextn.eh_proj.weight")
    blocks = to_bf16(dequant_q8(raw), "q8_0") if gguflib.TYPES[eh.type][0] == "q8_0" else to_bf16(raw, gguflib.TYPES[eh.type][0])
    stride = eh.ne[0] * 2
    for i, part in enumerate(("fc_hidden", "fc_embedding")):
        data = b"".join(blocks[r * stride + i * half * 2: r * stride + (i + 1) * half * 2] for r in range(rows))
        yield (f"mtp.{part}.weight", "BF16", [rows, half], 2 * rows * half, data)


def _count(t):
    n = 1
    for d in t.ne[:2]:
        n *= d
    return n


def dequant_q8(raw):
    """q8_0 (a bf16 scale per 32 values) as bf16 bytes."""
    out = bytearray()
    for i in range(0, len(raw) - 33, 34):
        d = struct.unpack("<e", raw[i:i + 2])[0]
        for q in struct.unpack("<32b", raw[i + 2:i + 34]):
            b = struct.unpack("<I", struct.pack("<f", q * d))[0]
            out += struct.pack("<H", (b + 0x7FFF + ((b >> 16) & 1)) >> 16)
    return bytes(out)


def to_bf16(raw, kind):
    """f32/f16 as bf16 bytes, round to nearest even; a codebook type is a hole, not dequantised."""
    if kind == "f32":
        vals = struct.unpack(f"<{len(raw) // 4}f", raw)
    elif kind == "f16":
        vals = struct.unpack(f"<{len(raw) // 2}e", raw)
    else:
        return bytes(raw)
    out = bytearray()
    for v in vals:
        b = struct.unpack("<I", struct.pack("<f", v))[0]
        out += struct.pack("<H", (b + 0x7FFF + ((b >> 16) & 1)) >> 16)
    return bytes(out)


def recipe(g, src, layer, head):
    """Rule lines for the head's block tensors, ahead of the trunk's: the first match decides.
    `src` is the head GGUF itself and `head` names it again, because the head spells its weights
    after its own layer (blk.<head layer>.) while the engine names them mtp.* / blk.<last>.qsa_qk.
    Only qsa_qk needs `head`: hc matrices are not a rule here, they come through as bf16 data."""
    b = f"blk.{layer}."
    # The engine's logical names for the head: what rad-convert matches rules against.
    patterns = [b + s for s in ("attn_qg.weight", "qsa_qk.weight", "attn_k.weight",
                                "attn_v.weight", "attn_output.weight",
                                "ffn_gate_up_exps.*.weight", "ffn_down_exps.*.weight",
                                "ffn_gate_up_shexp.weight", "ffn_down_shexp.weight",
                                "ffn_gate_shexp.weight")]
    return [f"{p}  ggufimport src={src} head={head}" for p in patterns]