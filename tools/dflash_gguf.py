"""A DFlash2 drafter GGUF (llama.cpp's `dflash` architecture) -> the Hugging Face layout Radiance's
`rad-convert --draft-model DIR` reads: config.json + model.safetensors (bf16).

    python3 -I tools/dflash_gguf.py DRAFTER.gguf OUTDIR

Tensor names follow rad_block_dflash2.h (arch/common, Radiance 2.9.0); the config keys follow
drafter_geom / declare_dflash2_from_meta. Q4_0 / Q8_0 / f32 weights are dequantised to bf16 (a
re-rounding of the GGUF's own rounding: the result is only as good as the GGUF, not the original).

Guesses, because nothing in the GGUF states them (they are printed on every run):
  * enc.output_norm.weight -> hidden_norm.weight and output_norm.weight -> norm.weight;
  * the GGUF's `target_layers` [6,16,26,36,46] are one past Radiance's `target_layer_ids`
    (a tap is the input of layer id+1), so ids are written as target_layers - 1;
  * conv base kernels and kernel projections keep the GGUF's axis order reversed (the usual
    GGUF rule); a conversion that transposed them would show as a shape the loader refuses.
"""
import json, os, struct, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
import numpy  # noqa: E402  (under -I the user site is off; the caller adds it, see tests/dflash_convert.sh)
import gguflib  # noqa: E402

TOP = {"fc.weight": "fc.weight", "enc.output_norm.weight": "hidden_norm.weight",
       "output_norm.weight": "norm.weight",
       "selector_hidden.weight": "candidate_selector.hidden_projection.weight",
       "selector_predecessor.weight": "candidate_selector.predecessor_codebook",
       "selector_successor.weight": "candidate_selector.successor_codebook"}
LAYER = {"attn_norm.weight": "input_layernorm.weight", "ffn_norm.weight": "post_attention_layernorm.weight",
         "attn_q_norm.weight": "self_attn.q_norm.weight", "attn_k_norm.weight": "self_attn.k_norm.weight",
         "attn_q.weight": "self_attn.q_proj.weight", "attn_k.weight": "self_attn.k_proj.weight",
         "attn_v.weight": "self_attn.v_proj.weight", "attn_output.weight": "self_attn.o_proj.weight",
         "ffn_gate.weight": "mlp.gate_proj.weight", "ffn_up.weight": "mlp.up_proj.weight",
         "ffn_down.weight": "mlp.down_proj.weight",
         "attn_conv_proj.weight": "attention_conv.kernel_projection.weight", "attn_conv_base": "attention_conv.base_kernel",
         "ffn_conv_proj.weight": "mlp_conv.kernel_projection.weight", "ffn_conv_base": "mlp_conv.base_kernel"}


def hf_name(n):
    if n in TOP:
        return TOP[n]
    p = n.split(".", 2)
    if p[0] == "blk" and p[2] in LAYER:
        return f"layers.{p[1]}.{LAYER[p[2]]}"
    raise ValueError(f"{n}: no mapping")


from dflash_gguf_common import bf16, dequant_any as dequant  # noqa: E402


def main():
    src, out = sys.argv[1], sys.argv[2]
    g = gguflib.GGUF(src)
    if g.get("general.architecture") != "dflash":
        raise SystemExit(f"{src}: architecture {g.get('general.architecture')!r}, not dflash")
    os.makedirs(out, exist_ok=True)
    parts, names = [], {}
    for n, t in g.tensors.items():
        hn = hf_name(n)
        shape = t.shape
        data = bf16(dequant(t, g.data(n)))
        assert len(data) == 2 * t.count, n
        parts.append((hn, "BF16", shape, len(data), data)); names[hn] = (n, shape)
    header, off = {}, 0
    for hn, dt, shape, size, _ in parts:
        header[hn] = {"dtype": dt, "shape": shape, "data_offsets": [off, off + size]}; off += size
    blob = json.dumps(header, separators=(",", ":")).encode(); blob += b" " * (-len(blob) % 8)
    with open(os.path.join(out, "model.safetensors"), "wb") as f:
        f.write(struct.pack("<Q", len(blob)) + blob)
        for *_, d in parts:
            f.write(d)
    a = "dflash."
    gi = lambda k: int(g.get(a + k))
    vocab = names["candidate_selector.predecessor_codebook"][1][0]
    layers = [int(x) - 1 for x in g.get(a + "target_layers")]
    swa = int(g.get(a + "attention.sliding_window", 0))
    cfg = {"architectures": ["DFlashDraftModel"], "model_type": "qwen3",
           "hidden_size": gi("embedding_length"), "num_hidden_layers": gi("block_count"),
           "num_attention_heads": gi("attention.head_count"), "num_key_value_heads": gi("attention.head_count_kv"),
           "head_dim": gi("attention.key_length"), "intermediate_size": gi("feed_forward_length"),
           "rms_norm_eps": float(g.get(a + "attention.layer_norm_rms_epsilon")), "rope_theta": float(g.get(a + "rope.freq_base")),
           "vocab_size": vocab, "max_position_embeddings": gi("context_length"), "hidden_act": "silu",
           "is_causal": bool(g.get(a + "attention.causal", False)), "use_sliding_window": swa > 0, "sliding_window": swa,
           "dflash_config": {"block_size": gi("block_size"), "conv_kernel_size": gi("conv_kernel_size"),
                             "conv_group_size": gi("conv_group_size"), "selector_rank": gi("selector_rank"),
                             "selector_top_k": gi("selector_top_k"), "target_layer_ids": layers,
                             "mask_token_id": int(g.get("tokenizer.ggml.mask_token_id")),
                             "use_swa": swa > 0, "swa_window_size": swa}}
    json.dump(cfg, open(os.path.join(out, "config.json"), "w"), indent=1)
    print(f"{len(parts)} tensors, {off/2**20:.0f} MiB bf16; target_layer_ids {layers} (GGUF target_layers {g.get(a + 'target_layers')})")
    print("GUESSED: enc.output_norm->hidden_norm, output_norm->norm, layer ids = GGUF - 1, conv axis order = GGUF reversed")


main()
