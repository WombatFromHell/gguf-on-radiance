#!/usr/bin/env python3
"""P0: turn the Coder GGUF into a "skeleton" checkpoint that rad-convert can read.

Radiance cannot open this GGUF itself (tensor type 42 means something else to it, and its
qwen4exp reader refuses ssm_out's 256-value blocks), so the converter reads a safetensors
checkpoint under the GGUF's own tensor names instead:

  * block-quantised tensors: I8 stubs of the right shape, left as holes in a sparse file. The
    ggufimport quantiser ignores them and reads the GGUF.
  * float tensors: the real data, with the delta net's value heads regrouped as core's GGUF
    reader regroups them.
  * what core derives while reading a GGUF: ssm_a_log, the PLE hash constants, and the metadata
    spellings (core/format/checkpoint.cpp: meta_from_gguf, qwen4exp_layouts; v2.9.0).

Also writes recipe.txt (every block tensor to ggufimport, the head to rtn int8 when its type is
one no logits kernel serves), and rebuilds tokenizer.json,
tokenizer_config.json and the chat template from the GGUF's metadata (tools/tokenizer.py).
With --mmproj the vision tower goes in too, as float tensors (tools/vision.py).
With --mtp-list and --mtp-donor, so does the draft head of another container (tools/drafter.py)."""
import argparse
import itertools
import json
import math
import os
import re
import shutil
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # also under python -I
import drafter  # noqa: E402
import gguflib  # noqa: E402
import mtp_gguf  # noqa: E402
import ple_dequant  # noqa: E402
import tokenizer  # noqa: E402
import vision  # noqa: E402

HEAD_ROWS = ("attn_qkv.weight", "ssm_conv1d.weight", "attn_gate.weight")   # last `inner` rows
PER_HEAD = ("ssm_alpha.weight", "ssm_beta.weight", "ssm_a", "ssm_dt.bias")  # `hv` rows
ENGINE_PATTERNS = (
    "*ffn_gate_up_exps*", "*ffn_down_exps*", "*attn_qkv*",
    "*attn_gate*", "*ssm_out*", "*attn_q.*", "*attn_k.*", "*attn_v.*", "*attn_output*",
    "*shexp*", "*attn_qg*", "*ple_ngram*", "*token_embd*",
    "*ffn_gate*", "*ffn_up*", "*ffn_down*",  # dense FFN (muse-glimmer); inert for MoE qwen4exp
)
# Head types stored as a codebook table over 4-bit codes: the affine four-plane form no logits
# kernel reads. The K-quants and the plain 8-bit types are left to import; the plan gate is the
# backstop if one of them turns out to be unserved too.
HEAD_CODEBOOK = frozenset({"iq1_s", "iq1_m", "iq2_xxs", "iq2_xs", "iq2_s", "iq3_xxs", "iq3_s",
                           "iq4_xs", "iq4_nl"})


def regroup_rows(data, n_rows, vrows, hv, hk):
    """GGUF head r*hk + k -> grouped head k*R + r, over the last `vrows` of `n_rows` rows."""
    if n_rows < vrows or len(data) % n_rows or vrows % hv:
        raise ValueError("tensor does not hold whole value heads")
    row = len(data) // n_rows
    base, unit, ratio = (n_rows - vrows) * row, vrows // hv * row, hv // hk
    out = bytearray(data)
    for p in range(hv):
        dst = (p % hk) * ratio + p // hk
        out[base + dst * unit:base + (dst + 1) * unit] = data[base + p * unit:base + (p + 1) * unit]
    return bytes(out)


def stringify(kind, value):
    """core's pass-through spelling of a GGUF key (arrays summarised)."""
    if isinstance(value, list):
        if value and len(value) <= 8 and all(isinstance(v, int) for v in value):
            return ",".join(str(int(v)) for v in value)
        return f"[{len(value)} values]"
    if isinstance(value, bool):
        return str(int(value))
    if isinstance(value, float):
        return f"{value:g}"
    return str(value)[:240]


def config_from(g):
    a = g.get("general.architecture")
    if a not in ("qwen4exp", "muse-glimmer"):
        raise ValueError("this skeleton generator knows qwen4exp and muse-glimmer")

    def gi(key, default=0):
        return int(g.get(f"{a}.{key}", default))

    cfg = {}

    def put(dotted, value):
        node = cfg
        *path, leaf = dotted.split(".")
        for p in path:
            node = node.setdefault(p, {})
        node[leaf] = value

    for key, (kind, value) in g.kv.items():
        if key.startswith(a + "."):
            put(key, stringify(kind, value))

    n_ff = gi("expert_feed_forward_length", gi("feed_forward_length"))
    token = g.tensors.get("token_embd.weight")
    cfg.update({
        "model_type": a,
        "_name_or_path": g.get("general.name", a),
        "num_hidden_layers": gi("block_count"),
        "hidden_size": gi("embedding_length"),
        "num_attention_heads": gi("attention.head_count"),
        "num_key_value_heads": gi("attention.head_count_kv", gi("attention.head_count")),
        "head_dim": gi("attention.key_length"),
        "intermediate_size": n_ff,
        "max_position_embeddings": gi("context_length"),
        "num_experts": gi("expert_count"),
        "num_experts_per_tok": gi("expert_used_count"),
        "num_shared_experts": gi("expert_shared_count"),
        "rms_norm_eps": float(g.get(f"{a}.attention.layer_norm_rms_epsilon", 1e-6)),
        "rope_theta": float(g.get(f"{a}.rope.freq_base", 10000.0)),
        "output_gate_type": "sigmoid",
        "gguf_source": "1",
    })
    if token is not None:
        cfg["vocab_size"] = token.shape[0]
    if a != "qwen4exp":
        return cfg  # muse-glimmer is dense: no ssm/ple/indexer/ngram aliases to declare

    put("qwen4exp.gguf_source", "1")
    block = int(g.get("prism.hadamard.block_size") or 0)
    if block:
        put("apr.hadamard.block_size", block)
    for alias, key in (("hc_count", "hyper_connection.count"),
                       ("hc_lowrank", "hyper_connection.low_rank"),
                       ("ssm.key_head_dim", "ssm.state_size"),
                       ("ssm.key_head_count", "ssm.group_count"),
                       ("ssm.conv_kernel", "ssm.conv_kernel"),
                       ("indexer_n_heads", "attention.indexer.head_count"),
                       ("indexer_head_dim", "attention.indexer.key_length"),
                       ("indexer_budget", "attention.indexer.top_k"),
                       ("ngram_size", "ple.ngram_size"),
                       ("heads_per_ngram", "ple.heads_per_ngram"),
                       ("ple_conv_kernel_size", "ple.conv_kernel")):
        put(f"qwen4exp.{alias}", str(gi(key)))

    state, inner = gi("ssm.state_size"), gi("ssm.inner_size")
    value_dim = gi("ssm.value_head_dim", state)
    if state <= 0 or inner <= 0 or value_dim <= 0 or inner % value_dim:
        raise ValueError("bad ssm geometry")
    put("qwen4exp.ssm.value_head_dim", str(value_dim))
    put("qwen4exp.ssm.value_head_count", str(inner // value_dim))

    ratios = {v for v in g.get(f"{a}.attention.compress_ratios", []) if v > 1}
    if len(ratios) != 1:
        raise ValueError("expected exactly one compress ratio above 1")
    put("qwen4exp.indexer_compress_ratio", str(ratios.pop()))

    heads = max(gi("ple.ngram_size") - 1, 0) * gi("ple.heads_per_ngram")
    if heads and gi("embedding_length_per_layer_input"):
        put("qwen4exp.ple_embed_dim", str(heads * gi("embedding_length_per_layer_input")))
    eos = g.get(f"{a}.ple.eos_token_id", g.get("tokenizer.ggml.eos_token_id"))
    if eos is not None:
        put("qwen4exp.eos_token_id", str(eos))
    divisor = gi("make_ngram_vocab_size_divisible_by", 128)
    put("qwen4exp.make_ngram_vocab_size_divisible_by", str(divisor))
    base = gi("ngram_vocab_size_base") or (g.get(f"{a}.ple.head_vocab_sizes") or [0])[0]
    if base:
        put("qwen4exp.ngram_vocab_size_base", str(base))

    if gi("rope.dimension_count") and cfg["head_dim"]:
        factor = gi("rope.dimension_count") / cfg["head_dim"]
        put("text_config.rope_parameters.partial_rotary_factor", f"{factor:.17g}")
    sections = [v for v in g.get(f"{a}.rope.dimension_sections", []) if v > 0][:3]
    if len(sections) == 3:
        text = " ".join(map(str, sections))
        for prefix in ("", "text_config."):
            put(prefix + "rope_parameters.mrope_section", text)
            put(prefix + "rope_parameters.mrope_interleaved", "1")
    layers = g.get(f"{a}.ple.layers")
    if layers:
        cfg["ple_layer_ids"] = ",".join(str(v + 1) for v in layers)
    return cfg


def ple_key(g, path):
    """{name: bf16 bytes} of the n-gram key and value projections: the PLE block runs them as plain
    bf16 (rad_block_ple.h), and the GGUF holds them quantised."""
    names = [n for n, t in g.tensors.items()
             if n.endswith((".ple_key.weight", ".ple_value.weight")) and t.type not in gguflib.FLOAT_TYPES]
    if not names:
        return {}
    if not path:
        # The GGUF's own copy, dequantised exactly (ggml-exact, tests/hc_dequant_check.py).
        return {n: ple_dequant.tensor_bf16(g, n) for n in names}
    with open(path, "rb") as f:
        data = f.read()
    keys = [n for n in names if n.endswith(".ple_key.weight")]
    if len(keys) != 1 or len(data) != 2 * g.tensors[keys[0]].count:
        raise SystemExit(f"{path}: {len(data)} bytes, not {keys[0]}'s {g.tensors[keys[0]].shape} in bf16")
    out = {keys[0]: data}
    out.update({n: ple_dequant.tensor_bf16(g, n) for n in names if n not in out})
    return out


def dequant_bf16(g, match):
    """{name: bf16 bytes} for every quantised tensor `match` selects. ggml-exact (tests/hc_dequant_check.py)."""
    out = {}
    for name, t in g.tensors.items():
        base = name[:-7] if name.endswith(".weight") else name
        if t.type in gguflib.FLOAT_TYPES or not match(base):
            continue
        out[name] = ple_dequant.tensor_bf16(g, name)
    return out


def hc_bf16(g):
    """The HC mixing matrices: rad_block_hc.h declares them bf16 and no kernel serves a quantised HC
    weight. Nothing else matches them in ENGINE_PATTERNS, so no recipe rule would re-read them either."""
    return dequant_bf16(g, lambda b: "hc_" in b and b.endswith(("_down", "_up", "_inject")))


def ssm_ab_bf16(g):
    """rad_block_gdn_q.h:364 concatenates ssm_alpha/ssm_beta into ssm_ab and declares it bf16; the
    GGUF holds them as q5_K and no kernel reads q5_K there, so they are dequantised here."""
    return dequant_bf16(g, lambda b: b.endswith((".ssm_alpha", ".ssm_beta")))


def apr_signs(g):
    "{name: bf16 bytes} of prism.hadamard's sign vectors, one tensor per sign width."

    # The export names one sign vector per width and Strata's iq_pack.py maps a folded weight to the
    # vector whose width is that weight's K; gate and up share their input, so both read the K of the
    # routed gate_up and the down arm its own.
    names = g.get("prism.hadamard.weight_names") or []
    if not names:
        return {}
    if (g.get("prism.hadamard.version") != 1
            or g.get("prism.hadamard.transform") != "normalized-sylvester-walsh-hadamard"
            or g.get("prism.hadamard.axis") != "input-last-dimension"
            or g.get("prism.hadamard.sign_mode") != "explicit"):
        raise ValueError("prism.hadamard is not the transform q4g_hadamard_rotate computes")
    if g.get("prism.hadamard.inverse_weight_names"):
        raise ValueError("prism.hadamard rotates the token embedding too; no kernel here undoes that")
    block = int(g.get("prism.hadamard.block_size", 0))
    widths = [int(w) for w in g.get("prism.hadamard.sign_widths") or []]
    values = [int(v) for v in g.get("prism.hadamard.sign_values") or []]
    if not widths or sum(widths) != len(values) or any(w <= 0 or w % block for w in widths):
        raise ValueError("prism.hadamard sign_widths and sign_values disagree")
    if any(v not in (1, -1) for v in values):
        raise ValueError("prism.hadamard sign values must be +1/-1")
    # Every layer folds all three routed projections: the arch rotates every routed expert, so a
    # partial export would be rotated where the checkpoint did not fold it.
    roles = set()
    for name in names:
        m = re.fullmatch(r"blk\.(\d+)\.ffn_(gate|up|down)_exps\.weight", name)
        if not m:
            raise ValueError(f"prism.hadamard folds {name}, which this skeleton does not rotate")
        roles.add((int(m.group(1)), m.group(2)))
    layers = {l for l, _ in roles}
    if layers != set(range(len(names) // 3)) or len(roles) != 3 * len(layers):
        raise ValueError("prism.hadamard folds only some of a layer's routed gate/up/down")
    table, at = {}, 0
    for w in widths:
        table[w] = values[at:at + w]
        at += w
    return {f"apr.hadamard_signs.{w}": b"".join(ple_dequant.bf16(v) for v in table[w]) for w in table}


def head_bf16(g):
    """{name: bf16 bytes} of a codebook head. rtn takes no source operand -- rad-convert rejects
    'src' -- so it quantises whatever the skeleton holds, and a stubbed head becomes int8 zeros.
    The ggml dequantiser beside ple_key's supplies the real values instead."""
    out = {}
    for n, t in g.tensors.items():
        if n != "output.weight" or gguflib.TYPES[t.type][0] not in HEAD_CODEBOOK:
            continue
        if t.type not in ple_dequant.DEQUANT:
            # hard stop, not a warning: a stubbed head converts cleanly and serves token soup,
            # which is how the deployed pack shipped broken. The pack cannot be right without it.
            sys.exit(f"skeleton: output.weight is {gguflib.TYPES[t.type][0]}, which has no "
                     f"dequantiser here; add one to ple_dequant.DEQUANT (see dequant_iq4_xs_block)")
        out[n] = ple_dequant.tensor_bf16(g, n)
    return out


def tensors_from(g, stub="I8", plain=None):
    """Yields (name, dtype, shape, nbytes, data or None for a stub). plain: {name: bf16 bytes} to store in place of blocks."""
    a = "qwen4exp"
    hk = int(g.get(f"{a}.ssm.group_count", 0))
    hv = int(g.get(f"{a}.ssm.time_step_rank", 0))
    inner = int(g.get(f"{a}.ssm.inner_size", 0))
    regroup = hk > 0 and hv > hk
    if regroup and (hv % hk or inner % hv):
        raise ValueError("value heads do not divide into key groups")

    for name, t in g.tensors.items():
        if t.type not in gguflib.TYPES:
            raise ValueError(f"{name}: GGUF type {t.type} is not handled")
        if plain and name in plain:
            yield name, "BF16", t.shape, len(plain[name]), plain[name]
            continue
        if t.type not in gguflib.FLOAT_TYPES:
            yield name, stub, t.shape, t.count * {"I8": 1, "BF16": 2}[stub], None
            continue
        data = g.data(name)
        dtype = gguflib.FLOAT_TYPES[t.type]
        if dtype == "F16":
            # The arch declares bf16 and rad-convert will not narrow f16 to it; f32 holds every
            # f16 value exactly and is narrowed like the GGUF's other f32 tensors.
            data = struct.pack(f"<{t.count}f", *struct.unpack(f"<{t.count}e", data))
            dtype = "F32"
        leaf = name.split(".", 2)[-1]
        layer = name.rsplit(".", name.count(".") - 1)[0] if name.startswith("blk.") else None
        if regroup and layer and f"{layer}.ssm_out.weight" in g.tensors:
            if leaf in HEAD_ROWS:
                data = regroup_rows(data, t.shape[0], inner, hv, hk)
            elif leaf in PER_HEAD:
                data = regroup_rows(data, t.shape[0], hv, hv, hk)
        yield name, dtype, t.shape, len(data), data
        if leaf == "ssm_a" and layer:
            # llama.cpp stores -exp(A_log); the kernels read A_log. `data` is already regrouped.
            if t.type != 0:
                raise ValueError(f"{name}: expected F32")
            values = struct.unpack(f"<{t.count}f", data)
            if any(not v < 0 for v in values):
                raise ValueError(f"{name}: every entry must be negative")
            log = struct.pack(f"<{t.count}f", *(math.log(-v) for v in values))
            yield f"{layer}.ssm_a_log", "F32", t.shape, len(log), log

    layers = g.get(f"{a}.ple.layers")
    if layers:
        layer = layers[0]
        for suffix, key in (("ple_mult", "layer_multipliers"),
                            ("ple_vocab_sizes", "head_vocab_sizes"),
                            ("ple_offsets", "head_offsets")):
            values = g.get(f"{a}.ple.{key}")
            if not values:
                raise ValueError(f"the GGUF lacks {a}.ple.{key}")
            blob = struct.pack(f"<{len(values)}q", *values)
            yield f"blk.{layer}.{suffix}", "I64", [len(values)], len(blob), blob


def write_safetensors(path, tensors):
    tensors = list(tensors)
    header, offset = {}, 0
    for name, dtype, shape, size, _ in tensors:
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + size]}
        offset += size
    blob = json.dumps(header, separators=(",", ":")).encode()
    blob += b" " * (-len(blob) % 8)
    stubs = 0
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(blob)) + blob)
        start = f.tell()
        for name, _, _, size, data in tensors:
            if data is None:
                stubs += size
                f.seek(size, os.SEEK_CUR)
            else:
                f.write(data)
        f.truncate(start + offset)
    return len(tensors), stubs


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("gguf", help="the GGUF (first shard of a split one)")
    ap.add_argument("out", help="skeleton directory to create (must be empty or absent)")
    ap.add_argument("--src-path", help="path of the GGUF as the converter will see it "
                                       "(default: the input's absolute path)")
    ap.add_argument("--mmproj", help="the mmproj GGUF, to carry the vision tower")
    ap.add_argument("--tokenizer", help="a tokenizer.json to copy in place of the rebuilt one")
    ap.add_argument("--quant-method", default="gguf",
                    help="quantization_config.quant_method, which with the architecture selects "
                         "the arch plugin (default gguf, for the GGUF-serving arch; empty: none)")
    ap.add_argument("--stub-dtype", choices=("I8", "BF16"), default="I8",
                    help="BF16 stubs let the stock bf16 arch plan the skeleton, which checks the "
                         "names, shapes and metadata (rad-convert --plan-only)")
    ap.add_argument("--ple-key", help="the n-gram key projection as raw bf16 (tools/fetch_ple_key.py), used only when the "
                                      "GGUF holds it quantised")
    ap.add_argument("--mtp-list", help="`rad-info -v` of a container with the MTP draft head")
    ap.add_argument("--mtp-donor", help="that container, for the head's plain tensors")
    ap.add_argument("--mtp-as-is", action="store_true",
                    help="copy the donor's norm gains unchanged (the donor already stores the gain, "
                         "as the served Coder container does), instead of adding one")
    ap.add_argument("--mtp-gguf", help="a llama.cpp-spelled MTP draft head GGUF (tools/mtp_gguf.py): "
                                      "its block tensors import as they are, its norms become data")
    args = ap.parse_args()
    if bool(args.mtp_list) != bool(args.mtp_donor):
        ap.error("--mtp-list and --mtp-donor go together")
    if args.mtp_as_is and not args.mtp_list:
        ap.error("--mtp-as-is needs --mtp-list and --mtp-donor")
    if args.mtp_list and args.mtp_gguf:
        ap.error("--mtp-list and --mtp-gguf are two ways to say the same thing")

    g = gguflib.GGUF(args.gguf)
    gh = gguflib.GGUF(args.mtp_gguf) if args.mtp_gguf else None
    plain = ple_key(g, args.ple_key)
    hc = hc_bf16(g)
    if hc:
        print(f"skeleton: {len(hc)} HC tensors dequantised to bf16 ({sum(map(len, hc.values())) / 2**30:.2f} GiB)")
    ssm = ssm_ab_bf16(g)
    if ssm:
        print(f"skeleton: {len(ssm)} ssm_ab tensors dequantised to bf16")
    plain.update(hc)
    plain.update(ssm)
    head = head_bf16(g)
    if head:
        print(f"skeleton: head dequantised to bf16 for rtn ({sum(len(b) for b in head.values()) / 2**30:.2f} GiB)")
        plain.update(head)
    os.makedirs(args.out, exist_ok=True)
    if os.listdir(args.out):
        sys.exit(f"{args.out} is not empty")
    mm = vision.load(args.mmproj) if args.mmproj else None
    with open(os.path.join(args.out, "config.json"), "w") as f:
        cfg = config_from(g)
        if args.quant_method:
            cfg["quantization_config"] = {"quant_method": args.quant_method}
        if mm:
            cfg.update(vision.config(mm, g.get("tokenizer.ggml.tokens")))
        if args.mtp_list:
            cfg.update(drafter.config(args.mtp_list))
        if gh:
            cfg.update(mtp_gguf.config(gh))
        json.dump(cfg, f, indent=1)
    parts = tensors_from(g, args.stub_dtype, plain)
    apr = apr_signs(g)
    if apr:
        parts = itertools.chain(parts, [(n, "BF16", (len(b) // 2,), len(b), b) for n, b in apr.items()])
        print("skeleton: prism.hadamard sign tensors "
              + ", ".join(sorted(n.rsplit(".", 1)[1] for n in apr)))
    if mm:
        parts = itertools.chain(parts, vision.tensors(mm))
        vision.write(mm, args.out)
    if args.mtp_list:
        parts = itertools.chain(parts, drafter.tensors(args.mtp_list, args.mtp_donor, args.mtp_as_is))
    if gh:
        parts = itertools.chain(parts, mtp_gguf.tensors(gh))
    n, stubs = write_safetensors(os.path.join(args.out, "model.safetensors"), parts)
    if g.get("tokenizer.ggml.model"):
        tokenizer.write(g, args.out)
    if args.tokenizer:
        shutil.copyfile(args.tokenizer, os.path.join(args.out, "tokenizer.json"))
    src = args.src_path or os.path.abspath(args.gguf)
    with open(os.path.join(args.out, "recipe.txt"), "w") as f:
        if gh:
            head = os.path.abspath(args.mtp_gguf)
            f.writelines(line + "\n" for line in mtp_gguf.recipe(gh, head, cfg['num_hidden_layers'], head))
        if args.mtp_list:
            f.writelines(line + "\n" for line in drafter.recipe(args.mtp_list))
        # A codebook head type is four planes no logits kernel serves (declare answers "no op
        # reads it"), so the head is requantised to int8 -- what logits_gemm_i8 serves, and the
        # more precise of the two. Every other head type imports as it is; a tied head has no
        # tensor of its own and gets no rule.
        head = g.tensors.get("output.weight")
        if head is not None and gguflib.TYPES[head.type][0] in HEAD_CODEBOOK:
            f.write("output.weight  rtn codes=i8 group=128\n")
        elif head is not None:
            f.write(f"output.weight  ggufimport src={src}\n")
        for pattern in ENGINE_PATTERNS:
            globs = [pattern]
            if (args.mtp_list or args.mtp_gguf) and pattern.startswith("*") \
                    and "embd" not in pattern \
                    and "ngram" not in pattern:
                # The head is layer 48 and some of its plain weights match these patterns: keep
                # the trunk's rules to layers 0-47.
                globs = [f"blk.{n}.{pattern}" for n in range(cfg["num_hidden_layers"])]
            for glob in globs:
                f.write(f"{glob}  ggufimport src={src}\n")
    print(f"{args.out}: {n} tensors, {stubs / 2**30:.2f} GiB of it holes ({args.stub_dtype} stubs)")


if __name__ == "__main__":
    main()
