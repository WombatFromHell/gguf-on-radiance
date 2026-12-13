"""Small synthetic stand-ins for the G7 inputs: a qwen4exp GGUF the skeleton accepts, a container
listing (`rad-info -v` lines) with an MTP head of 4 experts, the container's bytes and planes, and
a sharded bf16 checkpoint with the head's experts."""
import json
import os
import random
import struct
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
E, H, F = 4, 64, 32            # experts, hidden, expert width
RULE_W4 = "gptq table=w4nl,group=64,scale=fp8_e4m3,scale2=f32"


def bf16(vals):
    out = bytearray()
    for v in vals:
        b = struct.unpack("<I", struct.pack("<f", v))[0]
        out += struct.pack("<H", (b + 0x7FFF + ((b >> 16) & 1)) >> 16 & 0xFFFF)
    return bytes(out)


def gguf(path, repo):
    sys.path.insert(0, os.path.join(repo, "tools"))
    import gguflib
    a = "qwen4exp."
    kv = [gguflib.kv_record("general.architecture", gguflib.STRING, "qwen4exp")]
    for k, v in (("block_count", 2), ("embedding_length", H), ("attention.head_count", 2),
                 ("attention.key_length", 32), ("ssm.state_size", 16), ("ssm.inner_size", 64),
                 ("context_length", 4096)):
        kv.append(gguflib.kv_record(a + k, 4, v))
    kv.append(gguflib.kv_record(a + "attention.compress_ratios", gguflib.ARRAY, [1, 4], elem=4))
    rng = random.Random(1)
    q8 = bytearray(rng.randbytes(64 * 32 // 32 * 34))
    for i in range(0, len(q8), 34):
        q8[i:i + 2] = struct.pack("<e", 0.01)
    t = [("token_embd.weight", [H, 10], 0, struct.pack(f"<{H * 10}f", *[0.5] * (H * 10))),
         ("blk.0.attn_output.weight", [64, 32], 8, bytes(q8))]
    gguflib.write(path, kv, t)


def head_entries():
    """[(name, enc, shape, nbytes, rule, plain)] in listing order."""
    out = [("mtp.draft_head.weight", "u2", [1000, H], 1000 * H // 4 + 1000, "rtn codes=u2,zero=u8,group=128,scale=f16", False),
           ("blk.48.attn_qg.weight", "trellis", [128, H], 128 * H * 3 // 8 + 512,
            "gptq codes=u3,tcq=16,tcq_code=mad,block=1x*,scale=f32,transform=fwht128", False),
           ("blk.48.attn_q_norm.weight", "bf16", [32], 64, "checkpoint", True),
           ("blk.48.ffn_gate_inp.weight", "bf16", [E, H], E * H * 2, "checkpoint", True),
           ("mtp.pre_fc_norm_hidden.weight", "bf16", [H], H * 2, "checkpoint", True),
           ("mtp.fc_hidden.weight", "e4m3", [H, 2 * H], H * 2 * H + H * 4, "rtn fp8_e4m3,group=128,scale=f32", False)]
    for e in range(E):
        out.append((f"blk.48.ffn_gate_up_exps.{e}.weight", "w4nl", [2 * F, H], 2 * F * H * 33 // 64, RULE_W4, False))
        out.append((f"blk.48.ffn_down_exps.{e}.weight", "w4nl", [H, F], H * F * 33 // 64, RULE_W4, False))
    return out


def trunk_entries():
    return [("blk.0.attn_output.weight", "q8", [64, 32], 2176, "ggufimport src=/m/syn.gguf", False),
            ("token_embd.weight", "bf16", [10, H], 10 * H * 2, "ggufimport src=/m/syn.gguf", False)]


def size_text(n):
    return f"{n} B" if n < 1024 else f"{n / 1024:.1f} KiB"


def listing_lines(entries):
    return [f"  {n:44s} {enc:8s} {'x'.join(map(str, s)):10s} {size_text(nb):>10s}  @{off:<8d} {rule}"
            for n, enc, s, nb, off, rule in entries]


def container(path):
    """The fake .rad: 4 KiB header, then each weight's bytes 256-aligned. Writes PATH, PATH.list
    (rad-info -v) and PATH.planes (rad-info --planes '*'). Returns {name: (off, bytes)}."""
    rng = random.Random(2)
    ents, off, blob = [], 4096, bytearray(rng.randbytes(4096))
    for n, enc, s, nb, rule, plain in trunk_entries() + head_entries():
        data = bf16([rng.uniform(0.5, 1.5) for _ in range(nb // 2)]) if plain else rng.randbytes(nb)
        blob += data + bytes(-len(data) % 256)
        ents.append((n, enc, s, nb, off, rule))
        off = len(blob)
    with open(path, "wb") as f:
        f.write(blob)
    with open(path + ".list", "w") as f:
        f.write("model.rad: qwen4exp, 12 units\n  name  encoding  shape  bytes  offset  rule\n")
        f.write("\n".join(listing_lines(ents)) + "\n")
    with open(path + ".planes", "w") as f:
        for n, enc, s, nb, o, rule in ents:
            f.write(f"{o} {nb} {n}:codes\n")
    return {n: (o, nb) for n, _, _, nb, o, _ in ents}


def checkpoint(folder, shards=2):
    """bf16 head experts (and one other mtp. tensor) in SHARDS files with an index."""
    os.makedirs(folder, exist_ok=True)
    rng = random.Random(3)
    tensors = {}
    for e in range(E):
        for p, shape in (("gate_proj", [F, H]), ("up_proj", [F, H]), ("down_proj", [H, F])):
            n = shape[0] * shape[1]
            tensors[f"mtp.layers.0.mlp.experts.{e}.{p}.weight"] = (shape, bf16([rng.uniform(-1, 1) for _ in range(n)]))
    tensors["mtp.fc_hidden.weight"] = ([H, 2 * H], bf16([0.25] * (2 * H * H)))
    tensors["model.layers.0.mlp.gate.weight"] = ([E, H], bf16([0.5] * (E * H)))
    names = sorted(tensors)
    wm = {}
    for i in range(shards):
        part = names[i::shards]
        fn = f"model-{i + 1:05d}-of-{shards:05d}.safetensors"
        hdr, off, body = {}, 0, b""
        for n in part:
            shape, data = tensors[n]
            hdr[n] = {"dtype": "BF16", "shape": shape, "data_offsets": [off, off + len(data)]}
            off += len(data)
            body += data
            wm[n] = fn
        h = json.dumps(hdr).encode()
        h += b" " * (-len(h) % 8)
        with open(os.path.join(folder, fn), "wb") as f:
            f.write(struct.pack("<Q", len(h)) + h + body)
    with open(os.path.join(folder, "model.safetensors.index.json"), "w") as f:
        json.dump({"metadata": {}, "weight_map": wm}, f)
    return {n: d for n, (_, d) in tensors.items()}
