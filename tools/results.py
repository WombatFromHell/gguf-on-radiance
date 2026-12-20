#!/usr/bin/env python3
"""The results table. tools/measure.sh calls this; by hand only `tools/results.py table` is needed, after editing a row.

    results.py config speed|kl SERVED.yaml    the measuring config made from a served one, on stdout
    results.py speed PACK OUTDIR MODEL.rad    add a BetterBench run to benchmark/results/PACK.json
    results.py sizes PACK GGUF                what the pack's first GGUF shard (a path or a URL) holds, for the system RAM column
    results.py kl PACK OUTDIR REFDIR          add a kld-ref report
    results.py table                          benchmark/results/*.json -> docs/RESULTS.md
    results.py ram                            the system RAM tables of README.md and docs/SERVE.md, from the same files"""
import datetime
import glob
import json
import os
import re
import statistics as st
import subprocess
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROWS = os.path.join(HERE, "benchmark", "results")


def config(kind, path):
    y = open(path).read()

    def put(key, val):
        nonlocal y
        y, n = re.subn(rf"(?m)^(\s+){key}:.*$", rf"\g<1>{key}: {val}", y)
        if not n:                                      # a key the served config leaves at its default
            y = re.sub(r"(?m)^(    )(tp: .*)$", rf"\g<1>\g<2>\n    {key}: {val}", y, count=1)

    def drop(key):
        nonlocal y
        y = re.sub(rf"(?m)^\s+{key}:.*\n", "", y)

    if kind == "speed":
        put("max-model-len", 131072), put("max-num-seqs", 2), put("min-tokens", 131072), put("max-tokens", 262144)
        put("kv-cache-dtype", "i8"), put("reasoning-effort", "low"), put("prefix-cache-mib", 1024), put("checkpoint-slots", 20)
    else:
        put("max-num-seqs", 1), put("min-tokens", 32768), put("kv-cache-dtype", "bf16"), put("num-speculative-tokens", 0)
        for k in ("draft-coupling", "vision-tower-placement", "prefix-cache-mib", "prefix-cache-ttl", "checkpoint-slots"):
            drop(k)
        put("deterministic", "true"), put("kld-ref", "/kldref"), put("kld-out", "/cache/kld/out.json")
    sys.stdout.write(y)


def save(pack, key, val):
    p = os.path.join(ROWS, pack + ".json")
    d = json.load(open(p)) if os.path.exists(p) else {"pack": pack}
    val["date"] = datetime.date.today().isoformat()
    val["plugins"] = subprocess.check_output([os.path.join(HERE, "tools", "source_id.sh")], text=True)[:12]
    d[key] = val
    json.dump(d, open(p, "w"), indent=1)
    print(f"{p}: {key} {val}")


def speed(pack, out, model):
    d = json.load(open(os.path.join(out, "results.json")))
    w = d["config"]["weights"]
    med = {c: st.median(r["decode_tps"] for r in runs if r.get("ok")) for c, runs in d["single_stream"].items() if c in w}
    conc = {c["level"]: round(c["aggregate_tps"], 1) for c in d["concurrency"]}
    pre = {p["target_depth"]: round(st.median(p["pp_tps"])) for p in d["prefill"]}
    log = open(os.path.join(out, "serve.log"), errors="replace").read()
    kv = re.search(r"grow to ([\d.]+) GiB a card -- (\d+) tokens of context.*?([\d.]+) KiB a token at kv-cache-dtype (\w+)", log)
    mem = dict(l.split()[:2] for l in open(os.path.join(out, "memory.txt")) if len(l.split()) == 2)
    ram = sum(int(mem[k]) for k in ("anon", "shmem", "kernel"))
    save(pack, "speed", dict(
        decode=round(sum(med[c] * w[c] for c in med) / sum(w[c] for c in med), 1), total=conc, prefill=pre,
        kv_tokens=int(kv[2]), kv_kib_token=float(kv[3]), kv=kv[4], ram_gib=round(ram / 2**30, 1),
        pack_gib=round(os.path.getsize(model) / 2**30, 1)))


def kl(pack, out, ref):
    import numpy as np
    r = np.fromfile(os.path.join(out, "out.json.rows"), np.float32).reshape(-1, 4)     # KL, NLL, reference NLL, top-1
    man = json.load(open(os.path.join(ref, "kld.json")))
    assert len(r) == man["rows"], "not this reference's positions"
    g = os.path.join(ref, "gen.u8")
    masks = {"all": np.ones(len(r), bool)}
    if os.path.exists(g):
        masks["written"] = np.fromfile(g, np.uint8).astype(bool)
    v = {k: dict(n=int(m.sum()), mean=float(r[m, 0].mean(dtype=np.float64)), median=float(np.median(r[m, 0])),
                 p99=float(np.percentile(r[m, 0], 99)), top1=float(r[m, 3].mean(dtype=np.float64))) for k, m in masks.items()}
    save(pack, "kl", dict(reference=man["model"], corpus=man["corpus_fnv1a64"], **v))


def sizes(pack, src):
    sys.path.insert(0, os.path.join(HERE, "tools"))
    import gguflib
    import urllib.request
    n = 24 << 20                                       # the header and the tensor list
    b = (urllib.request.urlopen(urllib.request.Request(src, headers={"Range": f"bytes=0-{n - 1}"}), timeout=90)
         if "://" in src else open(src, "rb")).read(n)
    s = dict(experts=0, embedding=0, dense=0)
    for k, t in gguflib.Header(b).tensors.items():
        s["experts" if "_exps" in k else "embedding" if k.startswith("token_embd") else "dense"] += t.nbytes
    save(pack, "sizes", {k: round(v / 2**30, 2) for k, v in s.items()})


def system_ram(z, contexts=2, snapshots=20, kv=3.69, rest=6.0):
    """GiB a machine needs for `contexts` requests of 256K (int8 KV), `snapshots` GDN snapshots each, a 1 GiB prefix cache and
    `rest` for the system, on one 32 GB card. The constants are from Radiance 2.10.1's startup logs: 29.88 GiB of the card for
    dense weights, experts and KV, of which 0.27 more dense than the GGUF has (the draft head) and 0.74 for prompt staging;
    in RAM the draft head's experts and spare slots (1.36), the vision tower (0.84), room in the pool (1.0, and 0.41 for each
    further context) and the server (1.04)."""
    on_card = 29.88 - (z["dense"] + 0.27) - 0.74 - contexts * kv
    pool = z["experts"] - on_card + z["embedding"] + 0.84 + 1.36 + 1.0 + 0.41 * (contexts - 1)
    return pool + contexts * snapshots * 111 / 1024 + 1.0 + 1.04 + rest


def machine(gib):
    return next(m for m in (16, 24, 32, 40, 48, 64, 96, 128) if m >= gib)


KV = (("i8", 13.91), ("i6r", 10.7), ("i4r", 7.4))        # KiB a token, from Radiance's startup log
STATE = 0.214                                           # GiB of GDN state a request, in the KV pool
MACHINES = (16, 24, 32, 40, 48, 64)


def ram():
    rows = [json.load(open(p)) for p in glob.glob(os.path.join(ROWS, "*.json"))]
    rows = [d for d in rows if d.get("cards") == 1 and "sizes" in d]
    z = [(d["model"].replace("Qwen3.8-", ""), d["quant"].replace("GSQ-RCO ", ""), d["sizes"]) for d in rows]
    z.sort(key=lambda m: system_ram(m[2], 1))
    fit = ["| model | GGUF quant | KV cache | " + " | ".join(f"{m} GB" + " system RAM" * (m == 16) for m in MACHINES) + " |", "|" + "---|" * 9]
    for name, quant, s in z:
        for f, kib in KV:
            need = [system_ram(s, c, kv=2**18 * kib / 2**20 + STATE) for c in (1, 2, 3, 4)]
            n = [sum(x <= m for x in need) for m in MACHINES]
            fit.append(f"| {name} | {quant} | `{f}`{' (default)' * (f == 'i8')} | " + " | ".join(f"{c} x 256K" if c else "-" for c in n) + " |")
    base = ["| model | GGUF quant | " + " | ".join(f"`{f}`" + " (default)" * (f == "i8") for f, _ in KV) + " |", "|" + "---|" * 5]
    base += [f"| {name} | {quant} | " + " | ".join(f"{system_ram(s, 1, kv=2**17 * k / 2**20 + STATE):.1f} GiB" for _, k in KV) + " |"
             for name, quant, s in z]
    cost = ["| KV cache | 100,000 tokens | tokens a GiB | against `i8` |", "|---|---|---|---|"]
    cost += [f"| `{f}`{' (default)' * (f == 'i8')} | {1e5 * k / 2**20:.2f} GiB | {round(2**20 / k, -2):,.0f} | "
             + ("-" if f == "i8" else f"{KV[0][1] / k - 1:+.0%} tokens") + " |" for f, k in KV]
    i8 = KV[0][1] / 2**20                                # GiB a token
    top = ["| model | GGUF quant | 1 x 128K | 1 x 256K | 2 x 256K |", "|---|---|---|---|---|"]
    top += [f"| {name} | {quant} | " + " | ".join(f"{system_ram(s, c, kv=n * i8 + STATE):.1f} GiB" for c, n in ((1, 2**17), (1, 2**18), (2, 2**18))) + " |"
            for name, quant, s in z]
    for f, tags in (("README.md", (("ram-top", top),)), (os.path.join("docs", "SERVE.md"), (("ram-fit", fit), ("ram-base", base), ("ram-cost", cost)))):
        p = os.path.join(HERE, f)
        t = open(p).read()
        for tag, L in tags:
            a, b = f"<!-- {tag}: tools/results.py ram -->\n", f"<!-- end {tag} -->"
            i, j = t.index(a) + len(a), t.index(b)
            t = t[:i] + "\n".join(L) + "\n" + t[j:]
        open(p, "w").write(t)


def table():
    def cell(f):
        try:
            return f()
        except (KeyError, TypeError):
            return "-"
    rows = [json.load(open(p)) for p in glob.glob(os.path.join(ROWS, "*.json"))]
    rows.sort(key=lambda d: (d.get("order", 99), d["pack"]))
    L = []
    for d in rows:
        s, k = d.get("speed"), d.get("kl")
        L.append("| " + " | ".join([
            d.get("model", d["pack"]), d.get("quant", "-"), str(d.get("cards", 1)),
            cell(lambda: f"{d.get('vram_gib') or d['sizes']['experts'] + d['sizes']['dense']:.1f}"),
            cell(lambda: f"{k['written']['mean']:.4f}"), cell(lambda: f"{k['written']['p99']:.2f}"),
            cell(lambda: f"{100 * k['written']['top1']:.2f} %"),
            cell(lambda: f"{s['decode']:.1f}"), cell(lambda: f"{s['total']['2']:.1f}"),
            cell(lambda: f"{s['prefill']['32000']:,}"),
            cell(lambda: f"{s['kv_tokens']:,} ({s['kv']})"), "-" if d.get("cards", 1) > 1 else cell(lambda: "{0:.0f} ({1} GB machine)".format(system_ram(d["sizes"]), machine(system_ram(d["sizes"]))))]) + " |")
    p = os.path.join(HERE, "docs", "RESULTS.md")
    t = open(p).read()
    a, b = "<!-- table: tools/results.py -->\n", "<!-- end -->"
    i, j = t.index(a) + len(a), t.index(b)
    head = ("| model | quant | cards | VRAM for all weights, GiB | KL mean | KL p99 | top-1 | decode, tok/s | two requests, total tok/s | "
            "prefill at 32K, tok/s | KV tokens | system RAM for 2 x 256K, GiB |\n|" + "---|" * 12 + "\n")
    open(p, "w").write(t[:i] + head + "\n".join(L) + "\n" + t[j:])
    print("docs/RESULTS.md:", len(L), "rows")


if __name__ == "__main__":
    a = sys.argv[1:]
    {"config": config, "speed": speed, "kl": kl, "sizes": sizes, "ram": ram, "table": table}[a[0]](*a[1:])
