#!/usr/bin/env python3
"""Full next-token distributions from a running server, and their KL divergence between builds.

The API reports at most 20 alternatives, so the whole row of scores is taken from Radiance's buffer
probe: run the server with `server: log: trace` and
    RADIANCE_DUMP_BUF=logits RADIANCE_DUMP_BYTES=2000000 RADIANCE_DUMP_DIR=/cache/dump
(/cache is build/cache on the host).

    kld.py collect DUMPDIR OUT.npy SOURCEDIR     SOURCEDIR: a Radiance checkout, for prompt text
    kld.py compare REF.npy OTHER.npy...

The prompt set is fixed: 30 code, 30 prose, 30 tool-call and 10 long positions (KLD_LIMIT=N
collects the first N). Each prompt opens
with its own number, so none reuses another's cache."""
import glob
import json
import os
import sys
import urllib.request

import numpy as np

BASE = "http://127.0.0.1:5810"
MODEL = "qwen3.8-flash-next-coder"
TOOLS = [{"type": "function", "function": {
    "name": "write_file", "description": "Write a file in the repository",
    "parameters": {"type": "object", "required": ["path", "content"],
                   "properties": {"path": {"type": "string"}, "content": {"type": "string"}}}}}]
GROUPS = (("code", 30), ("prose", 30), ("tool", 30), ("long", 10))


def prompts(src):
    def text(pattern):
        return "".join(open(f, errors="ignore").read() for f in sorted(glob.glob(os.path.join(src, pattern))))
    code, prose = text("core/*.cpp"), text("docs/*.md")
    out = []
    for i in range(30):                                      # 600 .. 3,000 tokens, any cut point
        out.append(("completions", {"prompt": f"// Case {i}.\n" + code[20000 + i * 31000:][:2200 + 317 * i]}))
    for i in range(30):
        out.append(("completions", {"prompt": f"Case {i + 30}.\n" + prose[1000 + i * 9000:][:2200 + 317 * i]}))
    for i in range(30):
        ask = (f"Case {i + 60}. Here is part of a file.\n```\n" + code[500000 + i * 17000:][:1500 + 200 * i] +
               "\n```\nUse the write_file tool to save a short summary of it to notes/summary.md.")
        out.append(("chat/completions", {"messages": [{"role": "user", "content": ask}], "tools": TOOLS}))
    for i in range(10):                                      # about 8,000 .. 20,000 tokens
        out.append(("completions", {"prompt": f"// Case {i + 90}.\n" + code[i * 90000:][:28000 + 5000 * i]}))
    return out


def collect(dumpdir, out, src):
    os.makedirs(dumpdir, exist_ok=True)
    rows, off_by = [], 0.0
    extra = [float(x) for x in os.environ.get("KLD_CUTS", "").split(",") if x]   # more positions: the prompt cut here
    multi, mrows = [], []
    for api, body in prompts(src)[:int(os.environ.get("KLD_LIMIT", "100"))]:
        for cut in [1.0] + (extra if api == "completions" and len(body["prompt"]) < 20000 else []):
            row = one(dumpdir, api, body, cut)
            if cut == 1.0:
                rows.append(row[0]); off_by = max(off_by, row[1])
            multi.append(row[0])
    np.save(out.replace(".npy", ".multi.npy"), np.stack(multi))
    np.save(out, np.stack(rows))
    print(f"{len(rows)} distributions over {rows[0].size} tokens ({len(multi)} with cuts); "
          f"largest gap to the server's own top logprob {off_by:.2e}")


def one(dumpdir, api, body, cut):
    if True:
        for f in glob.glob(os.path.join(dumpdir, "*")):
            os.remove(f)
        if cut < 1.0:
            body = dict(body, prompt=body["prompt"][:int(len(body["prompt"]) * cut)])
        body = {"model": MODEL, "max_tokens": 1, "temperature": 0, **body}
        body.update({"logprobs": True, "top_logprobs": 1} if api.startswith("chat") else {"logprobs": 1})
        req = urllib.request.Request(f"{BASE}/v1/{api}", json.dumps(body).encode(), {"Content-Type": "application/json"})
        lp = json.load(urllib.request.urlopen(req, timeout=900))["choices"][0]["logprobs"]
        said = lp["content"][0]["logprob"] if api.startswith("chat") else lp["token_logprobs"][0]
        files = glob.glob(os.path.join(dumpdir, "*-logits.bin"))
        if not files:
            sys.exit("no dump: is the probe on, and DUMPDIR the server's?")
        last = max(files, key=lambda f: (int(os.path.basename(f).split("-")[0]), os.path.getmtime(f)))
        z = np.fromfile(last, dtype=np.float32).astype(np.float64)
        z -= z.max()
        z -= np.log(np.exp(z).sum())
        return z.astype(np.float32), abs(float(z.max()) - said)     # the dump is the row the server sampled


def compare(ref, others):
    if ref.endswith(".multi.npy"):
        a = np.load(ref).astype(np.float64)
        for path in others:
            b = np.load(path).astype(np.float64)
            kl = np.maximum((np.exp(a) * (a - b)).sum(axis=1), 0.0)
            print(f"{os.path.basename(path):24s} {len(kl)} positions: KLD mean {kl.mean():.5f} +- {kl.std() / len(kl) ** 0.5:.5f}  "
                  f"median {np.median(kl):.5f}  p90 {np.quantile(kl, 0.9):.5f}  p99 {np.quantile(kl, 0.99):.5f}  "
                  f"top token differs {int((a.argmax(1) != b.argmax(1)).sum())}/{len(kl)}")
        return
    full = np.load(ref).astype(np.float64)
    for path in others:
        b = np.load(path).astype(np.float64)
        a = full[:len(b)]                                    # a short run (KLD_LIMIT) compares its part
        kl = np.maximum((np.exp(a) * (a - b)).sum(axis=1), 0.0)
        top5 = np.argsort(-a, axis=1)[:, :5]
        gap = np.abs(np.take_along_axis(a, top5, 1) - np.take_along_axis(b, top5, 1))
        flips = int((a.argmax(1) != b.argmax(1)).sum())
        print(f"{os.path.basename(path):24s} KLD mean {kl.mean():.5f}  p99 {np.quantile(kl, 0.99):.5f}  "
              f"max {kl.max():.5f} | top-5 logprob gap median {np.median(gap):.3f} | top token differs {flips}/{len(a)}")
        at, parts = 0, []
        for name, n in GROUPS:
            if at < len(kl):
                parts.append(f"{name} {kl[at:at + n].mean():.5f}")
            at += n
        print(" " * 24, "mean by group:", "  ".join(parts))


if __name__ == "__main__":
    if len(sys.argv) == 5 and sys.argv[1] == "collect":
        collect(sys.argv[2], sys.argv[3], sys.argv[4])
    elif len(sys.argv) > 3 and sys.argv[1] == "compare":
        compare(sys.argv[2], sys.argv[3:])
    else:
        sys.exit(__doc__)
