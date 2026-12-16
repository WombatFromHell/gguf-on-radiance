#!/usr/bin/env python3
"""The G7 converter step's cloud checks, on small synthetic files.

    python3 -I test/g7_test.py REPO [--docker]

REPO is a gguf-on-radiance checkout. Each check prints PASS or FAIL; the exit code is the number of
failures. --docker also checks every variant's rules with rad-convert in the Radiance 2.9.0 image
(the option parse runs before the architecture is loaded, so no plugin is needed)."""
import hashlib
import http.server
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import threading

HERE = os.path.dirname(os.path.abspath(__file__))
G7 = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import fixtures  # noqa: E402

REPO = os.path.abspath(sys.argv[1])
DOCKER = "--docker" in sys.argv
T = tempfile.mkdtemp(prefix="g7test-")
fails = 0


def check(name, ok, detail=""):
    global fails
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail and not ok else ""))
    fails += not ok


def run(cmd, **kw):
    return subprocess.run(cmd, capture_output=True, text=True, **kw)


def tools_at(rev, dst, patch=False):
    os.makedirs(dst, exist_ok=True)
    a = subprocess.run(["git", "-C", REPO, "archive", rev, "tools"], capture_output=True, check=True).stdout
    subprocess.run(["tar", "-x", "-C", dst], input=a, check=True)
    if patch:
        subprocess.run(["patch", "-p1", "--quiet", "-d", dst, "-i", os.path.join(G7, "0001-skeleton-mtp-as-is.patch")], check=True)
    return os.path.join(dst, "tools")


def st_tensors(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        h = json.loads(f.read(n))
        h.pop("__metadata__", None)
        out = {}
        for k, t in h.items():
            a, b = t["data_offsets"]
            f.seek(8 + n + a)
            out[k] = f.read(b - a) if b > a else b""
        return h, out


# ---- fixtures
model_dir = os.path.join(T, "repo", "build", "model")
os.makedirs(model_dir)
MODEL = os.path.join(model_dir, "qwen3.8-flash-next-coder-iq1_m.rad")
ents = fixtures.container(MODEL)
LIST = MODEL + ".list"
GGUF = os.path.join(T, "gguf", "syn.gguf")
os.makedirs(os.path.dirname(GGUF))
fixtures.gguf(GGUF, REPO)
CK = os.path.join(T, "ck")
ck = fixtures.checkpoint(CK)

# ---- 1. the patch: --mtp-as-is keeps the donor's norm gains
base_tools = tools_at("b4fdbf7", os.path.join(T, "base"))
new_tools = tools_at("b4fdbf7", os.path.join(T, "patched"), patch=True)
sys.path.insert(0, new_tools)
import drafter  # noqa: E402

donor = open(MODEL, "rb").read()
d_def = {n: d for n, _, _, _, d in drafter.tensors(LIST, MODEL)}
d_asis = {n: d for n, _, _, _, d in drafter.tensors(LIST, MODEL, as_is=True)}
qn = "mtp.layers.0.self_attn.q_norm.weight"
o, nb = ents["blk.48.attn_q_norm.weight"]
check("as_is copies the norm gains byte for byte", d_asis[qn] == donor[o:o + nb])
check("the default still adds one to them", d_def[qn] != donor[o:o + nb] and d_def[qn] == drafter.add_one(donor[o:o + nb]))
o, nb = ents["blk.48.ffn_gate_inp.weight"]
check("plain non-norm weights are the donor's bytes either way",
      d_asis["mtp.layers.0.mlp.gate.weight"] == d_def["mtp.layers.0.mlp.gate.weight"] == donor[o:o + nb])
check("expert holes are holes", d_asis["mtp.layers.0.mlp.experts.0.gate_proj.weight"] is None)

for label, tools, extra in (("patched skeleton, --mtp-as-is", new_tools, ["--mtp-as-is"]),
                            ("patched skeleton, default", new_tools, []),
                            ("unpatched skeleton", base_tools, [])):
    out = os.path.join(T, "skel-" + label.replace(" ", "_").replace(",", ""))
    r = run([sys.executable, "-I", os.path.join(tools, "skeleton.py"), GGUF, out, "--src-path", "/m/syn.gguf",
             "--mtp-list", LIST, "--mtp-donor", MODEL] + extra)
    if r.returncode:
        check(f"{label}: runs", False, r.stderr[-300:])
        continue
    _, data = st_tensors(os.path.join(out, "model.safetensors"))
    o, nb = ents["blk.48.attn_q_norm.weight"]
    same = data[qn] == donor[o:o + nb]
    check(f"{label}: q_norm bytes {'kept' if extra else 'plus one'}", same == bool(extra))
    if extra:
        rec = open(os.path.join(out, "recipe.txt")).read().splitlines()
        check("skeleton recipe: head rules first, experts under one glob",
              rec[0].startswith("mtp.draft_head.weight") and any(l.startswith("blk.48.ffn_gate_up_exps.*.weight  gptq table=w4nl") for l in rec[:10]))
        cfg = json.load(open(os.path.join(out, "config.json")))
        check("skeleton config: mtp_num_experts", cfg.get("mtp_num_experts") == fixtures.E)
        SKEL = out
r = run([sys.executable, "-I", os.path.join(new_tools, "skeleton.py"), GGUF, os.path.join(T, "x"), "--mtp-as-is"])
check("--mtp-as-is alone is refused", r.returncode != 0 and "needs --mtp-list" in r.stderr)

# ---- 2. mtp_recipe
MR = os.path.join(G7, "mtp_recipe.py")
for v in ("e3", "e3d4", "e2"):
    r = run([sys.executable, "-I", MR, "rules", v])
    g = run([sys.executable, "-I", MR, "replace", v]).stdout.split()
    check(f"rules {v}: one per projection, matching the --replace globs",
          r.returncode == 0 and len(r.stdout.splitlines()) == len(g) == (1 if v == "e3d4" else 2)
          and all(l.split()[0].startswith(x) for l, x in zip(r.stdout.splitlines(), g)))
r = run([sys.executable, "-I", MR, "rules", "e9"])
check("unknown variant refused", r.returncode != 0)
r = run([sys.executable, "-I", MR, "sizes", LIST, "e3"])
check("sizes: head groups and a smaller total", r.returncode == 0 and "routed experts, gate_up" in r.stdout
      and "2-bit draft head" in r.stdout and "%" in r.stdout and "-" in r.stdout.splitlines()[-1].split("(")[1], r.stdout + r.stderr)
r = run([sys.executable, "-I", MR, "sizes", LIST])
check("sizes without a variant", r.returncode == 0 and "total" in r.stdout)

# index: fetched experts override the skeleton's holes
FETCHED = os.path.join(T, "mtp", "mtp-experts.safetensors")
os.makedirs(os.path.dirname(FETCHED))
r = run([sys.executable, "-I", os.path.join(G7, "mtp_fetch.py"), "--dir", CK, "--prefix", "mtp.layers.0.mlp.experts.", FETCHED])
check("mtp_fetch --dir", r.returncode == 0, r.stderr[-300:])
for v, n_expect in (("e3", 3 * fixtures.E), ("e3d4", 2 * fixtures.E)):
    sk = os.path.join(T, f"skel-{v}")
    os.makedirs(sk)
    for f in os.listdir(SKEL):
        os.symlink(os.path.relpath(os.path.join(SKEL, f), sk), os.path.join(sk, f))
    r = run([sys.executable, "-I", MR, "index", v, sk, FETCHED])
    wm = json.load(open(os.path.join(sk, "model.safetensors.index.json")))["weight_map"] if r.returncode == 0 else {}
    took = [k for k, f in wm.items() if f == "mtp-experts.safetensors"]
    link = os.path.join(sk, "mtp-experts.safetensors")
    check(f"index {v}: {n_expect} expert tensors from the fetched file, the rest from the skeleton",
          len(took) == n_expect and all(".experts." in k for k in took)
          and (v == "e3" or not any("down_proj" in k for k in took))
          and os.path.islink(link) and not os.path.isabs(os.readlink(link)) and os.path.exists(link), r.stdout + r.stderr)
# wrong shape in the fetched file is refused
bad = os.path.join(T, "bad.safetensors")
h = {"mtp.layers.0.mlp.experts.0.gate_proj.weight": {"dtype": "BF16", "shape": [2, 2], "data_offsets": [0, 8]}}
hb = json.dumps(h).encode()
open(bad, "wb").write(struct.pack("<Q", len(hb)) + hb + b"\0" * 8)
sk = os.path.join(T, "skel-bad")
os.makedirs(sk)
os.symlink(os.path.join(SKEL, "model.safetensors"), os.path.join(sk, "model.safetensors"))
r = run([sys.executable, "-I", MR, "index", "e3", sk, bad])
check("index refuses a fetched file with other shapes", r.returncode != 0 and "hole is BF16" in r.stderr)

# check: listings
new_list = os.path.join(T, "new.list")
lines = open(LIST).read().splitlines()
out = []
for ln in lines:
    if "ffn_gate_up_exps" in ln or "ffn_down_exps" in ln:
        name = ln.split()[0]
        ln = f"  {name} trellis 64x64 300 B  @999999 gptq codes=u3,tcq=16,tcq_code=mad"
    out.append(ln)
open(new_list, "w").write("\n".join(out) + "\n")
r = run([sys.executable, "-I", MR, "check", "e3", LIST, new_list])
check("check: re-encoded experts, everything else as before", r.returncode == 0 and "PASS" in r.stdout, r.stdout + r.stderr)
r = run([sys.executable, "-I", MR, "check", "e3d4", LIST, new_list])
check("check e3d4 flags the down experts it should not have touched", r.returncode != 0)
open(new_list, "w").write("\n".join(x.replace("@4096 ", "@4097 ") for x in out) + "\n")
r = run([sys.executable, "-I", MR, "check", "e3", LIST, new_list])
check("check flags a moved trunk weight", r.returncode != 0 and "blk.0.attn_output" in r.stdout)

# ---- 3. mtp_fetch over HTTP range reads


class Range(http.server.SimpleHTTPRequestHandler):
    ignore_range = False

    def translate_path(self, path):
        parts = path.split("/resolve/main/", 1)
        return os.path.join(CK, parts[1]) if len(parts) == 2 else "/nonexistent"

    def do_GET(self):
        p = self.translate_path(self.path)
        if not os.path.exists(p):
            self.send_error(404)
            return
        data = open(p, "rb").read()
        rng = self.headers.get("Range")
        if rng and not Range.ignore_range:
            a, b = map(int, rng.split("=")[1].split("-"))
            body = data[a:b + 1]
            self.send_response(206)
        else:
            body = data
            self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass


srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Range)
threading.Thread(target=srv.serve_forever, daemon=True).start()
URL = f"http://127.0.0.1:{srv.server_address[1]}"
env = dict(os.environ, no_proxy="127.0.0.1", NO_PROXY="127.0.0.1")
for k in ("http_proxy", "HTTP_PROXY", "https_proxy", "HTTPS_PROXY", "all_proxy", "ALL_PROXY"):
    env.pop(k, None)
F2 = os.path.join(T, "fetched-http.safetensors")
r = run([sys.executable, "-I", os.path.join(G7, "mtp_fetch.py"), "--repo", "x/y", "--base-url", URL,
         "--prefix", "mtp.layers.0.mlp.experts.", F2], env=env)
ok = r.returncode == 0
if ok:
    hdr, data = st_tensors(F2)
    want = {k: v for k, v in ck.items() if k.startswith("mtp.layers.0.mlp.experts.")}
    ok = data == want and all(hdr[k]["dtype"] == "BF16" for k in data)
check("mtp_fetch over HTTP: only the experts, byte for byte, from 2 shards", ok, r.stderr[-300:])
check("mtp_fetch: HTTP and --dir give the same tensors", ok and st_tensors(F2) == st_tensors(FETCHED))
r = run([sys.executable, "-I", os.path.join(G7, "mtp_fetch.py"), "--repo", "x/y", "--base-url", URL, "--list"], env=env)
check("mtp_fetch --list: default prefix mtp. lists the fc too, not the trunk",
      r.returncode == 0 and "mtp.fc_hidden.weight" in r.stdout and "model.layers" not in r.stdout)
Range.ignore_range = True
r = run([sys.executable, "-I", os.path.join(G7, "mtp_fetch.py"), "--repo", "x/y", "--base-url", URL, os.path.join(T, "z.st")], env=env, timeout=120)
check("mtp_fetch refuses a server that ignores ranges", r.returncode != 0 and "ignored the range" in (r.stderr + r.stdout))
Range.ignore_range = False
srv.shutdown()

# ---- 4. verify_planes
VP = os.path.join(G7, "verify_planes.py")
copy = os.path.join(T, "copy.rad")
shutil.copyfile(MODEL, copy)
pl = open(MODEL + ".planes").read().splitlines()
end = os.path.getsize(copy)
newpl = []
with open(copy, "ab") as f:
    for p in pl:
        o, n, name = p.split()
        if "_exps." in name:
            f.write(b"\x55" * 100)
            newpl.append(f"{end} 100 {name}")
            end += 100
        else:
            newpl.append(p)
open(copy + ".planes", "w").write("\n".join(newpl) + "\n")
glob = ["--replaced", "blk.48.ffn_gate_up_exps.*", "--replaced", "blk.48.ffn_down_exps.*"]
r = run([sys.executable, "-I", VP, MODEL, MODEL + ".planes", copy, copy + ".planes"] + glob)
check("verify_planes: PASS on an in-place style copy", r.returncode == 0 and "PASS" in r.stdout, r.stdout + r.stderr)
o, n = ents["blk.48.attn_q_norm.weight"]
with open(copy, "r+b") as f:
    f.seek(o + 3)
    b = f.read(1)
    f.seek(o + 3)
    f.write(bytes([b[0] ^ 1]))
r = run([sys.executable, "-I", VP, MODEL, MODEL + ".planes", copy, copy + ".planes"] + glob)
check("verify_planes: FAIL on one flipped bit in a kept plane", r.returncode != 0 and "attn_q_norm" in r.stdout)
r = run([sys.executable, "-I", VP, MODEL, MODEL + ".planes", MODEL, MODEL + ".planes"] + glob)
check("verify_planes: FAIL when the experts did not move", r.returncode != 0)

# ---- 5. rule syntax in the Radiance image
if DOCKER:
    IMG = os.environ.get("IMAGE", "mirror.gcr.io/stilldeadcode/radiance:2.10.1")
    for v in ("e3", "e3d4", "e2"):
        d = os.path.join(T, "dock-" + v)
        os.makedirs(os.path.join(d, "ck"))
        shutil.copyfile(os.path.join(CK, "model-00001-of-00002.safetensors"), os.path.join(d, "ck", "model.safetensors"))
        json.dump({"architectures": ["Nope"]}, open(os.path.join(d, "ck", "config.json"), "w"))
        open(os.path.join(d, "r.txt"), "w").write(run([sys.executable, "-I", MR, "rules", v]).stdout)
        r = run(["docker", "run", "--rm", "--network", "none", "--entrypoint", "/opt/radiance/bin/rad-convert",
                 "-v", f"{d}:/w", IMG, "/w/ck", "--recipe", "/w/r.txt", "--cpu", "--plan-only", "-o", "/w/o.rad"])
        txt = r.stdout + r.stderr
        n = len(open(os.path.join(d, "r.txt")).read().splitlines())
        check(f"rad-convert parses the {v} rules", re.search(rf"recipe\s+{n} rule\(s\)", txt) is not None and "takes no option" not in txt, txt[-400:])
    # and the image does refuse a bad option, so the check means something
    open(os.path.join(d, "r.txt"), "a").write("blk.*  gptq codes=u3 bogus=1\n")
    r = run(["docker", "run", "--rm", "--network", "none", "--entrypoint", "/opt/radiance/bin/rad-convert",
             "-v", f"{d}:/w", IMG, "/w/ck", "--recipe", "/w/r.txt", "--cpu", "--plan-only", "-o", "/w/o.rad"])
    check("rad-convert refuses a bad option (control)", "takes no option 'bogus'" in r.stdout + r.stderr)

# ---- 6. g7_convert.sh end to end with a fake podman
R = os.path.join(T, "repo")
shutil.rmtree(os.path.join(R, "tools"), ignore_errors=True)
tools_at("b4fdbf7", R)                         # the host's tree: without the patch
for d in ("build/cmake/radiance_home", "build/stub_home"):
    os.makedirs(os.path.join(R, d))
sha = hashlib.sha256(open(MODEL, "rb").read()).hexdigest()
server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Range)
threading.Thread(target=server.serve_forever, daemon=True).start()
FLOG = os.path.join(T, "fake.log")
wrap = os.path.join(T, "podman")
open(wrap, "w").write(f'#!/bin/sh\nexec {sys.executable} -I {os.path.join(HERE, "fake_podman.py")} "$@"\n')
os.chmod(wrap, 0o755)
env2 = dict(env, PODMAN=wrap, FAKE_LOG=FLOG, FAKE_ORIG=MODEL, GGUF=GGUF, MMPROJ="none",
            G7_EXPECT_SHA=sha, HF_REPO="x/y", HF_BASE_URL=f"http://127.0.0.1:{server.server_address[1]}")
SH = os.path.join(G7, "g7_convert.sh")
r = run(["bash", SH, "all", "e3"], cwd=R, env=env2, timeout=600)
txt = r.stdout + r.stderr
open(os.path.join(T, "all.log"), "w").write(txt)
check("g7_convert.sh all e3 (fake podman) runs to the end", r.returncode == 0 and "DRAFTER_MODEL=build/g7/e3/qwen3.8-flash-next-coder-iq1_m.rad" in txt, txt[-800:])
check("...the sha check ran before and after", txt.count("model unchanged: " + sha) == 2)
check("...the plan ran before the conversion",
      "--plan-only" in open(FLOG).read() and open(FLOG).read().index("--plan-only") < open(FLOG).read().rindex("--in-place"))
check("...the fake saw no rule broken", "FAKE FAIL" not in open(FLOG).read())
check("...mtp_recipe check and verify_planes passed", txt.count("PASS:") == 2)
check("...the original is byte for byte as it was", hashlib.sha256(open(MODEL, "rb").read()).hexdigest() == sha)
check("...the host's tools/ was not changed", "mtp-as-is" not in open(os.path.join(R, "tools", "skeleton.py")).read())
r = run(["bash", SH, "convert", "e3"], cwd=R, env=env2, timeout=120)
check("a second convert of the same variant is refused", r.returncode != 0 and "already converted" in r.stderr)
r = run(["bash", SH, "convert", "e3d4"], cwd=R, env=env2, timeout=300)
check("convert e3d4 after all e3 (reuses list, fetch and skel)", r.returncode == 0, (r.stdout + r.stderr)[-600:])
open(os.path.join(R, "build/g7/e3/qwen3.8-flash-next-coder-iq1_m.rad.unref"), "w").write("4096 1024\n")
r = run(["bash", SH, "punch", "e3"], cwd=R, env=env2, timeout=60)
check("punch e3 reads the unreferenced ranges", r.returncode == 0 and "punched" in r.stdout, r.stderr[-300:])
env3 = dict(env2, G7_EXPECT_SHA="0" * 64)
r = run(["bash", SH, "check"], cwd=R, env=env3, timeout=120)
check("check stops on a model with another sha256", r.returncode != 0 and "expected 000" in r.stderr)
server.shutdown()

print(f"\n{fails} failed" if fails else "\nall passed", f"(work in {T})")
sys.exit(fails)
