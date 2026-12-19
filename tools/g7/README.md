# G7 / B11: a smaller MTP drafter for the Coder

> Kept as it was run in December 2026. `llama` is the test host; its paths, and branches since merged or dropped, won't
> exist elsewhere. Read it as a record. To build and serve, start from the [README](../../README.md).

Written 13 Dec 2026 (Brisbane) in the cloud. **Nothing here has run on llama or the GPU** (B11 was set aside on 13 Dec and not run in the 14 Dec drafter round; `docs/attempts/README.md`). The tools were
checked on small synthetic files (`test/g7_test.py`, 45 checks, all pass), including the whole host script
with a stand-in podman and the recipe rules parsed by rad-convert in the Radiance 2.9.0 image.

## What it re-encodes, and what it can't

The MTP head is not a separate file: it sits inside the served `.rad` as layer 48 (`blk.48.*`, `mtp.*`).
So the "drafter file" is a **copy of the .rad** in its own folder, `build/g7/<variant>/qwen3.8-flash-next-coder-iq1_m.rad`,
in which only the head's **512 routed experts** are re-encoded. Every other byte of the copy stays where it
was (rad-convert `--in-place --replace` writes the new experts past the end). The original file is never
written: it is mounted read-only, and its sha256 is checked before and after (b3877a7d…3f3ba).

The rest of the head is already at the smallest form the engine reads:

| part | now | why it stays |
|---|---|---|
| draft head | 2-bit, groups of 128 | the MTP head's kernel reads only that form |
| fc_hidden, fc_embedding | fp8 (E4M3) | bf16 or E4M3 rows only |
| connection mixing (hc) | fp8 | bf16 or E4M3 only |
| attention | 3- and 4-bit trellis | already small |
| shared expert down | int8 | K = 640, which the trellis GEMMs don't take (K must be a multiple of 256) |
| **routed experts** | **4-bit table (w4nl64), about 1.3 GB** | **re-encoded here** |

The new values come from the real bf16 experts of `Qwen/Qwen3.8-Flash-Next` (the checkpoint the donor head
was quantised from), fetched by range reads, about 5 GB. They are not re-quantised from today's 4-bit codes.

## Variants

| variant | gate_up | down | experts, est. | change |
|---|---|---|---|---|
| e3d4 | 3-bit trellis | as now (4-bit table) | about 1.06 GB | −18 %, 0.23 GB VRAM freed |
| **e3** (suggested first) | 3-bit trellis | 3-bit trellis | about 0.95 GB | −27 %, 0.35 GB VRAM freed |
| e2 | 2-bit trellis | 3-bit trellis | about 0.74 GB | −43 %, 0.56 GB VRAM freed |

The rules are the IQR form the trunk's own experts use (computed trellis, one f32 scale a row, rotated 128
wide; `mtp_recipe.py rules e3` prints them). With no calibration data gptq rounds to nearest, as the donor's
head experts were.

**Expected gain, honestly: small.** A decode step reads about 43 MB of head experts; e3 saves about 12 MB of
that, roughly 0.02 ms at the card's bandwidth, against a step of well over 10 ms: about 0.2 % or less. That's under the sitting's 0.5 % bar on its own.
The larger possible win is the freed VRAM, if it lets more trunk experts out of the 4 GiB host pool; that
depends on placement and can only be seen on llama. Lower-bit experts can also lower acceptance, which
would make it slower. **Output can't change**: the trunk verifies every drafted token, so B11 must still
match the depth-1 reference byte for byte, and the sitting checks that.

## Host steps (llama)

On the `g9-stack` branch this folder is `tools/g7/`.
Run from the repo root on the branch the sitting uses. It needs the built tree (`build/cmake/radiance_home`,
`build/stub_home`, README steps 5 and 6), podman with `docker.io/stilldeadcode/radiance:2.10.1`, the GGUF
shards and mmproj, and network to huggingface.co.

```
cd ~/source/gguf-on-radiance
export GGUF=MODELDIR/...IQ1_M-00001-of-00002.gguf MMPROJ=MODELDIR/mmproj-Qwen3.8-Flash-Next-BF16.gguf
bash tools/g7/g7_convert.sh check        # tools, disk, sha256 (a few minutes, changes nothing)
bash tools/g7/g7_convert.sh list         # rad-info of the model; head sizes now and per variant
bash tools/g7/g7_convert.sh fetch        # ~5 GB of bf16 experts into build/g7/mtp/ (HF_TOKEN if gated)
bash tools/g7/g7_convert.sh skel         # skeleton, from a patched copy of tools/ (repo untouched)
bash tools/g7/g7_convert.sh convert e3   # copy, plan, convert, verify, sha256 again
```

`all e3` runs the five in one go. `convert` first runs `rad-convert --plan-only` on the copy, so a rule the
plugin or kernels refuse stops it before anything is written. If e3 is refused, try e3d4. `verify` checks
that the copy lists every other weight exactly as the original and samples every kept plane byte for byte
(`FULL=1` compares all of it, about two reads of the file). `punch e3` gives back the copy's old expert
planes on disk (about 1.3 GB).

- **Disk:** about 1.5 GB a variant if the filesystem does reflink copies (btrfs, xfs), else a full 56 GB copy each;
  `check` says which. Plus 5 GB for the fetched experts and a little for the skeleton.
- **Time:** the fetch depends on the link; the copy is instant with reflink, several minutes without; the
  trellis quantising of 1,024 expert matrices on the CPU I couldn't time here (a guess: under an hour).
- **Undo:** delete `build/g7/`. Nothing else is changed: not `serve/`, not `build/model/`, not the repo's `tools/`.

## How the G9 sitting uses it

Step 7 of `g9_sitting.sh` serves B11 when `DRAFTER_MODEL` is set. The copy has the same file name as the
original, so `serve/coder-mtp.yaml` (`model: /model/qwen3.8-flash-next-coder-iq1_m.rad`) works unchanged
and `DRAFTER_CONFIG` stays empty:

```
cat build/g7/e3/qwen3.8-flash-next-coder-iq1_m.rad > /dev/null      # warm it: the copy's page cache starts cold
DRAFTER_MODEL=build/g7/e3/qwen3.8-flash-next-coder-iq1_m.rad BRANCH=g9-stack bash tools/g9/g9_sitting.sh run
```

The row passes only if every prompt matches H0 and it is at least 0.5 % faster than all-off. Read the
drafted / accepted counts and the VRAM headroom line in its serve and sweep output: those say whether a
miss came from lower acceptance or from too little gain.

## What I couldn't check from the cloud

- The real head sizes and rule text (`list` prints them; the estimates above are from the donor's card).
- Whether the plugin's planner takes a trellis expert in the MTP head (the plan step answers this before writing).
- That `Qwen/Qwen3.8-Flash-Next` is reachable from llama and names its experts `mtp.layers.0.mlp.experts.N.{gate,up,down}_proj.weight`
  (`fetch` stops with the list if not).
- That the skeleton made with `--mtp-as-is` matches the served file exactly; `--in-place` refuses if any held weight
  would change, so a mismatch stops at the plan, not in the file.

## Files

- `g7_convert.sh`: the host steps above.
- `mtp_fetch.py`: fetches named checkpoint tensors by HTTP range reads (stdlib only).
- `mtp_recipe.py`: variants, rules, `--replace` globs, size table, the index that points the re-encoded experts at the
  fetched file, and the listing check.
- `verify_planes.py`: compares the copy's planes with the original's.
- `0001-skeleton-mtp-as-is.patch`: adds `tools/skeleton.py --mtp-as-is` (keep the donor's norm gains as stored, since
  the served file's are already +1). The script applies it to a copy of `tools/`; it's also committed locally on the
  cloud branch, not pushed.
- `test/`: the cloud checks (`python3 -I test/g7_test.py REPO [--docker]`).

## Last step

Run the conversion and test once you say yes.
