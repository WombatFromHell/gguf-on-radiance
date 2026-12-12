# Roadmap: from the build as it stands to "finished"

Every open check, plan and topic, in dependency order: an item comes after what it needs. Each says what
finishing it **unlocks**, what it **needs**, and **done when**. Status is as of 2026-12-12. Nothing here
changes Radiance core; everything is a plugin, a script or a document.

"Finished" means: the served build (five-format int8 experts, MTP depth 1) has measured quality against
the exact build, a known explanation for each output difference, a reproducible path from the GGUF to the
served file, and a recorded decision on every speed idea.

## Stage 0: groundwork that blocks later stages

**0.1 Clean-machine replay of the README steps.**
- Unlocks: trust in every other result; they were produced on one machine with scripts that were
  assembled afterwards.
- Needs: a second machine or a wiped work directory; about 170 GB of disk; the model download.
- Done when: steps 1-8 of the README run in order without edits, and the smoke test and
  `tests/mtp_bench.py` reproduce the speed table within run-to-run noise. Every deviation is fixed in the
  scripts or the README.

**0.2 Make the MTP head scriptable.**
- Unlocks: 0.1 (today a clean conversion has no head), and a conversion that serves
  `serve/coder-mtp.yaml` without a donor container.
- Needs: `tools/drafter.py` and `tools/skeleton.py` (they describe the head); the donor quant's licence
  check in `THIRD_PARTY.md`.
- Done when: `tools/convert.sh` (or one more script) produces a `.rad` with the head, including the
  nine norm gains (+1), and that file serves at the same speed and with the same acceptance (78 / 63 / 81 %
  at depth 1) as the hand-patched one. Needs a full reconversion, about an hour of CPU.

**0.3 The GSM8K prompts file and the KLD references.**
- Unlocks: `tests/overnight.sh` (it stops without `build/gsm8k/prompts.jsonl`, `ref2.multi.npy` and
  `ctl2.multi.npy`).
- Needs: `tests/gsm8k_raw.py prompts` (with `GSM8K_REFERENCE` set to an lm-eval samples file) or
  another way to get the same 150 five-shot prompts; `tests/kld_refs.sh`; the exact and int8 builds from
  `tests/build_variants.sh`.
- Done when: the three files exist, and `tests/kld.py compare ref2 ctl2` reproduces the control
  figure (mean about 0.055).

## Stage 1: quality of the served build

**1.1 Blank replies in GSM8K.** 44 of 150 replies were blank at depth 0 on the matrix-core build; cause unknown.
- Unlocks: a GSM8K number worth comparing (64.0 % is probably an undercount), and 1.3.
- Needs: a running server; the raw-reply records of `tests/gsm8k_raw.py` (they keep every response and the finish reason).
- Done when: a handful of blank ids replayed at depth 0 show whether they are thinking text, a stop
  condition or an empty generation, and the scorer or the config is fixed so blanks are either gone or
  explained.

**1.2 KLD of the int8 build, four and five formats.**
- Unlocks: the claim that the int8 expert kernels are safe to serve (today: four formats, 90 positions,
  mean 0.063; five formats not run).
- Needs: 0.3; `tests/kld_run.sh` via `tests/overnight.sh` steps `kld-four` and `kld-five`.
- Done when: both runs score against `ref2` and the `ctl2` control, and the five-format mean is at or
  under the limit 0.083 (1.5x the control 0.055). Over the limit: serve four formats
  (`tests/serve_i8.sh`) and decide about iq3_xxs separately.

**1.3 GSM8K and IFEval, exact build against int8.**
- Unlocks: the headline quality statement for the README; the go/no-go on the five-format build.
- Needs: 0.3, 1.1, 1.2; `tests/quality.sh` (lm-eval, `LM_EVAL_DIR`, `NLTK_DATA`) and `tests/gsm8k_raw.py`; the
  overnight pass runs GSM8K for exact, four and five formats and compares them.
- Done when: the three arms are within the sampling error of each other (150 questions gives stderr about
  3.9 points, so a larger sample is needed to see a 1-2 point difference), or a difference is traced to one format.

**1.4 The full overnight pass itself.** `tests/overnight.sh` chains 1.2 and 1.3 with a speed repeat.
- Unlocks: all of Stage 1 in one unattended run; it restores the server when it ends.
- Needs: 0.3, a start time (it takes the card for most of a night), nobody else on the card.
- Done when: `status.txt`, `kld-summary.txt`, `speed-summary.txt` and `gsm8k-compare.txt` exist in its
  output directory and the README's Correctness and Quality paragraphs are replaced by their numbers.

## Stage 2: output differences to explain

**2.1 Long-context output differs from depth 0 at MTP depth 1.** On a 44K-token prompt greedy text
diverges within about 300 characters; short prompts are byte-identical.
- Unlocks: knowing whether depth 1 is safe for long agent sessions, which is the use the 262,144 context is for.
- Needs: `tests/mtp_sweep.py` with a long prompt you supply; depth 0 and depth 1 on the same file; the
  logits probe (`tests/kld_run.sh`) to compare the first diverging position.
- Done when: the first diverging token is located and attributed (near-tie in the logits, which would be
  benign, or a verify-path difference) and the README Known issues entry is closed or becomes a bug with a fix.

**2.2 Re-check MTP depth and the int8 token cap after the kernels settle.**
- Unlocks: confidence that depth 1 is still the best setting; today depth 2 and 3 tie it only with the cap raised to 4.
- Needs: 1.2 (any kernel change invalidates the sweep); `tests/mtp_sweep.sh`.
- Done when: the sweep table is regenerated on the final build and the served depth is confirmed or changed.

**2.3 Accuracy of the int8 kernels at 8 rows (`Q4G_I8_MAXM=8`).**
- Unlocks: a DFlash2 run at 7 tokens on the int8 path (8 verify rows; today they fall to the exact
  kernels and the step costs 69.6 ms), and possibly MTP depth 2 and 3 with more headroom.
- Needs: `tests/moe_bench.sh i8` and the kernel error check at M=8 (checked only up to 4: 0.56-0.58 % rms); the
  `i8m4` build pattern with a new cap; 1.2's method for the KLD.
- Done when: kernel error at M=8 is in the 0.5-0.6 % band, the KLD of the cap-8 build is under the limit,
  and the speed is measured.

## Stage 3: DFlash2 decision

**3.1 Verify the three conversion guesses.** Tap ids (`[5,15,25,35,45]` against the GGUF's minus one), the
norm-name mapping, and the conv axis order. All look right by their ranges; none is proven.
- Unlocks: knowing whether low acceptance (21-41 % at 3 tokens) is a conversion error or the model.
- Needs (a web search found no public model card listing the drafter's target layers; related DFlash drafters for other Qwen models tap layers spread across depth, with HF index 0 = embedding output, which is exactly the off-by-one in question): either the original safetensors drafter (`incoai/Qwen3.8-Flash-Next-DFlash2`, about 1.15 GB) to compare
  against, or a re-convert at the shifted taps (about ten minutes to append, one 3-token sweep, then undo).
- Done when: acceptance with the alternative taps is measured, or the weights are compared bit for bit
  after dequantisation, and the README's "unconfirmed" line is replaced by a result.

**3.2 Is the rerank skipped with a q6_K head?** Radiance reranks only when the target head is fp8 or int8;
this one is q6_K. Unconfirmed whether it is skipped.
- Unlocks: a correct reading of 3.1, since a skipped rerank would lower acceptance without any conversion error.
- Needs: reading `arch/common/rad_block_dflash2.h` in Radiance 2.9.0 against the conversion log.
- Done when: a log line or code path states what runs, and it is written in the README.

**3.3 Profile one DFlash2 step** (`tests/prof_delta.py`).
- Unlocks: a measured split of the 35 ms step (the drafter's share is only estimated at 6-10 ms).
- Needs: the DFlash2 test build and container (`tests/dflash_convert.sh`).
- Done when: per-op times for the drafter and the verify are listed.

**3.4 Re-sweep at 3 and 7 tokens, then go / no-go against MTP depth 1.**
- Unlocks: closing the DFlash2 question. DFlash2 wins only if it beats 82.5 tok/s geomean (MTP depth 1).
- Needs: 2.3, 3.1-3.3, `tests/mtp_sweep.sh`.
- Done when: the table is regenerated, and the README says "served" or "not served" with the number that decided it.

**3.5 Optional: compare the Basalt MTP drafter** (Basalt is a separate local engine, `jesdga/Qwen3.8-Flash-Next-Basalt` on Hugging Face; its pack bundles the model's own BF16 MTP tensors. The "knoopx" name from the task list did not turn up as a Basalt author in a web search; knoopx publishes a different Qwen-family model. Confirm which pack is meant, on the Windows machine, before starting).
- Unlocks: a possibly better draft head than the one in use (acceptance is 63-81 % at depth 1).
- Needs: 0.2 (a scripted way to add a head) and the files from that machine.
- Done when: acceptance and tok/s are measured on the same prompts as the sweep.

## Stage 4: speed ideas, each gated on a measurement

All keep a fix only if decode improves by at least 2 % with prefill 2K-64K no more than 1 % lower.

**4.1 Hyper-connection fixes.** `hc_write_read` bf16 is the largest decode op (about 19 % of the step, 91 calls at about 43.8 us).
- Fix 1 (preloaded bf16 prologue, swizzled LDS store): estimated 3-5 us a call, 0.3-0.5 ms a step, about 2 %; deferred;
  needs about 3,000 lines of libr4d copied with `LICENSE.radiance` and a `THIRD_PARTY.md` line, and the card.
- Fix 2 (kernels A and B in one grid): estimated 2-4 us a call, the least certain.
- Unlocks: up to about 3 % decode, the only remaining item of that size.
- Needs: nothing from Stage 1, but run after 2.2 so there is one final baseline; the gates are byte-identical output
  of the current bf16 path at 1, 2, 4 and 8 rows, then an engine A/B (greedy text identical at depth 0 and 1, three
  interleaved runs).
- Done when: each fix is kept (commit) or saved as an attempt file with its numbers.

**4.2 Fused MoE** (estimated 3-7 % in total, from a research plan, not measured here). Order: step 0, profile 60 depth-0 steps
and list one MoE layer's ops (including which layers' gate_up still run on stock rows, iq3_xxs); step A, fold the shared expert
into the routed launches; step B, one quantisation per token plus the activation in the gate_up epilogue; step C, merge routed
gate_up and down at M=2-4 only (about 1-2 % with MTP; a merge at M=1 saves at most about 0.1 ms and was slower at one row
elsewhere). Gates: `tests/moe_bench.sh` max abs error 0 for B, relative rms at most 0.57 % for A; greedy byte-compare on
700-token prompts; KLD. **Every new kernel needs a chained form, or it breaks the chain**; rerun step 0 on the chained build
before choosing A, B or C. Earlier detail follows (steps B and A). Step B: fuse the separate `silu_mul` / `act_mul`
launches (about 7.5 us each, 46 a step). Step A: shared-expert launches, borderline (0.2-0.75 ms a step).
- Unlocks: a smaller but surer gain than 4.1.
- Needs: the plugin kernel entry points; the same gates as 4.1.
- Done when: kept or dropped with numbers.

**4.3 Scalar-spill fix and LDS swizzle / regroup fusion.** (Audit findings #2 and #4.) The audit counted 52 of 133 kernels spilling SGPRs
(routed-expert `gg_gemv_kernel` 34-55 each); our own count was 40 routed kernels at a mean of 32.9. Swizzle: cannot raise the
resident row count for the Coder's shapes, so not worth it. Regroup fusion: dropping the regroup launches saves about 0.4-1.5 % of a
decode step, below the bar. The spill fix (volatile kernarg reload) made kernels 20 %
slower and was rejected; the attempt is saved in the working repo. A `__noinline__` setup helper is the
untried fallback. The LDS swizzle and regroup fusion were dropped without being built.
- Unlocks: nothing now; listed so the decision is not reopened without new evidence.
- Done when: only if a new idea beats the 20 % loss on `tests/moe_bench_ab.sh`.

**4.4 Prefill at 2K is low whenever MTP is on** (2,772 tok/s against 3,347 with MTP off; equal from 16K up).
- Unlocks: short-prompt latency in agent use, where most requests are short.
- Needs: a look at what the draft head costs per prefill chunk; cannot be fixed in Radiance core.
- Done when: the cause is stated (extra drafter pass, chunk size, or warm-up) and either fixed in the plugin or
  noted as inherent.

**4.5 4096-token prompt batches.** Not run. The extra scratch should come from experts kept on the card, not the 96 MiB headroom, but a research note says Radiance's own guide measured 4096 batches 5 % slower on this model family, so a prompt-speed test decides; the aim is to see whether a larger prefill
batch raises prompt processing for the matrix-core rows.
- Unlocks: prefill throughput (now 3,200-3,350 tok/s).
- Needs: the `tests/wmma_check.sh` correctness check at the batch size, then the BetterBench quick prefill run.
- Done when: prefill tok/s at 2K-64K with the new batch is measured against the table.

## Stage 5: blocked on hardware

**5.1 Chained launches, forced.** The chain code is built (57 chained kernels, assembly-checked) and
`rad_kernel_chain` answers 2, but the engine turns chaining off on this machine (256 MiB BAR in a QEMU guest).
- Unlocks: an estimated 0.5-0.9 ms a step (3-5 %), the largest item that is only waiting.
- Needs: resizable BAR (host BIOS and guest OVMF aperture), or a bare-metal host. Public reports (forums, not documentation) say: resizing the BAR on the host (`resource0_resize`) alone left the guest's range unchanged in one test; OVMF's 64-bit MMIO window is set from the hypervisor (`-fw_cfg name=opt/ovmf/X-PciMmio64Mb,string=...`); QEMU's own ReBAR support for VFIO is an open upstream issue; Above-4G on and Resize-BAR on can conflict on some boards. Treat all of that as unverified here; then
  `RADIANCE_AQL_HOST_CHAIN=1` and a choice to risk a GPU hang. Nothing here runs it without an explicit yes.
- Done when: `Q4G_NO_CHAIN=1` against default is A/B'd with `tests/mtp_sweep.sh`, output byte-identical and
  ms/step lower; or the chain code is judged not worth keeping.

## Stage 6: housekeeping

**6.0 Static check of the built kernels.** Run `radisa check` (a gfx1201 audit tool; its audit covered 517 kernels) on the built
`q4g_kernels.o`.
- Unlocks: confirmation that the chain-flush fix (audit finding #1, `r4d_chain.h`) left no read-before-flush; the audit's own done check.
- Done when: it reports 133 kernels, 0 errors, 0 warnings. Not run here; the 133 figure is from the research session.
- Also from the audit: three iq3_s matrix-core kernels sit at the 256-VGPR cap (benign, but no headroom for iq3_s); `q4g_wmma.hip` has no
  chained variants, so prefill launches cannot chain.

**6.0b What the 2.4 GiB host pool holds.** Settle with three read-only checks of the running server. Moving the MTP head to the
GPU is worth it if it sits in the pool; cold experts are worth little.

**6.1 Open audit findings.** The README's "Source audit of Radiance 2.9.0" lists what was read but not run
(row selection per M band, `--debug-selection` printing no table). The original audit text was not recovered.
- Unlocks: removing "read, not tested" caveats.
- Done when: each finding is either tested or deleted.

**6.2 Re-pin on a Radiance release.** The plugins copy parts of 2.9.0 headers and kernels.
- Unlocks: using later releases (2.9.0 is pinned).
- Needs: rebuild on the new SDK image; rerun `tests/run.sh`, `tests/decoder_check.sh`, `tests/wmma_check.sh` and 1.2.
- Done when: all pass, or the diffs of the copied files (`THIRD_PARTY.md` lists them) are merged.

## Order at a glance

0.3 -> (1.1, 1.2) -> 1.3 -> 1.4 (the overnight pass bundles 1.2 and 1.3) -> 2.2 -> 4.x;
0.2 -> 0.1 and 3.5; 2.3 -> 3.4; 3.1, 3.2, 3.3 -> 3.4; 2.1 is independent; 5.1 waits on hardware.
