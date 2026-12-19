# Cheaper drafting: cutting the cost of each accepted token (plan, 14 Dec)

> Kept as it was run in December 2026. `llama` is the test host; its paths, and branches since merged or dropped, won't
> exist elsewhere. Read it as a record. To build and serve, start from the [README](../../README.md).

**Outcome (14 Dec, three rounds on llama, `RUNBOOK.md`):** D7's rescoring is in the final config (acceptance 74.7 %
to 85.4 %, 6.1 % more tokens a step, the same text). D1 (`Q4G_DRAFT_TOPK`) and D6 (lookup capped at one draft) gave
no gain; depth 2 and 3 stay out. D0 measured 13.6 and 17.6 ms of kernel time a step at depth 0 and 1. The head
variants (h2c, h2s, hx), B11, D2-D5, D8 and D9 were not built or not served. The plan below is as written before
the rounds, so its base and "today" figures are the 14 Dec ones.

Patrick, 14 Dec: "I don't just want a smaller drafter, I really want one with less expensive acceptance - so it is
actually faster overall." Plan only; nothing here is built. Marks: [m] measured, [e] estimated from measurements,
[g] a guess. Base: B19.h3 + HC1 (`Q4G_I8_HOLD=3 Q4G_HC=2`, g9-stack 6dd89f4), 18.7 ms a depth-1 step on code,
92.85 tok/s geomean, byte-identical. Limits: plugin only, base weights and file unchanged, drafter weights may
change, context 262,144, forced chaining, output byte-identical to the depth-1 reference unless marked.

## The arithmetic

tok/s = (1 + a) / T1, against (1) / T0 without drafting. Today, scaled to the new base [e]: T0 about 14.2-14.4 ms
(not yet measured on this base), T1 18.7 ms, a = 82 / 79 / 66 / 65 % (code / tool / long / prose). So drafting
costs about 4.3-4.5 ms a step and returns 0.65-0.82 tokens: about 5.5-6.9 ms per extra accepted token, against
14.3 ms for a plain token. It already pays (+38 % code, +25 % prose); the goal is to make the 4.4 ms smaller and
the 0.65-0.82 larger.

- 0.1 ms off T1 is +0.5 %.
- +1 point of acceptance is +0.55 %.
- 1 ms off the drafting cost is +5.6 % at today's acceptance.

## Where the extra 4.4 ms goes

From the depth-0 profile (0b) and depth-1 profile (0e), both on the dev build before B19 and HC1, profiled (the
profiler adds about 6 us a launch). The groups move as follows [m in profile terms, e as real time]:

| Part | Depth 0 -> 1, profiled | What it is | Real cost at depth 1 [e] |
|---|---|---|---|
| Routed experts, second verify row | 3.49 -> 5.79 ms | Row 2 reads mostly different experts: M=2 time is about 2x M=1 (iq2_s int8 39 -> 74 us) | 2.0-2.3 ms (B19 has cut some at both depths) |
| Logits head, second row | 0.85 -> 1.18 ms | Radiance's q6_K head at M=2 | 0.3 ms |
| 2-bit draft head | 0 -> 0.29 ms | The drafter's vocabulary head | 0.29 ms |
| Dense rows, hc, attention, GDN, elementwise | flat (within 0.1) | Same bytes at two rows | ~0 |
| Routing and gather | 1.06 -> 1.14 | | 0.08 |
| **Not relayed ("rest", 38 rows, 2.8 ms)** | most of the remaining ~2.5 ms | The MTP block's own pass (its attention, its own MoE on Radiance's trellis kernels, its hc, norms), sampling and accept, any recurrent-state copy for rollback | 1.5-2.0 ms, **unsplit** |

So two parts make up nearly all of it: the second verify row's experts (~2.1 ms) and the MTP block's own pass
(~1.5-2.0 ms, never split out). The draft head and the second logits row are another 0.6 ms.

## Options to cut the cost per accepted token

Gains are [g] on the new base unless marked. Effort: S = a setting or a few lines, M = one new kernel or converter
form, L = several kernels or training. "Same" = byte-identical by construction (only the drafted token can change;
the trunk's verify still decides). "Changes" = the served output may differ from the depth-1 reference, so it is
Patrick's call.

| # | Option | Gain | Effort | Output | Llama must measure first |
|---|---|---|---|---|---|
| D0 | **Split the 4.4 ms**: fresh depth-0 and depth-1 profiles on the new base with every row listed and the MTP block's rows tagged; a router dump of which experts each verify row picks | None itself; it ranks the rest | S (30-40 min of llama) | n/a | This first |
| D1 | **Fewer experts in the draft pass**: the MTP block's MoE uses its top 4-6 experts instead of all 10 (a plugin setting in the MTP block, drafter only) | 0.2-0.6 ms (1-3 %), less any acceptance lost | S | Same | D0's MTP-MoE time; acceptance at top 4, 6, 8 |
| D2 | **MTP block on the plugin's fast rows**: re-encode its experts and dense rows into GGUF types the plugin's int8 + hold kernels serve (iq4_nl / q2_0 class), fold its small ops, as the trunk already does | 0.5-1.2 ms (3-7 %) | M-L | Same | D0's MTP-block split; acceptance of the re-encoded block (it is lossy) |
| D3 | **Second logits row nearly free**: the plugin's q6_K head row reading each weight once for both rows (planner's Q6.2 / QA1, same per-row sum order) | 0.2-0.3 ms (1-1.5 %) | M (shared with QA1) | Same if the per-row order matches libr4d | `q6_bench` at M 1-2 against libr4d |
| D4 | **Shared experts between the two verify rows read once**: where both rows pick the same expert, one weight read serves both | 0-0.8 ms (0-4 %), by overlap | M | Same if each row's sum order is unchanged | D0's router dump (overlap per layer); whether today's M=2 kernel already reads once per expert |
| D5 | **Draft head over a shortlist**: the 2-bit head covers the ~32K tokens code actually uses, the rescoring kernel fixes the order | 0.2 ms (1 %) | M (converter + plugin) | Same | Token-use histogram from the bench outputs; acceptance with it |
| D6 | **History lookup capped at one draft** (`draft-suffix: on`, `draft-suffix-max: 1`): a copied token replaces the head's guess, and a lookup step may skip the MTP pass | On copy-heavy turns (file edits, repeats): acceptance toward 95 % and up to 1.5 ms off those steps; fresh writing about 0 | S (serve keys) | Same (still 2 rows) | Whether max 1 is accepted and whether a lookup step skips the head pass (serve log); `edit` and `redo` prompts |
| D7 | **Head variants and rescoring** (built today: h2c, h2s, hx, `Q4G_DRAFT_RERANK=1`) | +0-3 points (0-2 %) for ~0.02 ms | Done | Same | The planned R vs RR sweep and the h2c/hx conversions |
| D8 | **Retrain the MTP layer on the Coder** (self-distillation on the served trunk's hidden states, code and tool prompts) | +3-8 points (2-5 %), most on long prompts | L (days) | Same | Hidden-state dump size; only if Patrick wants the larger project |
| D9 | **Rollback cost**: if a rejected step copies or replays recurrent (GDN) state, find it in D0 | 0-0.3 ms | ? | Same | D0 only; acting may need Radiance |
| D10 | **B11, smaller MTP experts** | 0.02 ms | Done (needs 26 GiB) | Same | Subsumed by D2 if D2 goes ahead |

**Out, and why.**
- Depth 2+, trees, several candidates a position: 3+ verify rows (+7 ms at depth 2, 0d), and above 2 rows the int8
  path changes the output (G8).
- Skipping the draft on low-confidence steps (pay depth 0 when the head is unsure): Radiance 2.9.0 only chooses
  depth per sequence across steps (`draft-window: adaptive` + `draft-depth0`), not per step; a per-step gate needs
  an engine change. Depth-0 steps also differ from depth 1 on the long prompt, so it changes the output.
- `draft-depth: adaptive`: at temperature 0 it is a fixed depth (G8).

## Suggested order

1. **D0, one llama session (30-40 min).** Nothing else can be ranked reliably until the MTP block's ~1.5-2 ms and
   the expert overlap are measured on the new base.
2. **Today's last round as planned, on the new base:** D7 (R vs RR, the head variants) and D6 with max 1 added to
   the lookup sweep. Both need no new build beyond today's.
3. **D1** (an S switch) and **D3** (with the planner's QA1), then **D2** if D0 shows the MTP block at 1 ms or more.
4. **D4** only if the router dump shows real overlap; **D5** last of the builds.
5. **D8** only on Patrick's word.

Taken together, D1-D5 could take 1-2.5 ms off the drafting cost (+5-13 % at today's acceptance) [g], and D6-D8 add
acceptance on top. Every option above keeps the output byte-identical except where marked; the drafter's own
weights may change under Patrick's rule.

## Base switches for drafter tests

Serve every drafter test on the new base so its numbers compare with 92.85 tok/s: a build of g9-stack 6dd89f4 with
the rescoring commits (the patch file named then is not in this repository; the drafter branch carries them), served with `Q4G_I8=1 RADIANCE_AQL_HOST_CHAIN=1
Q4G_I8_HOLD=3 Q4G_HC=2` (B19.h3 + HC1, in the default since the 14 Dec release), and run R on the same
build and switches as each test's control. `accept/accept_sweep.sh` now passes `serve/coder-default.env` by default
(`BASE_ENV` overrides it); since that file turns rescoring on, use R0 there for plain drafting.

## Ready-made draft heads, and MXFP4 (survey, 14 Dec)

Patrick: "there are any number of heads (gguf) on huggingface to choose from" and "an mxfp4 one may be quick on this
gpu?" Read from the model pages and the Radiance 2.9.0 SDK headers; nothing downloaded (Hugging Face downloads are
blocked from the cloud).

**What every outside head has in common here.** Radiance 2.9.0 has no separate draft-model file (`draft-model: NOT
IMPLEMENTED -- merge the drafter at convert time`), so any head, from anywhere, means converting a new copy of the
.rad with the head merged in: the same ~26 GiB disk question as B11. None loads as-is, and none fits today's round.
All found heads are the base Flash-Next's MTP layer, the same layer today's drafter was grafted from; I found no
Coder-specific or code-tuned MTP head and no MXFP4 GGUF head for this model.

| Head | What it is | Size | Published acceptance | Cost to test | Worth it? |
|---|---|---|---|---|---|
| drluoto `mtp-...-Q5_K-frspec-65k` | Base MTP layer at Q5_K with a **65K-token frequency-ranked vocabulary head** (FR-Spec) | 2.70 GB | On its author's stack: acceptance 0.89 short code and 0.39 prose, against 0.86 / 0.35 for the full-vocab Q8_0 head (+2.8 % mean tok/s) | 2.7 GB download, convert (dequantise the layer and re-encode, or a converter path for GGUF types in the MTP block), the .rad copy | **Its idea, not its file**: the shortlist head is D5, and it shows a 65K shortlist did not lose acceptance. D5 can be built from our own head with no download |
| Unsloth MTP (`MTP/mtp-...-shared-Q8_0.gguf`, also Q4_K_M) | Base MTP layer, embeddings shared with the trunk | 2.79 GB Q8_0, 1.91 GB Q4_K_M (shared) | 1.3-1.7x on their stack; no acceptance figures | Download, convert, the .rad copy | Only as a quality ceiling for the MTP layer (Q8 against today's 4-bit); larger and slower to draft |
| aiconjured (Ollama) GSQ-RCO + Unsloth "Ckpt_Q38" head | Same Unsloth head beside a GSQ-RCO base trunk, one draft a step | 2.78 GB head | None | As above | No: same weights as the Unsloth row |

**MXFP4.** The plugin's int8 and hold kernels have no GGML MXFP4 row, so a downloaded MXFP4 GGUF head would not run
on them. Radiance itself does serve MXFP4 natively: its encodings include OCP MXFP4, and libr4d has
`r4d_gemm_mxfp4a8_*` decode and tiled GEMMs (e2m1 weights, one E8M0 scale per 32, **fp8 activations on fp8 WMMA**).
That confirms gfx1201 has no FP4 math: the 4-bit codes are unpacked and run on the fp8 path. So the useful form is
ours to make, not to download: a converter variant (`m4`) that re-encodes the MTP block's experts, and perhaps its
dense rows, to MXFP4 from the donor's bf16 (no download), the same .rad copy as B11.
- Cost [g]: the unpack is a 16-entry table, cheaper per byte than today's computed trellis codes, so the MTP
  block's MoE could run 20-40 % faster: about 0.1-0.3 ms a step, depending on D0's split of the MTP block.
- Acceptance [g]: MXFP4 is coarser than today's 4-bit trellis and the fp8 activations add rounding, so 0 to -1
  point; byte-identical output either way (only the draft changes).
- Fits D2 (the MTP block on faster kernels) as its no-new-kernel form. Worth a slot once D0 shows the MTP block's
  MoE time and once Patrick settles the disk question.

**Ranking for Patrick's list (all need the .rad copy):** 1. `m4` MXFP4 MTP block, ours (folds into D2); 2. D5 shortlist
head from our own head, as drluoto's FR-Spec result suggests; 3. h2c / hx (built); 4. the Unsloth Q8_0 layer, only as a
ceiling. Sources: huggingface.co/drluoto/Qwen3.8-Flash-Next-MTP-GGUF, unsloth.ai/docs/models/qwen3.8-next,
ollama.com/aiconjured/qwen3.8-flash-next-gsq-rco-gguf-mtp.
