# Not tried: the unpruned Flash-Next, IQ3_S build

ISTA-DASLab's unpruned repo, <https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF>, ships four
builds: Q2_0, IQ2_XS, IQ3_XXS and IQ3_S. Its **IQ3_S** build may be an easy model to get working with these
plugins. It has not been tried: the test host doesn't have the RAM for it.

## Why it may be easy

Patrick compared the tensor-allocation files of both repos and the GGUF headers (13 Dec 2026):

- All 1223 tensors have the same quant type in the Coder IQ1_M build and the unpruned IQ3_S build. The
  "IQ1_M" label is the target the quantiser aimed for; the Coder file holds no IQ1_M tensors.
- The only differences are 192 shapes: `ffn_gate_exps`, `ffn_up_exps`, `ffn_down_exps` and `ffn_gate_inp`
  in each of the 48 layers have 512 experts instead of 256 (for example `blk.0.ffn_down_exps.weight` is
  `[640, 2560, 512]` instead of `[640, 2560, 256]`). The shared expert and every other tensor are the same.
- Shard 2 (28.8 GB, the n-gram table) is the same in every build, and so is the 907 MB mmproj.

So the plugins already have kernels for every block type it uses. The architecture plugin reads the expert
count and top-k from the GGUF's metadata, and the conversion tools do the same. The MTP head already routes
over 512 experts, through Radiance's own kernels.

## Memory, on one 32 GB R9700

| | Coder IQ1_M | unpruned IQ3_S |
|---|---|---|
| shard 1 (all 1223 tensors) | 29.6 GB, measured | about 56 GB, estimate |
| routed experts (gate, up, down) | about 26 GB, estimate | about 52 GB, estimate |
| shard 2, the n-gram table | 28.8 GB | 28.8 GB |
| experts in host RAM (short context) | 2.4 GiB, measured 13 Dec; up to 7.31 GiB at a full KV cache in today's default | about 30 GiB, estimate |
| RAM for the server container | 31 GB today | about 36 GB with the n-gram table read from disk; about 64 GB to keep it cached |

How the figures were worked out:

- **Computed:** one expert tensor is 2560 x 640 x 256 = 419,430,400 values. By block type that is 0.134 GB
  (iq2_s), 0.161 GB (iq3_xxs), 0.180 GB (iq3_s), 0.118 GB (q2_0) or 0.236 GB (iq4_nl). The 96 gate and up
  tensors (iq2_s, iq3_s or iq3_xxs) come to 12.9-17.3 GB and the 48 down tensors (q2_0 or iq4_nl) to 5.7-11.3 GB,
  so the Coder's routed experts lie between 18.6 and 28.6 GB.
- **Estimate:** the per-layer split of types wasn't read here. Shard 1 less the non-expert tensors gives
  the central figure. Those tensors are about 1.6 GB of linears read every step, plus the token embedding
  (0.34 GB, computed) and the output head, so about 3 GB. That leaves about 26 GB of experts. The unpruned
  build doubles that, so shard 1 is about 56 GB (48-58 GB at the bounds above).
- **Estimate:** everything except the routed experts is the same size as the Coder's: the KV cache at
  262,144 tokens, the other weights and the buffers. The card is already full with the Coder, so the extra
  ~26 GB of experts would all have to sit in the pinned host pool (`host-pool-mib` about 30720).

## What would need checking

- The trunk's router and top-k path has only run with 256 experts.
- Experts in the host pool are read over PCIe on every step they're used. With PCIe 3.0 that costs speed. A
  depth-0 step reads about 0.96 GB of routed experts (an estimate from the speedup plan). If routing spread
  evenly, about half would come from the host: around 0.5 GB a step, roughly 40 ms at PCIe 3.0 x16, against
  a whole depth-0 step of 15 ms. Radiance's expert-tiered placement keeps the most-used experts on the card, so
  the real cost depends on how uneven the routing is. That can only be measured.
- A shorter context frees VRAM for experts, but the default stays at 262,144.
