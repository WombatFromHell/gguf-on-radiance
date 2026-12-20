# Flash-Next

Flash-Next is the unpruned model: 512 experts a layer, where Flash-Next Coder keeps 256. ISTA-DASLab's repository,
<https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF>, ships four builds: Q2_0, IQ2_XS, IQ3_XXS and
IQ3_S. All four run on these plugins, each with its own config in `serve/`.

```
tools/pack.sh MODELDIR DONOR.rad           # docs/PACK.md says what to download
tools/serve_default.sh flash-next --bg     # serve/flash-next-iq3s.yaml, on 127.0.0.1:5810
```

## Why IQ3_S works unchanged

All 1223 tensors have the same block type in Flash-Next Coder's IQ1_M build and Flash-Next's IQ3_S build ("IQ1_M" is
the target the quantiser aimed for; Flash-Next Coder's file holds no IQ1_M tensors). The only differences are 192
shapes: the three expert tensors and the router of each of the 48 layers have 512 experts instead of 256. The n-gram
table (28.8 GB), the vision tower and the MTP head are the same for both.

## What it needs

- **System RAM:** IQ3_S has 46.8 GiB of routed experts against Flash-Next Coder's 23.4, and the card keeps at most about
  25.6 GiB of experts. The rest sits in pinned system RAM: about 24 GiB at 32K of context, 28 GiB at 256K, so one request at
  256K needs a 40 GB machine with little else on it. The smaller builds need less: [the README](../README.md#what-fits-in-your-system-ram)
  has all five.
- **An SSD.** The n-gram table is read from the pack at random, about 35 small reads a token.

## The four builds

| build | pack | one request of 257,631 tokens: first token | decode at that length | short prompts, their n-gram rows cached |
|---|---|---|---|---|
| Q2_0 | 69 GB | 144 s (1,790 tok/s) | 8.3 tok/s | 90-109 tok/s |
| IQ2_XS | 73 GB | 162 s (1,594 tok/s) | 12.1 tok/s | 75-104 tok/s |
| IQ3_XXS | 80 GB | 237 s (1,085 tok/s) | 12.0 tok/s | 60-98 tok/s |
| IQ3_S | 87 GB | see below | - | 77-89 tok/s |

20 and 21 Dec 2026, each build's shipped config, greedy, one run. Each of the first three found all three codes hidden in the long
prompt. **The long-prompt figures include reading the n-gram table from hard disks,** where new text decoded at 2.4-8 tok/s; an SSD should do
better, but wasn't tested. Don't read the order of the decode figures as the builds' order: the disks decide it.

**IQ3_XXS needs about 30 GiB of RAM free when it starts.** On the test host, a 40 GB guest, it refused to start with 28.7 GiB free.

## Measured: IQ3_S

20 Dec 2026, one R9700, Radiance 2.10.1, v0.1.2's plugins, a guest with 39 GiB of RAM, the pack on a raidz1 of four hard
disks. Greedy, one request unless it says otherwise.

| | |
|---|---|
| decode, new text, pack on hard disks | 3.6-5.5 tok/s; the disks were about 90 % busy |
| decode, the same prompt again (its n-gram rows cached in RAM) | 77-89 tok/s |
| prefill, 24K tokens of repetitive text | 620 tok/s |
| load, from hard disks | 4 to 5 minutes |
| an image, a code hidden in a 24K-token prompt, short questions | answered correctly |
| the config as it ships: one prompt of 258,079 tokens | first token after 311 s (830 tok/s), the code hidden in it found; about 4.5 GB of the guest's RAM free |
| two requests of 216K and 245K tokens at once, with a pool for two | the pool held about 390K tokens, so one was paused; the other finished in 527 s |

The cached figure is what to hope for from an SSD, not a measurement on one: the test host had no SSD with room for the
pack.

## Not checked

- Decode speed with the pack on an SSD.
- Quality, for any of the four builds, against Flash-Next Coder or the original. No benchmark has been run.
- Two requests at full context. With the `i8` KV cache they need more pinned RAM than the test host could give; with
  `i4r` they fit, but that has only been started, not run.
