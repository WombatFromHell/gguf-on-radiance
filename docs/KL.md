# Measuring KL yourself

KL divergence says how far a quant's next-token predictions are from the original BF16 model's: 0 is identical, lower is
better. Two scores compare only if they come from the same text and the same reference, so this page follows the method
behind the figures on StillDeadcode's Radiance packs. Then a pack made from a GGUF can stand beside them in
[RESULTS.md](RESULTS.md).

It works the same way for every model Radiance runs. Only the reference changes: each model has its own, recorded once from
its BF16 weights, and every quant of that model is scored against it. You don't need the BF16 model yourself, only the
recording.

## What you need

1. **A pack** ([PACK.md](PACK.md)) that `tools/serve_default.sh` can serve.
2. **The BF16 reference for that exact model**, in one folder. Radiance writes the first four files with `kld-record`:

   | file | holds |
   |---|---|
   | `kld.json` | the list of documents and the model it was recorded from |
   | `tokens.i32` | the text, as tokens; your pack is scored on these, never on text tokenized again |
   | `top.bin` | the most likely tokens at each position, with their log-probabilities |
   | `rows.f32` | the BF16 model's own loss at each position |
   | `logp.f16` | only in a full-vocabulary recording: every token's log-probability |
   | `gen.u8` | the mask: 1 where the model wrote the token, 0 where a user, a tool or the template did |

   A fine-tune needs its own reference. Flash-Next Coder is scored against the unpruned Flash-Next.

## Getting the reference

Look on the model's Radiance packs first: a card with a KL table was measured against a recording, and its author has it.
The ones we know of:

| model | reference | public |
|---|---|---|
| Qwen3.8-27B | [StillDeadcode's challenge dataset](https://huggingface.co/datasets/StillDeadcode/qwen3.8-27b-quant-challenge), `golden/public`: 1,694,025 positions, 1,167,650 written by the model, `kld-top: 512` | yes |
| Qwen3.8-Flash-Next (and the Coder) | StillDeadcode's, behind the table on [qwen3.8-next-flash-iqr-v4](https://huggingface.co/StillDeadcode/qwen3.8-next-flash-iqr-v4): 83,053 positions, 66,187 written by the model, full vocabulary | not that we know of |
| Qwen4-35B-A3B | [eidonix's bundle](https://huggingface.co/datasets/eidonix/Qwen4-35B-A3B-KLD-Reference): another format and another text, so `kld-ref` can't read it and its scores don't compare with the Radiance packs' | yes |

If there is none to download, ask the author of the packs you want to compare with. What to ask for:

- the `kld-record` folder behind the KL table on their card: `kld.json`, `tokens.i32`, `top.bin`, `rows.f32`, and `logp.f16` if it
  is full-vocabulary;
- the mask, `gen.u8`;
- the Radiance version and the settings it was recorded with;
- the `kld-out` report of one of their packs against it, to check your setup with.

These details decide whether two scores compare:

- **The form.** A full-vocabulary recording takes about 0.5 MB a position (41 GB for Flash-Next's). With `kld-top: 512` it takes 4
  KB (0.34 GB): the 512 most likely tokens and the rest as one sum, which reads slightly lower. Don't mix the two in one
  table. If the published figures are full-vocabulary and you have the short form, the author's report on that short form
  shows how they line up.
- **The mask.** Without `gen.u8` only the all-positions score can be worked out, and prompts and tool output dominate it: for
  the same Flash-Next pack it is 0.0680, against 0.0224 for the model's own text.
- **The settings.** A BF16 KV cache, and `tp-wire: exact` if it ran on more than one card.

**Recording one yourself** takes a machine that can run the BF16 model (about 335 GB for Flash-Next). Add this to the model's
config. The corpus is a file with one
`{"source": ..., "prompt": ...}` a line:

```yaml
    kv-cache-dtype: bf16
    tp-wire: exact                   # with more than one card
    num-speculative-tokens: 0
    deterministic: true
    kld-record: /ref
    kld-corpus: /corpus.jsonl
    kld-top: 512                     # leave out for the full vocabulary
```

For a Qwen3.8 model, the challenge dataset's `corpus/public.jsonl` (1.69M tokens) is a good text to record: it is public and
already has a mask, made for the Qwen3.8 tokenizer and chat template. If you publish a recording, open an issue and we'll add it to the list.

## Scoring a pack

With the card free, and numpy installed:

```
MODEL=PACK.rad tools/measure.sh flash-next-q2_0 kl REFDIR
```

The name is a `tools/serve_default.sh` one. It runs Radiance's `kld-ref` with a BF16 KV cache, no drafts and `deterministic: true`,
takes the mean, median, p99 and top-1 agreement over all positions and over the masked ones, and adds them to the table. The
report stays in `build/measure/PACK/`. Keep the pack on an SSD: the n-gram table is read for every token of the text.

To check your setup first, record a few documents with the pack itself and score it against that. KL must come out as 0 and
top-1 agreement as 100 %.

## What the score leaves out

- **The int8 expert decode kernels.** `kld-ref` reads the text as a prompt, at least 64 tokens a step, and those kernels run only
  when generating. On their own they add about 0.4 % to each expert's output (`tests/so_tests.sh wmma_check`).
- **The served KV format.** The score uses a BF16 KV cache, as the published ones do; the shipped configs use `i8`.

## Qwen3.8-27B: any GGUF, today

For the 27B everything is public: the corpus, the BF16 recording, the mask and the tools, in the
[challenge dataset](https://huggingface.co/datasets/StillDeadcode/qwen3.8-27b-quant-challenge). Its `tools/llama_kld.cpp` scores a
GGUF in llama.cpp with the same arithmetic as Radiance, without these plugins. It builds against a prebuilt llama.cpp, with the
headers of the same version:

```
g++ -O3 -march=native -std=c++20 -I LLAMA_HEADERS llama_kld.cpp -o llama_kld -L LLAMA_LIBS -l:libllama.so -l:libggml.so \
  -l:libggml-base.so -lpthread -Wl,-rpath,LLAMA_LIBS -Wl,--allow-shlib-undefined
./llama_kld --model MODEL.gguf --ref golden/public --out report.json
python3 mergerep.py golden/public scored.json report.json      # the score over the model's own text
```

On llama.cpp's Vulkan backend, apply `tools/llama_kld-vulkan.patch` first (`patch -p1` in the dataset's folder): without it the
scorer's threads all synchronize the context at once, and it hangs or crashes. The scores don't change. `-ffast-math
-fno-math-errno` makes it faster, with the same mean to nine digits.

The leaderboard uses a private text drawn the same way, so a score on the public set should be close to a leaderboard one, but not equal.
