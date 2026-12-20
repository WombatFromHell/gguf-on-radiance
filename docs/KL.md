# Measuring KL yourself

KL divergence says how far a quant's next-token predictions are from the original BF16 model's: 0 is identical, lower is
better. Two scores compare only if they come from the same text and the same reference, so this page follows the method
behind the figures on StillDeadcode's Radiance packs. Then a pack made from a GGUF can stand beside them in
[RESULTS.md](RESULTS.md).

You don't need the BF16 model (about 335 GB for Flash-Next), only a recording of what it predicted.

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

## Getting the Flash-Next reference

We know of no public copy yet. The one to have is StillDeadcode's, behind the KL table on
[qwen3.8-next-flash-iqr-v4](https://huggingface.co/StillDeadcode/qwen3.8-next-flash-iqr-v4): 83,053 positions, 66,187 of
them written by the model. If you ask for it, or make one, these details decide whether the scores compare:

- **The form.** That table is full-vocabulary KL; such a recording takes about 41 GB at this length. With `kld-top: 512` it
  takes about 0.34 GB: the 512 most likely tokens and the rest as one sum, which reads slightly lower. Don't mix the two in
  one table. With the short form, one of StillDeadcode's packs scored on the same recording (its `kld-out` report) shows how
  the two line up.
- **The mask.** Without `gen.u8` only the all-positions score can be worked out. That is mostly the cost of predicting prompts
  and tool output: for the same pack it is 0.0680, against 0.0224 for the model's own text.
- **The settings.** Which Radiance version, the KV cache format, and `tp-wire: exact` if it ran on more than one card.

To record one, on a machine that can run the BF16 model, add this to the model's config. The corpus is a file with one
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

The public set of StillDeadcode's
[27B challenge](https://huggingface.co/datasets/StillDeadcode/qwen3.8-27b-quant-challenge) would make a good shared corpus
(`corpus/public.jsonl`, 1.69M tokens, about 7 GB recorded with `kld-top: 512`). Nobody has published a Flash-Next recording
of it that we know of.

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

The leaderboard uses a private text drawn the same way, so a score on the public set should be close to a leaderboard one, but not equal.
