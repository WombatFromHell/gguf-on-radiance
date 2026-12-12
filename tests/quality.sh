#!/bin/bash
# tests/quality.sh LABEL BUILD_HOME : GSM8K 5-shot (150) + IFEval chat (60), greedy, no drafting
here=$(cd "$(dirname "$0")/.." && pwd)
label=$1; export Q4G_HOME=$2 Q4G_ENV="${Q4G_ENV:-}"
out=${QUALITY_OUT:-$here/build/quality-$(date +%Y%m%d)}/$label
mkdir -p "$out"
bash $here/tests/start_server.sh || exit 1
# LM_EVAL_DIR: a directory with venv/bin/lm-eval (lm-eval 0.4.x with the ifeval extras); NLTK_DATA: its punkt_tab data. You supply both.
LM_EVAL_DIR=${LM_EVAL_DIR:?set LM_EVAL_DIR to the directory holding venv/bin/lm-eval}
export NLTK_DATA=${NLTK_DATA:?set NLTK_DATA to the nltk data directory} HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
cd "$LM_EVAL_DIR"
m=qwen3.8-flash-next-coder; u=http://127.0.0.1:5810/v1
venv/bin/lm-eval --model local-completions \
  --model_args model=$m,base_url=$u/completions,num_concurrent=1,max_retries=3,tokenized_requests=False,tokenizer_backend=None,timeout=1800 \
  --tasks gsm8k --num_fewshot 5 --limit 150 --gen_kwargs max_gen_toks=2048,do_sample=False,temperature=0.0 \
  --batch_size 1 --log_samples --output_path "$out/gsm8k" > "$out/gsm8k.log" 2>&1
echo "$label gsm8k exit $?"
venv/bin/lm-eval --model local-chat-completions \
  --model_args model=$m,base_url=$u/chat/completions,num_concurrent=1,max_retries=3,tokenized_requests=False,tokenizer_backend=None,timeout=1800 \
  --tasks ifeval --apply_chat_template --limit 60 \
  --gen_kwargs "max_gen_toks=8192,do_sample=False,temperature=0.0,reasoning_effort=medium,until=<|im_end|>" \
  --batch_size 1 --log_samples --output_path "$out/ifeval" > "$out/ifeval.log" 2>&1
echo "$label ifeval exit $?"
