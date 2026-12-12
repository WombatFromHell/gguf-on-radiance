#!/bin/bash
# tests/speed_table.sh: the README speed table's BetterBench runs (quick, no concurrency) on the five-format int8 build,
# MTP off (depth 0) and MTP depth 1, each on a freshly started server. Results: ~/.betterbench/runs, log build/table/.
here=$(cd "$(dirname "$0")/.." && pwd); cd "$here"; mkdir -p build/table
home=$here/build/serve-i8-5/radiance_home; commit=$(git rev-parse --short HEAD)
for d in 0 1; do
  sed "s/num-speculative-tokens: 1/num-speculative-tokens: $d/" serve/coder-mtp.yaml > build/table/cfg-d$d.yaml
  Q4G_HOME=$home Q4G_ENV="-e Q4G_I8=1" tests/start_server.sh build/table/cfg-d$d.yaml || exit 1
  spec=none; [ $d = 1 ] && spec=mtp1
  BETTERBENCH_NO_UPDATE_CHECK=1 ${BETTERBENCH:-betterbench} run --endpoint http://127.0.0.1:5810/v1 --model qwen3.8-flash-next-coder \
    --quick --no-concurrency --name flashnext-coder-iq1m-i8-d$d \
    --note engine=radiance --note engine_version=2.9.0 --note quant=iq1_m --note kv=i8 --note spec=$spec --note tp=1 --note seqs=1 \
    --note phase=quick-no-concurrency --note patch=qwen4exp_gguf,q4g_kernels,ggufimport,wmma,i8,iq3xxs-i8,chain --note plugins_commit=$commit \
    > build/table/bb-d$d.log 2>&1
done
podman stop -t 10 q4g-serve > /dev/null 2>&1
echo done > build/table/done
