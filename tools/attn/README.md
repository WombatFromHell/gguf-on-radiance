# tools/attn: the 17-18 Dec 2026 attention / gap / chaining test scripts

Scripts only; they use absolute paths under `build/` of the test host and need a GPU window (stop llama-swap, restore it with the config checksum check; each script does both).

- `run3/run3.sh`, `cross_bench.py`, `cfg-d1.yaml`, `cfg-d2.yaml`: `Q4G_ATTN_ROWS` A/B, depth 1 and 2, 3 interleaved boots per arm, text compared byte for byte (`cross_bench.py`: 7 prompts of 744..3351 tokens). Needs a long-context text file at `build/attn/sweep/long-context.txt` (not committed; any ~60,000-character source file).
- `run6/run6.sh`: `RADIANCE_DS41_CHAIN=1` A/B (Radiance's own dense GEMV rows chained), plus one traced boot.
- `prof/run5.sh`: kernel trace of a decode request under `rocprofv3 --kernel-trace` in the SDK image (the Radiance runtime image has no profiler); `prof/w4.py` is its workload and ms/step counter; `prof/gaps.py CSV 60` reports the idle time between kernels and the largest gaps by kernel pair. `prof/run5.sh` expects the runtime image's `/opt/radiance` copied to `build/attn/prof/radiance`.
