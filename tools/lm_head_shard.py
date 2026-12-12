"""Write the GGUF's output.weight (q6_K / q8_0 / f16 / f32) as a bf16 `lm_head.weight` safetensors shard.

    python3 -I tools/lm_head_shard.py SHARD1.gguf OUT.safetensors

The skeleton (tools/skeleton.py) stubs the head, but a DFlash2 drafter's 2-bit draft head is quantised
from lm_head.weight by the recipe, so it needs the real values. Put the shard beside the skeleton's own."""
import json, os, struct, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy  # noqa: E402  (the caller adds the user site, see tests/dflash_convert.sh)
import gguflib  # noqa: E402
from dflash_gguf_common import bf16, dequant_any  # noqa: E402
g = gguflib.GGUF(sys.argv[1]); t = g.tensors["output.weight"]
vals = dequant_any(t, g.data("output.weight"))
data = bf16(vals)
shape = t.shape
hdr = json.dumps({"lm_head.weight": {"dtype": "BF16", "shape": shape, "data_offsets": [0, len(data)]}}, separators=(",", ":")).encode()
hdr += b" " * (-len(hdr) % 8)
with open(sys.argv[2], "wb") as f:
    f.write(struct.pack("<Q", len(hdr)) + hdr + data)
print("lm_head.weight", shape, len(data) / 2**20, "MiB bf16")
