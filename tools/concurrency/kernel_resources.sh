#!/bin/bash
# tools/concurrency/kernel_resources.sh OUT BUILD...: the gfx1201 code objects of each build's q4g_kernels.so
# (e.g. cmake-i8 cmake-i8m16), their metadata and disassembly, into OUT/BUILD/; then kernel_resources.py on them.
# No GPU needed: it reads what tests/build_variants.sh compiled. Needs the SDK image localhost/radiance-sdk:2.10.0.
set -eu
here=$(cd "$(dirname "$0")/../.." && pwd); O=$(mkdir -p "$1" && cd "$1" && pwd); shift
for b in "$@"; do
  mkdir -p "$O/$b"
  podman run --rm --network none -v "$here/build:/b:ro" -v "$O/$b:/o" localhost/radiance-sdk:2.10.0 sh -c "
    L=/opt/rocm/llvm/bin
    \$L/llvm-objcopy -O binary --only-section=.hip_fatbin /b/$b/radiance_home/kernels/q4g_kernels.so /o/fatbin"
  python3 -I - "$O/$b/fatbin" "$O/$b/co" <<'PY'
import struct, sys
d = open(sys.argv[1], "rb").read(); i = n = 0
while (i := d.find(b"\x7fELF\x02\x01", i)) >= 0:
    shoff, = struct.unpack_from("<Q", d, i + 0x28); es, num = struct.unpack_from("<HH", d, i + 0x3a); end = i + shoff + es * num
    if struct.unpack_from("<H", d, i + 18)[0] == 224:   # EM_AMDGPU
        open(f"{sys.argv[2]}{n}.elf", "wb").write(d[i:end]); n += 1; i = end
    else: i += 4
PY
  podman run --rm --network none -v "$O/$b:/o" localhost/radiance-sdk:2.10.0 sh -c '
    for f in /o/*.elf; do /opt/rocm/llvm/bin/llvm-readelf --notes $f > $f.notes
      /opt/rocm/llvm/bin/llvm-objdump -d --no-show-raw-insn --no-leading-addr $f > $f.dis; done'
  rm -f "$O/$b/fatbin"
done
python3 -I "$here/tools/concurrency/kernel_resources.py" $(for b in "$@"; do echo "$O/$b"; done)
