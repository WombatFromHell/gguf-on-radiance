"""fake_co.py OUT.so KIND: a fake q4g_kernels library for dryrun.sh's regs mode (KIND new or old). A host ELF with a
.hip_fatbin section holding two offload bundles, one plain and one zlib-compressed, each with a gfx1201 code object
whose NT_AMDGPU_METADATA note lists kernels with made-up resource counts. Test data only."""
import struct, sys, zlib


def mp(v):
    if isinstance(v, bool): return b"\xc3" if v else b"\xc2"
    if isinstance(v, int): return struct.pack(">BI", 0xCE, v) if v > 127 else bytes([v])
    if isinstance(v, str):
        e = v.encode(); return (bytes([0xA0 | len(e)]) if len(e) < 32 else struct.pack(">BB", 0xD9, len(e))) + e
    if isinstance(v, list): return bytes([0x90 | len(v)]) + b"".join(mp(x) for x in v) if len(v) < 16 else struct.pack(">BH", 0xDC, len(v)) + b"".join(mp(x) for x in v)
    if isinstance(v, dict): return struct.pack(">BH", 0xDE, len(v)) + b"".join(mp(k) + mp(x) for k, x in v.items())
    raise TypeError(v)


def elf(sections):
    """a minimal ELF64 LE with the given (name, type, bytes) sections"""
    names = b"\0" + b"".join(n.encode() + b"\0" for n, _, _ in sections) + b".shstrtab\0"
    body, offs, off = b"", [], 64
    for _, _, d in sections:
        offs.append(off); body += d; off += len(d)
    stroff = off; body += names; off += len(names)
    shoff = off
    sh = b"\0" * 64
    ni = 1
    for (n, t, d), o in zip(sections, offs):
        sh += struct.pack("<IIQQQQIIQQ", ni, t, 0, 0, o, len(d), 0, 0, 1, 0); ni += len(n) + 1
    sh += struct.pack("<IIQQQQIIQQ", ni, 3, 0, 0, stroff, len(names), 0, 0, 1, 0)
    hdr = b"\x7fELF" + bytes([2, 1, 1]) + b"\0" * 9 + struct.pack("<HHIQQQIHHHHHH", 3, 224, 1, 0, 0, shoff, 0, 64, 0, 0, 64,
                                                                    len(sections) + 2, len(sections) + 1)
    return hdr + body + sh


def co(kernels):
    md = mp({"amdhsa.version": [1, 2], "amdhsa.kernels": kernels})
    note = struct.pack("<III", 7, len(md), 32) + b"AMDGPU\0\0" + md + b"\0" * (-len(md) % 4)
    return elf([(".note", 7, note)])


def bundle(code):
    ents = [("host-x86_64-unknown-linux-gnu-", b""), ("hipv4-amdgcn-amd-amdhsa--gfx1201", code)]
    hdr = b"__CLANG_OFFLOAD_BUNDLE__" + struct.pack("<Q", len(ents))
    size = len(hdr) + sum(24 + len(i) for i, _ in ents)
    out, data = hdr, b""
    for i, d in ents:
        out += struct.pack("<QQQ", size + len(data), len(d), len(i)) + i.encode(); data += d
    return out + data


def k(name, v, lds=8192, s=40, spill=0):
    return {".name": name, ".symbol": name + ".kd", ".vgpr_count": v, ".sgpr_count": s, ".vgpr_spill_count": spill,
            ".sgpr_spill_count": 0, ".group_segment_fixed_size": lds, ".private_segment_fixed_size": 4 * spill,
            ".max_flat_workgroup_size": 256, ".wavefront_size": 32, ".uses_dynamic_stack": False}


I8 = "_Z12gg_i8_kernelILi{}E12R4dUnchainedLi{}EEv10GgGemvArgs"
GV = "_Z14gg_gemv_kernelILi{}ELi1ELb0Et12R4dUnchainedLi{}EEv10GgGemvArgs"
GX = "_Z16gg_gemv_x_kernelILi{}ELi1ELb0Et12R4dUnchainedLi{}ELi{}EEv10GgFoldArgs"
if sys.argv[2] == "new":
    a = [k(I8.format(2, 0), 93), k(I8.format(2, 1), 99), k(I8.format(4, 0), 60), k(I8.format(4, 8), 72),
         k(I8.format(4, 16), 80), k(I8.format(2, 32), 93), k(I8.format(2, 33), 99), k(I8.format(8, 0), 120)]
    b = [k(GV.format(0, 0), 64, lds=4096), k(GV.format(0, 1), 99, lds=4096), k(GV.format(0, 2), 90, lds=4096),
         k(GV.format(0, 3), 112, lds=4096, spill=4), k(GX.format(0, 0, 1), 88, lds=4096), k(GX.format(0, 0, 8), 64, lds=4096),
         k("_Z3oddPKv", 10)]
else:
    a = [k(I8.format(2, 0), 93), k(I8.format(4, 0), 60)]
    b = [k(GV.format(0, 0), 64, lds=4096)]
plain = bundle(co(a))
z = zlib.compress(bundle(co(b)))
ccob = b"CCOB" + struct.pack("<HHII", 2, 0, 24 + len(z), len(bundle(co(b)))) + b"\0" * 8 + z
fat = plain + b"\0" * (-len(plain) % 4096) + ccob
open(sys.argv[1], "wb").write(elf([(".text", 1, b"\xc3" * 16), (".hip_fatbin", 1, fat)]))
