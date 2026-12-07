#!/usr/bin/env python3
"""Offline sh4emu validation of the fmguard (lock-BT) cave.

Runs standalone with zero proprietary firmware files required:
  T1 BLOCKS FM       : src=11 returns early (`rts`) without calling ESC (0x082a717c);
                       callee-saved registers r8..r14, r4..r6, and r15 stay intact.
  T2 PASSES BT       : src=40 tail-jumps transparently to ESC with identical args
                       and propagates ESC's return value cleanly.
  T3 PASSES NON-FM   : src in [24, 0, 1, 7, -2] all forward transparently to ESC.

Optional T4 (pass stock PCM3Root path as argv[1]):
  Applies build_fmguard.apply_to(binpath), verifies the exact 2-region diff
  (only 0x082ac898..+4 and 0x083f2908..+20 touched; 18 bytes differ), checks
  *(u32*)0x082ac898 == 0x083f2908, loads the patched binary slice into sh4emu,
  and re-runs T1-T3 against the patched image entrypoint.
"""
from pathlib import Path
import struct
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "common"))

import build_fmguard as F
import sh4emu

BASE = F.BASE
THIS_PTR = 0x086ed694
SCRATCH_VA = BASE + 0x00500000


def _run_cave(image_bytes: bytes | None, entry_va: int, src_val: int):
    cpu = sh4emu.SH4()
    if image_bytes is not None:
        n = min(len(image_bytes), cpu.memsize)
        cpu.mem[0:n] = image_bytes[:n]
    else:
        cave = F.build_cave()
        cpu.mem[F.CAVE - BASE : F.CAVE - BASE + len(cave)] = cave

    cpu.STACK_TOP = BASE + 0x14000000
    cpu.HEAP = BASE + 0x10000000
    cpu.HEAP_END = BASE + 0x13000000
    cpu.r[15] = cpu.STACK_TOP

    # Seed distinct markers in r8..r14 so we prove callee-saved preservation
    preserved_seed = {i: 0x10100000 + i for i in range(8, 15)}
    for reg, val in preserved_seed.items():
        cpu.r[reg] = val

    struct.pack_into("<iI", cpu.mem, SCRATCH_VA - BASE, src_val, 0)
    calls = []

    def esc_hook(c):
        this = c.r[4] & 0xffffffff
        s = struct.unpack_from("<i", c.mem, (c.r[5] & 0xffffffff) - BASE)[0]
        f = struct.unpack_from("<I", c.mem, (c.r[6] & 0xffffffff) - BASE)[0]
        calls.append((this, s, f))
        c.r[0] = 0x1234

    cpu.hooks[F.ESC] = esc_hook
    fault = None
    ret = None
    try:
        ret = sh4emu.call(cpu, entry_va, [THIS_PTR, SCRATCH_VA, SCRATCH_VA + 4])
    except sh4emu.SH4Error as exc:
        fault = str(exc)

    r8_14_ok = all((cpu.r[reg] & 0xffffffff) == val for reg, val in preserved_seed.items())
    args_ok = (
        (cpu.r[4] & 0xffffffff) == THIS_PTR
        and (cpu.r[5] & 0xffffffff) == SCRATCH_VA
        and (cpu.r[6] & 0xffffffff) == (SCRATCH_VA + 4)
    )
    sp_ok = (cpu.r[15] & 0xffffffff) == cpu.STACK_TOP
    return calls, ret, fault, r8_14_ok, args_ok, sp_ok


def run_suite(image_bytes: bytes | None, entry_va: int, label: str) -> bool:
    ok = True

    # T1: FM (11) must be blocked (ESC not called, no fault, regs preserved)
    calls, ret, fault, r8_14_ok, args_ok, sp_ok = _run_cave(image_bytes, entry_va, F.FM_SRC)
    t1 = fault is None and len(calls) == 0 and r8_14_ok and args_ok and sp_ok
    print(
        f"[{label}] T1 BLOCKS FM (src=11): calls={calls} fault={fault} "
        f"regs_ok={r8_14_ok and args_ok} sp_ok={sp_ok} => {'PASS' if t1 else 'FAIL'}"
    )
    ok &= t1

    # T2: BT (40) must pass through cleanly to ESC and return ESC's result
    calls2, ret2, fault2, r8_14_ok2, _, sp_ok2 = _run_cave(image_bytes, entry_va, 40)
    t2 = (
        fault2 is None
        and calls2 == [(THIS_PTR, 40, 0)]
        and ret2 == 0x1234
        and r8_14_ok2
        and sp_ok2
    )
    print(
        f"[{label}] T2 PASSES BT (src=40): calls={calls2} ret=0x{ret2 or 0:x} fault={fault2} "
        f"r8..14_ok={r8_14_ok2} sp_ok={sp_ok2} => {'PASS' if t2 else 'FAIL'}"
    )
    ok &= t2

    # T3: Other non-FM sources (AUX=24, 0, 1, 7, -2) must pass through transparently
    t3 = True
    details = []
    for src in (24, 0, 1, 7, -2):
        c_i, r_i, f_i, reg_i, _, sp_i = _run_cave(image_bytes, entry_va, src)
        case_ok = (
            f_i is None
            and c_i == [(THIS_PTR, src, 0)]
            and r_i == 0x1234
            and reg_i
            and sp_i
        )
        t3 &= case_ok
        details.append(f"{src}:{'ok' if case_ok else 'FAIL'}")
    print(
        f"[{label}] T3 PASSES NON-FM ({', '.join(details)}) => {'PASS' if t3 else 'FAIL'}"
    )
    ok &= t3
    return ok


def run_binary_check(binpath: Path) -> bool:
    orig = binpath.read_bytes()
    patched, cave, cbase, pslot = F.apply_to(binpath)

    diff_offsets = [i for i, (a, b) in enumerate(zip(orig, patched)) if a != b]
    slot_range = range(pslot - BASE, pslot - BASE + 4)
    cave_range = range(cbase - BASE, cbase - BASE + len(cave))
    allowed = set(slot_range) | set(cave_range)
    outside = [off for off in diff_offsets if off not in allowed]
    pool_target = struct.unpack_from("<I", patched, pslot - BASE)[0]

    diff_ok = (
        len(orig) == len(patched)
        and len(diff_offsets) == 18
        and not outside
        and pool_target == cbase
    )
    print(
        f"[binary] T4 PATCH INTEGRITY: size={len(patched)} changed={len(diff_offsets)}B "
        f"outside_allowed={len(outside)} pool_slot=0x{pool_target:08x} => "
        f"{'PASS' if diff_ok else 'FAIL'}"
    )
    if not diff_ok:
        return False

    return run_suite(patched, pool_target, "binary")


def main() -> int:
    ok = run_suite(None, F.CAVE, "standalone")
    if len(sys.argv) > 1:
        ok &= run_binary_check(Path(sys.argv[1]))
    print("\n" + ("ALL PASS — fmguard blocks FM (11) and transparently forwards all non-FM sources." if ok else "*** FAIL ***"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
