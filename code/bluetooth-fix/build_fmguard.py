#!/usr/bin/env python3
"""fmguard (lock-BT) patcher for Porsche PCM 3.1 PCM3Root (CHN400 MOPF & 9x1).

Stops FM from auto-seizing the audio source at cold boot or Bluetooth disconnect
while keeping manual FM selection intact.

How it works:
  Source arbitration submits transitions through pool slot 0x082ac898
  (loaded by 0x082ac836: `mov.l @(0x60, pc), r1`), which originally holds
  entertSourceChanged (0x082a717c, ABI: this=r4, &src=r5, &flag=r6).

  This patch repoints pool slot 0x082ac898 to a 20-byte SH-4 cave placed in
  existing `nop` padding at 0x083f2908..0x083f291c:
    - If *r5 == 11 (FM), return early (`rts`) without calling 0x082a717c.
    - For any other source (e.g. BT=40, AUX=24), tail-jump to 0x082a717c.

Only 18 bytes differ from stock (3 bytes in the 4-byte pool slot + 15 non-nop
bytes in the 20-byte cave). Pair with `build_shotgun_child_chain.py` so that
Bluetooth also activates DSP audio on cold start without manual AUX -> BT.
"""
import argparse
import hashlib
from pathlib import Path
import struct
import sys

BASE = 0x08040000
POOL_SLOT = 0x082ac898    # fileoff 0x26c898, original u32 = 0x082a717c
CALLER_LDR = 0x082ac836   # fileoff 0x26c836, original u16 = 0xd118 (mov.l @(0x60,pc), r1)
CAVE = 0x083f2908         # fileoff 0x3b2908, 20 bytes of 0x0009 (nop) padding
ESC = 0x082a717c          # entertSourceChanged(this, &src, &flag)
FM_SRC = 11               # FM source ID

EXPECTED_CALLER_LDR = 0xd118
NOP_WORD = 0x0009
CAVE_LEN = 20


def build_cave(esc: int = ESC, fm_src: int = FM_SRC) -> bytes:
    """Assemble the exact 20-byte SH-4 fmguard cave."""
    if not (-128 <= fm_src <= 127):
        raise ValueError(f"fm_src out of cmp/eq #imm range: {fm_src}")
    return struct.pack(
        "<HHHHHHHHI",
        0x6052,                     # 0x083f2908: mov.l @r5, r0      (r0 = *(&src))
        0x8800 | (fm_src & 0xff),   # 0x083f290a: cmp/eq #11, r0     (src == FM?)
        0x8902,                     # 0x083f290c: bt 0x083f2914      (yes -> skip)
        0xd002,                     # 0x083f290e: mov.l @(8, pc), r0 (r0 = ESC @0x083f2918)
        0x402b,                     # 0x083f2910: jmp @r0            (tail-jump to ESC)
        NOP_WORD,                   # 0x083f2912: nop                (delay slot)
        0x000b,                     # 0x083f2914: rts                (ignore FM commit)
        NOP_WORD,                   # 0x083f2916: nop                (delay slot)
        esc & 0xffffffff,           # 0x083f2918: .long 0x082a717c   (literal pool)
    )


def format_disasm(cave: bytes | None = None, cbase: int = CAVE) -> str:
    """Return hex and annotated SH-4 disassembly for the 20-byte cave."""
    if cave is None:
        cave = build_cave()
    words = struct.unpack("<HHHHHHHH", cave[:16])
    lit = struct.unpack("<I", cave[16:20])[0]
    asm_notes = [
        f"mov.l   @r5, r0          ; r0 = *(&src)",
        f"cmp/eq  #{FM_SRC}, r0          ; FM source?",
        f"bt      0x{cbase + 12:08x}       ; skip submit if FM",
        f"mov.l   0x{cbase + 16:08x}, r0   ; r0 = entertSourceChanged",
        f"jmp     @r0              ; tail-call original",
        f"nop                      ; delay slot",
        f"rts                      ; return without submitting",
        f"nop                      ; delay slot",
    ]
    lines = [f"fmguard cave @ 0x{cbase:08x} ({len(cave)} bytes): {cave.hex()}"]
    for idx, (word, note) in enumerate(zip(words, asm_notes)):
        lines.append(f"  0x{cbase + idx * 2:08x}:  {word:04x} -> {word & 0xff:02x} {(word >> 8) & 0xff:02x}   {note}")
    lines.append(
        f"  0x{cbase + 16:08x}:  {cave[16:20].hex()}          .long 0x{lit:08x}"
    )
    return "\n".join(lines)


def check_stock_preconditions(buf: bytes) -> None:
    """Fail-closed validation before patching PCM3Root."""
    cave_off = CAVE - BASE
    slot_off = POOL_SLOT - BASE
    ldr_off = CALLER_LDR - BASE
    if len(buf) < cave_off + CAVE_LEN:
        raise ValueError(
            f"binary too small ({len(buf)} bytes, need >= {cave_off + CAVE_LEN}); "
            "re-locate addresses for your firmware with objdump"
        )

    slot_val = struct.unpack_from("<I", buf, slot_off)[0]
    if slot_val == CAVE:
        raise ValueError(
            f"fmguard is already applied at pool slot 0x{POOL_SLOT:08x} (-> 0x{CAVE:08x})"
        )
    if slot_val != ESC:
        raise ValueError(
            f"unexpected u32 at pool slot 0x{POOL_SLOT:08x}: got 0x{slot_val:08x}, "
            f"expected 0x{ESC:08x}; re-locate addresses for your firmware with objdump"
        )

    ldr_val = struct.unpack_from("<H", buf, ldr_off)[0]
    if ldr_val != EXPECTED_CALLER_LDR:
        raise ValueError(
            f"unexpected u16 at caller 0x{CALLER_LDR:08x}: got 0x{ldr_val:04x}, "
            f"expected 0x{EXPECTED_CALLER_LDR:04x}; re-locate addresses for your firmware"
        )

    cave_cur = buf[cave_off : cave_off + CAVE_LEN]
    expected_nops = struct.pack("<H", NOP_WORD) * (CAVE_LEN // 2)
    if cave_cur != expected_nops:
        raise ValueError(
            f"cave area 0x{CAVE:08x}..0x{CAVE + CAVE_LEN:08x} is not empty nop padding "
            f"(got {cave_cur.hex()}); refuse to overwrite"
        )


def apply_to(binpath: str | Path) -> tuple[bytes, bytes, int, int]:
    """Read stock PCM3Root from binpath, verify preconditions, and return patched bytes."""
    raw = Path(binpath).read_bytes()
    check_stock_preconditions(raw)

    cave = build_cave()
    patched = bytearray(raw)
    struct.pack_into("<I", patched, POOL_SLOT - BASE, CAVE)
    patched[CAVE - BASE : CAVE - BASE + len(cave)] = cave
    return bytes(patched), cave, CAVE, POOL_SLOT


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("binpath", nargs="?", type=Path, help="Input stock PCM3Root binary")
    ap.add_argument("-o", "--out", type=Path, help="Output patched PCM3Root path")
    ap.add_argument(
        "--check-only",
        action="store_true",
        help="Validate stock PCM3Root preconditions without writing output",
    )
    ap.add_argument(
        "--dump",
        action="store_true",
        help="Print the 20-byte cave hex and annotated SH-4 disassembly",
    )
    args = ap.parse_args()

    if args.dump:
        print(format_disasm())
        if args.binpath is None:
            return 0

    if args.binpath is None:
        ap.error("provide a stock PCM3Root path or use --dump")

    raw = args.binpath.read_bytes()
    try:
        if args.check_only:
            check_stock_preconditions(raw)
            print(
                f"CHECK PASS: {args.binpath} ({len(raw)} bytes) matches stock "
                f"fmguard targets (pool=0x{POOL_SLOT:08x}, cave=0x{CAVE:08x})"
            )
            return 0

        patched, cave, cbase, pslot = apply_to(args.binpath)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    changed = sum(1 for a, b in zip(raw, patched) if a != b)
    sha = hashlib.sha256(patched).hexdigest()
    print(
        f"fmguard @0x{cbase:08x} ({len(cave)}B), pool slot 0x{pslot:08x} -> 0x{cbase:08x}, "
        f"{changed} bytes changed across 2 regions (4B slot + {len(cave)}B cave)"
    )

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_bytes(patched)
        print(f"Wrote {args.out} ({len(patched)} bytes, sha256={sha})")
    else:
        print("Dry run (pass -o <out_path> to write patched PCM3Root)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
