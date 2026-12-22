# Full-Support Engineering Roadmap — `XSAVE-AVX2-SHIM`

**Goal**: Complete, bit-exact, architectural **`x86-64-v3` (`AVX2`, `FMA3`, `BMI1`, `BMI2`, `ABM`/`LZCNT`, `MOVBE`, `F16C`, `OSXSAVE`)** — plus scoped **`x86-64-v4` (`AVX-512F/BW/DQ/VL`)** bridge support — on pre-Haswell Linux hardware using **`XSAVE`/`XSAVEOPT` + `SSE4.2` (`<smmintrin.h>`) + `AVX1`**, scaling from zero-dependency trap emulation up to an inline basic-block trampoline JIT and zero-`ptrace` static/no-glibc ELF execution for [`anthropics/rattle`](https://github.com/anthropics/rattle).

- **Primary Reference Host**: Dell PowerEdge T420 (`2× Intel Xeon E5-2470 v2`, Ivy Bridge-EN: `SSE4.1`, `SSE4.2`, `POPCNT`, `AES`, `PCLMULQDQ`, `XSAVE`, `XSAVEOPT`, `AVX` [AVX1], `F16C`, `RDRAND`, `FSGSBASE`, `SMEP`, `ERMS`, `cpuid_fault`; 40 logical CPUs, 110 GiB RAM).
- **Secondary Portability Target**: Pure `SSE4.2` + `FXSAVE`/`XSAVE` hosts *without* hardware `AVX1` (e.g., Intel Nehalem / Westmere Xeon 5500/5600 series where `XCR0` cannot set `XFEATURE_MASK_YMM`).
- **Primary Target Workload**: [`anthropics/rattle`](https://github.com/anthropics/rattle) (`antt` proof checker, 4-stage self-hosted `rattle` O3 compiler, verified no-glibc/static x86-64 Linux binaries, verified inline-AVX-512 `examples/zlib`, `examples/ray_tracer`, and Lean/AnTT `x86-model`).

---

## Milestone Summary

| Milestone | Scope | Status |
|---|---|---|
| **M0** | Hardware `XSAVE`/`XSAVEOPT` state layer, `ARCH_SET_CPUID` spoofing, `-mno-avx2` handler isolation | **Done** |
| **M1** | VEX/ModR/M/SIB/RIP decoder + seed `AVX2` (29 ops), `BMI1`/`BMI2`/`MOVBE`, `FMA3`, 3-tier runner | **Done** |
| **M2** | **100% Complete `AVX2` Instruction Set** (all arithmetic, pack/unpack, permutes, var-shifts, VSIB gathers, masked moves) | Planned |
| **M3** | **100% Complete `FMA3` (all 60 forms + IEEE-754 `MXCSR` / NaN fidelity)** & **`BMI1`/`BMI2`/`ABM`/`MOVBE`** (incl. `LZCNT`/`TZCNT` silent-alias mitigation) | Planned |
| **M4** | **Pure `SSE4.2`-Only Host Mode** (TLS Shadow-`YMM` + full `AVX1` & `F16C` emulation when `XCR0.YMM == 0`) | Planned |
| **M5** | **Zero-`ptrace` In-Process Static / No-Glibc ELF Loader** (`v3-static-loader` + `seccomp` signal guard for `anthropics/rattle`) | Planned |
| **M6** | **User-Space Basic-Block Trampoline JIT** (`SIGILL` ~5,000 cycles → ~8–15 cycles native `SSE4.2`+`AVX1` codegen) | Planned |
| **M7** | **Scoped `x86-64-v4` (`AVX-512F/BW/DQ/VL`) Shadow-`ZMM` + `k0..k7` Engine** (for Rattle's proved `examples/zlib` inline assembly) | Planned |
| **M8** | **End-to-End `anthropics/rattle` Bring-Up & Differential Verification** against Intel SDE, QEMU TCG, and `rattle/x86-model` | Planned |

---

## M0 — Hardware `XSAVE` + `CPUID` Foundation *(Completed)*

- [x] Unified `XSAVE` buffer layout (`XMM0..15` at `+0x0A0`, `MXCSR` at `+0x018`, `xstate_hdr` at `+0x200`, `YMM_Hi128` at `+0x240`) shared between in-process `ucontext_t` (`SIGILL`/`SIGSEGV`) and out-of-process `ptrace(PTRACE_GETREGSET, NT_X86_XSTATE)`.
- [x] `XSAVEOPT` initial-state protection: treat `YMM_Hi128` as zero when `(xstate_bv & XFEATURE_MASK_YMM) == 0` and explicitly zero all 256 bytes at `+0x240..+0x33F` before asserting `xstate_bv |= XFEATURE_MASK_YMM`.
- [x] `VEX.L=0` architectural upper-lane zeroing (`bits 255:128 = 0`) on all 128-bit VEX and scalar VEX destinations.
- [x] Per-thread `arch_prctl(ARCH_SET_CPUID, 0)` `SIGSEGV` interception with recursion-safe native `CPUID` passthrough + Haswell `x86-64-v3` feature-bit spoofing (`EAX=1`, `EAX=7,ECX=0`, `EAX=0x80000001`).
- [x] Strict compiler ISA isolation (`-march=ivybridge -mno-avx2 -mno-fma -mno-bmi -mno-bmi2 -mno-lzcnt -mno-movbe`) so signal handlers never emit `#UD`-faulting opcodes.

---

## M1 — Core Decoder, Seed `SSE4.2` Engine & 3-Tier Runner *(Completed)*

- [x] 2-byte (`0xC5`) and 3-byte (`0xC4`) VEX prefix + legacy `0F`/`0F38`/`0F3A` decoder with 64-bit ModR/M, SIB (`R12`/`R13`/no-index edge cases), `FS:`/`GS:` segment bases, and `[rip + disp32]` effective address calculation.
- [x] Seed 256-bit `SSE4.2` integer & cross-lane ops (`vpaddb/w/d/q`, `vpsubb/w/d/q`, `vpmullw/d`, `vpand/andn/or/xor`, `vpcmpeqb/w/d/q`, `vpcmpgtb/w/d/q` via `_mm_cmpgt_epi64`, `vpmin/max`, imm8 shifts, `vpbroadcastb/w/d/q`, `vbroadcasti128`, `vpshufb/d`, `vpermq`, `vpermpd`, `vpblendd`, `vperm2i128`, `vinserti128`, `vextracti128`, `vpmovmskb`).
- [x] Seed `BMI1`/`BMI2`/`MOVBE` (`andn`, `blsi`, `blsmsk`, `blsr`, `bzhi`, `pext`, `pdep`, `rorx`, `mulx`, `shlx`, `sarx`, `shrx`, `movbe`) and `FMA3` (`vfmadd`/`vfmsub` `132`/`213`/`231`).
- [x] 3-tier execution runner (`xsave-v3-run`: `preload`, `ptrace` for static/no-glibc ELFs, and `dbt` via `qemu-x86_64 -cpu Haswell,-hle,-rtm`).

---

## M2 — 100% Complete `AVX2` Opcode & Addressing Coverage

Implement every remaining instruction in the Intel AVX2 specification so any compiler (`rattle` O3 backend, `rustc`, `clang`, `gcc`, `zig`) can emit arbitrary `AVX2` code with `unimpl = 0`.

### M2.1 — Decoder Extensions (`src/vex_decoder.c`)
- [ ] **VSIB (`Vector SIB`) addressing mode** for gather instructions (`0F38 90..93`):
  - Decode `SIB.base` (GPR or `disp32` when `mod==0 && base_low==5`), `SIB.scale` (`1, 2, 4, 8`), and `SIB.index` as a **128/256-bit `XMM`/`YMM` vector register** (`((sib >> 3) & 7) | (vex_x << 3)`).
  - Enforce architectural `#UD` when any pair of `(dst, vsib_index, vvvv_mask)` aliases the same vector register!
- [ ] **`is4` 4th-operand register immediate** (`imm8[7:4]`) for `vpblendvb` (`0F3A 4C`).
- [ ] **Expanded `opcode_has_imm8()` table** covering `vpshuflw/hw` (`F2/F3 0F 70`), `vpalignr` (`0F3A 0F`), `vpblendw` (`0F3A 0E`), `vmpsadbw` (`0F3A 42`), `vpblendvb` (`0F3A 4C`), and `bextr` (`0F38 F7` non-66/F2/F3 — no imm8, vs XOP).
- [ ] **Alignment checking**: enforce `#GP(0)` (`SIGSEGV`) on unaligned memory operands ONLY where architecturally required (legacy non-VEX SSE; note VEX-encoded memory operands allow unaligned access except explicit `vmovdqa`/`vmovaps`/`vmovapd`!).

### M2.2 — Saturating, Horizontal, Multiply-Add & SAD Integer Ops (2×128-bit `SSE4.2`)
- [x] **Saturating add/sub (`0F`)**:
  - `vpaddsb` (`0xEC` → `_mm_adds_epi8`), `vpaddsw` (`0xED` → `_mm_adds_epi16`)
  - `vpaddusb` (`0xDC` → `_mm_adds_epu8`), `vpaddusw` (`0xDD` → `_mm_adds_epu16`)
  - `vpsubsb` (`0xE8` → `_mm_subs_epi8`), `vpsubsw` (`0xE9` → `_mm_subs_epi16`)
  - `vpsubusb` (`0xD8` → `_mm_subs_epu8`), `vpsubusw` (`0xD9` → `_mm_subs_epu16`)
- [x] **In-lane horizontal add/sub (`0F 38`, SSSE3 256-bit promotions)**:
  - `vphaddw` (`0x01` → `_mm_hadd_epi16`), `vphaddd` (`0x02` → `_mm_hadd_epi32`), `vphaddsw` (`0x03` → `_mm_hadds_epi16`)
  - `vphsubw` (`0x05` → `_mm_hsub_epi16`), `vphsubd` (`0x06` → `_mm_hsub_epi32`), `vphsubsw` (`0x07` → `_mm_hsubs_epi16`)
- [x] **Wide / high / Q15 multiplies & dot-products**:
  - `vpmulhuw` (`0F E4` → `_mm_mulhi_epu16`), `vpmulhw` (`0F E5` → `_mm_mulhi_epi16`), `vpmulhrsw` (`0F38 0B` → `_mm_mulhrs_epi16`)
  - `vpmuludq` (`0F F4` → `_mm_mul_epu32`), `vpmuldq` (`0F38 28` → `_mm_mul_epi32`)
  - `vpmaddwd` (`0F F5` → `_mm_madd_epi16`), `vpmaddubsw` (`0F38 04` → `_mm_maddubs_epi16`)
- [x] **Average, sign, abs & sum-of-absolute-differences**:
  - `vpavgb` (`0F E0` → `_mm_avg_epu8`), `vpavgw` (`0F E3` → `_mm_avg_epu16`)
  - `vpsignb/w/d` (`0F38 08/09/0A` → `_mm_sign_epi8/16/32`)
  - `vpabsb/w/d` (`0F38 1C/1D/1E` → `_mm_abs_epi8/16/32`)
  - `vpsadbw` (`0F F6` → `_mm_sad_epu8`)
- [ ] `vmpsadbw` (`0F3A 42 ib` → `_mm_mpsadbw_epu8` per 128-bit lane with `(imm8 >> 2) & 1` / `(imm8 >> 5) & 1` lane-specific offset selection!)

### M2.3 — Register-Count & Per-Element Variable Vector Shifts
- [ ] **XMM-count vector shifts (`0F`, `VEX.256`)** — *crucial rule: shift count reads the full 64-bit integer in `src2.u64[0]` (even if `src2` is a `m128` memory operand, all 128 bits are read); counts `>= elem_bits` yield `0` for logical shifts or sign-fill for `vpsraw/d`*:
  - `vpsrlw/d/q` (`0xD1 / 0xD2 / 0xD3` → `_mm_srl_epi16/32/64` broadcasting `count_xmm` to both 128-bit lanes)
  - `vpsraw/d` (`0xE1 / 0xE2` → `_mm_sra_epi16/32`)
  - `vpsllw/d/q` (`0xF1 / 0xF2 / 0xF3` → `_mm_sll_epi16/32/64`)
- [ ] **AVX2 per-element variable shifts (`0F 38`, both `VEX.128` AND `VEX.256`)**:
  - `vpsrlvd` (`0x45 W0`), `vpsrlvq` (`0x45 W1`): per-lane unsigned shift (`count >= 32/64 ? 0 : val >> count`)
  - `vpsravd` (`0x46 W0`): per-lane signed 32-bit arithmetic right shift (`count >= 32 ? (val < 0 ? -1 : 0) : val >> count`)
  - `vpsllvd` (`0x47 W0`), `vpsllvq` (`0x47 W1`): per-lane logical left shift (`count >= 32/64 ? 0 : val << count`)

### M2.4 — Pack, Unpack, Sign/Zero-Extend & Align
- [ ] **In-lane 256-bit Pack & Unpack (`0F` & `0F 38`)**:
  - `vpacksswb` (`0F 63`), `vpackuswb` (`0F 67`), `vpackssdw` (`0F 6B`), `vpackusdw` (`0F38 2B`)
  - `vpunpcklbw/wd/dq/qdq` (`0F 60/61/62/6C`), `vpunpckhbw/wd/dq/qdq` (`0F 68/69/6A/6D`)
- [ ] **Cross-lane 256-bit Sign-Extend & Zero-Extend (`0F 38`)** — *note: unlike in-lane ops, 256-bit `vpmovsx*` / `vpmovzx*` consume contiguous narrow elements from `src.lane[0]` (or `16`/`8`/`4` bytes from memory) and expand across BOTH `dst.lane[0]` and `dst.lane[1]`!*:
  - `vpmovsxbw` (`0x20`, 16×i8 → 16×i16), `vpmovsxbd` (`0x21`, 8×i8 → 8×i32), `vpmovsxbq` (`0x22`, 4×i8 → 4×i64)
  - `vpmovsxwd` (`0x23`, 8×i16 → 8×i32), `vpmovsxwq` (`0x24`, 4×i16 → 4×i64), `vpmovsxdq` (`0x25`, 4×i32 → 4×i64)
  - `vpmovzxbw` (`0x30`), `vpmovzxbd` (`0x31`), `vpmovzxbq` (`0x32`), `vpmovzxwd` (`0x33`), `vpmovzxwq` (`0x34`), `vpmovzxdq` (`0x35`)
- [ ] **In-lane byte concatenate & shift**:
  - `vpalignr` (`0F3A 0F ib` → `_mm_alignr_epi8` per 128-bit lane)

### M2.5 — Remaining Permutes, Shuffles, Blends, Broadcasts & Masked Memory Ops
- [ ] **Word shuffles & blends**:
  - `vpshufhw` (`F3 0F 70 ib`), `vpshuflw` (`F2 0F 70 ib`)
  - `vpblendw` (`66 0F3A 0E ib`), `vpblendvb` (`66 0F3A 4C is4` → `_mm_blendv_epi8` per lane using `ymm[imm8 >> 4]`)
- [ ] **Cross-lane 8×32-bit variable permutes**:
  - `vpermd` (`66 0F38 36 W0`, `VEX.256`): `dst.u32[i] = src2.u32[src1.u32[i] & 7]`
  - `vpermps` (`66 0F38 16 W0`, `VEX.256`): `dst.f32[i] = src2.f32[src1.u32[i] & 7]`
- [ ] **Register-source FP broadcasts** (AVX1 only supported memory-source `vbroadcastss/sd`; AVX2 added `xmm` register source!):
  - `vbroadcastss` (`66 0F38 18 W0`, `!is_mem`, `128` & `256`)
  - `vbroadcastsd` (`66 0F38 19 W0`, `!is_mem`, `256`)
- [ ] **Conditional masked integer loads/stores & streaming load**:
  - `vpmaskmovd` (`66 0F38 8C/8E W0`) & `vpmaskmovq` (`66 0F38 8C/8E W1`), `128` & `256`:
    - **Fault-suppression invariant**: masked-off elements (`sign_bit(mask[i]) == 0`) MUST NOT touch memory (so out-of-bounds / unmapped pages on masked-off lanes never fault!).
  - `vmovntdqa` (`66 0F38 2A`, `VEX.256`, 32-byte aligned memory source; `#GP` if `mem_addr & 31`).

### M2.6 — AVX2 Vector Gathers (`0F 38 90..93`)
- [ ] Implement resumable element-by-element gather state machine:
  - `vpgatherdd` (`90 W0`), `vpgatherdq` (`90 W1`), `vpgatherqd` (`91 W0`), `vpgatherqq` (`91 W1`)
  - `vgatherdps` (`92 W0`), `vgatherdpd` (`92 W1`), `vgatherqps` (`93 W0`), `vgatherqpd` (`93 W1`)
  - **Architectural fault/restart semantics**: iterate lane `0..N-1`; if `mask_msb(i) == 1`, compute `elem_addr = base + sext_or_32(index[i]) * scale + disp`. If `mem_read` faults on lane `k`, commit lanes `0..k-1` into `dst` and clear mask MSBs `0..k-1` *before* letting the page fault deliver (or fail cleanly), and once all lanes succeed, zero the entire destination mask register (`VEX.vvvv`) and clear upper 128 bits when output width is 128-bit (`vpgatherqd` `VEX.256` writes 4×32-bit into `xmm` and zeroes `ymmh`!).

---

## M3 — 100% Complete `FMA3` & `BMI1`/`BMI2`/`ABM`/`MOVBE` Fidelity

### M3.1 — All 60 `FMA3` Instruction Forms (`66 0F38 96..BF`)
- [ ] Complete the full `FMA3` opcode grid across `132` (`0x96..0x9F`), `213` (`0xA6..0xAF`), and `231` (`0xB6..0xBF`), for `W0` (`float` / `ps` / `ss`) and `W1` (`double` / `pd` / `sd`), in both `VEX.128` and `VEX.256`:
  - `vfmadd{132,213,231}{ps,pd,ss,sd}` (`+a * b + c`)
  - `vfmsub{132,213,231}{ps,pd,ss,sd}` (`+a * b - c`)
  - `vfnmadd{132,213,231}{ps,pd,ss,sd}` (`-(a * b) + c`)
  - `vfnmsub{132,213,231}{ps,pd,ss,sd}` (`-(a * b) - c`)
  - `vfmaddsub{132,213,231}{ps,pd}` (odd lanes `+c`, even lanes `-c`)
  - `vfmsubadd{132,213,231}{ps,pd}` (odd lanes `-c`, even lanes `+c`)
- [ ] **`MXCSR` Rounding, Subnormals & NaN Payload Exactness**:
  - Read `MXCSR` from `xsave_buf + 0x018` prior to execution: apply `DAZ` (Denormals-Are-Zero on inputs), `RC` rounding mode (`fesetround` / softfloat single-rounding FMA), and `FTZ` (Flush-To-Zero on underflowing results).
  - Match Intel x86 FMA NaN precedence: quieten signaling NaNs (`SNaN` → `QNaN` + `MXCSR.IE`), raise `IE` and return canonical indefinite QNaN (`0xFFC00000` / `0xFFF8000000000000`) on `0 * ±Inf + c` when `c` is not a quiet NaN (and test hardware Haswell behavior for `0 * Inf + QNaN`), and propagate `MXCSR` sticky exception bits (`IE`, `DE`, `OE`, `UE`, `PE`) back into `xsave_buf + 0x018` (raising `SIGFPE` if the corresponding `MXCSR` mask bit `7..12` is unmasked!).

### M3.2 — Complete `BMI1` / `BMI2` / `ABM` + Pre-Haswell `LZCNT`/`TZCNT` Solution
- [ ] Add `BEXTR` (`VEX.NDS.LZ.0F38.W0/1 F7 /r`, `pp == V3_PP_NONE`): extract `len = (src2 >> 8) & 0xFF` bits starting at `start = src2 & 0xFF` from `src1` (`r/m`), updating `ZF` and clearing `CF`, `OF`, `SF`, `AF`, `PF`.
- [ ] Audit exact `RFLAGS` semantics across every `BMI1` instruction (`ANDN`, `BEXTR`, `BLSI`, `BLSMSK`, `BLSR`), verifying `CF`, `ZF`, `SF`, `OF=0`, and undefined/cleared `AF`/`PF` against Haswell silicon and `anthropics/rattle/x86-model`.
- [ ] **Mitigate the Pre-Haswell `LZCNT`/`TZCNT` Silent-Alias Hardware Hazard**:
  - *Problem*: On Ivy Bridge (`Xeon E5-2470 v2`), `F3 0F BD` (`LZCNT`) and `F3 0F BC` (`TZCNT`) do **not** trap with `#UD` — the CPU ignores `F3` and executes `BSR`/`BSF`! While `TZCNT(x)` matches `BSF(x)` for all `x != 0` (differing only on `x == 0` and `CF`/`ZF`), **`LZCNT(x)` produces completely different integers from `BSR(x)` for EVERY input** (`LZCNT(1) == 63` vs `BSR(1) == 0`!).
  - *Solution*:
    1. Build an ELF code-section scanner (`src/abm_scanner.c`) integrated into `preload_shim.c` (`dl_iterate_phdr`) and `v3_runner.c` that disassembles executable `PT_LOAD` segments at load time to detect `F3 [66] [REX] 0F BC` (`TZCNT`) and `F3 [66] [REX] 0F BD` (`LZCNT`).
    2. When `LZCNT`/`TZCNT` sites are present:
       - **Rewrite mode (default for writable/private mappings)**: record the original bytes in an immutable side-table and patch the `F3 0F` lead bytes to `0F 0B` (`UD2`), so `sigill_handler` intercepts the exact `RIP` and executes true architectural `LZCNT` / `TZCNT` (including `CF = (src == 0)` and `ZF = (res == 0)`!).
       - **Strict read-only mode (`--strict-readonly-text`)**: automatically promote execution of binaries containing `F3 0F BD` (`LZCNT`) to Tier 3 (`--mode=dbt`) so no wrong `BSR` result can ever occur silently.

---

## M4 — Pure `SSE4.2`-Only Host Portability (Hosts Without `AVX1`)

Allow `XSAVE-AVX2-SHIM` to run unmodified on older `SSE4.2` machines lacking `AVX1` (e.g., Westmere / Nehalem, or VMs with `AVX` masked out):

- [ ] Detect host `XCR0` via `_xgetbv(0)` (guarded by `CPUID.01H:ECX.OSXSAVE`):
  - If `(xcr0 & XFEATURE_MASK_YMM) != 0` (Ivy Bridge / Sandy Bridge): use hardware `XSAVE` `+0x240` (`YMM_Hi128`) directly (fast path).
  - If `(xcr0 & XFEATURE_MASK_YMM) == 0` (Nehalem / Westmere): allocate per-thread **TLS Shadow Upper-YMM file** (`__thread alignas(16) uint8_t g_shadow_ymmh[16][16]`) + shadow `XCR0 = 0x7` for trapped `XGETBV` (`0F 01 D0`).
- [ ] Add `AVX1` (256-bit & VEX-128 FP/data-movement) + `F16C` (`vcvtph2ps` `66 0F38 13`, `vcvtps2ph` `66 0F3A 1D`) emulation fallback using 2×128-bit legacy `SSE` / `SSE2` / `SSE3` / `SSSE3` / `SSE4.1` / `SSE4.2` when running in Shadow-YMM mode, plus `vzeroupper` / `vzeroall`.

---

## M5 — Zero-`ptrace` In-Process Static / No-Glibc ELF Loader (`anthropics/rattle` Fast Native Path)

`anthropics/rattle` produces static `musl` (`build/rattle`) and freestanding no-glibc x86-64 Linux executables. `ptrace` works today (Tier 2) but incurs two context switches per trapped instruction.

- [ ] Implement **`build/v3-static-loader`** (user-space ELF exec-loader, compiled at a high non-conflicting PIE base `0x7f0000000000`):
  1. `mmap` the target static ELF's `PT_LOAD` segments (`ET_EXEC` or static `ET_DYN`) at their requested virtual addresses and set up `brk` compatibility if needed.
  2. Allocate an isolated 64 KiB alternate signal stack (`sigaltstack`) so the shim's `SIGILL`/`SIGSEGV` handlers never touch tight or custom Rattle stack frames.
  3. Install `sigill_handler` (`XSAVE` + `SSE4.2`), `sigsegv_cpuid_handler` (`arch_prctl(ARCH_SET_CPUID, 0)`), and the M3.2 `LZCNT` trap table.
  4. Install a lightweight **`seccomp-bpf` filter** (optional, via `SECCOMP_RET_TRACE` or `SECCOMP_RET_USER_NOTIF`) that passes 99.99% of syscalls at full kernel speed and only intercepts `SYS_rt_sigaction(SIGILL, ...)` / `SYS_sigaltstack` so a static runtime (`musl` / Rattle) cannot accidentally clobber the emulator's `SIGILL` handler.
  5. Construct a clean Linux ABI initial stack (`argc`, `argv`, `envp`, `auxv` with `AT_PHDR`, `AT_ENTRY`, `AT_RANDOM`, `AT_PAGESZ`, and sanitized `AT_HWCAP`/`AT_HWCAP2`), zero GPRs, and `jmp` directly to the static binary's `e_entry`!
- [ ] **Result**: Static no-glibc Rattle binaries get **in-process Tier-1 `XSAVE` + `SSE4.2` speed** (zero `ptrace` stops, full 40-thread scalability via `CLONE_THREAD` inheriting signal handlers + altstack per new thread).

---

## M6 — User-Space Basic-Block Trampoline JIT (Eliminating 5,000-Cycle Signal Overhead)

Even in-process, a Linux `SIGILL` → `XSAVE` → handler → `rt_sigreturn` (`XRSTOR`) round-trip costs ~5,000 CPU cycles (~2 µs). A dynamic trampoline reduces hot AVX2 instructions to **~8–15 cycles**:

- [ ] **Near-Text Executable Trampoline Arena**:
  - Allocate `PROT_READ | PROT_WRITE` -> `PROT_READ | PROT_EXEC` trampoline slabs within `±2 GiB` of target `.text` mappings (`/proc/self/maps` gap finder) so 5-byte `jmp rel32` (`E9 <disp32>`) reaches directly without clobbering any GPR!
- [ ] **Micro-JIT Emitter (`src/v3_trampoline_jit.c`)**:
  - On first `SIGILL` (or after `N=4` hits in a lock-free `RIP` counter table):
    - Decode the faulting instruction (and, if its length is 4 bytes — e.g., 2-byte VEX `C5 xx op modrm` — coalesce the immediately following non-branch instruction so the patch window is `>= 5` bytes).
    - Emit native **Ivy Bridge `AVX1` + `SSE4.2`** machine code directly into the trampoline slab! Example for `vpaddd %ymm2, %ymm1, %ymm0` (zero memory traffic, zero `XSAVE`, zero syscalls!):
      1. Spill 2 scratch `XMM` registers to a thread-local scratch slot (`%fs:...`).
      2. `vextractf128 $1, %ymm1, %xmm_tmp1` + `vextractf128 $1, %ymm2, %xmm_tmp2` (native `AVX1`!)
      3. `vpaddd %xmm2, %xmm1, %xmm0` (native 128-bit `AVX1` — computes lower 128 bits & zeroes upper!)
      4. `vpaddd %xmm_tmp2, %xmm_tmp1, %xmm_tmp1` (native 128-bit `AVX1` — computes upper 128 bits!)
      5. `vinsertf128 $1, %xmm_tmp1, %ymm0, %ymm0` (native `AVX1` — reassembles 256-bit `%ymm0`!)
      6. Restore scratch `XMM`s from `%fs:...` and `jmp rel32` back to `RIP_next`!
  - Patch the original code site atomically using 8-byte aligned `lock cmpxchg8b`/`cmpxchg16b` (writing `0xCC` `INT3` lead byte during cross-modifying code protocol if needed, or single atomic 8-byte store per Intel SDM Vol. 3A §9.1.3).
- [ ] Preserve `--strict-readonly-text` switch to disable all `.text` mutation when strict code-immutability is required.

---

## M7 — Scoped `x86-64-v4` (`AVX-512F/BW/DQ/VL`) Engine for Verified Rattle Assembly

`anthropics/rattle` includes a showcase verified `zlib` (`rattle/examples/zlib`) with formally proved inline **`AVX-512`** assembly. Ivy Bridge's `XCR0` cannot enable `Opmask` (`bit 5`), `ZMM_Hi256` (`bit 6`), or `Hi16_ZMM` (`bit 7`), so `EVEX` (`0x62`) always raises `#UD` (`SIGILL`):

- [ ] **4-byte `EVEX` (`0x62`) Prefix Decoder**:
  - Decode `R'`, `R`, `X`, `B`, `mm`, `W`, `vvvv`, `V'`, `pp`, `z` (zeroing vs merging masking), `L'L` (`128` / `256` / `512`-bit), `b` (embedded broadcast / rounding), and `aaa` (`k0..k7` opmask register), plus compressed `disp8 * N` scaling!
- [ ] **TLS Hybrid Register File (`XSAVE` + Shadow `ZMM` & Opmasks)**:
  - Bits `255:0` of `ZMM0..15` live in hardware `YMM0..15` (`XSAVE` `+0x0A0` and `+0x240`) so mixed `AVX`/`AVX2`/`AVX-512` code stays coherent automatically!
  - Bits `511:256` of `ZMM0..15`, full 512 bits of `ZMM16..31`, and 64-bit opmasks `k0..k7` live in per-thread TLS (`__thread v4_shadow_state_t`).
- [ ] Implement the core `AVX-512F` / `AVX-512BW` / `AVX-512VL` integer, permute, mask (`kmov*`, `kand*`, `kor*`, `vpcmp* -> k`), and `vpshufb`/`vpermb`/`vpternlogd` instructions used by `rattle/examples/zlib` via 4×128-bit `SSE4.2` lanes (with Tier 3 `--mode=dbt --avx512` available immediately as a full reference fallback).

---

## M8 — Conformance, Multi-Thread Torture & `anthropics/rattle` Differential Verification

### M8.1 — Multi-Threaded & Signal-Safety Hardening (40-Thread T420)
- [ ] Ensure `CLONE_VM | CLONE_THREAD` (`pthread_create` and musl/Rattle raw `clone` syscalls) propagate `ARCH_SET_CPUID` (`TIF_NOCPUID` inheritance check across `clone` on Linux 7.0) and per-thread `sigaltstack`.
- [ ] Nested signal & async-signal-safety audit: zero heap allocations (`malloc`/`free`), zero `stdio` locks on the hot `SIGILL`/`SIGSEGV` path (use lock-free atomics and raw `write(2)` only when debug logging is enabled).
- [ ] 40-thread concurrent stress test (`tests/test_mt_stress.c`): 40 threads simultaneously executing randomized `AVX2` + `FMA3` + `BMI2` + `CPUID` streams while receiving asynchronous `SIGALRM`/`SIGPROF` profiling timers, verifying zero `YMM` state corruption across `XSAVE`/`XRSTOR`.

### M8.2 — Full-ISA Differential Test Harness
- [ ] **Automated Differential Fuzzing (`tests/diff_harness.py` + `tests/fuzz_insn_runner.c`)**:
  - Generate 10,000+ randomized register/memory/MXCSR/RFLAGS inputs per opcode across all `M1..M3` (`AVX2`, `FMA3`, `BMI1`, `BMI2`, `ABM`, `MOVBE`) instructions.
  - Compare bit-for-bit output `(GPR[0..15], YMM[0..15], RFLAGS, MXCSR, memory)` between:
    1. **`XSAVE-AVX2-SHIM` (`preload` & `ptrace` `SSE4.2` engine)**
    2. **QEMU TCG (`qemu-x86_64 -cpu Haswell,-hle,-rtm`)**
    3. **Intel SDE (`sde64 -hsw`)** (when installed)
    4. **`anthropics/rattle/x86-model`** (executable Lean x86-64 semantics — closing the formal loop so our `SSE4.2` emulation matches Rattle's own machine specification bit-for-bit!).

### M8.3 — `anthropics/rattle` End-to-End Qualification Milestones on T420
- [ ] **Stage A (`AnTT` Native)**: Build `antt` with `RUSTFLAGS="-C target-cpu=ivybridge"` and verify `antt` checks its prelude & Mathlib sample natively across 40 Xeon threads.
- [ ] **Stage B (`Rattle` Bootstrap)**: Complete `./bootstrap.sh` 4-stage self-hosting O3 bootstrap (`stage3 == stage4` SHA-256 byte-for-byte match) on the T420 (`110 GiB RAM`).
- [ ] **Stage C (Verified Programs under `XSAVE` + `SSE4.2`)**: Run `//tests/programs/cat`, `tests/first_programs/bank`, `//tests/runner/stack:stack_test`, `examples/exprc`, `examples/zlib`, and `examples/ray_tracer`, capturing opcode telemetry (`XSAVE_AVX2_STATS=1`) and verifying `unimpl = 0` across every Rattle-emitted binary.
