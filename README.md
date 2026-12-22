# XSAVE-AVX2-SHIM

Capability-driven **`x86-64-v3` (`AVX2` / `FMA3` / `BMI1` / `BMI2` / `ABM` / `MOVBE`) emulation and execution layer** for **Ivy Bridge-EN (`SSE4.2` + `AVX1` + `F16C` + `XSAVE` / `XSAVEOPT` + `cpuid_fault`)** Linux hosts — built to keep pre-Haswell multi-socket workstations useful for modern `x86-64-v3` toolchains and static no-glibc targets such as [`anthropics/rattle`](https://github.com/anthropics/rattle).

> **Current status:** `M0`, `M1`, and `M2.2` complete and verified across all three execution tiers (`LD_PRELOAD`, `ptrace NT_X86_XSTATE`, and `QEMU` DBT) on dual `Intel Xeon E5-2470 v2` (`unimpl=0`, `0 failures`).

---

## Why `XSAVE` + `SSE4.2` Works Cleanly on Ivy Bridge

`Intel Xeon E5-2470 v2` (Ivy Bridge-EN) sits one microarchitecture below Haswell (`x86-64-v3`):

| Feature Group | Ivy Bridge Silicon | `x86-64-v3` / `rattle` | How This Repo Bridges It |
|---|---|---|---|
| **256-bit `YMM0..15` & `XCR0`** | **Native** (`AVX1` + `XSAVE` + `XSAVEOPT`, `XCR0 = 0x7`) | Native | 256-bit loads/stores (`vmovdqu`, `vmovups`) and 256-bit FP (`vaddps`, `vmulpd`) execute natively in silicon at 100% speed |
| **256-bit Integer SIMD & Cross-Lane Ops** | Missing (`AVX2` `#UD`) | Required (`AVX2`) | Hardware `XSAVE` captures `XMM0..15` (`+0x0A0`) + `YMM_Hi128` (`+0x240`); shim splits each 256-bit vector into **two 128-bit `SSE4.2` (`<smmintrin.h>`) lanes** and `XRSTOR`s back into hardware `YMM` |
| **Fused Multiply-Add (`FMA3`)** | Missing (`FMA` `#UD`) | Required (`FMA3`) | Single-rounding `FMA3` (`132` / `213` / `231` `ps`/`pd`/`ss`/`sd`) via `fma()`/`fmaf()` over `XSAVE` lanes |
| **Bit Manipulation (`BMI1`/`BMI2`/`ABM`/`MOVBE`)** | `POPCNT` native; rest `#UD` (note `LZCNT` caveat below) | Required | Scalar GPR decoder + bit-exact `andn`, `blsi`, `blsmsk`, `blsr`, `bzhi`, `pext`, `pdep`, `rorx`, `sarx`, `shlx`, `shrx`, `mulx`, `movbe` |
| **`CPUID` Feature Checks** | `cpuid_fault` in hardware | Startup guards check `AVX2`/`BMI2`/`FMA` | `arch_prctl(ARCH_SET_CPUID, 0)` faults user `CPUID` into `SIGSEGV` and spoofs Haswell `x86-64-v3` leaf `1`, `7`, and `0x80000001` feature bits |

### Key Hardware Invariants

1. **`XSAVEOPT` initial-state safety**: On `XSAVEOPT` CPUs, if a process has not yet dirtied the upper 128 bits of `YMM0..15`, the kernel's `XSAVE` header (`+0x200`) leaves `xstate_bv` bit 2 (`XFEATURE_MASK_YMM = 0x4`) clear and skips writing `+0x240..+0x33F`. Before asserting `xstate_bv |= 0x4` to commit a 256-bit result, this shim zeroes `+0x240..+0x33F` whenever `(xstate_bv & 0x4) == 0`, preventing `XRSTOR` from loading stale bytes.
2. **Handler ISA isolation**: All shim/emulator objects (`src/*.c`) are compiled strictly with `-march=ivybridge -mno-avx2 -mno-fma -mno-bmi -mno-bmi2 -mno-lzcnt -mno-movbe` so signal handlers can never emit a recursive `#UD`.
3. **Pre-Haswell `LZCNT` / `TZCNT` caveat**: On Ivy Bridge, `F3 0F BD` (`LZCNT`) and `F3 0F BC` (`TZCNT`) do not trap with `#UD` — silicon ignores `F3` and executes `BSR`/`BSF`. Binaries relying on exact `LZCNT` semantics should use `--mode=dbt` until the `M3.2` load-time scanner/rewriter lands.

---

## Three Execution Tiers (Dynamic, Static No-Glibc, and Bulk Throughput)

[`anthropics/rattle`](https://github.com/anthropics/rattle) produces **statically-linked / no-glibc x86-64 Linux ELFs** (no `PT_INTERP`, so `LD_PRELOAD` is ignored by the kernel) and runs a multi-stage self-hosting O3 bootstrap. `build/xsave-v3-run` bridges all three cases:

| Tier | Mode | Mechanism | Best For |
|---|---|---|---|
| **1** | `--mode=preload` (`build/libxsave_avx2.so`) | In-process `LD_PRELOAD` `SIGILL` (`ucontext_t` `XSAVE`) + `arch_prctl(ARCH_SET_CPUID, 0)` `CPUID` spoofing | Dynamically linked `x86-64-v3` binaries, C/Rust/Python native extensions |
| **2** | `--mode=ptrace` (`build/xsave-v3-run`) | Out-of-process `ptrace` supervisor reading/writing hardware `XSAVE` via `PTRACE_GETREGSET(NT_X86_XSTATE)` across `fork`/`vfork`/`clone`/`execve` | **Static / `musl` / no-glibc Rattle binaries** running directly on Ivy Bridge silicon |
| **3** | `--mode=dbt` (`qemu-x86_64`) | Dynamic binary translation via `qemu-x86_64 -cpu Haswell,-hle,-rtm` (or `--avx512` → `Skylake-Server,-hle,-rtm` for inline AVX-512) | Multi-hour bootstraps, tight SIMD loops, `LZCNT`, and Rattle `examples/zlib` |

`--mode=auto` (default) inspects the target ELF's `PT_INTERP` header automatically: dynamic binaries select `preload`, and static/no-glibc binaries select `ptrace` (or `dbt` when `--fast` / `XSAVE_V3_FAST=1` is set).

---

## Implemented Instruction Coverage (`M0` + `M1` + `M2.2`)

- **Bitwise & arithmetic (`0F`, 128/256-bit)**: `vpand`, `vpandn`, `vpor`, `vpxor`, `vpaddb/w/d/q`, `vpsubb/w/d/q`, `vpmullw`, `vpmulld` (`0F38`)
- **Saturating add/sub (`0F`)**: `vpaddsb/sw/usb/usw`, `vpsubsb/sw/usb/usw`
- **Horizontal add/sub (`0F38`)**: `vphaddw/d/sw`, `vphsubw/d/sw`
- **Multiply-add, high, wide, avg, abs, sign & SAD (`0F`/`0F38`)**: `vpmulhuw`, `vpmulhw`, `vpmuludq`, `vpmuldq`, `vpmaddwd`, `vpmaddubsw`, `vpmulhrsw`, `vpavgb/w`, `vpsadbw`, `vpsignb/w/d`, `vpabsb/w/d`
- **Comparisons & min/max (`0F`/`0F38`)**: `vpcmpeqb/w/d/q`, `vpcmpgtb/w/d/q`, `vpminub/sw/sb/sd/uw/ud`, `vpmaxub/sw/sb/sd/uw/ud`
- **Shifts, broadcasts, permutes & masks**: `vpsllw/d/q` (imm8), `vpsrlw/d/q` (imm8), `vpsraw/d` (imm8), `vpslldq`, `vpsrldq`, `vpbroadcastb/w/d/q`, `vbroadcasti128`, `vpshufb`, `vpshufd`, `vpermq`, `vpermpd`, `vpblendd`, `vperm2i128`, `vinserti128`, `vextracti128`, `vpmovmskb`
- **Scalar `x86-64-v3` & `FMA3`**: `andn`, `blsi`, `blsmsk`, `blsr`, `bzhi`, `pext`, `pdep`, `rorx`, `mulx`, `shlx`, `sarx`, `shrx`, `movbe`, and `vfmadd`/`vfmsub` (`132`/`213`/`231` `ps`/`pd`/`ss`/`sd`)

See [`docs/ROADMAP.md`](docs/ROADMAP.md) for the full `M0`–`M8` specification (VSIB gathers, variable shifts, all 60 `FMA3` forms with `MXCSR`, `LZCNT` scanner, pure-`SSE4.2` Shadow-`YMM` mode, zero-`ptrace` static ELF loader, basic-block trampoline JIT, scoped `AVX-512`, and differential fuzzing against `anthropics/rattle/x86-model`).

---

## Quickstart & Verification

```sh
make
make check
```

Verified output on `Intel Xeon E5-2470 v2` (without shim, `build/test_avx2_dynamic` terminates with `SIGILL`, exit `132`):

```text
--- [1/3] Tier 1: In-process LD_PRELOAD (XSAVE + SSE4.2 + ARCH_SET_CPUID) ---
[PASS] XSAVE + SSE4.2 AVX2/BMI1/BMI2/FMA3 suite passed (0 failures)
[libxsave_avx2.so] avx2=38 fma3=1 bmi/movbe=3 cpuid=1 unimpl=0
--- [2/3] Tier 2: Out-of-process ptrace NT_X86_XSTATE + SSE4.2 (Static / no-glibc ELF) ---
[PASS] XSAVE + SSE4.2 AVX2/BMI1/BMI2/FMA3 suite passed (0 failures)
[xsave-v3-run:ptrace] avx2=38 fma3=1 bmi/movbe=3 cpuid=0 unimpl=0
--- [3/3] Tier 3: JIT DBT mode (qemu-x86_64 -cpu Haswell on Static ELF) ---
[PASS] XSAVE + SSE4.2 AVX2/BMI1/BMI2/FMA3 suite passed (0 failures)
```

### Usage Examples

```sh
# Auto-detect dynamic (LD_PRELOAD) vs static no-glibc (ptrace NT_X86_XSTATE)
./build/xsave-v3-run --stats ./my-avx2-binary

# Explicit LD_PRELOAD with opcode telemetry & unimplemented-opcode logging
XSAVE_AVX2_STATS=1 XSAVE_AVX2_LOG_UNIMPL=1 \
  LD_PRELOAD="$PWD/build/libxsave_avx2.so" ./build/test_avx2_dynamic

# Explicit ptrace mode on a static no-glibc ELF
./build/xsave-v3-run --mode=ptrace --stats -- ./build/test_avx2_static --no-cpuid-check

# High-throughput DBT mode (add --avx512 for inline AVX-512 demos)
./build/xsave-v3-run --mode=dbt ./rattle-binary
```

---

## Repository Layout

```text
XSAVE-AVX2-SHIM/
├── AGENTS.md                        # Workspace rules & hardware safety invariants
├── .agents/skills/rattle-v3-runner/ # Agent skill + scripts/probe_host_isa.sh
├── Makefile                         # Builds shim (-march=ivybridge -mno-avx2) & AVX2 tests
├── docs/
│   ├── ROADMAP.md                   # Full M0–M8 engineering roadmap
│   └── RATTLE_INTEGRATION.md        # Step-by-step runbook for anthropics/rattle
├── include/
│   ├── xsave_layout.h               # Hardware XSAVE offsets (+0x0A0 XMM, +0x200 hdr, +0x240 YMM_Hi128)
│   ├── vex_decoder.h                # 2/3-byte VEX + 0F38/0F3A + ModR/M/SIB/RIP-relative decoder
│   └── avx2_sse42_exec.h            # Unified SSE4.2 execution engine & CPUID spoofing interface
├── src/
│   ├── vex_decoder.c                # Instruction decoder
│   ├── avx2_sse42_exec.c            # 2x128-bit SSE4.2 AVX2 + FMA3 + BMI1/BMI2/MOVBE engine
│   ├── preload_shim.c               # Tier 1: LD_PRELOAD SIGILL + ARCH_SET_CPUID SIGSEGV handler
│   └── v3_runner.c                  # Tier 2 & 3: PT_INTERP detector, ptrace & QEMU DBT launcher
├── scripts/
│   ├── rattle-bazel-run-under.sh    # Drop-in Bazel --run_under wrapper for anthropics/rattle
│   └── setup-rattle-workspace.sh    # Checks prerequisites (musl, Bazelisk) & clones rattle
└── tests/
    └── test_avx2_suite.c            # Anti-constant-folded -mavx2 -mbmi -mbmi2 -mfma test suite
```

See [`docs/RATTLE_INTEGRATION.md`](docs/RATTLE_INTEGRATION.md) for running `anthropics/rattle` end-to-end.
