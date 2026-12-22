# XSAVE-AVX2-SHIM

Capability-driven **`x86-64-v3` (`AVX2` / `FMA3` / `BMI1` / `BMI2` / `ABM` / `MOVBE`) emulation and execution layer** for **Ivy Bridge-EN (`SSE4.2` + `AVX1` + `F16C` + `XSAVE` / `XSAVEOPT` + `cpuid_fault`)** Linux hosts — built to run [`anthropics/rattle`](https://github.com/anthropics/rattle) and modern `x86-64-v3` toolchains on the Dell PowerEdge T420 (`2× Intel Xeon E5-2470 v2`, 40 threads, 110 GiB RAM).

---

## Why `XSAVE` + `SSE4.2` Works Cleanly on Ivy Bridge-EN

`Intel Xeon E5-2470 v2` sits one microarchitecture below Haswell (`x86-64-v3`):

| Feature Group | T420 Hardware (`E5-2470 v2`) | Haswell / `anthropics/rattle` (`x86-64-v3`) | How This Repo Bridges It |
|---|---|---|---|
| **256-bit `YMM0..15` Registers & `XCR0`** | **Native** (`AVX1` + `XSAVE` + `XSAVEOPT`, `XCR0 = 0x7`) | Native | 256-bit loads/stores (`vmovdqu`, `vmovups`) and 256-bit FP (`vaddps`, `vmulpd`) execute natively in silicon at 100% speed |
| **256-bit Integer SIMD & Cross-Lane Ops** | Missing (`AVX2` `#UD`) | Required (`AVX2`) | Hardware `XSAVE` captures `XMM0..15` (`+0x0A0`) + `YMM_Hi128` (`+0x240`); shim splits each 256-bit vector into **two 128-bit `SSE4.2` (`<smmintrin.h>`) lanes** and `XRSTOR`s back into hardware `YMM` |
| **Fused Multiply-Add (`FMA3`)** | Missing (`FMA` `#UD`) | Required (`FMA3`) | Single-rounding `FMA3` (`132` / `213` / `231` forms for `ps`/`pd`/`ss`/`sd`) via wide/exact `fma()` over `XSAVE` lanes |
| **Bit Manipulation (`BMI1`/`BMI2`/`ABM`/`MOVBE`)** | `POPCNT` native; `BMI1`/`BMI2`/`LZCNT`/`MOVBE` `#UD` | Required | Scalar GPR decoder + bit-exact `andn`, `blsi`, `blsmsk`, `blsr`, `tzcnt`, `lzcnt`, `bzhi`, `pext`, `pdep`, `rorx`, `sarx`, `shlx`, `shrx`, `mulx`, `movbe` |
| **`CPUID` Feature Checks** | `cpuid_fault` supported in MSR `0x140` | Startup guards check `AVX2`/`BMI2`/`FMA` | `arch_prctl(ARCH_SET_CPUID, 0)` faults user `CPUID` into `SIGSEGV` and spoofs Haswell `x86-64-v3` leaf `1`, `7`, and `0x80000001` feature bits |

### Critical `XSAVEOPT` Invariant Handled Here
On CPUs with `XSAVEOPT`, if a process has not yet dirtied the upper 128 bits of `YMM0..15` (e.g., right after `execve` or `vzeroupper`), the kernel's `XSAVE` header (`+0x200`) leaves `xstate_bv` bit 2 (`XFEATURE_MASK_YMM = 0x4`) clear and skips writing `+0x240..+0x33F`. Before asserting `xstate_bv |= 0x4` to write a 256-bit result, this shim explicitly zeroes `+0x240..+0x33F` whenever `(xstate_bv & 0x4) == 0`, preventing `XRSTOR` from loading stale stack/buffer bytes into untouched `YMM` registers.

---

## Three Execution Tiers (Why `anthropics/rattle` Needs More Than `LD_PRELOAD`)

[`anthropics/rattle`](https://github.com/anthropics/rattle) has two distinct execution profiles:
1. **Static / no-glibc binaries**: Both the bootstrapped `build/rattle` compiler (statically linking `AnTT` + `musl`) and every verified Rattle output executable target **x86-64 Linux with no glibc** (no `PT_INTERP` dynamic linker, so `LD_PRELOAD` is ignored by the kernel).
2. **4-stage self-hosting O3 bootstrap (`./bootstrap.sh`)**: Compiles the compiler 4 times over 4–6 hours; tight SIMD inner loops would bottleneck on 5,000-cycle kernel signal traps if run solely via per-instruction `#UD` trapping.

To handle both, `build/xsave-v3-run` provides three complementary tiers:

1. **Tier 1 — `preload` (`build/libxsave_avx2.so`)**
   - In-process `LD_PRELOAD` library using `SIGILL` (`ucontext_t` `XSAVE` frame) + `arch_prctl(ARCH_SET_CPUID, 0)` (`SIGSEGV` `CPUID` spoofing).
   - Zero extra processes; 100% native speed on all non-AVX2 instructions; ideal for dynamically-linked binaries, C/Rust test harnesses, and Python/native wheels.
2. **Tier 2 — `ptrace` (`build/xsave-v3-run --mode=ptrace`)**
   - Out-of-process `ptrace` supervisor that follows `fork`/`vfork`/`clone`/`execve` and reads/writes the tracee's hardware 832-byte `XSAVE` area via `PTRACE_GETREGSET(NT_X86_XSTATE)`, executing the **exact same `SSE4.2` emulation core (`v3_emu_step`)** on **static / `musl` / no-glibc Rattle binaries**.
3. **Tier 3 — `dbt` (`build/xsave-v3-run --mode=dbt` & `scripts/rattle-bazel-run-under.sh`)**
   - Dynamic binary translation via `qemu-x86_64 -cpu Haswell` (or `--avx512` -> `-cpu Skylake-Server` for Rattle's inline-AVX-512 `examples/zlib` proof demo), JIT-compiling basic blocks into native Ivy Bridge `SSE4.2` + `AVX1` without signal round-trips.
   - `--mode=auto` (default) inspects the target ELF's `PT_INTERP` header: dynamic binaries use `preload`, and static no-glibc binaries use `ptrace` (or `dbt` when `--fast` / `XSAVE_V3_FAST=1` is set).

---

## Repository Layout

```text
XSAVE-AVX2-SHIM/
├── AGENTS.md                        # Antigravity workspace rules & safety invariants
├── .agents/skills/rattle-v3-runner/ # Antigravity skill for building & running anthropics/rattle
├── Makefile                         # Builds shim (-march=ivybridge -mno-avx2) & AVX2 tests (-mavx2)
├── README.md                        # Architecture & usage guide
├── docs/
│   ├── ROADMAP.md                   # Milestones M0..M5 (VEX coverage, trampoline JIT, x86-model diffing)
│   └── RATTLE_INTEGRATION.md        # Step-by-step runbook for anthropics/rattle on this T420
├── include/
│   ├── xsave_layout.h               # Hardware XSAVE offsets (+0x0A0 XMM, +0x200 hdr, +0x240 YMM_Hi128)
│   ├── vex_decoder.h                # 2/3-byte VEX + 0F38/0F3A + ModR/M/SIB/RIP-relative decoder
│   └── avx2_sse42_exec.h            # Unified SSE4.2 execution engine & CPUID spoofing interface
├── src/
│   ├── vex_decoder.c                # Instruction decoder
│   ├── avx2_sse42_exec.c            # 2x128-bit SSE4.2 AVX2 + FMA3 + BMI1/BMI2/ABM/MOVBE engine
│   ├── preload_shim.c               # Tier 1: LD_PRELOAD SIGILL + ARCH_SET_CPUID SIGSEGV handler
│   └── v3_runner.c                  # Tier 2 & 3: Static/dynamic ELF detector, ptrace NT_X86_XSTATE & DBT launcher
├── scripts/
│   ├── rattle-bazel-run-under.sh    # Drop-in Bazel --run_under wrapper for anthropics/rattle
│   └── setup-rattle-workspace.sh    # Clones anthropics/rattle & checks T420 prerequisites (musl, Bazelisk)
└── tests/
    └── test_avx2_suite.c            # True -mavx2 -mbmi -mbmi2 -mfma -mlzcnt dynamic & static test suite
```

---

## Quickstart

```sh
make
make check
```

Run any `x86-64-v3` binary (dynamic or static no-glibc):

```sh
# Auto-detect dynamic (LD_PRELOAD XSAVE+SSE4.2) vs static no-glibc (ptrace NT_X86_XSTATE+SSE4.2)
./build/xsave-v3-run ./my-avx2-binary

# Explicit LD_PRELOAD with instruction telemetry
XSAVE_AVX2_STATS=1 LD_PRELOAD="$PWD/build/libxsave_avx2.so" ./build/test_avx2_dynamic

# Explicit ptrace XSAVE+SSE4.2 on a static no-glibc binary
./build/xsave-v3-run --mode=ptrace --stats ./build/test_avx2_static

# High-throughput JIT DBT mode for multi-hour Rattle bootstrap / Bazel test suites
./build/xsave-v3-run --mode=dbt ./rattle-binary
```

See [`docs/RATTLE_INTEGRATION.md`](docs/RATTLE_INTEGRATION.md) for running `anthropics/rattle` end-to-end, and [`docs/ROADMAP.md`](docs/ROADMAP.md) for planned opcode expansion and user-space trampoline JIT work.
