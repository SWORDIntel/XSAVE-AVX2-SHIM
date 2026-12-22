---
description: Workspace rules and hardware invariants for XSAVE-AVX2-SHIM and anthropics/rattle execution on Ivy Bridge-EN
---

# XSAVE-AVX2-SHIM Workspace Rules

Follow these architectural and safety invariants whenever editing or extending this repository:

## 1. Compiler ISA Isolation (No Recursive `#UD` in Signal Handlers)
- **NEVER** compile `src/*.c` (`libxsave_avx2.so` or `xsave-v3-run`) with `-mavx2`, `-mfma`, `-mbmi`, `-mbmi2`, `-mlzcnt`, `-mmovbe`, or `-march=haswell` / `-march=x86-64-v3`.
- Always compile shim/emulator code with `-march=ivybridge -msse4.2 -mavx -mf16c -mxsave -mno-avx2 -mno-fma -mno-bmi -mno-bmi2 -mno-lzcnt -mno-movbe`. Emitting a single AVX2/BMI instruction inside `sigill_handler` will trigger an infinite recursive `SIGILL` and crash the process.
- Only test binaries under `tests/` may be compiled with `-mavx2 -mbmi -mbmi2 -mfma -mmovbe`.

## 2. Hardware `XSAVE` / `XSAVEOPT` State Invariants
- Lower 128-bit lanes (`XMM0..15`) reside at `xsave_buf + 0x0A0`; `xstate_hdr` (`xstate_bv`) resides at `+0x200`; upper 128-bit lanes (`YMM_Hi128`) reside at `+0x240`.
- **Honor `XSAVEOPT` initial-state optimization**: When `(xstate_bv & XFEATURE_MASK_YMM) == 0`, `+0x240..+0x33F` may contain unwritten/stale memory. Always read upper lanes as zero when bit 2 is clear, and zero all 256 bytes at `+0x240` before first asserting `xstate_bv |= XFEATURE_MASK_YMM`.
- **Honor VEX.L=0 upper-lane zeroing**: Every 128-bit VEX-encoded vector write (`vex_l == false`) and scalar VEX FMA write must zero bits `255:128` of the destination `YMM` register, matching architectural x86-64 VEX semantics.
- **Pre-Haswell `TZCNT`/`LZCNT` (`F3 0F BC` / `F3 0F BD`) caveat**: On Ivy Bridge CPUs without `BMI1`/`ABM`, `F3 0F BC/BD` do **not** trap with `#UD` — hardware silently executes `BSF`/`BSR` instead! Do not assume `#UD` traps will catch raw `LZCNT` instructions; binaries relying on exact `LZCNT` semantics must run through Tier 3 (`--mode=dbt`) or binary rewriting (M4).

## 3. `ARCH_SET_CPUID` Recursion Prevention
- Inside `sigsegv_cpuid_handler`, always re-enable native `CPUID` (`arch_prctl(ARCH_SET_CPUID, 1)`) before invoking `__cpuid_count(...)` and restore `arch_prctl(ARCH_SET_CPUID, 0)` immediately afterward so the handler never faults recursively.

## 4. `anthropics/rattle` Execution Rules
- `rattle` and Rattle-compiled verified binaries are **static / no-glibc (`musl` or freestanding) x86-64 Linux ELFs** lacking `PT_INTERP`. Never rely solely on `LD_PRELOAD` for Rattle outputs; use `xsave-v3-run --mode=ptrace` (for `XSAVE` + `SSE4.2` hardware validation) or `xsave-v3-run --mode=dbt` / `scripts/rattle-bazel-run-under.sh` (for multi-hour O3 bootstrap and bulk `bazel test` suites).
- Keep `AnTT` (`antt/`) compiled natively for the host (`RUSTFLAGS="-C target-cpu=ivybridge"`) so proof checking runs at full 40-thread native Xeon speed.
