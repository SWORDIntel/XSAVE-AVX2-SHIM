---
name: rattle-v3-runner
description: >-
  Use this skill when building, testing, or debugging XSAVE-AVX2-SHIM or running
  anthropics/rattle (AnTT, the self-hosted Rattle compiler, or verified static
  x86-64-v3 binaries) on an Ivy Bridge / SSE4.2+AVX1+XSAVE Linux host.
---

# Rattle & `x86-64-v3` Execution Skill (`XSAVE-AVX2-SHIM`)

Follow these procedures to verify the `XSAVE` + `SSE4.2` shim and execute [`anthropics/rattle`](https://github.com/anthropics/rattle) binaries on pre-Haswell (`SSE4.2` + `AVX1` + `XSAVE`) hosts.

## Steps

1. **Probe host ISA capabilities and verify build artifacts**:
   Run [probe_host_isa.sh](./scripts/probe_host_isa.sh) and build/test all three tiers:
   ```sh
   make check
   ```
   Confirm all three tiers (`LD_PRELOAD`, `ptrace` `NT_X86_XSTATE`, and `dbt`) report `[PASS]`.

2. **Choose the right execution tier for the target binary**:
   - **Dynamic `x86-64-v3` ELF (`PT_INTERP` present)**:
     ```sh
     XSAVE_AVX2_STATS=1 ./build/xsave-v3-run --mode=preload -- <binary> [args...]
     ```
   - **Static / `musl` / no-glibc Rattle ELF (hardware `XSAVE` + `SSE4.2` verification)**:
     ```sh
     XSAVE_AVX2_LOG_UNIMPL=1 ./build/xsave-v3-run --mode=ptrace --stats -- <rattle-binary> [args...]
     ```
   - **Multi-hour Rattle `./bootstrap.sh`, tight SIMD loops, or `LZCNT` / `AVX-512` (`examples/zlib`)**:
     ```sh
     ./build/xsave-v3-run --mode=dbt [--avx512] -- <rattle-binary> [args...]
     ```

3. **Run `anthropics/rattle` via Bazel**:
   - Prepare the Rattle workspace if not yet cloned:
     [setup-rattle-workspace.sh](../../../scripts/setup-rattle-workspace.sh)
   - Compile `AnTT` natively for Ivy Bridge (`export RUSTFLAGS="-C target-cpu=ivybridge"`).
   - Pass [rattle-bazel-run-under.sh](../../../scripts/rattle-bazel-run-under.sh) to Bazel:
     ```sh
     bazel test --run_under="$PWD/scripts/rattle-bazel-run-under.sh" //tests/runner/stack:stack_test
     ```

4. **Extend missing VEX opcodes when `unimpl > 0`**:
   - Run with `XSAVE_AVX2_LOG_UNIMPL=1` to log exact `(enc, map, pp, opcode, vex_l, rex_w)` tuples.
   - Implement the 2×128-bit `SSE4.2` decomposition in `src/avx2_sse42_exec.c` (and add `imm8` flag in `src/vex_decoder.c` if the opcode takes an immediate byte).
   - Add a regression test in `tests/test_avx2_suite.c` and re-run `make check` + `objdump -d build/libxsave_avx2.so | grep -E 'vpadd|vperm|pext|pdep'` (must return empty so no AVX2/BMI leaked into the shim).
