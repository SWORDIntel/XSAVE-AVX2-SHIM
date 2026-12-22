# Engineering Roadmap — `XSAVE-AVX2-SHIM`

Target host baseline: Dell PowerEdge T420 (`2× Intel Xeon E5-2470 v2`, Ivy Bridge-EN: `SSE4.2`, `AVX1`, `F16C`, `AES`, `PCLMULQDQ`, `POPCNT`, `XSAVE`, `XSAVEOPT`, `cpuid_fault`; 40 logical CPUs, 110 GiB RAM).
Primary workload target: [`anthropics/rattle`](https://github.com/anthropics/rattle) (`antt`, `rattle` self-hosted O3 compiler, verified no-glibc x86-64 Linux binaries, and `x86-model`).

---

## M0 — Hardware `XSAVE` + `CPUID` Foundation (Done in Scaffold)

- [x] Map Linux x86-64 `XSAVE` layout (`XMM0..15` at `+0x0A0`, `xstate_hdr` at `+0x200`, `YMM_Hi128` at `+0x240`) identically across `SIGILL` `ucontext_t` frames and `ptrace(PTRACE_GETREGSET, NT_X86_XSTATE)`.
- [x] Enforce `XSAVEOPT` initial-state safety: zero `+0x240..+0x33F` whenever `(xstate_bv & XFEATURE_MASK_YMM) == 0` before setting `XFEATURE_MASK_YMM`, and enforce VEX.L=0 upper-128-bit zeroing semantics.
- [x] Enable user-space `CPUID` faulting via `arch_prctl(ARCH_SET_CPUID, 0)` (`SIGSEGV` interception) to advertise `x86-64-v3` (`AVX2`, `FMA`, `BMI1`, `BMI2`, `LZCNT`, `MOVBE`) on `EAX=1`, `EAX=7,ECX=0`, and `EAX=0x80000001`.
- [x] Build-system isolation: compile all shim/emulator objects strictly with `-march=ivybridge -mno-avx2 -mno-fma -mno-bmi -mno-bmi2` so signal handlers can never recursively `#UD`.

## M1 — Core VEX Decoder & 2×128-bit `SSE4.2` AVX2 Engine (Done in Scaffold)

- [x] 2-byte (`0xC5`) and 3-byte (`0xC4`) VEX prefix parser + ModR/M + SIB + disp8/disp32 + `[rip + disp32]` effective address evaluator.
- [x] 256-bit integer arithmetic & bitwise ops via 2×128-bit `SSE4.2`:
  - `vpaddb/w/d/q`, `vpsubb/w/d/q`, `vpmulld`, `vpand`, `vpandn`, `vpor`, `vpxor`
- [x] 256-bit comparisons & min/max via `SSE4.1`/`SSE4.2`:
  - `vpcmpeqb/w/d/q`, `vpcmpgtb/w/d/q` (`_mm_cmpgt_epi64`), `vpminub/sd/ud`, `vpmaxub/sd/ud`
- [x] 256-bit shifts, broadcasts, cross-lane shuffles & mask extraction:
  - `vpsllw/d/q` (imm8), `vpsrlw/d/q` (imm8), `vpsraw/d` (imm8), `vpslldq`, `vpsrldq`
  - `vpbroadcastb/w/d/q`, `vbroadcasti128`, `vpermq`, `vperm2i128`, `vpblendd`, `vpshufb`, `vpshufd`, `vpmovmskb`
- [x] Scalar `x86-64-v3` extensions (`BMI1`, `BMI2`, `ABM`, `MOVBE`) and `FMA3` (`132`/`213`/`231` `ps`/`pd`/`ss`/`sd`).

## M2 — Full `AVX2` Gather / Variable-Shift / Pack-Unpack Coverage

- [ ] Variable per-lane vector shifts: `vpsllvd/q`, `vpsrlvd/q`, `vpsravd` (`0F 38 45/46/47`).
- [ ] Cross-lane variable permutes: `vpermd` (`0F 38 36`), `vpermps` (`0F 38 16`), `vpermpd` (`0F 3A 01`).
- [ ] 256-bit in-lane pack/unpack/sign-extend family:
  - `vpunpcklbw/wd/dq/qdq`, `vpunpckhbw/wd/dq/qdq`, `vpacksswb/dw`, `vpackuswb/dw`
  - `vpmovsxbw/bd/bq/wd/wq/dq`, `vpmovzxbw/bd/bq/wd/wq/dq`
- [ ] Vector gathers (`vpgatherdd/dq/qd/qq`, `vgatherdps/dpd/qps/qpd`) with architectural mask-clearing semantics and fault ordering.
- [ ] Register-count vector shifts (`vpsllw/d/q xmm_count`) and saturating adds/subs (`vpaddsb/sw/usb/usw`, `vpsubsb/sw/usb/usw`, `vpmaddwd`, `vpmaddubsw`, `vpmuludq`, `vpmuldq`, `vpmulhw/huw/hrsw`).

## M3 — `anthropics/rattle` Bring-Up on T420

- [x] Dual-mode static/dynamic runner (`xsave-v3-run`) + Bazel `--run_under` wrapper (`scripts/rattle-bazel-run-under.sh`) + workspace bootstrapper (`scripts/setup-rattle-workspace.sh`).
- [ ] Install `bazelisk` -> `/usr/local/bin/bazel` and `rustup target add x86_64-unknown-linux-musl` on the booted Debian 13 host.
- [ ] Clone `anthropics/rattle`, inspect emitted opcodes from `antt` and stage-0 `rattle`, and log any unimplemented VEX opcodes via `XSAVE_AVX2_LOG_UNIMPL=1` so M2 prioritizes exact Rattle backend emissions first.
- [ ] Complete `./bootstrap.sh` 4-stage self-hosted O3 bootstrap (`build/rattle` stage 3 == stage 4 byte-for-byte) using Tier 3 DBT (`qemu-x86_64 -cpu Haswell`) for bulk throughput, then run compiled outputs (`//tests/programs/cat`, `build/bank`, `examples/exprc`) under Tier 2 `ptrace` (`XSAVE` + `SSE4.2`) to validate native-hardware + `XSAVE` execution.
- [ ] Run `examples/zlib` (including its verified inline `AVX-512` path via `--avx512` DBT profile) and `examples/ray_tracer`.

## M4 — User-Space Patching / Basic-Block Trampoline JIT (Eliminate 5,000-Cycle Trap Cost)

A kernel `SIGILL` -> user handler -> `rt_sigreturn` (`XRSTOR`) round-trip costs ~5,000 cycles (~2 µs), whereas a dynamic trampoline costs ~5–15 cycles:

- [ ] On first `SIGILL` at `RIP` (when the code page can be shadowed or `mprotect`ed RW->RX in a non-self-modifying segment), decode the basic block containing the AVX2 instruction, emit an inline `SSE4.2` + `AVX1` machine-code sequence into an executable trampoline slab allocated within ±2 GiB of `.text`, and patch a 5-byte `jmp rel32` (when instruction length ≥ 5, true for virtually all 3-byte-VEX AVX2 instructions!).
- [ ] Add an explicit `--strict-readonly-text` flag that disables `.text` patching whenever running programs under formal self-modification constraints (see `anthropics/rattle` `x86-model/x86/docs/CLAIM.md` A20–A21).

## M5 — Differential Verification Against `anthropics/rattle/x86-model`

- [ ] Feed randomized 256-bit `YMM` + `RFLAGS` test vectors through both `v3_emu_step()` (`SSE4.2` + `XSAVE`) and Rattle's executable Lean `x86-model` semantics to mechanically verify bit-exact register and `RFLAGS` (`ZF`/`CF`/`SF`/`OF`/`PF`/`AF` for `BMI1`/`BMI2`/`ABM`) equivalence.
