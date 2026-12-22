# Running `anthropics/rattle` on the Dell PowerEdge T420

[`anthropics/rattle`](https://github.com/anthropics/rattle) targets **x86-64 Linux (Haswell / Zen `x86-64-v3` with `AVX2`)**, 32 GiB RAM, and 12+ cores.

Your T420 has **110 GiB RAM**, **40 logical CPUs**, and **NVMe ZFS storage** — exceeding every resource requirement by 3× except for the Ivy Bridge-EN CPU (`Intel Xeon E5-2470 v2`), which stops at `SSE4.2` + `AVX1` + `F16C` + `XSAVE` + `XSAVEOPT` + `cpuid_fault`.

---

## 1. Key Architectural Facts About `anthropics/rattle`

1. **`AnTT` (`antt/`)** is compiled from Rust source via Cargo (`rustup`). Because you compile it locally on the T420, `RUSTFLAGS="-C target-cpu=ivybridge"` makes `AnTT` itself run 100% natively on your Xeon E5-2470 v2 with zero emulation overhead!
2. **`rattle` (`rattle/build/rattle`) & Verified Output Binaries** are **statically-linked (`musl` or freestanding no-glibc) x86-64 Linux executables** whose verified backend targets Haswell+ (`AVX2`, `BMI1`, `BMI2`, `FMA`, `LZCNT`).
   - Because static / no-glibc binaries have no `PT_INTERP` dynamic loader, **`LD_PRELOAD` alone is ignored by Linux** when executing `build/rattle` or Rattle-compiled programs.
   - Use **`xsave-v3-run --mode=ptrace`** to test Rattle binaries directly on real Xeon hardware with `XSAVE` + `SSE4.2` (`PTRACE_GETREGSET(NT_X86_XSTATE)`), and **`xsave-v3-run --mode=dbt`** (`qemu-x86_64 -cpu Haswell`, already installed at `/usr/bin/qemu-x86_64`!) or `binfmt_misc` / Bazel `--run_under` for multi-hour O3 bootstrap and `bazel test` runs.
3. **Formal Verification Caveat (`x86-model/x86/docs/CLAIM.md`)**:
   - Rattle's machine-level theorems assume a real Haswell+ / Zen+ processor with no `ptrace` debugger attached (`THREAT_MODEL.md#the-machine`). Running Rattle binaries under `ptrace` (`XSAVE`+`SSE4.2`) or `qemu-x86_64` is great for research, development, proof checking (`antt`), and testing on Ivy Bridge hardware, while keeping in mind that the emulator sits inside your trusted computing base (TCB).

---

## 2. One-Time Host Setup (After Rebooting into Debian 13)

```sh
cd ~/Documents/Github/XSAVE-AVX2-SHIM
make check
./scripts/setup-rattle-workspace.sh ~/Documents/Github-NotMine/rattle
```

What `setup-rattle-workspace.sh` checks / sets up:
- Verifies `rustup` has the `x86_64-unknown-linux-musl` target (`rustup target add x86_64-unknown-linux-musl`).
- Checks for `bazel` (`bazelisk`) and installs `bazelisk` into `~/.local/bin/bazel` if missing.
- Clones `https://github.com/anthropics/rattle.git` into `~/Documents/Github-NotMine/rattle`.

---

## 3. Bootstrapping Rattle Faster on Ivy Bridge

### A. Build `AnTT` natively for Ivy Bridge
When `AnTT` compiles with `-C target-cpu=ivybridge`, proof checking (230k+ Mathlib theorems and Rattle MIR proof obligations) runs at **100% native 40-thread Xeon speed**:

```sh
export RUSTFLAGS="-C target-cpu=ivybridge"
```

### B. Handling `build/rattle` During `./bootstrap.sh`
During `./bootstrap.sh`, stage 1–4 execute the newly-compiled static `rattle` binary repeatedly:
- **Option 1 — Bazel `--run_under` (for `bazel run` / `bazel test`)**:
  ```sh
  cd ~/Documents/Github-NotMine/rattle/rattle
  echo hello | bazel run \
    --run_under="$HOME/Documents/Github/XSAVE-AVX2-SHIM/scripts/rattle-bazel-run-under.sh" \
    //tests/programs/cat
  ```
- **Option 2 — Direct `XSAVE` + `SSE4.2` execution of any compiled Rattle static binary**:
  ```sh
  ~/Documents/Github/XSAVE-AVX2-SHIM/build/xsave-v3-run --mode=ptrace --stats ./build/bank
  ```
- **Option 3 — Verified `examples/zlib` (which includes proven inline `AVX-512` assembly)**:
  ```sh
  ~/Documents/Github/XSAVE-AVX2-SHIM/build/xsave-v3-run --mode=dbt --avx512 ./zlib_bench
  ```
