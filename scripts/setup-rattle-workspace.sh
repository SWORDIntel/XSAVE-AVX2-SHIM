#!/bin/bash
# Prepares a local workspace on the Dell PowerEdge T420 for building & running anthropics/rattle.
set -euo pipefail

DEST="${1:-$HOME/Documents/Github-NotMine/rattle}"

echo "=== [1/4] Checking Ivy Bridge-EN host CPU & memory ==="
grep -m1 'model name' /proc/cpuinfo || true
free -h

echo "=== [2/4] Ensuring Rust musl target & native Ivy Bridge RUSTFLAGS ==="
if command -v rustup >/dev/null 2>&1; then
    rustup target add x86_64-unknown-linux-musl
else
    echo "WARN: rustup not in PATH (check ~/.cargo/bin)" >&2
fi

echo "=== [3/4] Checking Bazel / Bazelisk ==="
mkdir -p "$HOME/.local/bin"
if ! command -v bazel >/dev/null 2>&1 && [ ! -x "$HOME/.local/bin/bazel" ]; then
    echo "Downloading bazelisk -> $HOME/.local/bin/bazel ..."
    curl -fsSL -o "$HOME/.local/bin/bazel" \
        "https://github.com/bazelbuild/bazelisk/releases/latest/download/bazelisk-linux-amd64"
    chmod +x "$HOME/.local/bin/bazel"
fi

echo "=== [4/4] Cloning anthropics/rattle into $DEST ==="
if [ ! -d "$DEST/.git" ]; then
    mkdir -p "$(dirname "$DEST")"
    git clone https://github.com/anthropics/rattle.git "$DEST"
else
    echo "Already cloned at $DEST"
fi

cat <<EOF

Ready! Recommended bootstrap environment for T420 (Ivy Bridge-EN):
  export PATH="\$HOME/.local/bin:\$HOME/.cargo/bin:\$PATH"
  export RUSTFLAGS="-C target-cpu=ivybridge"

For Bazel test/run targets emitting AVX2 static binaries:
  bazel run --run_under="$HOME/Documents/Github/XSAVE-AVX2-SHIM/scripts/rattle-bazel-run-under.sh" //tests/programs/cat
EOF
