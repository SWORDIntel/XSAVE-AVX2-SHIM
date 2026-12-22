#!/bin/sh
# Drop-in Bazel --run_under wrapper for anthropics/rattle on Ivy Bridge-EN (Xeon E5-2470 v2).
# Usage:
#   bazel test --run_under="$HOME/Documents/Github/XSAVE-AVX2-SHIM/scripts/rattle-bazel-run-under.sh" //...
#   XSAVE_RATTLE_MODE=ptrace bazel run --run_under="..." //tests/programs/cat
set -eu

SCRIPT_DIR="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
ROOT_DIR="$(dirname "$SCRIPT_DIR")"
RUNNER="$ROOT_DIR/build/xsave-v3-run"

if [ ! -x "$RUNNER" ]; then
    make -C "$ROOT_DIR" >/dev/null
fi

MODE="${XSAVE_RATTLE_MODE:-dbt}"
EXTRA_ARGS=""
if [ "${XSAVE_RATTLE_AVX512:-0}" = "1" ]; then
    EXTRA_ARGS="--avx512"
fi

# shellcheck disable=SC2086
exec "$RUNNER" --mode="$MODE" $EXTRA_ARGS -- "$@"
