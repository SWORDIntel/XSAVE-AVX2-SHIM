#!/bin/sh
set -eu

echo "=== Host CPU & XSAVE / SIMD Flags ==="
grep -m1 'model name' /proc/cpuinfo || true
FLAGS="$(grep -m1 '^flags' /proc/cpuinfo || true)"
for f in sse4_1 sse4_2 popcnt aes xsave xsaveopt avx f16c cpuid_fault avx2 fma bmi1 bmi2 movbe avx512f; do
    if printf "%s" "$FLAGS" | grep -qw "$f"; then
        printf "  [+] %-12s : native\n" "$f"
    else
        printf "  [-] %-12s : emulated\n" "$f"
    fi
done
