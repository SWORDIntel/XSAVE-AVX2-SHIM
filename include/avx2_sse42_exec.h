#ifndef AVX2_SSE42_EXEC_H
#define AVX2_SSE42_EXEC_H

#include <stdbool.h>
#include <stdint.h>
#include "xsave_layout.h"

typedef struct {
    uint64_t avx2_insns;
    uint64_t fma_insns;
    uint64_t bmi_insns;
    uint64_t cpuid_traps;
    uint64_t unimplemented;
} v3_emu_stats_t;

/* Emulate a single trapped #UD (AVX2/FMA3/BMI1/BMI2/ABM/MOVBE) instruction at st->rip */
bool v3_emu_step(v3_cpu_state_t *st);

/* If st->rip points to CPUID (0F A2), emulate CPUID and spoof Haswell x86-64-v3 feature bits */
bool v3_emu_cpuid_if_at_rip(v3_cpu_state_t *st);

/* Thread-safe atomic telemetry snapshot */
void v3_emu_get_stats(v3_emu_stats_t *out);
void v3_emu_print_stats(const char *tag);

#endif /* AVX2_SSE42_EXEC_H */
