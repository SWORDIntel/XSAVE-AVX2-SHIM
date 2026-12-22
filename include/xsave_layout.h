#ifndef XSAVE_LAYOUT_H
#define XSAVE_LAYOUT_H

#include <stdint.h>
#include <stdbool.h>
#include <stddef.h>
#include <smmintrin.h>

/*
 * Architectural x86-64 XSAVE layout (Intel SDM Vol. 1 §13.4):
 *   0x000 .. 0x1FF (512 B) : Legacy FXSAVE area
 *     0x0A0 .. 0x19F       : XMM0..XMM15 (16 x 16 B, lower 128 bits of YMM0..15)
 *     0x1D0 .. 0x1FF       : Linux _fpx_sw_bytes (in signal frames only)
 *   0x200 .. 0x23F ( 64 B) : XSAVE header (xstate_bv at +0x200, xcomp_bv at +0x208)
 *   0x240 .. 0x33F (256 B) : YMM_Hi128 area (16 x 16 B, upper 128 bits of YMM0..15)
 *
 * Total minimum uncompacted AVX XSAVE size = 0x340 (832 bytes).
 */
#define XSAVE_OFFSET_MXCSR      0x018u
#define XSAVE_OFFSET_XMM        0x0A0u
#define XSAVE_OFFSET_SW_BYTES   0x1D0u
#define XSAVE_OFFSET_HDR        0x200u
#define XSAVE_OFFSET_YMMH       0x240u
#define XSAVE_MIN_AVX_SIZE      0x340u

#define XFEATURE_MASK_FP        (1ULL << 0)
#define XFEATURE_MASK_SSE       (1ULL << 1)
#define XFEATURE_MASK_YMM       (1ULL << 2)
#define XCOMP_BV_COMPACTED_BIT  (1ULL << 63)

#define LINUX_FP_XSTATE_MAGIC1  0x46505853u /* "FPXS" */

typedef union {
    __m128i  lane[2]; /* lane[0] = XMM (bits 127:0), lane[1] = YMM_Hi128 (bits 255:128) */
    uint8_t  u8[32];
    int8_t   i8[32];
    uint16_t u16[16];
    int16_t  i16[16];
    uint32_t u32[8];
    int32_t  i32[8];
    uint64_t u64[4];
    int64_t  i64[4];
    float    f32[8];
    double   f64[4];
} ymm256_t;

/* Architectural x86-64 GPR numbering (0=RAX, 1=RCX, 2=RDX, 3=RBX, 4=RSP, 5=RBP, 6=RSI, 7=RDI, 8..15=R8..R15) */
enum {
    V3_REG_RAX = 0,
    V3_REG_RCX = 1,
    V3_REG_RDX = 2,
    V3_REG_RBX = 3,
    V3_REG_RSP = 4,
    V3_REG_RBP = 5,
    V3_REG_RSI = 6,
    V3_REG_RDI = 7,
    V3_REG_R8  = 8,
    V3_REG_R9  = 9,
    V3_REG_R10 = 10,
    V3_REG_R11 = 11,
    V3_REG_R12 = 12,
    V3_REG_R13 = 13,
    V3_REG_R14 = 14,
    V3_REG_R15 = 15
};

#define V3_RFLAGS_CF (1ULL << 0)
#define V3_RFLAGS_PF (1ULL << 2)
#define V3_RFLAGS_AF (1ULL << 4)
#define V3_RFLAGS_ZF (1ULL << 6)
#define V3_RFLAGS_SF (1ULL << 7)
#define V3_RFLAGS_OF (1ULL << 11)

/*
 * Abstract memory callbacks so the exact same decoder + SSE4.2 engine executes:
 *   1. In-process inside a SIGILL/SIGSEGV signal handler (direct memcpy), AND
 *   2. Out-of-process inside the ptrace NT_X86_XSTATE runner for static/no-glibc Rattle binaries.
 */
typedef bool (*v3_mem_read_fn)(void *opaque, uint64_t addr, void *dst, size_t len);
typedef bool (*v3_mem_write_fn)(void *opaque, uint64_t addr, const void *src, size_t len);

typedef struct {
    uint64_t        gpr[16];
    uint64_t        rip;
    uint64_t        rflags;
    uint64_t        fs_base;
    uint64_t        gs_base;
    uint8_t        *xsave_buf;   /* Points to >= 832-byte uncompacted XSAVE buffer */
    size_t          xsave_size;
    v3_mem_read_fn  mem_read;
    v3_mem_write_fn mem_write;
    void           *mem_opaque;
} v3_cpu_state_t;

/* Read full 256-bit YMM register from XSAVE area, honoring XSAVEOPT initial-state bit */
static inline ymm256_t xsave_read_ymm(const v3_cpu_state_t *st, unsigned reg) {
    ymm256_t out;
    const uint8_t *base = st->xsave_buf;
    uint64_t xstate_bv = *(const uint64_t *)(base + XSAVE_OFFSET_HDR);

    reg &= 15u;
    out.lane[0] = _mm_loadu_si128((const __m128i *)(base + XSAVE_OFFSET_XMM + reg * 16u));
    if ((xstate_bv & XFEATURE_MASK_YMM) && st->xsave_size >= XSAVE_MIN_AVX_SIZE) {
        out.lane[1] = _mm_loadu_si128((const __m128i *)(base + XSAVE_OFFSET_YMMH + reg * 16u));
    } else {
        out.lane[1] = _mm_setzero_si128();
    }
    return out;
}

/*
 * Write 128-bit (clear_upper=true -> VEX.L=0 zeroes bits 255:128) or 256-bit YMM register
 * back into the XSAVE area, safely initializing YMM_Hi128 if XSAVEOPT left XFEATURE_MASK_YMM=0.
 */
static inline void xsave_write_ymm(v3_cpu_state_t *st, unsigned reg, ymm256_t val, bool is_256) {
    uint8_t *base = st->xsave_buf;
    uint64_t *xstate_bv = (uint64_t *)(base + XSAVE_OFFSET_HDR);

    reg &= 15u;
    if (st->xsave_size >= XSAVE_MIN_AVX_SIZE && !(*xstate_bv & XFEATURE_MASK_YMM)) {
        for (unsigned i = 0; i < 16u; ++i) {
            _mm_storeu_si128((__m128i *)(base + XSAVE_OFFSET_YMMH + i * 16u), _mm_setzero_si128());
        }
    }

    _mm_storeu_si128((__m128i *)(base + XSAVE_OFFSET_XMM + reg * 16u), val.lane[0]);
    if (st->xsave_size >= XSAVE_MIN_AVX_SIZE) {
        __m128i hi = is_256 ? val.lane[1] : _mm_setzero_si128();
        _mm_storeu_si128((__m128i *)(base + XSAVE_OFFSET_YMMH + reg * 16u), hi);
        *xstate_bv |= (XFEATURE_MASK_SSE | XFEATURE_MASK_YMM);
    } else {
        *xstate_bv |= XFEATURE_MASK_SSE;
    }
}

#endif /* XSAVE_LAYOUT_H */
