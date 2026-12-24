#define _GNU_SOURCE
#include "avx2_sse42_exec.h"
#include "vex_decoder.h"
#include <cpuid.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <smmintrin.h>

static _Atomic uint64_t g_stat_avx2   = 0;
static _Atomic uint64_t g_stat_fma    = 0;
static _Atomic uint64_t g_stat_bmi    = 0;
static _Atomic uint64_t g_stat_cpuid  = 0;
static _Atomic uint64_t g_stat_unimpl = 0;

void v3_emu_get_stats(v3_emu_stats_t *out) {
    out->avx2_insns    = __atomic_load_n(&g_stat_avx2, __ATOMIC_RELAXED);
    out->fma_insns     = __atomic_load_n(&g_stat_fma, __ATOMIC_RELAXED);
    out->bmi_insns     = __atomic_load_n(&g_stat_bmi, __ATOMIC_RELAXED);
    out->cpuid_traps   = __atomic_load_n(&g_stat_cpuid, __ATOMIC_RELAXED);
    out->unimplemented = __atomic_load_n(&g_stat_unimpl, __ATOMIC_RELAXED);
}

void v3_emu_print_stats(const char *tag) {
    v3_emu_stats_t s;
    v3_emu_get_stats(&s);
    fprintf(stderr,
            "[%s] avx2=%llu fma3=%llu bmi/movbe=%llu cpuid=%llu unimpl=%llu\n",
            tag ? tag : "xsave-avx2-shim",
            (unsigned long long)s.avx2_insns,
            (unsigned long long)s.fma_insns,
            (unsigned long long)s.bmi_insns,
            (unsigned long long)s.cpuid_traps,
            (unsigned long long)s.unimplemented);
}

/* Load 128-bit or 256-bit source operand (ModR/M rm or memory) */
static bool load_vec_rm(const v3_cpu_state_t *st, const v3_decoded_insn_t *ins, size_t mem_bytes, ymm256_t *out) {
    if (!ins->is_mem) {
        *out = xsave_read_ymm(st, ins->rm);
        if (!ins->vex_l) {
            out->lane[1] = _mm_setzero_si128();
        }
        return true;
    }
    memset(out, 0, sizeof(*out));
    return st->mem_read(st->mem_opaque, ins->mem_addr, out->u8, mem_bytes);
}

/* Load 32-bit or 64-bit GPR / memory source operand */
static bool load_gpr_rm(const v3_cpu_state_t *st, const v3_decoded_insn_t *ins, bool is_64, uint64_t *out) {
    if (!ins->is_mem) {
        uint64_t v = st->gpr[ins->rm];
        *out = is_64 ? v : (uint64_t)(uint32_t)v;
        return true;
    }
    if (is_64) {
        uint64_t v = 0;
        if (!st->mem_read(st->mem_opaque, ins->mem_addr, &v, 8)) return false;
        *out = v;
        return true;
    } else {
        uint32_t v = 0;
        if (!st->mem_read(st->mem_opaque, ins->mem_addr, &v, 4)) return false;
        *out = (uint64_t)v;
        return true;
    }
}

static inline void write_gpr(v3_cpu_state_t *st, unsigned reg, bool is_64, uint64_t val) {
    reg &= 15u;
    st->gpr[reg] = is_64 ? val : (uint64_t)(uint32_t)val;
}

static inline void update_bmi1_flags(v3_cpu_state_t *st, uint64_t res, bool is_64, bool cf) {
    uint64_t sign_bit = is_64 ? (1ULL << 63) : (1ULL << 31);
    uint64_t mask     = is_64 ? ~0ULL : 0xFFFFFFFFULL;
    uint64_t v        = res & mask;

    st->rflags &= ~(V3_RFLAGS_CF | V3_RFLAGS_OF | V3_RFLAGS_SF | V3_RFLAGS_ZF | V3_RFLAGS_AF | V3_RFLAGS_PF);
    if (cf) st->rflags |= V3_RFLAGS_CF;
    if (v == 0) st->rflags |= V3_RFLAGS_ZF;
    if (v & sign_bit) st->rflags |= V3_RFLAGS_SF;
}

/* Spoof Haswell x86-64-v3 feature bits when CPUID is trapped via ARCH_SET_CPUID */
bool v3_emu_cpuid_if_at_rip(v3_cpu_state_t *st) {
    uint8_t op[2] = {0, 0};
    if (!st->mem_read(st->mem_opaque, st->rip, op, 2)) {
        return false;
    }
    if (op[0] != 0x0F || op[1] != 0xA2) {
        return false;
    }

    uint32_t leaf    = (uint32_t)st->gpr[V3_REG_RAX];
    uint32_t subleaf = (uint32_t)st->gpr[V3_REG_RCX];
    uint32_t eax = 0, ebx = 0, ecx = 0, edx = 0;

    __cpuid_count(leaf, subleaf, eax, ebx, ecx, edx);

    if (leaf == 1u) {
        /* Advertise FMA (ECX bit 12) and MOVBE (ECX bit 22); OSXSAVE/AVX already set on Ivy Bridge */
        ecx |= (1u << 12) | (1u << 22);
    } else if (leaf == 7u && subleaf == 0u) {
        /* Advertise BMI1 (EBX bit 3), AVX2 (EBX bit 5), BMI2 (EBX bit 8) */
        ebx |= (1u << 3) | (1u << 5) | (1u << 8);
    } else if (leaf == 0x80000001u) {
        /* Advertise LZCNT / ABM (ECX bit 5) */
        ecx |= (1u << 5);
    }

    st->gpr[V3_REG_RAX] = (uint64_t)eax;
    st->gpr[V3_REG_RBX] = (uint64_t)ebx;
    st->gpr[V3_REG_RCX] = (uint64_t)ecx;
    st->gpr[V3_REG_RDX] = (uint64_t)edx;
    st->rip += 2;
    __atomic_fetch_add(&g_stat_cpuid, 1, __ATOMIC_RELAXED);
    return true;
}

static __m128i sse42_sll_lanes(uint8_t op, __m128i a, uint8_t imm) {
    if (op == 0x71) return _mm_slli_epi16(a, imm);
    if (op == 0x72) return _mm_slli_epi32(a, imm);
    return _mm_slli_epi64(a, imm);
}

static __m128i sse42_srl_lanes(uint8_t op, __m128i a, uint8_t imm) {
    if (op == 0x71) return _mm_srli_epi16(a, imm);
    if (op == 0x72) return _mm_srli_epi32(a, imm);
    return _mm_srli_epi64(a, imm);
}

/* _mm_alignr_epi8 needs a compile-time immediate; expand the 0..31 domain. */
static __m128i alignr_var(__m128i x, __m128i y, unsigned n) {
#define ALIGNCASE(c) case c: return _mm_alignr_epi8(x, y, c)
    switch (n) {
        ALIGNCASE(0);  ALIGNCASE(1);  ALIGNCASE(2);  ALIGNCASE(3);
        ALIGNCASE(4);  ALIGNCASE(5);  ALIGNCASE(6);  ALIGNCASE(7);
        ALIGNCASE(8);  ALIGNCASE(9);  ALIGNCASE(10); ALIGNCASE(11);
        ALIGNCASE(12); ALIGNCASE(13); ALIGNCASE(14); ALIGNCASE(15);
        ALIGNCASE(16); ALIGNCASE(17); ALIGNCASE(18); ALIGNCASE(19);
        ALIGNCASE(20); ALIGNCASE(21); ALIGNCASE(22); ALIGNCASE(23);
        ALIGNCASE(24); ALIGNCASE(25); ALIGNCASE(26); ALIGNCASE(27);
        ALIGNCASE(28); ALIGNCASE(29); ALIGNCASE(30); ALIGNCASE(31);
        default: return _mm_setzero_si128();
    }
#undef ALIGNCASE
}

static __m128i sse42_sra_lanes(uint8_t op, __m128i a, uint8_t imm) {
    if (op == 0x71) return _mm_srai_epi16(a, imm);
    return _mm_srai_epi32(a, imm);
}

static __m128i sse42_bslli128_var(__m128i a, uint8_t shift) {
    uint8_t tmp[16], out[16];
    memset(out, 0, 16);
    if (shift < 16) {
        _mm_storeu_si128((__m128i *)tmp, a);
        memcpy(out + shift, tmp, 16 - shift);
    }
    return _mm_loadu_si128((const __m128i *)out);
}

static __m128i sse42_bsrli128_var(__m128i a, uint8_t shift) {
    uint8_t tmp[16], out[16];
    memset(out, 0, 16);
    if (shift < 16) {
        _mm_storeu_si128((__m128i *)tmp, a);
        memcpy(out, tmp + shift, 16 - shift);
    }
    return _mm_loadu_si128((const __m128i *)out);
}

/* Emulate BMI1 / BMI2 / MOVBE instructions */
static bool emu_bmi_movbe(v3_cpu_state_t *st, const v3_decoded_insn_t *ins) {
    bool w64 = ins->rex_w;
    unsigned bits = w64 ? 64u : 32u;

    /* Legacy MOVBE: 0F 38 F0 (load->reg) / 0F 38 F1 (reg->store) */
    if (ins->enc == V3_ENC_LEGACY && ins->map == V3_MAP_0F38 &&
        (ins->opcode == 0xF0 || ins->opcode == 0xF1) && ins->is_mem) {
        bool is_16 = (ins->pp == V3_PP_66) && !w64;
        if (ins->opcode == 0xF0) {
            if (is_16) {
                uint16_t v = 0;
                if (!st->mem_read(st->mem_opaque, ins->mem_addr, &v, 2)) return false;
                v = __builtin_bswap16(v);
                st->gpr[ins->reg] = (st->gpr[ins->reg] & ~0xFFFFULL) | (uint64_t)v;
            } else if (w64) {
                uint64_t v = 0;
                if (!st->mem_read(st->mem_opaque, ins->mem_addr, &v, 8)) return false;
                write_gpr(st, ins->reg, true, __builtin_bswap64(v));
            } else {
                uint32_t v = 0;
                if (!st->mem_read(st->mem_opaque, ins->mem_addr, &v, 4)) return false;
                write_gpr(st, ins->reg, false, __builtin_bswap32(v));
            }
        } else {
            if (is_16) {
                uint16_t v = __builtin_bswap16((uint16_t)st->gpr[ins->reg]);
                if (!st->mem_write(st->mem_opaque, ins->mem_addr, &v, 2)) return false;
            } else if (w64) {
                uint64_t v = __builtin_bswap64(st->gpr[ins->reg]);
                if (!st->mem_write(st->mem_opaque, ins->mem_addr, &v, 8)) return false;
            } else {
                uint32_t v = __builtin_bswap32((uint32_t)st->gpr[ins->reg]);
                if (!st->mem_write(st->mem_opaque, ins->mem_addr, &v, 4)) return false;
            }
        }
        st->rip += ins->length;
        __atomic_fetch_add(&g_stat_bmi, 1, __ATOMIC_RELAXED);
        return true;
    }

    if (ins->enc != V3_ENC_VEX || ins->vex_l) {
        return false;
    }

    /* RORX: VEX.LZ.F2.0F3A.W0/1 F0 /r ib */
    if (ins->map == V3_MAP_0F3A && ins->pp == V3_PP_F2 && ins->opcode == 0xF0) {
        uint64_t src = 0;
        if (!load_gpr_rm(st, ins, w64, &src)) return false;
        unsigned cnt = ins->imm8 & (bits - 1u);
        uint64_t res;
        if (w64) {
            res = (cnt == 0) ? src : ((src >> cnt) | (src << (64u - cnt)));
        } else {
            uint32_t s32 = (uint32_t)src;
            res = (cnt == 0) ? s32 : ((s32 >> cnt) | (s32 << (32u - cnt)));
        }
        write_gpr(st, ins->reg, w64, res);
        st->rip += ins->length;
        __atomic_fetch_add(&g_stat_bmi, 1, __ATOMIC_RELAXED);
        return true;
    }

    if (ins->map != V3_MAP_0F38) {
        return false;
    }

    uint64_t src2 = 0;
    if (!load_gpr_rm(st, ins, w64, &src2)) return false;
    uint64_t src1 = w64 ? st->gpr[ins->vvvv] : (uint64_t)(uint32_t)st->gpr[ins->vvvv];

    /* ANDN: VEX.NDS.LZ.0F38.W0/1 F2 /r */
    if (ins->pp == V3_PP_NONE && ins->opcode == 0xF2) {
        uint64_t res = (~src1) & src2;
        write_gpr(st, ins->reg, w64, res);
        update_bmi1_flags(st, res, w64, false);
        st->rip += ins->length;
        __atomic_fetch_add(&g_stat_bmi, 1, __ATOMIC_RELAXED);
        return true;
    }

    /* BMI1 group 0xF3: /1 BLSR, /2 BLSMSK, /3 BLSI (dest is VEX.vvvv!) */
    if (ins->pp == V3_PP_NONE && ins->opcode == 0xF3) {
        uint8_t subop = ins->reg & 7u;
        uint64_t res = 0;
        bool cf = false;
        if (subop == 1u) { /* BLSR: (src - 1) & src */
            res = (src2 - 1ULL) & src2;
            cf = (src2 == 0);
        } else if (subop == 2u) { /* BLSMSK: (src - 1) ^ src */
            res = (src2 - 1ULL) ^ src2;
            cf = (src2 == 0);
        } else if (subop == 3u) { /* BLSI: (-src) & src */
            res = (0ULL - src2) & src2;
            cf = (src2 != 0);
        } else {
            return false;
        }
        write_gpr(st, ins->vvvv, w64, res);
        update_bmi1_flags(st, res, w64, cf);
        st->rip += ins->length;
        __atomic_fetch_add(&g_stat_bmi, 1, __ATOMIC_RELAXED);
        return true;
    }

    /* BZHI: VEX.NDS.LZ.0F38.W0/1 F5 /r (src1=r/m, index=vvvv, dest=reg) */
    if (ins->pp == V3_PP_NONE && ins->opcode == 0xF5) {
        unsigned idx = (unsigned)(src1 & 0xFFu);
        uint64_t res;
        bool cf = false;
        if (idx >= bits) {
            res = src2;
            cf = true;
        } else if (idx == 0) {
            res = 0;
        } else {
            res = src2 & ((1ULL << idx) - 1ULL);
        }
        write_gpr(st, ins->reg, w64, res);
        update_bmi1_flags(st, res, w64, cf);
        st->rip += ins->length;
        __atomic_fetch_add(&g_stat_bmi, 1, __ATOMIC_RELAXED);
        return true;
    }

    /* PEXT (F3 0F38 F5) & PDEP (F2 0F38 F5) */
    if ((ins->pp == V3_PP_F3 || ins->pp == V3_PP_F2) && ins->opcode == 0xF5) {
        uint64_t mask = src2;
        uint64_t val  = src1;
        uint64_t res  = 0;
        uint64_t k    = 0;
        for (unsigned b = 0; b < bits; ++b) {
            if ((mask >> b) & 1ULL) {
                if (ins->pp == V3_PP_F3) { /* PEXT */
                    if ((val >> b) & 1ULL) res |= (1ULL << k);
                } else { /* PDEP */
                    if ((val >> k) & 1ULL) res |= (1ULL << b);
                }
                k++;
            }
        }
        write_gpr(st, ins->reg, w64, res);
        st->rip += ins->length;
        __atomic_fetch_add(&g_stat_bmi, 1, __ATOMIC_RELAXED);
        return true;
    }

    /* MULX: VEX.NDD.LZ.F2.0F38.W0/1 F6 /r (RDX/EDX * r/m -> hi=reg, lo=vvvv, no flags) */
    if (ins->pp == V3_PP_F2 && ins->opcode == 0xF6) {
        if (w64) {
            unsigned __int128 prod = (unsigned __int128)st->gpr[V3_REG_RDX] * (unsigned __int128)src2;
            uint64_t lo = (uint64_t)prod;
            uint64_t hi = (uint64_t)(prod >> 64);
            write_gpr(st, ins->vvvv, true, lo);
            write_gpr(st, ins->reg, true, hi);
        } else {
            uint64_t prod = (uint64_t)(uint32_t)st->gpr[V3_REG_RDX] * (uint64_t)(uint32_t)src2;
            write_gpr(st, ins->vvvv, false, (uint32_t)prod);
            write_gpr(st, ins->reg, false, (uint32_t)(prod >> 32));
        }
        st->rip += ins->length;
        __atomic_fetch_add(&g_stat_bmi, 1, __ATOMIC_RELAXED);
        return true;
    }

    /* SHLX (66 0F38 F7), SARX (F3 0F38 F7), SHRX (F2 0F38 F7) */
    if (ins->opcode == 0xF7 && (ins->pp == V3_PP_66 || ins->pp == V3_PP_F3 || ins->pp == V3_PP_F2)) {
        unsigned cnt = (unsigned)(src1 & (bits - 1u));
        uint64_t res = 0;
        if (ins->pp == V3_PP_66) {
            res = w64 ? (src2 << cnt) : ((uint32_t)src2 << cnt);
        } else if (ins->pp == V3_PP_F2) {
            res = w64 ? (src2 >> cnt) : ((uint32_t)src2 >> cnt);
        } else {
            res = w64 ? (uint64_t)((int64_t)src2 >> cnt) : (uint64_t)(uint32_t)((int32_t)(uint32_t)src2 >> cnt);
        }
        write_gpr(st, ins->reg, w64, res);
        st->rip += ins->length;
        __atomic_fetch_add(&g_stat_bmi, 1, __ATOMIC_RELAXED);
        return true;
    }

    return false;
}

/* Emulate FMA3 single/double precision packed & scalar (132 / 213 / 231) */
static bool emu_fma3(v3_cpu_state_t *st, const v3_decoded_insn_t *ins) {
    if (ins->enc != V3_ENC_VEX || ins->map != V3_MAP_0F38 || ins->pp != V3_PP_66) {
        return false;
    }
    uint8_t op = ins->opcode;
    /* Supported: 0x98/99/A8/A9/B8/B9 (fmadd ps/pd/ss/sd) and 0x9A/9B/AA/AB/BA/BB (fmsub) */
    bool is_scalar = (op & 1u) != 0;
    bool is_sub    = ((op & 0x0Fu) == 0x0Au) || ((op & 0x0Fu) == 0x0Bu);
    bool is_132    = (op >= 0x98 && op <= 0x9B);
    bool is_213    = (op >= 0xA8 && op <= 0xAB);
    bool is_231    = (op >= 0xB8 && op <= 0xBB);

    if (!is_132 && !is_213 && !is_231) return false;
    if (((op & 0x0Fu) != 0x08u) && ((op & 0x0Fu) != 0x09u) && !is_sub) return false;

    bool is_double = ins->rex_w;
    size_t mem_bytes = is_scalar ? (is_double ? 8 : 4) : (ins->vex_l ? 32 : 16);

    ymm256_t r1 = xsave_read_ymm(st, ins->reg);
    ymm256_t r2 = xsave_read_ymm(st, ins->vvvv);
    ymm256_t r3;
    if (!load_vec_rm(st, ins, mem_bytes, &r3)) return false;

    ymm256_t out = is_scalar ? r2 : (ymm256_t){ .lane = { _mm_setzero_si128(), _mm_setzero_si128() } };

    if (!is_double) {
        unsigned n = is_scalar ? 1u : (ins->vex_l ? 8u : 4u);
        for (unsigned i = 0; i < n; ++i) {
            float a = is_132 ? r1.f32[i] : (is_213 ? r2.f32[i] : r2.f32[i]);
            float b = is_132 ? r3.f32[i] : (is_213 ? r1.f32[i] : r3.f32[i]);
            float c = is_132 ? r2.f32[i] : (is_213 ? r3.f32[i] : r1.f32[i]);
            if (is_sub) c = -c;
            out.f32[i] = fmaf(a, b, c);
        }
    } else {
        unsigned n = is_scalar ? 1u : (ins->vex_l ? 4u : 2u);
        for (unsigned i = 0; i < n; ++i) {
            double a = is_132 ? r1.f64[i] : (is_213 ? r2.f64[i] : r2.f64[i]);
            double b = is_132 ? r3.f64[i] : (is_213 ? r1.f64[i] : r3.f64[i]);
            double c = is_132 ? r2.f64[i] : (is_213 ? r3.f64[i] : r1.f64[i]);
            if (is_sub) c = -c;
            out.f64[i] = fma(a, b, c);
        }
    }

    xsave_write_ymm(st, ins->reg, out, is_scalar ? false : ins->vex_l);
    st->rip += ins->length;
    __atomic_fetch_add(&g_stat_fma, 1, __ATOMIC_RELAXED);
    return true;
}

/* Emulate 256-bit AVX2 integer & cross-lane SIMD via 2x128-bit hardware SSE4.2 */
static bool emu_avx2_sse42(v3_cpu_state_t *st, const v3_decoded_insn_t *ins) {
    if (ins->enc != V3_ENC_VEX || ins->pp != V3_PP_66) {
        return false;
    }

    size_t vec_bytes = ins->vex_l ? 32u : 16u;
    unsigned lanes   = ins->vex_l ? 2u : 1u;

    /* Map 0F: 256-bit integer arithmetic, bitwise, compares, immediate shifts, vpshufd, vpmovmskb */
    if (ins->map == V3_MAP_0F) {
        /* VPMOVMSKB: VEX.256.66.0F.WIG D7 /r (reg = GPR, rm = YMM) */
        if (ins->opcode == 0xD7 && !ins->is_mem) {
            ymm256_t src = xsave_read_ymm(st, ins->rm);
            uint32_t m0 = (uint32_t)_mm_movemask_epi8(src.lane[0]) & 0xFFFFu;
            uint32_t m1 = ins->vex_l ? ((uint32_t)_mm_movemask_epi8(src.lane[1]) & 0xFFFFu) : 0u;
            write_gpr(st, ins->reg, false, m0 | (m1 << 16));
            st->rip += ins->length;
            __atomic_fetch_add(&g_stat_avx2, 1, __ATOMIC_RELAXED);
            return true;
        }

        /* Immediate shifts: 0x71 / 0x72 / 0x73 (dest is VEX.vvvv, src is ModR/M rm!) */
        if ((ins->opcode == 0x71 || ins->opcode == 0x72 || ins->opcode == 0x73) && !ins->is_mem) {
            ymm256_t src = xsave_read_ymm(st, ins->rm);
            ymm256_t dst = { .lane = { _mm_setzero_si128(), _mm_setzero_si128() } };
            uint8_t subop = ins->reg & 7u;
            for (unsigned l = 0; l < lanes; ++l) {
                if (subop == 2u) dst.lane[l] = sse42_srl_lanes(ins->opcode, src.lane[l], ins->imm8);
                else if (subop == 4u && ins->opcode != 0x73) dst.lane[l] = sse42_sra_lanes(ins->opcode, src.lane[l], ins->imm8);
                else if (subop == 6u) dst.lane[l] = sse42_sll_lanes(ins->opcode, src.lane[l], ins->imm8);
                else if (subop == 3u && ins->opcode == 0x73) dst.lane[l] = sse42_bsrli128_var(src.lane[l], ins->imm8);
                else if (subop == 7u && ins->opcode == 0x73) dst.lane[l] = sse42_bslli128_var(src.lane[l], ins->imm8);
                else return false;
            }
            xsave_write_ymm(st, ins->vvvv, dst, ins->vex_l);
            st->rip += ins->length;
            __atomic_fetch_add(&g_stat_avx2, 1, __ATOMIC_RELAXED);
            return true;
        }

        /* VPSHUFD: VEX.128/256.66.0F.WIG 70 /r ib */
        if (ins->opcode == 0x70) {
            ymm256_t src, dst = { .lane = { _mm_setzero_si128(), _mm_setzero_si128() } };
            if (!load_vec_rm(st, ins, vec_bytes, &src)) return false;
            for (unsigned l = 0; l < lanes; ++l) {
                int32_t s[4], d[4];
                _mm_storeu_si128((__m128i *)s, src.lane[l]);
                d[0] = s[(ins->imm8 >> 0) & 3];
                d[1] = s[(ins->imm8 >> 2) & 3];
                d[2] = s[(ins->imm8 >> 4) & 3];
                d[3] = s[(ins->imm8 >> 6) & 3];
                dst.lane[l] = _mm_loadu_si128((const __m128i *)d);
            }
            xsave_write_ymm(st, ins->reg, dst, ins->vex_l);
            st->rip += ins->length;
            __atomic_fetch_add(&g_stat_avx2, 1, __ATOMIC_RELAXED);
            return true;
        }

        ymm256_t a = xsave_read_ymm(st, ins->vvvv);
        ymm256_t b, dst = { .lane = { _mm_setzero_si128(), _mm_setzero_si128() } };
        if (!load_vec_rm(st, ins, vec_bytes, &b)) return false;

        for (unsigned l = 0; l < lanes; ++l) {
            switch (ins->opcode) {
                case 0xDB: dst.lane[l] = _mm_and_si128(a.lane[l], b.lane[l]); break;     /* vpand */
                case 0xDF: dst.lane[l] = _mm_andnot_si128(a.lane[l], b.lane[l]); break;  /* vpandn */
                case 0xEB: dst.lane[l] = _mm_or_si128(a.lane[l], b.lane[l]); break;      /* vpor */
                case 0xEF: dst.lane[l] = _mm_xor_si128(a.lane[l], b.lane[l]); break;     /* vpxor */
                case 0xFC: dst.lane[l] = _mm_add_epi8(a.lane[l], b.lane[l]); break;      /* vpaddb */
                case 0xFD: dst.lane[l] = _mm_add_epi16(a.lane[l], b.lane[l]); break;     /* vpaddw */
                case 0xFE: dst.lane[l] = _mm_add_epi32(a.lane[l], b.lane[l]); break;     /* vpaddd */
                case 0xD4: dst.lane[l] = _mm_add_epi64(a.lane[l], b.lane[l]); break;     /* vpaddq */
                case 0xF8: dst.lane[l] = _mm_sub_epi8(a.lane[l], b.lane[l]); break;      /* vpsubb */
                case 0xF9: dst.lane[l] = _mm_sub_epi16(a.lane[l], b.lane[l]); break;     /* vpsubw */
                case 0xFA: dst.lane[l] = _mm_sub_epi32(a.lane[l], b.lane[l]); break;     /* vpsubd */
                case 0xFB: dst.lane[l] = _mm_sub_epi64(a.lane[l], b.lane[l]); break;     /* vpsubq */
                case 0x74: dst.lane[l] = _mm_cmpeq_epi8(a.lane[l], b.lane[l]); break;    /* vpcmpeqb */
                case 0x75: dst.lane[l] = _mm_cmpeq_epi16(a.lane[l], b.lane[l]); break;   /* vpcmpeqw */
                case 0x76: dst.lane[l] = _mm_cmpeq_epi32(a.lane[l], b.lane[l]); break;   /* vpcmpeqd */
                case 0x64: dst.lane[l] = _mm_cmpgt_epi8(a.lane[l], b.lane[l]); break;    /* vpcmpgtb */
                case 0x65: dst.lane[l] = _mm_cmpgt_epi16(a.lane[l], b.lane[l]); break;   /* vpcmpgtw */
                case 0x66: dst.lane[l] = _mm_cmpgt_epi32(a.lane[l], b.lane[l]); break;   /* vpcmpgtd */
                case 0xDA: dst.lane[l] = _mm_min_epu8(a.lane[l], b.lane[l]); break;      /* vpminub */
                case 0xDE: dst.lane[l] = _mm_max_epu8(a.lane[l], b.lane[l]); break;      /* vpmaxub */
                case 0xEA: dst.lane[l] = _mm_min_epi16(a.lane[l], b.lane[l]); break;     /* vpminsw */
                case 0xEE: dst.lane[l] = _mm_max_epi16(a.lane[l], b.lane[l]); break;     /* vpmaxsw */
                case 0xD5: dst.lane[l] = _mm_mullo_epi16(a.lane[l], b.lane[l]); break;   /* vpmullw */
                case 0xD8: dst.lane[l] = _mm_subs_epu8(a.lane[l], b.lane[l]); break;     /* vpsubusb */
                case 0xD9: dst.lane[l] = _mm_subs_epu16(a.lane[l], b.lane[l]); break;    /* vpsubusw */
                case 0xDC: dst.lane[l] = _mm_adds_epu8(a.lane[l], b.lane[l]); break;     /* vpaddusb */
                case 0xDD: dst.lane[l] = _mm_adds_epu16(a.lane[l], b.lane[l]); break;    /* vpaddusw */
                case 0xE0: dst.lane[l] = _mm_avg_epu8(a.lane[l], b.lane[l]); break;      /* vpavgb */
                case 0xE3: dst.lane[l] = _mm_avg_epu16(a.lane[l], b.lane[l]); break;     /* vpavgw */
                case 0xE4: dst.lane[l] = _mm_mulhi_epu16(a.lane[l], b.lane[l]); break;   /* vpmulhuw */
                case 0xE5: dst.lane[l] = _mm_mulhi_epi16(a.lane[l], b.lane[l]); break;   /* vpmulhw */
                case 0xE8: dst.lane[l] = _mm_subs_epi8(a.lane[l], b.lane[l]); break;     /* vpsubsb */
                case 0xE9: dst.lane[l] = _mm_subs_epi16(a.lane[l], b.lane[l]); break;    /* vpsubsw */
                case 0xEC: dst.lane[l] = _mm_adds_epi8(a.lane[l], b.lane[l]); break;     /* vpaddsb */
                case 0xED: dst.lane[l] = _mm_adds_epi16(a.lane[l], b.lane[l]); break;    /* vpaddsw */
                case 0xF4: dst.lane[l] = _mm_mul_epu32(a.lane[l], b.lane[l]); break;     /* vpmuludq */
                case 0xF5: dst.lane[l] = _mm_madd_epi16(a.lane[l], b.lane[l]); break;    /* vpmaddwd */
                case 0xF6: dst.lane[l] = _mm_sad_epu8(a.lane[l], b.lane[l]); break;      /* vpsadbw */
                default: return false;
            }
        }
        xsave_write_ymm(st, ins->reg, dst, ins->vex_l);
        st->rip += ins->length;
        __atomic_fetch_add(&g_stat_avx2, 1, __ATOMIC_RELAXED);
        return true;
    }

    /* Map 0F38: SSE4.1/4.2 256-bit promotions (vpshufb, vpcmpeqq, vpcmpgtq, vpmulld, min/max32, broadcasts) */
    if (ins->map == V3_MAP_0F38) {
        /* Broadcasts: vpbroadcastb (0x78), vpbroadcastw (0x79), vpbroadcastd (0x58), vpbroadcastq (0x59), vbroadcasti128 (0x5A) */
        if (ins->opcode == 0x78 || ins->opcode == 0x79 || ins->opcode == 0x58 || ins->opcode == 0x59) {
            size_t elem_sz = (ins->opcode == 0x78) ? 1u : (ins->opcode == 0x79) ? 2u : (ins->opcode == 0x58) ? 4u : 8u;
            ymm256_t src, dst = { .lane = { _mm_setzero_si128(), _mm_setzero_si128() } };
            if (!load_vec_rm(st, ins, elem_sz, &src)) return false;
            __m128i rep;
            if (elem_sz == 1u)      rep = _mm_set1_epi8(src.i8[0]);
            else if (elem_sz == 2u) rep = _mm_set1_epi16(src.i16[0]);
            else if (elem_sz == 4u) rep = _mm_set1_epi32(src.i32[0]);
            else                    rep = _mm_set1_epi64x(src.i64[0]);
            dst.lane[0] = rep;
            if (ins->vex_l) dst.lane[1] = rep;
            xsave_write_ymm(st, ins->reg, dst, ins->vex_l);
            st->rip += ins->length;
            __atomic_fetch_add(&g_stat_avx2, 1, __ATOMIC_RELAXED);
            return true;
        }
        if (ins->opcode == 0x5A && ins->vex_l && ins->is_mem) { /* vbroadcasti128 */
            ymm256_t src, dst;
            if (!load_vec_rm(st, ins, 16u, &src)) return false;
            dst.lane[0] = src.lane[0];
            dst.lane[1] = src.lane[0];
            xsave_write_ymm(st, ins->reg, dst, true);
            st->rip += ins->length;
            __atomic_fetch_add(&g_stat_avx2, 1, __ATOMIC_RELAXED);
            return true;
        }

        /* VPERMD (W0) / variable VPERMQ (W1): VEX.66.0F38.W0/W1 36 /r
           dst = permute(data=rm, idx=vvvv) — full cross-lane dword/qword permute.
           Emulated scalarly (no AVX2 ops required). */
        if (ins->opcode == 0x36 && ins->pp == V3_PP_66) {
            ymm256_t a = xsave_read_ymm(st, ins->vvvv);   /* indexes */
            ymm256_t b, dst = { .lane = { _mm_setzero_si128(), _mm_setzero_si128() } };
            size_t data_bytes = ins->vex_l ? 32u : 16u;
            if (!load_vec_rm(st, ins, data_bytes, &b)) return false;   /* data */
            if (ins->rex_w) {
                for (unsigned i = 0; i < (ins->vex_l ? 4u : 2u); ++i)
                    dst.u64[i] = b.u64[a.u64[i] & (ins->vex_l ? 3u : 1u)];
            } else {
                for (unsigned i = 0; i < (ins->vex_l ? 8u : 4u); ++i)
                    dst.i32[i] = b.i32[a.i32[i] & (ins->vex_l ? 7u : 3u)];
            }
            xsave_write_ymm(st, ins->reg, dst, ins->vex_l);
            st->rip += ins->length;
            __atomic_fetch_add(&g_stat_avx2, 1, __ATOMIC_RELAXED);
            return true;
        }

        /* Unary ops (2-operand: dst = reg, src = rm; do NOT read VEX.vvvv): vpabsb/w/d */
        if (ins->opcode == 0x1C || ins->opcode == 0x1D || ins->opcode == 0x1E) {
            ymm256_t b, dst = { .lane = { _mm_setzero_si128(), _mm_setzero_si128() } };
            if (!load_vec_rm(st, ins, vec_bytes, &b)) return false;
            for (unsigned l = 0; l < lanes; ++l) {
                if (ins->opcode == 0x1C)      dst.lane[l] = _mm_abs_epi8(b.lane[l]);  /* vpabsb */
                else if (ins->opcode == 0x1D) dst.lane[l] = _mm_abs_epi16(b.lane[l]); /* vpabsw */
                else                          dst.lane[l] = _mm_abs_epi32(b.lane[l]); /* vpabsd */
            }
            xsave_write_ymm(st, ins->reg, dst, ins->vex_l);
            st->rip += ins->length;
            __atomic_fetch_add(&g_stat_avx2, 1, __ATOMIC_RELAXED);
            return true;
        }

        ymm256_t a = xsave_read_ymm(st, ins->vvvv);
        ymm256_t b, dst = { .lane = { _mm_setzero_si128(), _mm_setzero_si128() } };
        if (!load_vec_rm(st, ins, vec_bytes, &b)) return false;

        for (unsigned l = 0; l < lanes; ++l) {
            switch (ins->opcode) {
                case 0x00: dst.lane[l] = _mm_shuffle_epi8(a.lane[l], b.lane[l]); break;  /* vpshufb */
                case 0x01: dst.lane[l] = _mm_hadd_epi16(a.lane[l], b.lane[l]); break;    /* vphaddw */
                case 0x02: dst.lane[l] = _mm_hadd_epi32(a.lane[l], b.lane[l]); break;    /* vphaddd */
                case 0x03: dst.lane[l] = _mm_hadds_epi16(a.lane[l], b.lane[l]); break;   /* vphaddsw */
                case 0x04: dst.lane[l] = _mm_maddubs_epi16(a.lane[l], b.lane[l]); break; /* vpmaddubsw */
                case 0x05: dst.lane[l] = _mm_hsub_epi16(a.lane[l], b.lane[l]); break;    /* vphsubw */
                case 0x06: dst.lane[l] = _mm_hsub_epi32(a.lane[l], b.lane[l]); break;    /* vphsubd */
                case 0x07: dst.lane[l] = _mm_hsubs_epi16(a.lane[l], b.lane[l]); break;   /* vphsubsw */
                case 0x08: dst.lane[l] = _mm_sign_epi8(a.lane[l], b.lane[l]); break;     /* vpsignb */
                case 0x09: dst.lane[l] = _mm_sign_epi16(a.lane[l], b.lane[l]); break;    /* vpsignw */
                case 0x0A: dst.lane[l] = _mm_sign_epi32(a.lane[l], b.lane[l]); break;    /* vpsignd */
                case 0x0B: dst.lane[l] = _mm_mulhrs_epi16(a.lane[l], b.lane[l]); break;  /* vpmulhrsw */
                case 0x28: dst.lane[l] = _mm_mul_epi32(a.lane[l], b.lane[l]); break;     /* vpmuldq */
                case 0x29: dst.lane[l] = _mm_cmpeq_epi64(a.lane[l], b.lane[l]); break;   /* vpcmpeqq */
                case 0x37: dst.lane[l] = _mm_cmpgt_epi64(a.lane[l], b.lane[l]); break;  /* vpcmpgtq (SSE4.2!) */
                case 0x38: dst.lane[l] = _mm_min_epi8(a.lane[l], b.lane[l]); break;     /* vpminsb */
                case 0x39: dst.lane[l] = _mm_min_epi32(a.lane[l], b.lane[l]); break;    /* vpminsd */
                case 0x3A: dst.lane[l] = _mm_min_epu16(a.lane[l], b.lane[l]); break;    /* vpminuw */
                case 0x3B: dst.lane[l] = _mm_min_epu32(a.lane[l], b.lane[l]); break;    /* vpminud */
                case 0x3C: dst.lane[l] = _mm_max_epi8(a.lane[l], b.lane[l]); break;     /* vpmaxsb */
                case 0x3D: dst.lane[l] = _mm_max_epi32(a.lane[l], b.lane[l]); break;    /* vpmaxsd */
                case 0x3E: dst.lane[l] = _mm_max_epu16(a.lane[l], b.lane[l]); break;    /* vpmaxuw */
                case 0x3F: dst.lane[l] = _mm_max_epu32(a.lane[l], b.lane[l]); break;    /* vpmaxud */
                case 0x40: dst.lane[l] = _mm_mullo_epi32(a.lane[l], b.lane[l]); break;  /* vpmulld */
                default: return false;
            }
        }
        xsave_write_ymm(st, ins->reg, dst, ins->vex_l);
        st->rip += ins->length;
        __atomic_fetch_add(&g_stat_avx2, 1, __ATOMIC_RELAXED);
        return true;
    }

    /* Map 0F3A: Cross-lane AVX2 permutes & blends (vpermq 0x00, vpermpd 0x01, vpblendd 0x02, vperm2i128 0x46) */
    if (ins->map == V3_MAP_0F3A) {
        /* VPALIGNR (0F3A 0F): dst = (vvvv : rm) >> imm8 bytes (256/128-bit).
           SSSE3 palignr handles each 128-bit slice; cross-lane carry for
           imm >= 16 is picked via the second slice's sources. */
        if (ins->opcode == 0x0F && ins->pp == V3_PP_66) {
            ymm256_t a = xsave_read_ymm(st, ins->vvvv);   /* high part */
            ymm256_t b, dst;
            size_t data_bytes = ins->vex_l ? 32u : 16u;
            if (!load_vec_rm(st, ins, data_bytes, &b)) return false;
            unsigned imm = ins->imm8 & (ins->vex_l ? 31u : 15u);
            if (!ins->vex_l) {
                dst.lane[0] = alignr_var(b.lane[0], a.lane[0], imm);
                dst.lane[1] = _mm_setzero_si128();
            } else if (imm < 16u) {
                dst.lane[0] = alignr_var(a.lane[1], a.lane[0], imm);
                dst.lane[1] = alignr_var(b.lane[0], a.lane[1], imm);
            } else {
                unsigned n2 = imm - 16u;
                dst.lane[0] = alignr_var(b.lane[0], a.lane[1], n2);
                dst.lane[1] = alignr_var(b.lane[1], b.lane[0], n2);
            }
            xsave_write_ymm(st, ins->reg, dst, ins->vex_l);
            st->rip += ins->length;
            __atomic_fetch_add(&g_stat_avx2, 1, __ATOMIC_RELAXED);
            return true;
        }
        /* VPBLENDVB (0F3A 4C): dst = mask ? vvvv : rm, per byte; mask = YMM/XMM
           selected by imm8>>4. SSE4.1 pblendvb covers each 128-bit lane. */
        if (ins->opcode == 0x4C && ins->pp == V3_PP_66) {
            unsigned mask_reg = (ins->imm8 >> 4) & 7u;
            ymm256_t mask = xsave_read_ymm(st, mask_reg);
            ymm256_t a = xsave_read_ymm(st, ins->vvvv);
            ymm256_t b, dst;
            size_t data_bytes = ins->vex_l ? 32u : 16u;
            if (!load_vec_rm(st, ins, data_bytes, &b)) return false;
            unsigned lanes = ins->vex_l ? 2u : 1u;
            for (unsigned l = 0; l < lanes; ++l)
                dst.lane[l] = _mm_blendv_epi8(b.lane[l], a.lane[l], mask.lane[l]);
            xsave_write_ymm(st, ins->reg, dst, ins->vex_l);
            st->rip += ins->length;
            __atomic_fetch_add(&g_stat_avx2, 1, __ATOMIC_RELAXED);
            return true;
        }
        /* VPERMQ (0x00) / VPERMPD (0x01): VEX.256.66.0F3A.W1 00/01 /r ib */
        if ((ins->opcode == 0x00 || ins->opcode == 0x01) && ins->vex_l) {
            ymm256_t src, dst;
            if (!load_vec_rm(st, ins, 32u, &src)) return false;
            for (unsigned i = 0; i < 4u; ++i) {
                dst.u64[i] = src.u64[(ins->imm8 >> (i * 2u)) & 3u];
            }
            xsave_write_ymm(st, ins->reg, dst, true);
            st->rip += ins->length;
            __atomic_fetch_add(&g_stat_avx2, 1, __ATOMIC_RELAXED);
            return true;
        }
        /* VPBLENDD: VEX.128/256.66.0F3A.W0 02 /r ib */
        if (ins->opcode == 0x02) {
            ymm256_t a = xsave_read_ymm(st, ins->vvvv);
            ymm256_t b, dst = { .lane = { _mm_setzero_si128(), _mm_setzero_si128() } };
            if (!load_vec_rm(st, ins, vec_bytes, &b)) return false;
            unsigned count = ins->vex_l ? 8u : 4u;
            for (unsigned i = 0; i < count; ++i) {
                dst.u32[i] = ((ins->imm8 >> i) & 1u) ? b.u32[i] : a.u32[i];
            }
            xsave_write_ymm(st, ins->reg, dst, ins->vex_l);
            st->rip += ins->length;
            __atomic_fetch_add(&g_stat_avx2, 1, __ATOMIC_RELAXED);
            return true;
        }
        /* VINSERTI128: VEX.NDS.256.66.0F3A.W0 38 /r ib */
        if (ins->opcode == 0x38 && ins->vex_l) {
            ymm256_t dst = xsave_read_ymm(st, ins->vvvv);
            ymm256_t src2;
            if (!load_vec_rm(st, ins, 16u, &src2)) return false;
            dst.lane[ins->imm8 & 1u] = src2.lane[0];
            xsave_write_ymm(st, ins->reg, dst, true);
            st->rip += ins->length;
            __atomic_fetch_add(&g_stat_avx2, 1, __ATOMIC_RELAXED);
            return true;
        }
        /* VEXTRACTI128: VEX.256.66.0F3A.W0 39 /r ib (MR encoding: src=reg, dst=r/m!) */
        if (ins->opcode == 0x39 && ins->vex_l) {
            ymm256_t src = xsave_read_ymm(st, ins->reg);
            __m128i lane = src.lane[ins->imm8 & 1u];
            if (!ins->is_mem) {
                ymm256_t dst = { .lane = { lane, _mm_setzero_si128() } };
                xsave_write_ymm(st, ins->rm, dst, false);
            } else {
                uint8_t tmp[16];
                _mm_storeu_si128((__m128i *)tmp, lane);
                if (!st->mem_write(st->mem_opaque, ins->mem_addr, tmp, 16u)) return false;
            }
            st->rip += ins->length;
            __atomic_fetch_add(&g_stat_avx2, 1, __ATOMIC_RELAXED);
            return true;
        }
        /* VPERM2I128: VEX.NDS.256.66.0F3A.W0 46 /r ib */
        if (ins->opcode == 0x46 && ins->vex_l) {
            ymm256_t a = xsave_read_ymm(st, ins->vvvv);
            ymm256_t b, dst;
            if (!load_vec_rm(st, ins, 32u, &b)) return false;
            __m128i pool[4] = { a.lane[0], a.lane[1], b.lane[0], b.lane[1] };
            dst.lane[0] = (ins->imm8 & 0x08u) ? _mm_setzero_si128() : pool[ins->imm8 & 3u];
            dst.lane[1] = (ins->imm8 & 0x80u) ? _mm_setzero_si128() : pool[(ins->imm8 >> 4) & 3u];
            xsave_write_ymm(st, ins->reg, dst, true);
            st->rip += ins->length;
            __atomic_fetch_add(&g_stat_avx2, 1, __ATOMIC_RELAXED);
            return true;
        }
    }

    return false;
}

bool v3_emu_step(v3_cpu_state_t *st) {
    v3_decoded_insn_t ins;
    if (!v3_decode_insn(st, &ins)) {
        __atomic_fetch_add(&g_stat_unimpl, 1, __ATOMIC_RELAXED);
        return false;
    }

    if (emu_avx2_sse42(st, &ins)) return true;
    if (emu_bmi_movbe(st, &ins))  return true;
    if (emu_fma3(st, &ins))       return true;

    if (getenv("XSAVE_AVX2_LOG_UNIMPL")) {
        fprintf(stderr,
                "[xsave-avx2-shim] unimplemented opcode at rip=0x%llx: enc=%d map=%d pp=%d op=0x%02x vex_l=%d w=%d\n",
                (unsigned long long)st->rip,
                (int)ins.enc, (int)ins.map, (int)ins.pp,
                (unsigned)ins.opcode, (int)ins.vex_l, (int)ins.rex_w);
    }
    __atomic_fetch_add(&g_stat_unimpl, 1, __ATOMIC_RELAXED);
    return false;
}
