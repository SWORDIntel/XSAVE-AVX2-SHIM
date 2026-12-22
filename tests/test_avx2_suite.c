#include <cpuid.h>
#include <immintrin.h>
#include <stdalign.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_failures = 0;

#define CHECK_EQ_U64(label, got, exp) do { \
    uint64_t _g = (uint64_t)(got); \
    uint64_t _e = (uint64_t)(exp); \
    if (_g != _e) { \
        fprintf(stderr, "[FAIL] %s: got 0x%llx, expected 0x%llx\n", \
                (label), (unsigned long long)_g, (unsigned long long)_e); \
        g_failures++; \
    } \
} while (0)

__attribute__((noinline))
static void test_avx2_integer_and_sse42_cmpgtq(void) {
    alignas(32) int32_t a[8] = { 10, 20, 30, 40, 50, 60, 70, 80 };
    alignas(32) int32_t b[8] = {  3,  4,  5,  6,  7,  8,  9, 10 };
    alignas(32) int32_t sum[8] = {0};
    alignas(32) int32_t prod[8] = {0};
    __asm__ volatile("" : "+m"(a), "+m"(b));

    __m256i va = _mm256_load_si256((const __m256i *)a);
    __m256i vb = _mm256_load_si256((const __m256i *)b);

    /* VPADDD + VPMULLD across 256-bit YMM */
    __m256i vs = _mm256_add_epi32(va, vb);
    __m256i vp = _mm256_mullo_epi32(va, vb);
    _mm256_store_si256((__m256i *)sum, vs);
    _mm256_store_si256((__m256i *)prod, vp);

    for (int i = 0; i < 8; ++i) {
        CHECK_EQ_U64("vpaddd", (uint32_t)sum[i], (uint32_t)(a[i] + b[i]));
        CHECK_EQ_U64("vpmulld", (uint32_t)prod[i], (uint32_t)(a[i] * b[i]));
    }

    /* VPCMPGTQ (256-bit promotion of SSE4.2 PCMPGTQ!) + VPMOVMSKB */
    alignas(32) int64_t q1[4] = { 100LL, -50LL, (1LL << 40), 7LL };
    alignas(32) int64_t q2[4] = {  99LL,  10LL, (1LL << 39), 7LL };
    __asm__ volatile("" : "+m"(q1), "+m"(q2));
    __m256i vq1 = _mm256_load_si256((const __m256i *)q1);
    __m256i vq2 = _mm256_load_si256((const __m256i *)q2);
    __m256i vgt = _mm256_cmpgt_epi64(vq1, vq2);
    uint32_t mask = (uint32_t)_mm256_movemask_epi8(vgt);
    /* Lanes 0 and 2 are true -> bytes 0..7 (0x000000FF) and bytes 16..23 (0x00FF0000) */
    CHECK_EQ_U64("vpcmpgtq+vpmovmskb", mask, 0x00FF00FFULL);
}

__attribute__((noinline))
static void test_avx2_cross_lane_permutes_and_broadcast(void) {
    alignas(32) uint64_t src[4] = {
        0x1111111111111111ULL,
        0x2222222222222222ULL,
        0x3333333333333333ULL,
        0x4444444444444444ULL
    };
    alignas(32) uint64_t out[4] = {0};
    __asm__ volatile("" : "+m"(src));

    __m256i v = _mm256_load_si256((const __m256i *)src);
    /* VPERMQ imm8 = 0x1B -> reverse all 4 64-bit lanes across the 128-bit lane boundary */
    __m256i rev = _mm256_permute4x64_epi64(v, 0x1B);
    _mm256_store_si256((__m256i *)out, rev);

    CHECK_EQ_U64("vpermq[0]", out[0], src[3]);
    CHECK_EQ_U64("vpermq[1]", out[1], src[2]);
    CHECK_EQ_U64("vpermq[2]", out[2], src[1]);
    CHECK_EQ_U64("vpermq[3]", out[3], src[0]);

    /* VPBROADCASTD + VPSLLD imm8 */
    int32_t scalar = 0x1234;
    __asm__ volatile("" : "+r"(scalar));
    __m256i bcast = _mm256_set1_epi32(scalar);
    __m256i shl   = _mm256_slli_epi32(bcast, 4);
    alignas(32) uint32_t bout[8] = {0};
    _mm256_store_si256((__m256i *)bout, shl);
    for (int i = 0; i < 8; ++i) {
        CHECK_EQ_U64("vpbroadcastd+vpslld", bout[i], 0x12340ULL);
    }
}

__attribute__((noinline))
static void test_bmi1_bmi2_and_fma3(void) {
    volatile uint64_t val  = 0xABCD123456789EF0ULL;
    volatile uint64_t mask = 0xF00FF00FF00FF00FULL;

    /* BMI2: PEXT & PDEP round-trip */
    uint64_t ext = _pext_u64(val, mask);
    uint64_t dep = _pdep_u64(ext, mask);
    CHECK_EQ_U64("bmi2_pext_pdep", dep, val & mask);

    /* BMI2: BZHI & RORX */
    volatile uint64_t all_ones = 0xFFFFFFFFFFFFFFFFULL;
    volatile uint64_t mask_0f  = 0x0F0F0F0FULL;
    volatile uint64_t blsi_in  = 0x12340080ULL;
    uint64_t bzhi = _bzhi_u64(all_ones, 19);
    CHECK_EQ_U64("bmi2_bzhi", bzhi, (1ULL << 19) - 1ULL);

    /* BMI1: ANDN & BLSI */
    uint64_t andn_res = _andn_u64(mask_0f, 0xFFFFFFFFULL);
    CHECK_EQ_U64("bmi1_andn", andn_res, 0xF0F0F0F0ULL);
    uint64_t blsi_res = _blsi_u64(blsi_in);
    CHECK_EQ_U64("bmi1_blsi", blsi_res, 0x80ULL);

    /* FMA3: 256-bit VFMADDps */
    alignas(32) float fa[8] = { 1.5f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.5f };
    alignas(32) float fb[8] = { 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f, 2.0f };
    alignas(32) float fc[8] = { 0.5f, 1.0f, 1.5f, 2.0f, 2.5f, 3.0f, 3.5f, 1.0f };
    alignas(32) float fout[8] = {0};
    __asm__ volatile("" : "+m"(fa), "+m"(fb), "+m"(fc));

    __m256 vfa = _mm256_load_ps(fa);
    __m256 vfb = _mm256_load_ps(fb);
    __m256 vfc = _mm256_load_ps(fc);
    __m256 vfm = _mm256_fmadd_ps(vfa, vfb, vfc);
    _mm256_store_ps(fout, vfm);

    for (int i = 0; i < 8; ++i) {
        float exp = fa[i] * fb[i] + fc[i];
        if (fout[i] != exp) {
            fprintf(stderr, "[FAIL] fma3[%d]: got %f, expected %f\n", i, fout[i], exp);
            g_failures++;
        }
    }
}

static int16_t clamp_i16(int32_t v) {
    if (v > 32767) return 32767;
    if (v < -32768) return -32768;
    return (int16_t)v;
}

static int8_t clamp_i8(int32_t v) {
    if (v > 127) return 127;
    if (v < -128) return -128;
    return (int8_t)v;
}

static uint16_t clamp_u16(int32_t v) {
    if (v > 65535) return 65535;
    if (v < 0) return 0;
    return (uint16_t)v;
}

static uint8_t clamp_u8(int32_t v) {
    if (v > 255) return 255;
    if (v < 0) return 0;
    return (uint8_t)v;
}

__attribute__((noinline))
static void test_avx2_m2_2_ops(void) {
    alignas(32) int8_t sb_a[32];
    alignas(32) int8_t sb_b[32];
    alignas(32) uint8_t ub_a[32];
    alignas(32) uint8_t ub_b[32];
    alignas(32) int16_t sw_a[16];
    alignas(32) int16_t sw_b[16];
    alignas(32) uint16_t uw_a[16];
    alignas(32) uint16_t uw_b[16];
    alignas(32) int32_t sd_a[8] = {
        -2147483647 - 1, -123456, 0, 123456,
        70000, -50000, 100000, -1
    };
    alignas(32) int32_t sd_b[8] = {
        -1, 30000, 7, -40000,
        70000, 50000, -3, 2
    };

    for (int i = 0; i < 32; ++i) {
        sb_a[i] = (int8_t)((i * 19) - 128);
        sb_b[i] = (int8_t)(((i % 5) == 0) ? 0 : (((i & 1) ? -1 : 1) * (i * 7 - 50)));
        ub_a[i] = (uint8_t)(i * 13 + 180);
        ub_b[i] = (uint8_t)(i * 11 + 90);
    }
    sb_a[0] = -128; sb_b[0] = -1;
    sb_a[1] = 127;  sb_b[1] = 5;
    sb_a[2] = -120; sb_b[2] = -30;
    sb_a[3] = 50;   sb_b[3] = 0;

    for (int i = 0; i < 16; ++i) {
        sw_a[i] = (int16_t)((i * 5123) - 32768);
        sw_b[i] = (int16_t)(((i & 1) ? -1 : 1) * (i * 4001 + 1000));
        uw_a[i] = (uint16_t)(i * 4099 + 50000);
        uw_b[i] = (uint16_t)(i * 3001 + 20000);
    }
    sw_a[0] = 32767;  sw_b[0] = -10;
    sw_a[1] = -32768; sw_b[1] = 10;
    sw_a[2] = -32768; sw_b[2] = -32768;

    __asm__ volatile("" : "+m"(sb_a), "+m"(sb_b), "+m"(ub_a), "+m"(ub_b),
                          "+m"(sw_a), "+m"(sw_b), "+m"(uw_a), "+m"(uw_b),
                          "+m"(sd_a), "+m"(sd_b));

    __m256i vsba = _mm256_load_si256((const __m256i *)sb_a);
    __m256i vsbb = _mm256_load_si256((const __m256i *)sb_b);
    __m256i vuba = _mm256_load_si256((const __m256i *)ub_a);
    __m256i vubb = _mm256_load_si256((const __m256i *)ub_b);
    __m256i vswa = _mm256_load_si256((const __m256i *)sw_a);
    __m256i vswb = _mm256_load_si256((const __m256i *)sw_b);
    __m256i vuwa = _mm256_load_si256((const __m256i *)uw_a);
    __m256i vuwb = _mm256_load_si256((const __m256i *)uw_b);
    __m256i vsda = _mm256_load_si256((const __m256i *)sd_a);
    __m256i vsdb = _mm256_load_si256((const __m256i *)sd_b);

    alignas(32) int8_t out_i8[32];
    alignas(32) uint8_t out_u8[32];
    alignas(32) int16_t out_i16[16];
    alignas(32) uint16_t out_u16[16];
    alignas(32) int32_t out_i32[8];
    alignas(32) uint64_t out_u64[4];
    alignas(32) int64_t out_i64[4];

    /* Map 0F: Saturating add/sub */
    _mm256_store_si256((__m256i *)out_i8, _mm256_adds_epi8(vsba, vsbb));
    for (int i = 0; i < 32; ++i)
        CHECK_EQ_U64("vpaddsb", (uint8_t)out_i8[i], (uint8_t)clamp_i8((int32_t)sb_a[i] + sb_b[i]));

    _mm256_store_si256((__m256i *)out_i16, _mm256_adds_epi16(vswa, vswb));
    for (int i = 0; i < 16; ++i)
        CHECK_EQ_U64("vpaddsw", (uint16_t)out_i16[i], (uint16_t)clamp_i16((int32_t)sw_a[i] + sw_b[i]));

    _mm256_store_si256((__m256i *)out_u8, _mm256_adds_epu8(vuba, vubb));
    for (int i = 0; i < 32; ++i)
        CHECK_EQ_U64("vpaddusb", out_u8[i], clamp_u8((int32_t)ub_a[i] + ub_b[i]));

    _mm256_store_si256((__m256i *)out_u16, _mm256_adds_epu16(vuwa, vuwb));
    for (int i = 0; i < 16; ++i)
        CHECK_EQ_U64("vpaddusw", out_u16[i], clamp_u16((int32_t)uw_a[i] + uw_b[i]));

    _mm256_store_si256((__m256i *)out_i8, _mm256_subs_epi8(vsba, vsbb));
    for (int i = 0; i < 32; ++i)
        CHECK_EQ_U64("vpsubsb", (uint8_t)out_i8[i], (uint8_t)clamp_i8((int32_t)sb_a[i] - sb_b[i]));

    _mm256_store_si256((__m256i *)out_i16, _mm256_subs_epi16(vswa, vswb));
    for (int i = 0; i < 16; ++i)
        CHECK_EQ_U64("vpsubsw", (uint16_t)out_i16[i], (uint16_t)clamp_i16((int32_t)sw_a[i] - sw_b[i]));

    _mm256_store_si256((__m256i *)out_u8, _mm256_subs_epu8(vuba, vubb));
    for (int i = 0; i < 32; ++i)
        CHECK_EQ_U64("vpsubusb", out_u8[i], clamp_u8((int32_t)ub_a[i] - ub_b[i]));

    _mm256_store_si256((__m256i *)out_u16, _mm256_subs_epu16(vuwa, vuwb));
    for (int i = 0; i < 16; ++i)
        CHECK_EQ_U64("vpsubusw", out_u16[i], clamp_u16((int32_t)uw_a[i] - uw_b[i]));

    /* Map 0F: Multiplies & dot-products */
    _mm256_store_si256((__m256i *)out_i16, _mm256_mulhi_epi16(vswa, vswb));
    for (int i = 0; i < 16; ++i)
        CHECK_EQ_U64("vpmulhw", (uint16_t)out_i16[i], (uint16_t)(((int32_t)sw_a[i] * sw_b[i]) >> 16));

    _mm256_store_si256((__m256i *)out_u16, _mm256_mulhi_epu16(vuwa, vuwb));
    for (int i = 0; i < 16; ++i)
        CHECK_EQ_U64("vpmulhuw", out_u16[i], (uint16_t)(((uint32_t)uw_a[i] * uw_b[i]) >> 16));

    _mm256_store_si256((__m256i *)out_u64, _mm256_mul_epu32(vsda, vsdb));
    for (int i = 0; i < 4; ++i)
        CHECK_EQ_U64("vpmuludq", out_u64[i], (uint64_t)(uint32_t)sd_a[2 * i] * (uint32_t)sd_b[2 * i]);

    _mm256_store_si256((__m256i *)out_i32, _mm256_madd_epi16(vswa, vswb));
    for (int i = 0; i < 8; ++i) {
        int32_t exp = (int32_t)sw_a[2 * i] * sw_b[2 * i] + (int32_t)sw_a[2 * i + 1] * sw_b[2 * i + 1];
        CHECK_EQ_U64("vpmaddwd", (uint32_t)out_i32[i], (uint32_t)exp);
    }

    /* Map 0F: Avg & SAD */
    _mm256_store_si256((__m256i *)out_u8, _mm256_avg_epu8(vuba, vubb));
    for (int i = 0; i < 32; ++i)
        CHECK_EQ_U64("vpavgb", out_u8[i], ((uint32_t)ub_a[i] + ub_b[i] + 1u) >> 1);

    _mm256_store_si256((__m256i *)out_u16, _mm256_avg_epu16(vuwa, vuwb));
    for (int i = 0; i < 16; ++i)
        CHECK_EQ_U64("vpavgw", out_u16[i], ((uint32_t)uw_a[i] + uw_b[i] + 1u) >> 1);

    _mm256_store_si256((__m256i *)out_u64, _mm256_sad_epu8(vuba, vubb));
    for (int q = 0; q < 4; ++q) {
        uint64_t sum = 0;
        for (int j = 0; j < 8; ++j) {
            int diff = (int)ub_a[8 * q + j] - (int)ub_b[8 * q + j];
            sum += (uint64_t)(diff < 0 ? -diff : diff);
        }
        CHECK_EQ_U64("vpsadbw", out_u64[q], sum);
    }

    /* Map 0F38: Horizontal add/sub */
    _mm256_store_si256((__m256i *)out_i16, _mm256_hadd_epi16(vswa, vswb));
    for (int l = 0; l < 2; ++l) {
        int o = 8 * l;
        for (int k = 0; k < 4; ++k) {
            CHECK_EQ_U64("vphaddw.a", (uint16_t)out_i16[o + k], (uint16_t)(sw_a[o + 2 * k] + sw_a[o + 2 * k + 1]));
            CHECK_EQ_U64("vphaddw.b", (uint16_t)out_i16[o + 4 + k], (uint16_t)(sw_b[o + 2 * k] + sw_b[o + 2 * k + 1]));
        }
    }

    _mm256_store_si256((__m256i *)out_i32, _mm256_hadd_epi32(vsda, vsdb));
    for (int l = 0; l < 2; ++l) {
        int o = 4 * l;
        CHECK_EQ_U64("vphaddd[0]", (uint32_t)out_i32[o + 0], (uint32_t)(sd_a[o + 0] + sd_a[o + 1]));
        CHECK_EQ_U64("vphaddd[1]", (uint32_t)out_i32[o + 1], (uint32_t)(sd_a[o + 2] + sd_a[o + 3]));
        CHECK_EQ_U64("vphaddd[2]", (uint32_t)out_i32[o + 2], (uint32_t)(sd_b[o + 0] + sd_b[o + 1]));
        CHECK_EQ_U64("vphaddd[3]", (uint32_t)out_i32[o + 3], (uint32_t)(sd_b[o + 2] + sd_b[o + 3]));
    }

    _mm256_store_si256((__m256i *)out_i16, _mm256_hadds_epi16(vswa, vswb));
    for (int l = 0; l < 2; ++l) {
        int o = 8 * l;
        for (int k = 0; k < 4; ++k) {
            CHECK_EQ_U64("vphaddsw.a", (uint16_t)out_i16[o + k],
                         (uint16_t)clamp_i16((int32_t)sw_a[o + 2 * k] + sw_a[o + 2 * k + 1]));
            CHECK_EQ_U64("vphaddsw.b", (uint16_t)out_i16[o + 4 + k],
                         (uint16_t)clamp_i16((int32_t)sw_b[o + 2 * k] + sw_b[o + 2 * k + 1]));
        }
    }

    _mm256_store_si256((__m256i *)out_i16, _mm256_hsub_epi16(vswa, vswb));
    for (int l = 0; l < 2; ++l) {
        int o = 8 * l;
        for (int k = 0; k < 4; ++k) {
            CHECK_EQ_U64("vphsubw.a", (uint16_t)out_i16[o + k], (uint16_t)(sw_a[o + 2 * k] - sw_a[o + 2 * k + 1]));
            CHECK_EQ_U64("vphsubw.b", (uint16_t)out_i16[o + 4 + k], (uint16_t)(sw_b[o + 2 * k] - sw_b[o + 2 * k + 1]));
        }
    }

    _mm256_store_si256((__m256i *)out_i32, _mm256_hsub_epi32(vsda, vsdb));
    for (int l = 0; l < 2; ++l) {
        int o = 4 * l;
        CHECK_EQ_U64("vphsubd[0]", (uint32_t)out_i32[o + 0], (uint32_t)((uint32_t)sd_a[o + 0] - (uint32_t)sd_a[o + 1]));
        CHECK_EQ_U64("vphsubd[1]", (uint32_t)out_i32[o + 1], (uint32_t)((uint32_t)sd_a[o + 2] - (uint32_t)sd_a[o + 3]));
        CHECK_EQ_U64("vphsubd[2]", (uint32_t)out_i32[o + 2], (uint32_t)((uint32_t)sd_b[o + 0] - (uint32_t)sd_b[o + 1]));
        CHECK_EQ_U64("vphsubd[3]", (uint32_t)out_i32[o + 3], (uint32_t)((uint32_t)sd_b[o + 2] - (uint32_t)sd_b[o + 3]));
    }

    _mm256_store_si256((__m256i *)out_i16, _mm256_hsubs_epi16(vswa, vswb));
    for (int l = 0; l < 2; ++l) {
        int o = 8 * l;
        for (int k = 0; k < 4; ++k) {
            CHECK_EQ_U64("vphsubsw.a", (uint16_t)out_i16[o + k],
                         (uint16_t)clamp_i16((int32_t)sw_a[o + 2 * k] - sw_a[o + 2 * k + 1]));
            CHECK_EQ_U64("vphsubsw.b", (uint16_t)out_i16[o + 4 + k],
                         (uint16_t)clamp_i16((int32_t)sw_b[o + 2 * k] - sw_b[o + 2 * k + 1]));
        }
    }

    /* Map 0F38: Multiply-add / high / wide */
    _mm256_store_si256((__m256i *)out_i16, _mm256_maddubs_epi16(vuba, vsbb));
    for (int i = 0; i < 16; ++i) {
        int32_t v = (int32_t)ub_a[2 * i] * sb_b[2 * i] + (int32_t)ub_a[2 * i + 1] * sb_b[2 * i + 1];
        CHECK_EQ_U64("vpmaddubsw", (uint16_t)out_i16[i], (uint16_t)clamp_i16(v));
    }

    _mm256_store_si256((__m256i *)out_i16, _mm256_mulhrs_epi16(vswa, vswb));
    for (int i = 0; i < 16; ++i) {
        int16_t exp = (int16_t)((((int64_t)sw_a[i] * sw_b[i]) + 16384) >> 15);
        CHECK_EQ_U64("vpmulhrsw", (uint16_t)out_i16[i], (uint16_t)exp);
    }

    _mm256_store_si256((__m256i *)out_i64, _mm256_mul_epi32(vsda, vsdb));
    for (int i = 0; i < 4; ++i)
        CHECK_EQ_U64("vpmuldq", (uint64_t)out_i64[i], (uint64_t)((int64_t)sd_a[2 * i] * (int64_t)sd_b[2 * i]));

    /* Map 0F38: Sign & Abs */
    _mm256_store_si256((__m256i *)out_i8, _mm256_sign_epi8(vsba, vsbb));
    for (int i = 0; i < 32; ++i) {
        int8_t exp = (sb_b[i] < 0) ? (int8_t)(0u - (uint8_t)sb_a[i]) : (sb_b[i] == 0 ? 0 : sb_a[i]);
        CHECK_EQ_U64("vpsignb", (uint8_t)out_i8[i], (uint8_t)exp);
    }

    _mm256_store_si256((__m256i *)out_i16, _mm256_sign_epi16(vswa, vswb));
    for (int i = 0; i < 16; ++i) {
        int16_t exp = (sw_b[i] < 0) ? (int16_t)(0u - (uint16_t)sw_a[i]) : (sw_b[i] == 0 ? 0 : sw_a[i]);
        CHECK_EQ_U64("vpsignw", (uint16_t)out_i16[i], (uint16_t)exp);
    }

    _mm256_store_si256((__m256i *)out_i32, _mm256_sign_epi32(vsda, vsdb));
    for (int i = 0; i < 8; ++i) {
        int32_t exp = (sd_b[i] < 0) ? (int32_t)(0u - (uint32_t)sd_a[i]) : (sd_b[i] == 0 ? 0 : sd_a[i]);
        CHECK_EQ_U64("vpsignd", (uint32_t)out_i32[i], (uint32_t)exp);
    }

    _mm256_store_si256((__m256i *)out_i8, _mm256_abs_epi8(vsba));
    for (int i = 0; i < 32; ++i) {
        uint8_t x = (uint8_t)sb_a[i];
        CHECK_EQ_U64("vpabsb", (uint8_t)out_i8[i], (sb_a[i] < 0) ? (uint8_t)(0u - x) : x);
    }

    _mm256_store_si256((__m256i *)out_i16, _mm256_abs_epi16(vswa));
    for (int i = 0; i < 16; ++i) {
        uint16_t x = (uint16_t)sw_a[i];
        CHECK_EQ_U64("vpabsw", (uint16_t)out_i16[i], (sw_a[i] < 0) ? (uint16_t)(0u - x) : x);
    }

    _mm256_store_si256((__m256i *)out_i32, _mm256_abs_epi32(vsda));
    for (int i = 0; i < 8; ++i) {
        uint32_t x = (uint32_t)sd_a[i];
        CHECK_EQ_U64("vpabsd", (uint32_t)out_i32[i], (sd_a[i] < 0) ? (0u - x) : x);
    }
}

int main(int argc, char **argv) {
    bool check_cpuid = true;
    if (argc > 1 && strcmp(argv[1], "--no-cpuid-check") == 0) {
        check_cpuid = false;
    }

    if (check_cpuid) {
        unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
        __cpuid_count(7, 0, eax, ebx, ecx, edx);
        int has_bmi1 = (ebx >> 3) & 1;
        int has_avx2 = (ebx >> 5) & 1;
        int has_bmi2 = (ebx >> 8) & 1;
        CHECK_EQ_U64("cpuid.avx2", has_avx2, 1);
        CHECK_EQ_U64("cpuid.bmi1", has_bmi1, 1);
        CHECK_EQ_U64("cpuid.bmi2", has_bmi2, 1);
    }

    test_avx2_integer_and_sse42_cmpgtq();
    test_avx2_m2_2_ops();
    test_avx2_cross_lane_permutes_and_broadcast();
    test_bmi1_bmi2_and_fma3();

    if (g_failures == 0) {
        printf("[PASS] XSAVE + SSE4.2 AVX2/BMI1/BMI2/FMA3 suite passed (0 failures)\n");
        return 0;
    }
    fprintf(stderr, "[FAIL] %d checks failed\n", g_failures);
    return 1;
}
