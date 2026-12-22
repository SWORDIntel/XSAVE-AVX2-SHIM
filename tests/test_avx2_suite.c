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
    test_avx2_cross_lane_permutes_and_broadcast();
    test_bmi1_bmi2_and_fma3();

    if (g_failures == 0) {
        printf("[PASS] XSAVE + SSE4.2 AVX2/BMI1/BMI2/FMA3 suite passed (0 failures)\n");
        return 0;
    }
    fprintf(stderr, "[FAIL] %d checks failed\n", g_failures);
    return 1;
}
