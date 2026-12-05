#ifndef XENO_H
#define XENO_H

#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <omp.h>
#include <immintrin.h>

// AVX2 Vectorized v7 Encoder: packs 32 BF16 weights per vector iteration!
// Step 1: Extract Top-15 sorted exponents.
// Step 2: Vectorized range/equality check -> 4-bit code + 8-bit S+M via AVX2 shuffles!
static inline void xeno_v7_find_top15(const uint16_t *w, size_t n, uint8_t top15_out[16], uint8_t exp_to_code[256]) {
    uint64_t cnt[256] = {0};
    size_t samp = n < 262144 ? n : 262144;
    for (size_t i = 0; i < samp; i++) cnt[(w[i] >> 7) & 0xFF]++;
    memset(exp_to_code, 15, 256);
    memset(top15_out, 0, 16);
    for (int k = 0; k < 15; k++) {
        int b = -1;
        for (int e = 0; e < 256; e++) if (exp_to_code[e] == 15 && (b < 0 || cnt[e] > cnt[b])) b = e;
        top15_out[k] = (uint8_t)b;
        exp_to_code[b] = (uint8_t)k;
    }
    for (int i = 0; i < 15; i++)
        for (int j = i + 1; j < 15; j++)
            if (top15_out[j] < top15_out[i]) { uint8_t t = top15_out[i]; top15_out[i] = top15_out[j]; top15_out[j] = t; }
    memset(exp_to_code, 15, 256);
    for (int k = 0; k < 15; k++) exp_to_code[top15_out[k]] = (uint8_t)k;
}

// Fast AVX2 v7 Encoder (handles contiguous Top-15 range or general Top-15 via vpcmpeqb!)
static size_t xeno_v7_encode_avx2(const uint16_t *w, size_t n_weights,
                                  const uint8_t top15[16], const uint8_t exp_to_code[256],
                                  uint8_t *codes, uint8_t *sm,
                                  uint32_t *exc_idx, uint16_t *exc_val, size_t exc_cap) {
    // Check if top15[0..14] is a contiguous exponent range [e_min .. e_min+14] (true for ~99% of Gaussians!)
    int is_contig = 1;
    for (int k = 1; k < 15; k++) if (top15[k] != top15[0] + k) { is_contig = 0; break; }
    uint8_t e_min = top15[0];

    int max_t = omp_get_max_threads();
    size_t *t_exc_cnt = calloc((size_t)max_t, sizeof(size_t));
    uint32_t **t_idx = malloc((size_t)max_t * sizeof(uint32_t *));
    uint16_t **t_val = malloc((size_t)max_t * sizeof(uint16_t *));
    size_t cap_t = (exc_cap / (size_t)max_t) + 1024;
    for (int t = 0; t < max_t; t++) { t_idx[t] = malloc(cap_t * 4); t_val[t] = malloc(cap_t * 2); }

    #pragma omp parallel
    {
        int tid = omp_get_thread_num(), nt = omp_get_num_threads();
        size_t blks = n_weights / 32;
        size_t b0 = (tid * blks) / nt, b1 = ((tid + 1) * blks) / nt;
        uint32_t *ei = t_idx[tid]; uint16_t *ev = t_val[tid];
        size_t ec = 0;

        const __m256i v_sign_shuf = _mm256_set1_epi16((short)0x8000);
        const __m256i v_mant_mask = _mm256_set1_epi16(0x007F);
        const __m256i v_emin = _mm256_set1_epi8((char)e_min);
        const __m256i v_14   = _mm256_set1_epi8(14);
        const __m256i v_15   = _mm256_set1_epi8(15);
        const __m256i v_pack_lo_hi = _mm256_set1_epi16(0x1001); // maddubs: even*1 + odd*16!
        const __m256i v_perm_bytes = _mm256_setr_epi8(
            0,2,4,6,8,10,12,14, 1,3,5,7,9,11,13,15,
            0,2,4,6,8,10,12,14, 1,3,5,7,9,11,13,15
        );

        // Precompute 15 broadcast vectors for general non-contiguous fallback
        __m256i v_top[15];
        for (int k = 0; k < 15; k++) v_top[k] = _mm256_set1_epi8((char)top15[k]);

        for (size_t b = b0; b < b1; b++) {
            size_t i = b * 32;
            __m256i w0 = _mm256_loadu_si256((const __m256i *)(w + i));
            __m256i w1 = _mm256_loadu_si256((const __m256i *)(w + i + 16));

            // Extract S+M: ((w & 0x8000) >> 8) | (w & 0x007F)
            __m256i sm0 = _mm256_or_si256(_mm256_srli_epi16(_mm256_and_si256(w0, v_sign_shuf), 8), _mm256_and_si256(w0, v_mant_mask));
            __m256i sm1 = _mm256_or_si256(_mm256_srli_epi16(_mm256_and_si256(w1, v_sign_shuf), 8), _mm256_and_si256(w1, v_mant_mask));
            __m256i sm32 = _mm256_permute4x64_epi64(_mm256_packus_epi16(sm0, sm1), 0xD8);
            _mm256_storeu_si256((__m256i *)(sm + i), sm32);

            // Extract 32 exponents into 32 bytes
            __m256i e0 = _mm256_and_si256(_mm256_srli_epi16(w0, 7), _mm256_set1_epi16(0xFF));
            __m256i e1 = _mm256_and_si256(_mm256_srli_epi16(w1, 7), _mm256_set1_epi16(0xFF));
            __m256i exp32 = _mm256_permute4x64_epi64(_mm256_packus_epi16(e0, e1), 0xD8);

            __m256i codes32;
            __m256i exc_mask_v;
            if (is_contig) {
                __m256i delta = _mm256_sub_epi8(exp32, v_emin);
                // Unsigned <= 14 iff max_epu8(delta, 14) == 14!
                __m256i in_rng = _mm256_cmpeq_epi8(_mm256_max_epu8(delta, v_14), v_14);
                codes32 = _mm256_blendv_epi8(v_15, delta, in_rng);
                exc_mask_v = _mm256_andnot_si256(in_rng, _mm256_set1_epi8(-1));
            } else {
                codes32 = v_15;
                for (int k = 0; k < 15; k++) {
                    __m256i eq = _mm256_cmpeq_epi8(exp32, v_top[k]);
                    codes32 = _mm256_blendv_epi8(codes32, _mm256_set1_epi8((char)k), eq);
                }
                exc_mask_v = _mm256_cmpeq_epi8(codes32, v_15);
            }

            // Pack 32 x 4-bit codes into 16 bytes via maddubs(codes32, 0x1001)!
            __m256i packed16 = _mm256_maddubs_epi16(codes32, v_pack_lo_hi); // 16 x epi16 holding packed bytes in low 8 bits
            __m128i c_lo = _mm256_castsi256_si128(packed16);
            __m128i c_hi = _mm256_extracti128_si256(packed16, 1);
            __m128i c16  = _mm_packus_epi16(c_lo, c_hi);
            _mm_storeu_si128((__m128i *)(codes + (i >> 1)), c16);

            uint32_t emask = (uint32_t)_mm256_movemask_epi8(exc_mask_v);
            if (__builtin_expect(emask != 0, 0)) {
                while (emask) {
                    int bit = __builtin_ctz(emask);
                    if (ec < cap_t) { ei[ec] = (uint32_t)(i + bit); ev[ec] = w[i + bit]; ec++; }
                    emask &= emask - 1;
                }
            }
            (void)v_perm_bytes;
        }
        t_exc_cnt[tid] = ec;
    }
    size_t total_exc = 0;
    for (int t = 0; t < max_t; t++) {
        if (total_exc + t_exc_cnt[t] <= exc_cap) {
            memcpy(exc_idx + total_exc, t_idx[t], t_exc_cnt[t] * 4);
            memcpy(exc_val + total_exc, t_val[t], t_exc_cnt[t] * 2);
        }
        total_exc += t_exc_cnt[t];
        free(t_idx[t]); free(t_val[t]);
    }
    free(t_idx); free(t_val); free(t_exc_cnt);
    (void)exp_to_code;
    return total_exc;
}

static void xeno_v7_decode_avx2(const uint8_t *codes, const uint8_t *sm,
                                const uint8_t top15[16], size_t n_weights,
                                const uint32_t *exc_idx, const uint16_t *exc_val, size_t n_exc,
                                uint16_t *w_out) {
    uint8_t lut_b[32]; for (int i = 0; i < 16; i++) lut_b[i] = lut_b[i+16] = top15[i];
    __m256i v_lut; memcpy(&v_lut, lut_b, 32);

    #pragma omp parallel
    {
        const __m256i v_ms = _mm256_set1_epi16(0x0080), v_mm = _mm256_set1_epi16(0x007F);
        int tid = omp_get_thread_num(), nt = omp_get_num_threads();
        size_t blks = n_weights / 32;
        size_t b0 = (tid * blks) / nt, b1 = ((tid + 1) * blks) / nt;
        for (size_t b = b0; b < b1; b++) {
            size_t i = b * 32;
            __m128i c16 = _mm_loadu_si128((const __m128i *)(codes + (i >> 1)));
            __m128i cl = _mm_and_si128(c16, _mm_set1_epi8(0x0F));
            __m128i ch = _mm_and_si128(_mm_srli_epi16(c16, 4), _mm_set1_epi8(0x0F));
            __m256i exp32 = _mm256_shuffle_epi8(v_lut, _mm256_set_m128i(_mm_unpackhi_epi8(cl, ch), _mm_unpacklo_epi8(cl, ch)));
            __m256i sm32  = _mm256_loadu_si256((const __m256i *)(sm + i));
            __m256i e0 = _mm256_cvtepu8_epi16(_mm256_castsi256_si128(exp32)), s0 = _mm256_cvtepu8_epi16(_mm256_castsi256_si128(sm32));
            __m256i e1 = _mm256_cvtepu8_epi16(_mm256_extracti128_si256(exp32, 1)), s1 = _mm256_cvtepu8_epi16(_mm256_extracti128_si256(sm32, 1));
            _mm256_storeu_si256((__m256i *)(w_out + i),      _mm256_or_si256(_mm256_slli_epi16(_mm256_and_si256(s0, v_ms), 8), _mm256_or_si256(_mm256_slli_epi16(e0, 7), _mm256_and_si256(s0, v_mm))));
            _mm256_storeu_si256((__m256i *)(w_out + i + 16), _mm256_or_si256(_mm256_slli_epi16(_mm256_and_si256(s1, v_ms), 8), _mm256_or_si256(_mm256_slli_epi16(e1, 7), _mm256_and_si256(s1, v_mm))));
        }
    }
    for (size_t e = 0; e < n_exc; e++) w_out[exc_idx[e]] = exc_val[e];
}

#endif
