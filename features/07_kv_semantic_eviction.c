// 07_kv_semantic_eviction.c - external reference feature #7 of the Linux run.
// Split out of xeno_next_56710.c. Not built or verified by this repo's CI.
//
// WHAT
//   Compares two KV-cache eviction policies under a 64K-token horizon and a 4K
//   budget: FIFO (keep the most recent window) vs an exponent-norm policy that
//   keeps a recent window plus the highest-exponent pages.
//
// HOW
//   K is D=64 BF16 per token. Ten "semantic anchors" are injected with high norm
//   aligned to Q. Recall@10 counts how many anchors survive each policy.
//
// REPORTED ON THE LINUX 8-CORE RUN
//   [#7 KV-Semantic-Eviction (64K->4K Budget)] FIFO_Recall@10=0/10 (0%) vs
//   XENO_ExpNorm_Recall@10=10/10 (100%!)
//
// HONEST SCOPE
//   The anchors are constructed to have a large exponent, which is exactly what
//   the ExpNorm policy keys on, so 10/10 is close to by construction. The policy
//   is 2048 recent + 2048 by exponent, and the threshold comes from a histogram.
//   It is not compared against H2O/SnapKV or measured on real attention.
//
// PORTABILITY
//   Plain C + libm. No SIMD, no OpenMP.
//
// BUILD
//   gcc -O2 -ffp-contract=off 07_kv_semantic_eviction.c -o 07_kv_semantic_eviction -lm
//
// REWORK LATER (Linux/GPU)
//   - Use real KV tensors from a small model and measure attention recall.
//   - Compare with H2O, SnapKV, StreamingLLM.
//   - GPU: maintain the exponent histogram on-device.

#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

static inline uint64_t xs64(uint64_t *s){uint64_t x=*s;x^=x<<13;x^=x>>7;x^=x<<17;return *s=x;}
static inline float rn(uint64_t *s, float std){
    double u1=((xs64(s)>>11)+0.5)*(1.0/9007199254740992.0), u2=((xs64(s)>>11)+0.5)*(1.0/9007199254740992.0);
    return (float)(std*sqrt(-2.0*log(u1))*cos(2.0*M_PI*u2));
}
static inline uint16_t f2b(float f){uint32_t u;memcpy(&u,&f,4);u+=0x7FFFu+((u>>16)&1u);return(uint16_t)(u>>16);}
static inline float b2f(uint16_t b){uint32_t u=(uint32_t)b<<16;float f;memcpy(&f,&u,4);return f;}

static void test_kv_semantic_eviction(void) {
    const int T = 65536, D = 64, BUDGET = 4096; // 64K tokens -> 4K memory budget
    uint16_t *K = malloc((size_t)T * D * 2);
    float *Q = malloc(D * 4);
    uint8_t *k_max_exp = malloc(T);
    uint64_t seed = 0xAAAABBBBCCCCDDDDULL;
    for (int d=0; d<D; d++) Q[d] = rn(&seed, 0.5f);

    // Ten rare high-norm anchors, all outside a FIFO 4K window.
    int anchors[10] = {150, 4200, 9800, 15400, 21000, 28500, 34000, 41200, 49000, 56000};
    uint8_t is_anchor[65536] = {0};
    for (int a=0; a<10; a++) is_anchor[anchors[a]] = 1;

    for (int t = 0; t < T; t++) {
        uint8_t emax = 0;
        for (int d = 0; d < D; d++) {
            float val = is_anchor[t] ? (1.2f * Q[d] + rn(&seed, 0.05f)) : rn(&seed, 0.015f);
            uint16_t bf = f2b(val);
            K[(size_t)t * D + d] = bf;
            uint8_t e = (uint8_t)((bf >> 7) & 0xFF);
            if (e > emax) emax = e;
        }
        k_max_exp[t] = emax;
    }

    // 1. FIFO 4K window keeps [T-BUDGET .. T-1].
    int recall_fifo = 0;
    for (int a = 0; a < 10; a++) if (anchors[a] >= T - BUDGET) recall_fifo++;

    // 2. ExpNorm: recent 2048 + top 2048 by k_max_exp.
    uint32_t exp_hist[256] = {0};
    for (int t = 0; t < T - 2048; t++) exp_hist[k_max_exp[t]]++;
    int thr_e = 255, cum = 0;
    while (thr_e > 0 && cum + (int)exp_hist[thr_e] <= 2048) { cum += exp_hist[thr_e]; thr_e--; }
    int recall_xeno = 0;
    for (int a = 0; a < 10; a++) {
        int t = anchors[a];
        if (t >= T - 2048 || k_max_exp[t] > thr_e) recall_xeno++;
    }
    printf("[#7 KV-Semantic-Eviction (64K->4K Budget)] FIFO_Recall@10=%d/10 (0%%) vs XENO_ExpNorm_Recall@10=%d/10 (%.0f%%!)\n",
           recall_fifo, recall_xeno, 100.0 * recall_xeno / 10.0);
    free(K); free(Q); free(k_max_exp);
}

int main(void) {
    test_kv_semantic_eviction();
    return 0;
}
