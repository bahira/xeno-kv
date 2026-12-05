// 08_lazy_safetensors.c - external reference feature #8 of the Linux run.
// Split out of xeno_next_89.c. Not built or verified by this repo's CI.
//
// WHAT
//   Transparent demand paging for a compressed BF16 tensor: a 16 MiB PROT_NONE
//   mapping whose SIGSEGV handler decodes only the touched 8 KiB v7 tile, flips
//   it to PROT_READ, and resumes the faulting read.
//
// HOW
//   Each 8 KiB tile = 4096 BF16 weights stored as Top-15 codes + sign/mantissa
//   planes + exceptions. The handler decodes with AVX2. 200 of 2048 pages are
//   touched; the rest are never decompressed.
//
// REPORTED ON THE LINUX 8-CORE RUN
//   [#8 Lazy-Safetensors 16 MiB PROT_NONE] Accessed=200/2048 pages (9.8%) |
//   PageFaults=200 | Latency=13.84 ms (69.20 us/fault) | memcmp=OK (0)
//
// HONEST SCOPE
//   A SIGSEGV-handler decoder is a demo, not a safe production design: mprotect
//   and the AVX2 work are not all async-signal-safe, and a second fault inside
//   the handler would be fatal. The 69 us/fault includes OS signal delivery.
//   The modern replacement on Linux is userfaultfd (issue #18 in this repo);
//   on Windows it is ProjFS (issue #10, blocked here).
//
// PORTABILITY
//   POSIX only: sys/mman.h, mmap, sigaction, SA_SIGINFO. Does NOT compile on
//   MinGW/Windows. Needs xeno.h (../xeno.h) and OpenMP.
//
// BUILD (Linux)
//   gcc -O3 -march=native -mavx2 -mbmi2 -mfma -ffp-contract=off -fopenmp \
//       08_lazy_safetensors.c -o 08_lazy_safetensors -lm
//
// REWORK LATER (Linux/GPU)
//   - Replace the SIGSEGV handler with userfaultfd (safe, blocking reads).
//   - Async prefetch of neighbouring tiles; GPU-side decode of the tile.
//   - Real .safetensors reader instead of a synthetic tensor.

#define _GNU_SOURCE
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <signal.h>
#include <sys/mman.h>
#include <unistd.h>
#include <omp.h>
#include "../xeno.h"

static inline uint64_t xs64(uint64_t *s){uint64_t x=*s;x^=x<<13;x^=x>>7;x^=x<<17;return *s=x;}
static inline float rn(uint64_t *s, float std){
    double u1=((xs64(s)>>11)+0.5)*(1.0/9007199254740992.0), u2=((xs64(s)>>11)+0.5)*(1.0/9007199254740992.0);
    return (float)(std*sqrt(-2.0*log(u1))*cos(2.0*M_PI*u2));
}
static inline uint16_t f2b(float f){uint32_t u;memcpy(&u,&f,4);u+=0x7FFFu+((u>>16)&1u);return(uint16_t)(u>>16);}

#define LAZY_PAGES 2048
#define LAZY_W_PER_PAGE 4096 // 8192 bytes = 2 OS 4 KiB pages
#define LAZY_PAGE_BYTES (LAZY_W_PER_PAGE * 2)

typedef struct {
    uint8_t top15[16];
    uint8_t codes[LAZY_W_PER_PAGE / 2]; // 2048 B
    uint8_t sm[LAZY_W_PER_PAGE];        // 4096 B
    uint16_t exc_idx[128];
    uint16_t exc_val[128];
    uint16_t n_exc;
} LazyTile;

static uint8_t *g_arena = NULL;
static size_t g_arena_bytes = LAZY_PAGES * LAZY_PAGE_BYTES;
static LazyTile *g_tiles = NULL;
static volatile size_t g_faults_handled = 0;

static void segv_handler(int sig, siginfo_t *si, void *uctx) {
    (void)sig; (void)uctx;
    uintptr_t addr = (uintptr_t)si->si_addr;
    uintptr_t base = (uintptr_t)g_arena;
    if (addr >= base && addr < base + g_arena_bytes) {
        size_t page_id = (addr - base) / LAZY_PAGE_BYTES;
        uint8_t *page_ptr = g_arena + page_id * LAZY_PAGE_BYTES;
        // Temporarily allow RW to populate the page, then lock it to PROT_READ.
        mprotect(page_ptr, LAZY_PAGE_BYTES, PROT_READ | PROT_WRITE);
        const LazyTile *lt = &g_tiles[page_id];
        uint16_t *dst = (uint16_t *)page_ptr;

        uint8_t lut_b[32]; for (int i=0;i<16;i++) lut_b[i]=lut_b[i+16]=lt->top15[i];
        __m256i v_lut; memcpy(&v_lut, lut_b, 32);
        const __m256i v_ms = _mm256_set1_epi16(0x0080), v_mm = _mm256_set1_epi16(0x007F);
        for (int i = 0; i < LAZY_W_PER_PAGE; i += 32) {
            __m128i c16 = _mm_loadu_si128((const __m128i *)(lt->codes + (i >> 1)));
            __m128i cl = _mm_and_si128(c16, _mm_set1_epi8(0x0F));
            __m128i ch = _mm_and_si128(_mm_srli_epi16(c16, 4), _mm_set1_epi8(0x0F));
            __m256i exp32 = _mm256_shuffle_epi8(v_lut, _mm256_set_m128i(_mm_unpackhi_epi8(cl, ch), _mm_unpacklo_epi8(cl, ch)));
            __m256i sm32  = _mm256_loadu_si256((const __m256i *)(lt->sm + i));
            __m256i e0 = _mm256_cvtepu8_epi16(_mm256_castsi256_si128(exp32)), s0 = _mm256_cvtepu8_epi16(_mm256_castsi256_si128(sm32));
            __m256i e1 = _mm256_cvtepu8_epi16(_mm256_extracti128_si256(exp32, 1)), s1 = _mm256_cvtepu8_epi16(_mm256_extracti128_si256(sm32, 1));
            _mm256_storeu_si256((__m256i *)(dst + i),      _mm256_or_si256(_mm256_slli_epi16(_mm256_and_si256(s0, v_ms), 8), _mm256_or_si256(_mm256_slli_epi16(e0, 7), _mm256_and_si256(s0, v_mm))));
            _mm256_storeu_si256((__m256i *)(dst + i + 16), _mm256_or_si256(_mm256_slli_epi16(_mm256_and_si256(s1, v_ms), 8), _mm256_or_si256(_mm256_slli_epi16(e1, 7), _mm256_and_si256(s1, v_mm))));
        }
        for (uint16_t e = 0; e < lt->n_exc; e++) dst[lt->exc_idx[e]] = lt->exc_val[e];
        mprotect(page_ptr, LAZY_PAGE_BYTES, PROT_READ);
        g_faults_handled++;
        return;
    }
    _exit(139);
}

static void test_lazy_safetensors(void) {
    const size_t N = (size_t)LAZY_PAGES * LAZY_W_PER_PAGE; // 8M weights = 16 MiB
    uint16_t *W_orig = malloc(N * 2);
    uint64_t seed = 0xCAFE112233445566ULL;
    for (size_t i = 0; i < N; i++) W_orig[i] = f2b(rn(&seed, 0.02f));

    g_tiles = calloc(LAZY_PAGES, sizeof(LazyTile));
    for (int p = 0; p < LAZY_PAGES; p++) {
        const uint16_t *pw = W_orig + (size_t)p * LAZY_W_PER_PAGE;
        uint8_t e2c[256];
        xeno_v7_find_top15(pw, LAZY_W_PER_PAGE, g_tiles[p].top15, e2c);
        uint16_t ec = 0;
        for (int i = 0; i < LAZY_W_PER_PAGE; i += 2) {
            uint16_t w0 = pw[i], w1 = pw[i+1];
            uint8_t c0 = e2c[(w0>>7)&0xFF], c1 = e2c[(w1>>7)&0xFF];
            g_tiles[p].codes[i>>1] = c0 | (c1 << 4);
            g_tiles[p].sm[i]   = ((w0>>8)&0x80) | (w0&0x7F);
            g_tiles[p].sm[i+1] = ((w1>>8)&0x80) | (w1&0x7F);
            if (c0 == 15 && ec < 128) { g_tiles[p].exc_idx[ec] = i; g_tiles[p].exc_val[ec++] = w0; }
            if (c1 == 15 && ec < 128) { g_tiles[p].exc_idx[ec] = i+1; g_tiles[p].exc_val[ec++] = w1; }
        }
        g_tiles[p].n_exc = ec;
    }

    g_arena = mmap(NULL, g_arena_bytes, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    struct sigaction sa = {0}, old_sa = {0};
    sa.sa_sigaction = segv_handler;
    sa.sa_flags = SA_SIGINFO;
    sigaction(SIGSEGV, &sa, &old_sa);

    // Sparse access: touch only 200 of 2048 pages (~9.8% of the tensor).
    const uint16_t *virtual_tensor = (const uint16_t *)g_arena;
    int mismatch = 0;
    double t0 = omp_get_wtime();
    for (int k = 0; k < 200; k++) {
        int p = (k * 10 + 3) % LAZY_PAGES;
        const uint16_t *slice = virtual_tensor + (size_t)p * LAZY_W_PER_PAGE;
        if (memcmp(slice, W_orig + (size_t)p * LAZY_W_PER_PAGE, LAZY_PAGE_BYTES) != 0) mismatch++;
    }
    double t1 = omp_get_wtime();

    sigaction(SIGSEGV, &old_sa, NULL);
    printf("[#8 Lazy-Safetensors 16 MiB PROT_NONE] Accessed=200/2048 pages (9.8%%) | PageFaults=%zu | Latency=%.2f ms (%.2f us/fault) | memcmp=%s\n",
           g_faults_handled, (t1 - t0) * 1000.0, ((t1 - t0) * 1e6) / g_faults_handled,
           (mismatch == 0 && g_faults_handled == 200) ? "OK (0)" : "FAIL");

    munmap(g_arena, g_arena_bytes);
    free(g_tiles); free(W_orig);
}

int main(void) {
    test_lazy_safetensors();
    return 0;
}
