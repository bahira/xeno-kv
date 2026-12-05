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
#include "/tmp/xeno.h"

static inline uint64_t xs64(uint64_t *s){uint64_t x=*s;x^=x<<13;x^=x>>7;x^=x<<17;return *s=x;}
static inline float rn(uint64_t *s, float std){
    double u1=((xs64(s)>>11)+0.5)*(1.0/9007199254740992.0), u2=((xs64(s)>>11)+0.5)*(1.0/9007199254740992.0);
    return (float)(std*sqrt(-2.0*log(u1))*cos(2.0*M_PI*u2));
}
static inline uint16_t f2b(float f){uint32_t u;memcpy(&u,&f,4);u+=0x7FFFu+((u>>16)&1u);return(uint16_t)(u>>16);}

// =========================================================================
// 8. #8 Lazy-Safetensors (Transparent Page-Fault Demand Decompression!)
// Maps 16 MiB PROT_NONE virtual tensor (2048 pages x 8 KiB = 4096 BF16 weights/page)
// SIGSEGV handler intercepts read faults, decodes ONLY that 8 KiB v7 tile in ~us,
// calls mprotect(PROT_READ), and resumes transparently!
// =========================================================================
#define LAZY_PAGES 2048
#define LAZY_W_PER_PAGE 4096 // 8192 bytes = 2 OS 4KB pages!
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
        // Temporarily allow RW to populate page, then lock to PROT_READ!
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

    // Allocate 16 MiB PROT_NONE lazy virtual memory arena!
    g_arena = mmap(NULL, g_arena_bytes, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    struct sigaction sa = {0}, old_sa = {0};
    sa.sa_sigaction = segv_handler;
    sa.sa_flags = SA_SIGINFO;
    sigaction(SIGSEGV, &sa, &old_sa);

    // Sparse MoE/LoRA access: touch ONLY 200 out of 2048 pages (~9.8% of tensor)!
    const uint16_t *virtual_tensor = (const uint16_t *)g_arena;
    int mismatch = 0;
    double t0 = omp_get_wtime();
    for (int k = 0; k < 200; k++) {
        int p = (k * 10 + 3) % LAZY_PAGES;
        // Transparent direct pointer read — triggers page fault ONLY on first touch of page p!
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

// =========================================================================
// 9. #9 3DGS-WebGPU-Pipeline (1,000,000-Splat Scene Top7-3Bit Packer!)
// 1M splats x 14 BF16 attributes (pos3, scale3, rot4, opacity1, sh_dc3) = 28 MB!
// =========================================================================
static void test_3dgs_packer(void) {
    const size_t SPLATS = 1000000;
    const size_t ATTRS = 14; // aligned to 32 weights total
    const size_t N = (SPLATS * ATTRS + 31) & ~(size_t)31;
    uint16_t *gs = aligned_alloc(32, N * 2), *gs_rec = aligned_alloc(32, N * 2);
    uint64_t seed = 0x3D65998877665544ULL;
    for (size_t i = 0; i < N; i++) gs[i] = f2b(rn(&seed, 0.02f));

    uint64_t cnt[256] = {0};
    for (size_t i = 0; i < 262144; i++) cnt[(gs[i] >> 7) & 0xFF]++;
    uint8_t top7[8] = {0}, e2c[256]; memset(e2c, 7, 256);
    for (int k=0; k<7; k++) {
        int b=-1; for(int e=0;e<256;e++) if(e2c[e]==7&&(b<0||cnt[e]>cnt[b]))b=e;
        top7[k]=b; e2c[b]=k;
    }
    for(int i=0;i<7;i++) for(int j=i+1;j<7;j++) if(top7[j]<top7[i]){uint8_t t=top7[i];top7[i]=top7[j];top7[j]=t;}
    memset(e2c,7,256); for(int k=0;k<7;k++) e2c[top7[k]]=k;

    uint8_t *c3 = aligned_alloc(32, (N / 8) * 3 + 64), *sm = aligned_alloc(32, N + 64);
    size_t cap = N / 20 + 4096;
    uint32_t *ei = malloc(cap * 4); uint16_t *ev = malloc(cap * 2);
    size_t ne = 0;

    double t0 = omp_get_wtime();
    for (size_t i = 0; i < N; i += 8) {
        uint32_t p24 = 0;
        for (int k = 0; k < 8; k++) {
            uint8_t c = e2c[(gs[i+k] >> 7) & 0xFF];
            p24 |= ((uint32_t)c) << (3 * k);
            sm[i+k] = ((gs[i+k] >> 8) & 0x80) | (gs[i+k] & 0x7F);
            if (c == 7 && ne < cap) { ei[ne] = (uint32_t)(i+k); ev[ne++] = gs[i+k]; }
        }
        size_t p = (i / 8) * 3;
        c3[p] = p24 & 0xFF; c3[p+1] = (p24 >> 8) & 0xFF; c3[p+2] = (p24 >> 16) & 0xFF;
    }
    double t_enc = omp_get_wtime() - t0;

    // Decode with AVX2 Top7-3Bit
    static const uint8_t shuf_a[32] = {0,1,0,1,0,1,1,2,1,2,1,2,2,0x80,2,0x80, 3,4,3,4,3,4,4,5,4,5,4,5,5,0x80,5,0x80};
    static const uint8_t shuf_b[32] = {6,7,6,7,6,7,7,8,7,8,7,8,8,0x80,8,0x80, 9,10,9,10,9,10,10,11,10,11,10,11,11,0x80,11,0x80};
    __m256i vsa, vsb; memcpy(&vsa, shuf_a, 32); memcpy(&vsb, shuf_b, 32);
    __m256i vmul = _mm256_setr_epi16(128,16,2,64,8,1,32,4, 128,16,2,64,8,1,32,4);
    uint8_t lut8[32]; for(int i=0;i<8;i++) lut8[i]=lut8[i+8]=lut8[i+16]=lut8[i+24]=top7[i];
    __m256i vlut; memcpy(&vlut, lut8, 32);

    double best_dec = 1e9;
    for (int rep = 0; rep < 5; rep++) {
        double td0 = omp_get_wtime();
        #pragma omp parallel
        {
            const __m256i m7 = _mm256_set1_epi16(7), vms = _mm256_set1_epi16(0x80), vmm = _mm256_set1_epi16(0x7F);
            int tid = omp_get_thread_num(), nt = omp_get_num_threads();
            size_t blks = N / 32, b0 = (tid * blks) / nt, b1 = ((tid + 1) * blks) / nt;
            for (size_t b = b0; b < b1; b++) {
                size_t i = b * 32;
                __m256i cb = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)(c3 + b * 12)));
                __m256i i0 = _mm256_and_si256(_mm256_srli_epi16(_mm256_mullo_epi16(_mm256_shuffle_epi8(cb, vsa), vmul), 7), m7);
                __m256i i1 = _mm256_and_si256(_mm256_srli_epi16(_mm256_mullo_epi16(_mm256_shuffle_epi8(cb, vsb), vmul), 7), m7);
                __m256i e0 = _mm256_slli_epi16(_mm256_and_si256(_mm256_shuffle_epi8(vlut, i0), _mm256_set1_epi16(0xFF)), 7);
                __m256i e1 = _mm256_slli_epi16(_mm256_and_si256(_mm256_shuffle_epi8(vlut, i1), _mm256_set1_epi16(0xFF)), 7);
                __m256i sm32 = _mm256_load_si256((const __m256i *)(sm + i));
                __m256i s0 = _mm256_cvtepu8_epi16(_mm256_castsi256_si128(sm32));
                __m256i s1 = _mm256_cvtepu8_epi16(_mm256_extracti128_si256(sm32, 1));
                _mm256_stream_si256((__m256i *)(gs_rec + i),      _mm256_or_si256(_mm256_slli_epi16(_mm256_and_si256(s0, vms), 8), _mm256_or_si256(e0, _mm256_and_si256(s0, vmm))));
                _mm256_stream_si256((__m256i *)(gs_rec + i + 16), _mm256_or_si256(_mm256_slli_epi16(_mm256_and_si256(s1, vms), 8), _mm256_or_si256(e1, _mm256_and_si256(s1, vmm))));
            }
            _mm_sfence();
        }
        for (size_t e = 0; e < ne; e++) gs_rec[ei[e]] = ev[e];
        double td1 = omp_get_wtime();
        if (td1 - td0 < best_dec) best_dec = td1 - td0;
    }

    size_t comp_bytes = (N / 8) * 3 + N + ne * 4 + 32;
    printf("[#9 3DGS-1M-Splats Packer] Raw=%.2f MB -> Top7-3Bit=%.2f MB (%.2f%%) | Enc=%.2f ms | Dec(vmovntdq)=%.2f ms (%.2f GB/s) | memcmp=%s\n",
           (N*2.0)/1e6, comp_bytes/1e6, 100.0*comp_bytes/(N*2.0), t_enc*1000.0, best_dec*1000.0, (N*2.0)/1e9/best_dec,
           memcmp(gs, gs_rec, N*2)==0 ? "OK (0)" : "FAIL");
    free(gs); free(gs_rec); free(c3); free(sm); free(ei); free(ev);
}

int main(void) {
    test_lazy_safetensors();
    test_3dgs_packer();
    return 0;
}
