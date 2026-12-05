// xeno_system.c - two system-level experiments from the research program:
//   A. self-speculative draft acceptance with TRAINED weights (not random noise)
//   B. RoPE-KV AR(2) compression + attention pruning on a real long context (T=32768)
// Usage: xeno_system
// Part III frontier module (see usecases/part3/xeno_common.h).
#include "xeno_common.h"

#define AV 32
#define AD 16

static float rec_w(uint16_t b12, int tier, const uint8_t lut[16]) {
    uint8_t t0 = (b12 >> 8) & 0xF, t1 = (b12 >> 4) & 0xF, t2 = b12 & 0xF, code, mant;
    if (tier == 0) { code = (uint8_t)(((t0 & 7) << 1) | 1); mant = 0x40; }
    else { code = (uint8_t)(((t0 & 7) << 1) | (t1 >> 3)); mant = (uint8_t)(tier == 1 ? (((t1 & 7) << 4) | 8) : (((t1 & 7) << 4) | t2)); }
    uint16_t w = (uint16_t)(((uint16_t)(t0 & 8) << 12) | ((uint16_t)lut[code] << 7) | mant);
    return xeno_bf16_f32(w);
}

// ---------- A. trained model draft acceptance ----------
static void draft_acceptance(void) {
    static float P[AV][AD], W[AV][AD];
    uint64_t s = 0x9E3779B97F4A7C15ULL;
    for (int v = 0; v < AV; v++) for (int d = 0; d < AD; d++) P[v][d] = (float)(sin(0.7*v + 1.3*d) + 0.5*cos(0.3*v*d + d));
    // train a softmax classifier: W x -> token
    for (int step = 0; step < 8000; step++) {
        int v = (int)(s % AV); float x[AD];
        s ^= s>>12; s ^= s<<25; s ^= s>>27;
        for (int d = 0; d < AD; d++) x[d] = P[v][d] + 0.35f * (float)(((s >> (d & 31)) & 0xFFFF) / 32768.0 - 1.0);
        float lg[AV], mx = -1e30f;
        for (int u = 0; u < AV; u++) { double a = 0; for (int d = 0; d < AD; d++) a += W[u][d] * x[d]; lg[u] = (float)a; if (lg[u] > mx) mx = lg[u]; }
        float sum = 0; for (int u = 0; u < AV; u++) { lg[u] = expf(lg[u] - mx); sum += lg[u]; } for (int u = 0; u < AV; u++) lg[u] /= sum;
        for (int u = 0; u < AV; u++) { float g = lg[u] - (u == v ? 1.0f : 0.0f); for (int d = 0; d < AD; d++) W[u][d] -= 0.08f * g * x[d]; }
    }
    // accuracy + peakedness
    int correct = 0; double mean_pmax = 0;
    for (int t = 0; t < 2000; t++) {
        int v = (int)((s >> 3) % AV); s ^= s>>12; s ^= s<<25; s ^= s>>27;
        float x[AD]; for (int d = 0; d < AD; d++) x[d] = P[v][d] + 0.35f * (float)(((s >> (d & 31)) & 0xFFFF) / 32768.0 - 1.0);
        float lg[AV], mx = -1e30f; int best = 0;
        for (int u = 0; u < AV; u++) { double a = 0; for (int d = 0; d < AD; d++) a += W[u][d] * x[d]; lg[u] = (float)a; if (lg[u] > mx) { mx = lg[u]; best = u; } }
        float sum = 0; for (int u = 0; u < AV; u++) { lg[u] = expf(lg[u] - mx); sum += lg[u]; }
        mean_pmax += lg[best] / sum;
        if (best == v) correct++;
    }
    // quantize + Top15 + 12-bit code
    uint16_t bf[AV][AD], b12[AV][AD]; uint64_t cnt[256] = {0};
    for (int u = 0; u < AV; u++) for (int d = 0; d < AD; d++) { bf[u][d] = xeno_f32_bf16(W[u][d]); cnt[(bf[u][d] >> 7) & 0xFF]++; }
    uint8_t top15[16] = {0}, e2c[256]; memset(e2c, 15, 256);
    for (int k = 0; k < 15; k++) { int b = -1; for (int e = 0; e < 256; e++) if (e2c[e] == 15 && (b < 0 || cnt[e] > cnt[b])) b = e; top15[k] = (uint8_t)b; e2c[b] = (uint8_t)k; }
    for (int i = 0; i < 15; i++) for (int j = i + 1; j < 15; j++) if (top15[j] < top15[i]) { uint8_t t = top15[i]; top15[i] = top15[j]; top15[j] = t; }
    memset(e2c, 15, 256); for (int k = 0; k < 15; k++) e2c[top15[k]] = (uint8_t)k;
    for (int u = 0; u < AV; u++) for (int d = 0; d < AD; d++) {
        uint16_t w = bf[u][d]; uint8_t c = e2c[(w >> 7) & 0xFF], sm = (uint8_t)(((w >> 8) & 0x80) | (w & 0x7F));
        b12[u][d] = (uint16_t)(((uint16_t)(sm & 0x80) << 4) | ((uint16_t)c << 7) | (sm & 0x7F));
    }
    int agree[3] = {0, 0, 0};
    for (int t = 0; t < 2000; t++) {
        int v = (int)((s >> 5) % AV); s ^= s>>12; s ^= s<<25; s ^= s>>27;
        float x[AD]; for (int d = 0; d < AD; d++) x[d] = P[v][d] + 0.35f * (float)(((s >> (d & 31)) & 0xFFFF) / 32768.0 - 1.0);
        int ex = 0; { float mx = -1e30f; for (int u = 0; u < AV; u++) { double a = 0; for (int d = 0; d < AD; d++) a += W[u][d] * x[d]; if (a > mx) { mx = (float)a; ex = u; } } }
        for (int tier = 0; tier < 3; tier++) {
            int best = 0; float mx = -1e30f;
            for (int u = 0; u < AV; u++) { double a = 0; for (int d = 0; d < AD; d++) a += (double)rec_w(b12[u][d], tier, top15) * x[d]; if (a > mx) { mx = (float)a; best = u; } }
            if (best == ex) agree[tier]++;
        }
    }
    printf("[SYSTEM A Draft acceptance, trained softmax D=%d V=%d] train_acc=%.1f%% peak_p=%.3f | top-1 agreement vs exact: T0=%.1f%% T1=%.1f%% T2=%.1f%%\n",
           AD, AV, 100.0*correct/2000, mean_pmax/2000, 100.0*agree[0]/2000, 100.0*agree[1]/2000, 100.0*agree[2]/2000);
}

// ---------- B. RoPE-KV + attention pruning at T=32768 ----------
static void rope_attn_long(void) {
    const int T = 32768, D = 64, PAGE = 64, NP = T / PAGE;
    uint16_t *K = malloc((size_t)T * D * 2);
    float base[64]; uint64_t s = 0xDEADBEEFCAFE1234ULL;
    for (int d = 0; d < D; d++) base[d] = (float)(sin(0.3*d) + 0.5*cos(0.11*d));
    for (int t = 0; t < T; t++) for (int j = 0; j < D/2; j++) {
        double th = pow(10000.0, -2.0*j/D), ang = th * t;
        float x = base[2*j] * (float)(1.0 + 0.05*sin(0.01*t + j));
        float y = base[2*j+1] * (float)(1.0 + 0.05*cos(0.01*t + j));
        float ca = (float)cos(ang), sa = (float)sin(ang);
        K[(size_t)t*D+2*j] = xeno_f32_bf16(x*ca - y*sa);
        K[(size_t)t*D+2*j+1] = xeno_f32_bf16(x*sa + y*ca);
    }
    // RoPE AR(2): per pair, c = 2cos(theta)
    size_t n = (size_t)T * D, pad = ((n + 4) / 5) * 5;
    uint8_t *pl[4]; for (int k = 0; k < 4; k++) pl[k] = calloc(pad + 8, 1);
    for (int j = 0; j < D/2; j++) {
        double th = pow(10000.0, -2.0*j/D); float c = (float)(2.0*cos(th));
        for (int p = 0; p < 2; p++) {
            int d = 2*j + p; float x1 = 0, x2 = 0;
            for (int t = 0; t < T; t++) {
                float cur = xeno_bf16_f32(K[(size_t)t*D+d]);
                float pred = (t >= 2) ? (c*x1 - x2) : (t == 1 ? x1 : 0.0f);
                uint32_t u = xeno_f32_u32(cur), up = xeno_f32_u32(pred);
                int32_t diff = (int32_t)((uint32_t)xeno_phi_f32(u) - (uint32_t)xeno_phi_f32(up));
                uint32_t Z = xeno_zz32(diff); size_t i = (size_t)t*D+d;
                pl[0][i] = Z & 0xFF; pl[1][i] = (Z >> 8) & 0xFF; pl[2][i] = (Z >> 16) & 0xFF; pl[3][i] = (Z >> 24) & 0xFF;
                x2 = x1; x1 = cur;
            }
        }
    }
    uint8_t *out = malloc(pad * 8 + 4096), *sc = malloc(pad * 8 + 4096);
    const size_t Tpad = ((T + 4) / 5) * 5;
    uint32_t dsz[64][4]; size_t tot = 0;
    uint8_t *tmp = malloc(Tpad + 8);
    double t0 = xeno_now_sec();
    for (int d = 0; d < D; d++) for (int k = 0; k < 4; k++) {
        for (int t = 0; t < T; t++) tmp[t] = pl[k][(size_t)t*D+d];
        for (int t = T; t < (int)Tpad; t++) tmp[t] = 0;
        dsz[d][k] = (uint32_t)xeno_tans11_comp(tmp, Tpad, out + tot, sc); tot += dsz[d][k];
    }
    double t1 = xeno_now_sec();
    uint8_t *dp[4]; for (int k = 0; k < 4; k++) dp[k] = calloc(pad + 8, 1);
    size_t off = 0;
    for (int d = 0; d < D; d++) for (int k = 0; k < 4; k++) {
        xeno_tans11_decomp(out + off, Tpad, tmp);
        for (int t = 0; t < T; t++) dp[k][(size_t)t*D+d] = tmp[t];
        off += dsz[d][k];
    }
    free(tmp);
    // reconstruct per pair sequentially
    uint16_t *Kr = malloc((size_t)T * D * 2); int ok = 1;
    for (int j = 0; j < D/2; j++) {
        double th = pow(10000.0, -2.0*j/D); float c = (float)(2.0*cos(th));
        for (int p = 0; p < 2; p++) {
            int d = 2*j + p; float x1 = 0, x2 = 0;
            for (int t = 0; t < T; t++) {
                float pred = (t >= 2) ? (c*x1 - x2) : (t == 1 ? x1 : 0.0f);
                size_t i = (size_t)t*D+d;
                uint32_t Z = (uint32_t)dp[0][i] | ((uint32_t)dp[1][i] << 8) | ((uint32_t)dp[2][i] << 16) | ((uint32_t)dp[3][i] << 24);
                int32_t diff = xeno_unzz32(Z); uint32_t up = xeno_f32_u32(pred);
                float rec = xeno_u32_f32(xeno_inv_phi_f32((int32_t)((uint32_t)xeno_phi_f32(up) + (uint32_t)diff)));
                Kr[i] = xeno_f32_bf16(rec); x2 = x1; x1 = rec;
            }
        }
    }
    for (size_t i = 0; i < n; i++) if (Kr[i] != K[i]) { ok = 0; break; }
    double t2 = xeno_now_sec();
    // attention pruning: per page, per dim max exponent
    float Q[64]; for (int d = 0; d < D; d++) Q[d] = (float)(sin(0.7*d) + 0.3*cos(0.2*d));
    // realistic attention sinks/outliers: 4 pages with large values aligned with Q
    for (int p = 0; p < NP; p++) if (p == 7 || p == 23 || p == 41 || p == 58)
        for (int t = 0; t < PAGE; t++) for (int d = 0; d < D; d++) {
            size_t i = (size_t)(p*PAGE+t)*D + d;
            K[i] = xeno_f32_bf16(xeno_bf16_f32(K[i]) + 3.0f * Q[d]);
        }
    uint8_t *ub = calloc((size_t)NP * D, 1);
    for (int p = 0; p < NP; p++) for (int t = 0; t < PAGE; t++) for (int d = 0; d < D; d++) {
        uint8_t e = (uint8_t)((K[(size_t)(p*PAGE+t)*D+d] >> 7) & 0xFF); if (e > ub[p*D+d]) ub[p*D+d] = e;
    }
    float inv = 1.0f / sqrtf((float)D), gmax = -1e30f;
    for (int t = 0; t < T; t++) { double a = 0; for (int d = 0; d < D; d++) a += (double)Q[d] * xeno_bf16_f32(K[(size_t)t*D+d]); float v = (float)(a*inv); if (v > gmax) gmax = v; }
    float thr = gmax - 0.5f; int pruned = 0, falsep = 0;
    for (int p = 0; p < NP; p++) {
        double u = 0; for (int d = 0; d < D; d++) { uint8_t e = ub[p*D+d]; float ku = e < 254 ? xeno_bf16_f32((uint16_t)(e+1) << 7) : 1e30f; u += fabs((double)Q[d]) * ku; }
        u *= inv;
        if (u < thr) { pruned++; for (int t = 0; t < PAGE; t++) { double a = 0; for (int d = 0; d < D; d++) a += (double)Q[d] * xeno_bf16_f32(K[(size_t)(p*PAGE+t)*D+d]); if ((float)(a*inv) >= thr) falsep++; } }
    }
    printf("[SYSTEM B RoPE-KV+Prune T=%d D=%d] KV ratio=%.2f%% (%zu B) | Enc=%.1f MiB/s | memcmp=%s | Pruned=%d/%d pages (%.1f%%) FalsePruned=%d\n",
           T, D, 100.0*tot/(n*2), tot, (n*2.0/1048576.0)/(t1-t0), ok ? "OK" : "FAIL", pruned, NP, 100.0*pruned/NP, falsep);
    (void)t2;
    for (int k = 0; k < 4; k++) free(pl[k]);
    free(K); free(Kr); free(out); free(sc); free(ub);
    for (int k = 0; k < 4; k++) free(dp[k]);
}

int main(void) { draft_acceptance(); rope_attn_long(); return 0; }
