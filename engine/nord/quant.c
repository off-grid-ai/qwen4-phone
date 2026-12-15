// Reference dequantization of gguf formats and activation quantization (mirrors ggml's reference code).
#include "nord.h"
#include "tables.h"
#include <math.h>
#include <string.h>

#if defined(__aarch64__)
float fp16_to_f32(uint16_t h) { __fp16 v; memcpy(&v, &h, 2); return (float)v; }
uint16_t f32_to_fp16(float f) { __fp16 v = (__fp16)f; uint16_t h; memcpy(&h, &v, 2); return h; }
#else
float fp16_to_f32(uint16_t h) {
    uint32_t s = (uint32_t)(h & 0x8000) << 16, e = (h >> 10) & 0x1f, m = h & 0x3ff, u;
    if (e == 0) {
        if (m == 0) u = s;
        else { e = 127 - 15 + 1; while (!(m & 0x400)) { m <<= 1; e--; } m &= 0x3ff; u = s | (e << 23) | (m << 13); }
    } else if (e == 31) u = s | 0x7f800000 | (m << 13);
    else u = s | ((e + 127 - 15) << 23) | (m << 13);
    float f; memcpy(&f, &u, 4); return f;
}
uint16_t f32_to_fp16(float f) {   // round to nearest even (same as F16C / ARM fcvt)
    uint32_t x; memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000; int32_t e = ((x >> 23) & 0xff) - 127 + 15; uint32_t m = x & 0x7fffff;
    if (((x >> 23) & 0xff) == 0xff) return sign | 0x7c00 | (m ? 0x200 : 0);
    if (e >= 31) return sign | 0x7c00;
    if (e <= 0) {
        if (e < -10) return sign;
        m |= 0x800000; int shift = 14 - e; uint32_t hm = m >> shift; uint32_t rem = m & ((1u << shift) - 1), half = 1u << (shift - 1);
        if (rem > half || (rem == half && (hm & 1))) hm++;
        return sign | hm;
    }
    uint32_t hm = m >> 13, rem = m & 0x1fff;
    uint32_t h = sign | (e << 10) | hm;
    if (rem > 0x1000 || (rem == 0x1000 && (hm & 1))) h++;
    return h;
}
#endif

static inline float h2f(const uint8_t *p) { uint16_t h; memcpy(&h, p, 2); return fp16_to_f32(h); }

const float *nord_ple_cb;
void dequant_row(int type, const void *src, float *y, int64_t n) {
    const uint8_t *p = src;
    switch (type) {
    case GT_PLEVQ8: case GT_PLEVQ10: case GT_PLEVQ12: {   // fp16 scale, then n/4 codes (8 bit; 10 bit: 4 codes in 5 bytes; 12 bit: 2 in 3)
        const float d = h2f(p); const uint8_t *q = p + 2; const float *cb = nord_ple_cb;
        for (int64_t i = 0; i < n / 4; i++) {
            uint32_t c;
            if (type == GT_PLEVQ8) c = q[i];
            else if (type == GT_PLEVQ12) { const uint8_t *b = q + (i >> 1) * 3; c = i & 1 ? (b[1] >> 4) | (b[2] << 4) : b[0] | ((b[1] & 15) << 8); }
            else { const uint8_t *b = q + (i >> 2) * 5; int k = (int)(i & 3) * 10; uint64_t v = (uint64_t)b[0] | (uint64_t)b[1] << 8 | (uint64_t)b[2] << 16 | (uint64_t)b[3] << 24 | (uint64_t)b[4] << 32; c = (v >> k) & 1023; }
            const float *e = cb + 4 * c; y[4 * i] = d * e[0]; y[4 * i + 1] = d * e[1]; y[4 * i + 2] = d * e[2]; y[4 * i + 3] = d * e[3];
        }
        return; }
    case GT_F32: memcpy(y, p, n * 4); return;
    case GT_F16: for (int64_t i = 0; i < n; i++) y[i] = h2f(p + 2 * i); return;
    case GT_BF16: for (int64_t i = 0; i < n; i++) { uint16_t h; memcpy(&h, p + 2 * i, 2); y[i] = bf16_to_f32(h); } return;
    case GT_Q8_0:
        for (int64_t b = 0; b < n / 32; b++, p += 34) { float d = h2f(p); for (int j = 0; j < 32; j++) y[b * 32 + j] = d * (int8_t)p[2 + j]; }
        return;
    case GT_Q4_0:
        for (int64_t b = 0; b < n / 32; b++, p += 18) { float d = h2f(p);
            for (int j = 0; j < 16; j++) { y[b * 32 + j] = d * ((p[2 + j] & 15) - 8); y[b * 32 + j + 16] = d * ((p[2 + j] >> 4) - 8); } }
        return;
    case GT_Q4_1:
        for (int64_t b = 0; b < n / 32; b++, p += 20) { float d = h2f(p), m = h2f(p + 2);
            for (int j = 0; j < 16; j++) { y[b * 32 + j] = d * (p[4 + j] & 15) + m; y[b * 32 + j + 16] = d * (p[4 + j] >> 4) + m; } }
        return;
    case GT_IQ4_NL:
        for (int64_t b = 0; b < n / 32; b++, p += 18) { float d = h2f(p);
            for (int j = 0; j < 16; j++) { y[b * 32 + j] = d * kvalues_iq4nl[p[2 + j] & 15]; y[b * 32 + j + 16] = d * kvalues_iq4nl[p[2 + j] >> 4]; } }
        return;
    case GT_IQ2_XXS:
        for (int64_t i = 0; i < n / 256; i++, p += 66) {
            float d = h2f(p); const uint8_t *qs = p + 2;
            for (int ib = 0; ib < 8; ib++) {
                uint32_t a0, a1; memcpy(&a0, qs + 8 * ib, 4); memcpy(&a1, qs + 8 * ib + 4, 4);
                float db = d * (0.5f + (a1 >> 28)) * 0.25f;
                for (int l = 0; l < 4; l++) {
                    const uint8_t *grid = (const uint8_t *)(iq2xxs_grid + ((a0 >> 8 * l) & 255));
                    uint8_t signs = ksigns_iq2xs[(a1 >> 7 * l) & 127];
                    for (int j = 0; j < 8; j++) *y++ = db * grid[j] * (signs & kmask_iq2xs[j] ? -1.f : 1.f);
                }
            }
        }
        return;
    case GT_IQ2_XS:
        for (int64_t i = 0; i < n / 256; i++, p += 74) {
            float d = h2f(p); const uint8_t *qs = p + 2, *sc = p + 66;
            for (int ib = 0; ib < 8; ib++) {
                float db0 = d * (0.5f + (sc[ib] & 15)) * 0.25f, db1 = d * (0.5f + (sc[ib] >> 4)) * 0.25f;
                for (int l = 0; l < 4; l++) {
                    uint16_t q; memcpy(&q, qs + 2 * (4 * ib + l), 2);
                    const uint8_t *grid = (const uint8_t *)(iq2xs_grid + (q & 511));
                    uint8_t signs = ksigns_iq2xs[q >> 9];
                    for (int j = 0; j < 8; j++) *y++ = (l < 2 ? db0 : db1) * grid[j] * (signs & kmask_iq2xs[j] ? -1.f : 1.f);
                }
            }
        }
        return;
    case GT_IQ3_XXS:
        for (int64_t i = 0; i < n / 256; i++, p += 98) {
            float d = h2f(p); const uint8_t *qs = p + 2, *ss = p + 2 + 64;
            for (int ib = 0; ib < 8; ib++) {
                uint32_t a; memcpy(&a, ss + 4 * ib, 4);
                float db = d * (0.5f + (a >> 28)) * 0.5f;
                for (int l = 0; l < 4; l++) {
                    uint8_t signs = ksigns_iq2xs[(a >> 7 * l) & 127];
                    const uint8_t *g1 = (const uint8_t *)(iq3xxs_grid + qs[8 * ib + 2 * l]);
                    const uint8_t *g2 = (const uint8_t *)(iq3xxs_grid + qs[8 * ib + 2 * l + 1]);
                    for (int j = 0; j < 4; j++) {
                        y[j] = db * g1[j] * (signs & kmask_iq2xs[j] ? -1.f : 1.f);
                        y[j + 4] = db * g2[j] * (signs & kmask_iq2xs[j + 4] ? -1.f : 1.f);
                    }
                    y += 8;
                }
            }
        }
        return;
    case GT_IQ3_S:
        for (int64_t i = 0; i < n / 256; i++, p += 110) {
            float d = h2f(p); const uint8_t *qs = p + 2, *qh = p + 66, *sg = p + 74, *sc = p + 106;
            for (int ib = 0; ib < 8; ib++) {
                float db = d * (1 + 2 * ((sc[ib / 2] >> 4 * (ib & 1)) & 15));
                for (int l = 0; l < 4; l++) {
                    const uint8_t *g1 = (const uint8_t *)(iq3s_grid + (qs[8 * ib + 2 * l] | ((qh[ib] << (8 - 2 * l)) & 256)));
                    const uint8_t *g2 = (const uint8_t *)(iq3s_grid + (qs[8 * ib + 2 * l + 1] | ((qh[ib] << (7 - 2 * l)) & 256)));
                    uint8_t s = sg[4 * ib + l];
                    for (int j = 0; j < 4; j++) {
                        y[j] = db * g1[j] * (s & kmask_iq2xs[j] ? -1.f : 1.f);
                        y[j + 4] = db * g2[j] * (s & kmask_iq2xs[j + 4] ? -1.f : 1.f);
                    }
                    y += 8;
                }
            }
        }
        return;
    }
}

static inline int nearest_int(float f) { return (int)lrintf(f); }

void act_quant(int type, const float *x, int K, ActBuf *b) {
    if (type == ACT_F32) { memcpy(b->f, x, K * 4); return; }
    if (type == ACT_Q8) {
        for (int i = 0; i < K / 32; i++) {
            const float *xb = x + 32 * i; float amax = 0;
            for (int j = 0; j < 32; j++) { float a = fabsf(xb[j]); amax = a > amax ? a : amax; }
            float d = amax / 127.f, id = d ? 1.f / d : 0.f;
            int sum = 0;
            for (int j = 0; j < 32; j++) { int v = nearest_int(xb[j] * id); b->q[32 * i + j] = v; sum += v; }
            b->d[i] = fp16_to_f32(f32_to_fp16(d));
            b->s[i] = fp16_to_f32(f32_to_fp16(sum * d));
        }
        return;
    }
    if (type == ACT_Q8B64) {
        for (int i = 0; i < K / 64; i++) {
            const float *xb = x + 64 * i; float amax = 0;
            for (int j = 0; j < 64; j++) { float a = fabsf(xb[j]); amax = a > amax ? a : amax; }
            float d = amax / 127.f, id = d ? 1.f / d : 0.f; int sum = 0;
            for (int j = 0; j < 64; j++) { int v = nearest_int(xb[j] * id); b->q[64 * i + j] = v; sum += v; }
            b->d[i] = d; b->s[i] = d * sum;
        }
        return;
    }
    // ACT_Q8K (block 256)
    for (int i = 0; i < K / 256; i++) {
        const float *xb = x + 256 * i; float max = 0, amax = 0;
        for (int j = 0; j < 256; j++) { float a = fabsf(xb[j]); if (a > amax) { amax = a; max = xb[j]; } }
        if (!amax) { b->d[i] = 0; memset(b->q + 256 * i, 0, 256); continue; }
        float iscale = -127.f / max;
        for (int j = 0; j < 256; j++) { int v = nearest_int(iscale * xb[j]); b->q[256 * i + j] = v > 127 ? 127 : v; }
        b->d[i] = 1.f / iscale;
    }
}
