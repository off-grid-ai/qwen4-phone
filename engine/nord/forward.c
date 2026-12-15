// qwen4exp forward pass for N tokens (1..NORD_MAXT), mirroring llama.cpp src/models/qwen4exp.cpp.
#define _GNU_SOURCE
#include "nord.h"
#if defined(__AVX2__) && !defined(__aarch64__)
#include <immintrin.h>
#endif
int nord_ptr_in_arena(const void *p);
long nord_cold_hits;
static int m_hc_embd_cache;
double nord_gdn_sub[4];   // conv, recurrence, norm (seconds, summed)
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif
#define MAXT NORD_MAXT
static inline float silu(float x) { return x / (1.0f + expf(-x)); }
static inline float sigm(float x) { return 1.0f / (1.0f + expf(-x)); }
static inline float softplus(float x) { return x > 20.0f ? x : log1pf(expf(x)); }
// Vectorized exp (Cody-Waite reduction + degree-6 polynomial, ~1e-7 relative) for silu over long rows.
typedef float vf4 __attribute__((vector_size(16)));
typedef int vi4 __attribute__((vector_size(16)));
static inline vf4 vexp4(vf4 x) {
    vi4 xi; memcpy(&xi, &x, 16);
    const vf4 hi = { 88.0f, 88.0f, 88.0f, 88.0f }, lo = { -87.0f, -87.0f, -87.0f, -87.0f };
    vi4 mh = x > hi, ml = x < lo; vi4 hii, loi; memcpy(&hii, &hi, 16); memcpy(&loi, &lo, 16);
    xi = (xi & ~mh) | (hii & mh); xi = (xi & ~ml) | (loi & ml); memcpy(&x, &xi, 16);
    vf4 t = x * 1.44269504f; vi4 ti; memcpy(&ti, &t, 16);
    vi4 hb = (ti & (vi4){ (int)0x80000000, (int)0x80000000, (int)0x80000000, (int)0x80000000 }) | (vi4){ 0x3f000000, 0x3f000000, 0x3f000000, 0x3f000000 };
    vf4 half; memcpy(&half, &hb, 16);                       // +-0.5 with the sign of t: round to nearest
    vi4 ni = __builtin_convertvector(t + half, vi4); vf4 n = __builtin_convertvector(ni, vf4);
    vf4 r = x - n * 0.693145752f - n * 1.42860677e-6f;
    vf4 p = r * (1.0f / 720) + 1.0f / 120; p = p * r + 1.0f / 24; p = p * r + 1.0f / 6; p = p * r + 0.5f; p = p * r + 1.0f; p = p * r + 1.0f;
    vi4 e = (ni + 127) << 23; vf4 sc; memcpy(&sc, &e, 16);
    return p * sc;
}

// Exact vector sigmoid: a NEON re-implementation of ARM optimized-routines expf (the algorithm bionic's and glibc's expf use),
// bit-identical to the scalar sigm() above for every |x| < 87 (checked exhaustively on the phone over all 2^32 floats);
// groups with any |x| >= 87 or NaN fall back to the scalar call. 5x faster than the libm call per element.
#if defined(__aarch64__)
static const uint64_t EXP2F_T[32] = {0x3ff0000000000000,0x3fefd9b0d3158574,0x3fefb5586cf9890f,0x3fef9301d0125b51,0x3fef72b83c7d517b,0x3fef54873168b9aa,0x3fef387a6e756238,0x3fef1e9df51fdee1,0x3fef06fe0a31b715,0x3feef1a7373aa9cb,0x3feedea64c123422,0x3feece086061892d,0x3feebfdad5362a27,0x3feeb42b569d4f82,0x3feeab07dd485429,0x3feea47eb03a5585,0x3feea09e667f3bcd,0x3fee9f75e8ec5f74,0x3feea11473eb0187,0x3feea589994cce13,0x3feeace5422aa0db,0x3feeb737b0cdc5e5,0x3feec49182a3f090,0x3feed503b23e255d,0x3feee89f995ad3ad,0x3feeff76f2fb5e47,0x3fef199bdd85529c,0x3fef3720dcef9069,0x3fef5818dcfba487,0x3fef7c97337b9b5f,0x3fefa4afa2a490da,0x3fefd0765b6e4540};
static inline float64x2_t vexpd_aor(float64x2_t xd) {
    float64x2_t z = vmulq_f64(vdupq_n_f64(0x1.71547652b82fep+5), xd);
    float64x2_t kd = vrndaq_f64(z); int64x2_t ki = vcvtaq_s64_f64(z);
    float64x2_t r = vsubq_f64(z, kd);
    uint64_t i0 = (uint64_t)vgetq_lane_s64(ki, 0), i1 = (uint64_t)vgetq_lane_s64(ki, 1);
    uint64x2_t t = { EXP2F_T[i0 % 32] + (i0 << 47), EXP2F_T[i1 % 32] + (i1 << 47) };
    float64x2_t zz = vfmaq_f64(vdupq_n_f64(0x1.ebfce50fac4f3p-3 / 1024.0), vdupq_n_f64(0x1.c6af84b912394p-5 / 32768.0), r);
    float64x2_t y = vfmaq_f64(vdupq_n_f64(1.0), vdupq_n_f64(0x1.62e42ff0c52d6p-1 / 32.0), r);
    y = vfmaq_f64(y, zz, vmulq_f64(r, r));
    return vmulq_f64(y, vreinterpretq_f64_u64(t));
}
static inline vf4 vexpf4x(vf4 x) {   // exact expf per lane
    float32x4_t xv; memcpy(&xv, &x, 16);
    if (!(vmaxvq_f32(vabsq_f32(xv)) < 87.0f)) { vf4 o; for (int k = 0; k < 4; k++) o[k] = expf(x[k]); return o; }
    float32x4_t e = vcombine_f32(vcvt_f32_f64(vexpd_aor(vcvt_f64_f32(vget_low_f32(xv)))), vcvt_f32_f64(vexpd_aor(vcvt_high_f64_f32(xv))));
    vf4 o; memcpy(&o, &e, 16); return o;
}
// in place x[i] = expf(x[i] - mx), returning the double sum in index order (identical to the scalar loop)
static inline double vexp_sub_sum(float *x, int n, float mx) {
    double sum = 0; int i = 0; vf4 m4 = { mx, mx, mx, mx };
    for (; i + 4 <= n; i += 4) { vf4 v; memcpy(&v, x + i, 16); v = vexpf4x(v - m4); memcpy(x + i, &v, 16); sum += v[0]; sum += v[1]; sum += v[2]; sum += v[3]; }
    for (; i < n; i++) { x[i] = expf(x[i] - mx); sum += x[i]; }
    return sum;
}
static inline vf4 vsigm4x(vf4 x) {   // exact 1/(1+expf(-x)) per lane
    float32x4_t xv; memcpy(&xv, &x, 16);
    if (!(vmaxvq_f32(vabsq_f32(xv)) < 87.0f)) { vf4 o; for (int k = 0; k < 4; k++) o[k] = sigm(x[k]); return o; }
    float32x4_t n = vnegq_f32(xv);
    float32x4_t e = vcombine_f32(vcvt_f32_f64(vexpd_aor(vcvt_f64_f32(vget_low_f32(n)))), vcvt_f32_f64(vexpd_aor(vcvt_high_f64_f32(n))));
    float32x4_t s = vdivq_f32(vdupq_n_f32(1.0f), vaddq_f32(vdupq_n_f32(1.0f), e));
    vf4 o; memcpy(&o, &s, 16); return o;
}
#define NORD_VSIG 1
#endif
static void silu_rows(float *x, int n) {   // x = silu(x)
    int i = 0;
    for (; i + 4 <= n; i += 4) { vf4 v; memcpy(&v, x + i, 16); v = v / (1.0f + vexp4(-v)); memcpy(x + i, &v, 16); }
    for (; i < n; i++) x[i] = silu(x[i]);
}
static void swiglu_rows(float *g, const float *u, int n) {   // g = silu(g) * u
    int i = 0;
    for (; i + 4 <= n; i += 4) { vf4 v, w; memcpy(&v, g + i, 16); memcpy(&w, u + i, 16); v = v / (1.0f + vexp4(-v)) * w; memcpy(g + i, &v, 16); }
    for (; i < n; i++) g[i] = silu(g[i]) * u[i];
}

static size_t mat_bytes(const Mat *w) {
    return NF_IS_X4(w->fmt) ? w->stride * (w->M / 4) : w->stride * w->M;
}

// ------------------------------------------------------------------ activation sets
typedef struct { ActBuf b[MAXT]; int K; } ActSet;
static void actset_init(ActSet *s, int K) {
    s->K = K;
    for (int i = 0; i < MAXT; i++) {
        s->b[i].K = K; s->b[i].q = aligned_alloc(64, K); s->b[i].d = malloc(K / 32 * 4); s->b[i].s = malloc(K / 32 * 4);
        s->b[i].f = aligned_alloc(64, K * 4);
    }
}
// quantize N rows of x (stride ldx) for consumers of `type`, fill Act; large rows are split across the pool
typedef struct { ActBuf *b; int type; const float *x; int ldx, K, CH; } QCtx;
static void quant_unit(void *vc, int u, int tid) {
    (void)tid; QCtx *c = vc; int nch = c->K / c->CH, n = u / nch, k0 = (u % nch) * c->CH;
    ActBuf *b = &c->b[n]; int bs = c->type == ACT_Q8K ? 256 : c->type == ACT_Q8B64 ? 64 : 32;
    ActBuf sub = { c->CH, b->q + k0, b->d + k0 / bs, b->s + k0 / bs, b->f + k0 };
    act_quant(c->type, c->x + (size_t)n * c->ldx + k0, c->CH, &sub);
}
static void quant_rows_b(ActBuf *bb, int type, const float *x, int ldx, int N, int K, Act *a) {   // N rows into bb[0..N)
    a->type = type; a->K = K; a->N = N; a->src = x; a->ldsrc = ldx;
    if (K >= 4096 && type != ACT_F32) { QCtx c = { bb, type, x, ldx, K, 1024 }; pool_run(quant_unit, &c, N * (K / 1024)); }
    for (int n = 0; n < N; n++) {
        if (!(K >= 4096 && type != ACT_F32)) act_quant(type, x + (size_t)n * ldx, K, &bb[n]);
        a->q[n] = bb[n].q; a->d[n] = bb[n].d; a->s[n] = bb[n].s; a->f[n] = bb[n].f;
    }
}
static void quant_rows(ActSet *s, int type, const float *x, int ldx, int N, int K, Act *a) { quant_rows_b(s->b, type, x, ldx, N, K, a); }

// ------------------------------------------------------------------ fused matmul jobs
typedef struct { const Mat *m; const Act *x; float *y; int ldy; float scale; int rpu, u0, rM; } MMJ;   // rM: rows the CPU does (rest on the GPU)
typedef struct { MMJ *j; int nj; } MMCtx;
static void mm_unit(void *vctx, int u, int tid) {
    (void)tid; MMCtx *c = vctx; int k = 0;
    while (k + 1 < c->nj && c->j[k + 1].u0 <= u) k++;
    MMJ *j = &c->j[k];
    int r0 = (u - j->u0) * j->rpu, r1 = r0 + j->rpu; if (r1 > j->rM) r1 = j->rM;
    mat_mul_rows(j->m, j->x, j->y, j->ldy, j->scale, r0, r1);
}
static void quant_rows(ActSet *s, int type, const float *x, int ldx, int N, int K, Act *a);
static double run_mm(MMJ *j, int nj) {
    int u = 0; double bytes = 0;
    static ActSet alt[4]; static Act alta[4]; int na = 0;   // jobs sharing an Act whose matrix wants another act type
    for (int i = 0; i < nj; i++) {
        int t = mat_act_type(j[i].m);
        if (t == j[i].x->type || !j[i].x->src || na >= 4) continue;
        if (alt[na].K < j[i].x->K) { if (alt[na].K) for (int b = 0; b < MAXT; b++) { free(alt[na].b[b].q); free(alt[na].b[b].d); free(alt[na].b[b].s); free(alt[na].b[b].f); } actset_init(&alt[na], j[i].x->K); }
        quant_rows(&alt[na], t, j[i].x->src, j[i].x->ldsrc, j[i].x->N, j[i].x->K, &alta[na]);
        for (int k = nj - 1; k >= i; k--) if (j[k].x == j[i].x && mat_act_type(j[k].m) == t) j[k].x = &alta[na];
        na++;
    }
    int gt[8]; for (int i = 0; i < nj; i++) { int t = i < 8 ? nord_gpu_start(j[i].m, j[i].x, j[i].y, j[i].ldy, j[i].scale, &j[i].rM) : (j[i].rM = j[i].m->M, -1); if (i < 8 && t < 0) t = nord_dsp_start(j[i].m, j[i].x, j[i].y, j[i].ldy, j[i].scale, &j[i].rM); if (i < 8) gt[i] = t; }
    for (int i = 0; i < nj; i++) {
        size_t rb = mat_bytes(j[i].m) / j[i].m->M;
        int rpu = (int)(32768 / rb); rpu = rpu < 4 ? 4 : rpu & ~3;
        static int mu = 0; if (!mu) mu = getenv("NORD_MINU") ? atoi(getenv("NORD_MINU")) : 2; int minu = mu * pool_nthreads();   // small matrices: enough units that 3x-slower A55s do not leave a tail
        int cap = ((j[i].m->M / minu) + 3) & ~3; if (cap < 4) cap = 4;
        if (rpu > cap) rpu = cap;
        j[i].rpu = rpu; j[i].u0 = u; u += (j[i].rM + rpu - 1) / rpu;
        bytes += mat_bytes(j[i].m);
    }
    MMCtx c = { j, nj };
    pool_run(mm_unit, &c, u);
    for (int i = 0; i < nj && i < 8; i++) { if (gt[i] == 1000) nord_dsp_wait(gt[i]); else nord_gpu_wait(gt[i]); }
    return bytes;
}

// ------------------------------------------------------------------ work buffers
typedef struct {
    int init;
    float *res, *xn, *lo, *gate, *mixed, *inject, *blk, *qkvz, *ba, *conv, *gdn_o, *q, *k, *v, *att, *rlog, *sh_g, *sh_u, *sh_o,
          *e_g, *e_u, *e_o, *ple_emb, *ple_key, *ple_val, *tmp;
    ActSet a_big, a_mid, a_lo, a_ff, a_k, a_shh;
    ActBuf ffk[8 * MAXT];   // expert down-projection activations, one per (expert, token) slot
} Work;
static Work W;
double nord_uexp, nord_ffn_calls;   // distinct experts read per layer call (profiling)

static void work_init(const Model *m) {
    if (W.init) return;
    int E = m->n_embd, HE = m->hc * E;
#define A(n) aligned_alloc(64, ((size_t)(n) * 4 + 63) & ~(size_t)63)
    W.res = A(MAXT * HE); W.xn = A(MAXT * HE); W.lo = A(MAXT * 512); W.gate = A(MAXT * HE); W.mixed = A(MAXT * E);
    W.inject = A(MAXT * 8); W.blk = A(MAXT * E); W.qkvz = A(MAXT * 12288); W.ba = A(MAXT * 64); W.conv = A(MAXT * 8192);
    W.gdn_o = A(MAXT * 4096); W.q = A(MAXT * 8192); W.k = A(MAXT * 512); W.v = A(MAXT * 512); W.att = A(MAXT * 4096);
    W.rlog = A(MAXT * 512); W.sh_g = A(MAXT * 512); W.sh_u = A(MAXT * 512); W.sh_o = A(MAXT * E);
    W.e_g = A(8 * MAXT * 512); W.e_u = A(8 * MAXT * 512); W.e_o = A((size_t)8 * MAXT * E);   // [slot][FF], [slot][E]
    W.ple_emb = A(MAXT * 2048); W.ple_key = A(MAXT * HE); W.ple_val = A(MAXT * E); W.tmp = A(MAXT * HE);
    actset_init(&W.a_big, HE); actset_init(&W.a_mid, 4096); actset_init(&W.a_lo, 512); actset_init(&W.a_ff, E); actset_init(&W.a_k, E);
    for (int i = 0; i < 8 * MAXT; i++) { ActBuf *b = &W.ffk[i]; b->K = 512; b->q = aligned_alloc(64, 512); b->d = malloc(512 / 32 * 4); b->s = malloc(512 / 32 * 4); b->f = aligned_alloc(64, 512 * 4); }
    actset_init(&W.a_shh, 512);
    W.init = 1;
}

// ------------------------------------------------------------------ state
State *state_new(const Model *m, int max_ctx) {
    State *s = calloc(1, sizeof *s);
    s->max_ctx = max_ctx;
    int nl = 0, na = 0;
    s->lin_idx = calloc(m->n_layer, sizeof(int)); s->attn_idx = calloc(m->n_layer, sizeof(int));
    for (int i = 0; i < m->n_layer; i++) { if (m->L[i].recurrent) s->lin_idx[i] = nl++; else s->attn_idx[i] = na++; }
    int S = m->ssm_d_state, conv_dim = 2 * m->ssm_n_group * S + m->ssm_dt_rank * S;
    s->gdn_state = calloc((size_t)nl * m->ssm_dt_rank * S * S, 4);
    s->conv_state = calloc((size_t)nl * (m->ssm_d_conv - 1) * conv_dim, 4);
    s->ple_state = calloc((size_t)(m->ple_conv_k - 1) * m->ple_ngram * m->hc * m->n_embd, 4);
    s->tok_hist = calloc(max_ctx + MAXT, sizeof(int));
    size_t kvn = (size_t)na * max_ctx * m->n_head_kv * m->head_dim;
    s->kc = calloc(kvn, 2); s->vc = calloc(kvn, 2);
    if (m->qsa && na) {   // QSA indexer keys, like the KV: calloc'd, pages touched as the context grows (~3.2 KB/token)
        s->ik = calloc((size_t)na * max_ctx * m->idx_dim, 2);
        s->ikp = calloc((size_t)na * (max_ctx / m->qsa + 1) * m->idx_dim, 2);
    }
    s->n_lin = nl;
    s->gdn_buf = calloc((size_t)2 * nl * NORD_MAXV * (conv_dim + 2 * m->ssm_dt_rank), 4);   // spec passes only (N <= NORD_MAXV)
    s->conv_save = calloc((size_t)nl * (m->ssm_d_conv - 1) * conv_dim, 4);
    s->conv_in = calloc((size_t)nl * NORD_MAXV * conv_dim, 4);
    int HE = m->hc * m->n_embd, hist = (m->ple_conv_k - 1) * m->ple_ngram;
    s->ple_save = calloc((size_t)hist * HE, 4); s->ple_norm = calloc((size_t)MAXT * HE, 4);
    s->h_out = calloc((size_t)MAXT * HE, 4);
    return s;
}
void state_reset(const Model *m, State *s) {
    int nl = 0, na = 0;
    for (int i = 0; i < m->n_layer; i++) { if (m->L[i].recurrent) nl++; else na++; }
    int S = m->ssm_d_state, conv_dim = 2 * m->ssm_n_group * S + m->ssm_dt_rank * S;
    memset(s->gdn_state, 0, (size_t)nl * m->ssm_dt_rank * S * S * 4);
    memset(s->conv_state, 0, (size_t)nl * (m->ssm_d_conv - 1) * conv_dim * 4);
    memset(s->ple_state, 0, (size_t)(m->ple_conv_k - 1) * m->ple_ngram * m->hc * m->n_embd * 4);
    s->n_past = 0; s->pending = 0; s->spec = 0;
}

// after a spec forward of N tokens, keep the first a (1 <= a <= N)
void spec_commit(const Model *m, State *st, int a) {
    const int S = m->ssm_d_state, conv_dim = 2 * m->ssm_n_group * S + m->ssm_dt_rank * S, KC = m->ssm_d_conv;
    const int N = st->spec_N, H = KC - 1;
    for (int li = 0; li < st->n_lin; li++) {   // conv state = last KC-1 rows of (saved state ++ inputs[0..a))
        float *cs = st->conv_state + (size_t)li * H * conv_dim, *sv = st->conv_save + (size_t)li * H * conv_dim;
        const float *in = st->conv_in + (size_t)li * NORD_MAXV * conv_dim;
        for (int r = 0; r < H; r++) { int src = a + r; memcpy(cs + (size_t)r * conv_dim, src < H ? sv + (size_t)src * conv_dim : in + (size_t)(src - H) * conv_dim, conv_dim * 4); }
    }
    if (m->ple_tab) {
        int HE = m->hc * m->n_embd, hist = (m->ple_conv_k - 1) * m->ple_ngram;
        for (int r = 0; r < hist; r++) { int src = a + r; memcpy(st->ple_state + (size_t)r * HE, src < hist ? st->ple_save + (size_t)src * HE : st->ple_norm + (size_t)(src - hist) * HE, HE * 4); }
    }
    st->n_past = st->n_past - N + a;
    st->pending = a; st->cur_buf ^= 1;   // the gdn rows of this pass are applied at the start of the next one
}

// ------------------------------------------------------------------ small ops
static float rms_scale(const float *x, int n, float eps) {
    double sum = 0; for (int i = 0; i < n; i++) sum += (double)(x[i] * x[i]);
    return 1.0f / sqrtf((float)(sum / n) + eps);
}

// hyper-connection pre-mix: res [N][hc*E] -> mixed [N][E], inject [N][hc]
typedef struct { const Model *m; const float *res, *normw; float *mixed; int N, qtype; const Mat *up; const Act *b; float *cres; const float *cblk, *cinj; } HcCtx;
// per (token, stream): rms norm * w, then quantize that stream straight into the down-projection activation
static void hc_norm_unit(void *vc, int u, int tid) {
    (void)tid; HcCtx *c = vc; const int E = c->m->n_embd, HE = c->m->hc * E, n = u / c->m->hc, ch = u % c->m->hc;
    const float *x = c->res + (size_t)n * HE + ch * E; float *o = W.xn + (size_t)n * HE + ch * E;
    if (c->cblk) {   // the previous block's hc_combine for this (token, stream), fused here: same expression as hc_combine
        float w = 2.0f * sigm(c->cinj[n * c->m->hc + ch]);
        float *r = c->cres + (size_t)n * HE + ch * E; const float *b = c->cblk + (size_t)n * E;
        for (int i = 0; i < E; i++) r[i] += b[i] * w;
    }
    float sc = rms_scale(x, E, c->m->eps);
    for (int i = 0; i < E; i++) o[i] = (x[i] * sc) * c->normw[ch * E + i];
    if (c->qtype != ACT_F32) {
        ActBuf *b = &W.a_big.b[n]; int bs = c->qtype == ACT_Q8K ? 256 : c->qtype == ACT_Q8B64 ? 64 : 32;
        ActBuf sub = { E, b->q + ch * E, b->d + ch * E / bs, b->s + ch * E / bs, b->f + ch * E };
        act_quant(c->qtype, o, E, &sub);
    }
}
// per 64-wide slice of E: the up-projection rows of all hc streams for that slice, then the sigmoid-gated mean
static int HC_CH = 64, nord_hc_scalar;   // NORD_HCCH: columns per hc_post unit (more units = less tail from the slow cores)
static void hc_post_unit(void *vc, int u, int tid) {
    (void)tid; HcCtx *c = vc; const int E = c->m->n_embd, hc = c->m->hc, HE = hc * E;
    const int i0 = u * HC_CH;
    for (int k = 0; k < hc; k++) mat_mul_rows(c->up, c->b, W.gate, HE, 1.0f, k * E + i0, k * E + i0 + HC_CH);
    for (int n = 0; n < c->N; n++) {
        const float *xn = W.xn + (size_t)n * HE, *g = W.gate + (size_t)n * HE; float *o = c->mixed + (size_t)n * E;
        int i = i0;
#ifdef NORD_VSIG
        if (!nord_hc_scalar)
            for (; i + 4 <= i0 + HC_CH; i += 4) {   // same expression and order as the scalar loop, 4 lanes
                vf4 x0, g0; memcpy(&x0, xn + i, 16); memcpy(&g0, g + i, 16);
                vf4 s = x0 * vsigm4x(g0);
                for (int k = 1; k < hc; k++) { vf4 xk, gk; memcpy(&xk, xn + k * E + i, 16); memcpy(&gk, g + k * E + i, 16); s += xk * vsigm4x(gk); }
                s = s * (1.0f / hc); memcpy(o + i, &s, 16);
            }
#endif
        for (; i < i0 + HC_CH; i++) {
            float s = xn[i] * sigm(g[i]);
            for (int k = 1; k < hc; k++) s += xn[k * E + i] * sigm(g[k * E + i]);
            o[i] = s * (1.0f / hc);
        }
    }
}
double nord_hc_sub[5];   // NORD_PROF: hc_mix norm, down mm, silu+quant, post (up+mix), calls
static void hc_mix_c(const Model *m, int N, const float *res, const float *normw, const Mat *down, const Mat *up, int has_inject,
                   float *mixed, float *inject, const float *cblk) {   // cblk: apply hc_combine(res, cblk, inject) first, per unit
    const int E = m->n_embd, hc = m->hc, HE = hc * E, lr = m->hc_lr;
    HcCtx hcx = { m, res, normw, mixed, N, mat_act_type(down), up, NULL, (float *)res, cblk, inject };
    { static int init; if (!init) { init = 1; if (getenv("NORD_HCCH")) HC_CH = atoi(getenv("NORD_HCCH")); nord_hc_scalar = getenv("NORD_VSIG_OFF") != NULL; } }
    double h0 = now_sec();
    pool_run(hc_norm_unit, &hcx, N * hc);
    double h1 = now_sec(); nord_hc_sub[0] += h1 - h0;
    Act a = { 0 }; a.type = hcx.qtype; a.K = HE; a.N = N;
    for (int n = 0; n < N; n++) { ActBuf *b = &W.a_big.b[n]; a.q[n] = b->q; a.d[n] = b->d; a.s[n] = b->s; a.f[n] = hcx.qtype == ACT_F32 ? W.xn + (size_t)n * HE : b->f; }
    MMJ j1 = { down, &a, W.lo, 512, 1.0f / hc };
    prof_bytes[P_HC] += run_mm(&j1, 1);
    double h2 = now_sec(); nord_hc_sub[1] += h2 - h1;
    for (int n = 0; n < N; n++) {
        float *lo = W.lo + n * 512;
        if (has_inject) for (int c = 0; c < hc; c++) inject[n * hc + c] = lo[lr + c];
        silu_rows(lo, lr);
    }
    Act b; quant_rows(&W.a_lo, mat_act_type(up), W.lo, 512, N, lr, &b);
    hcx.b = &b;
    double h3 = now_sec(); nord_hc_sub[2] += h3 - h2;
    pool_run(hc_post_unit, &hcx, E / HC_CH);
    nord_hc_sub[3] += now_sec() - h3; nord_hc_sub[4] += 1;
    prof_bytes[P_HC] += mat_bytes(up);
}
static void hc_mix(const Model *m, int N, const float *res, const float *normw, const Mat *down, const Mat *up, int has_inject, float *mixed, float *inject) {
    hc_mix_c(m, N, res, normw, down, up, has_inject, mixed, inject, NULL);
}
static int hc_fuse = -1;   // NORD_HCFUSE=0 turns the combine fusion off
static void hc_combine(const Model *m, int N, float *res, const float *blk, const float *inject) {
    const int E = m->n_embd, hc = m->hc;
    for (int n = 0; n < N; n++)
        for (int c = 0; c < hc; c++) {
            float w = 2.0f * sigm(inject[n * hc + c]);
            float *r = res + (size_t)n * hc * E + c * E; const float *b = blk + (size_t)n * E;
            for (int i = 0; i < E; i++) r[i] += b[i] * w;
        }
}

// ------------------------------------------------------------------ gated delta net (parallel over v-heads)
// Speculative verification: in spec mode the state is read but not written; the accepted prefix is applied lazily
// at the start of the next pass (`pend`), so the 60 MB of fp32 state is read+written once per pass, as in plain decode.
typedef float v4f __attribute__((vector_size(16)));
static inline float hsum4(v4f a) { return (a[0] + a[1]) + (a[2] + a[3]); }
// one delta-rule step on a state row: s *= eg; s += (v - s.k) * beta * k; returns s.q (if q)
static inline float gdn_step(float *restrict s, const float *restrict k, float v, float eg, float beta, const float *restrict q, int S) {
    v4f a0 = { 0 }, a1 = a0, a2 = a0, a3 = a0;
    for (int i = 0; i < S; i += 16) {
        v4f s0, s1, s2, s3, k0, k1, k2, k3;
        memcpy(&s0, s + i, 16); memcpy(&s1, s + i + 4, 16); memcpy(&s2, s + i + 8, 16); memcpy(&s3, s + i + 12, 16);
        memcpy(&k0, k + i, 16); memcpy(&k1, k + i + 4, 16); memcpy(&k2, k + i + 8, 16); memcpy(&k3, k + i + 12, 16);
        s0 *= eg; s1 *= eg; s2 *= eg; s3 *= eg;
        a0 += s0 * k0; a1 += s1 * k1; a2 += s2 * k2; a3 += s3 * k3;
        memcpy(s + i, &s0, 16); memcpy(s + i + 4, &s1, 16); memcpy(s + i + 8, &s2, 16); memcpy(s + i + 12, &s3, 16);
    }
    float delta = (v - hsum4((a0 + a1) + (a2 + a3))) * beta;
    v4f o0 = { 0 }, o1 = o0, o2 = o0, o3 = o0;
    for (int i = 0; i < S; i += 16) {
        v4f s0, s1, s2, s3, k0, k1, k2, k3;
        memcpy(&s0, s + i, 16); memcpy(&s1, s + i + 4, 16); memcpy(&s2, s + i + 8, 16); memcpy(&s3, s + i + 12, 16);
        memcpy(&k0, k + i, 16); memcpy(&k1, k + i + 4, 16); memcpy(&k2, k + i + 8, 16); memcpy(&k3, k + i + 12, 16);
        s0 += delta * k0; s1 += delta * k1; s2 += delta * k2; s3 += delta * k3;
        memcpy(s + i, &s0, 16); memcpy(s + i + 4, &s1, 16); memcpy(s + i + 8, &s2, 16); memcpy(s + i + 12, &s3, 16);
        if (q) { v4f q0, q1, q2, q3; memcpy(&q0, q + i, 16); memcpy(&q1, q + i + 4, 16); memcpy(&q2, q + i + 8, 16); memcpy(&q3, q + i + 12, 16);
                 o0 += s0 * q0; o1 += s1 * q1; o2 += s2 * q2; o3 += s3 * q3; }
    }
    return q ? hsum4((o0 + o1) + (o2 + o3)) : 0.f;
}
// four state rows (same head) at once: k and q are loaded once per 4 rows. Uses s'.q = eg*(s.q) + delta*(k.q)
// so a step is one dot pass (s.k, s.q) and one update pass (s = eg*s + delta*k).
static inline void gdn_step4(float *restrict *s, const float *restrict k, const float *v, float eg, float beta,
                             const float *restrict q, float kq, int S, float *o) {
    v4f ak[4] = { { 0 } }, aq[4] = { { 0 } };
    for (int i = 0; i < S; i += 4) {
        v4f kk, qq = { 0 }; memcpy(&kk, k + i, 16); if (q) memcpy(&qq, q + i, 16);
        for (int r = 0; r < 4; r++) { v4f x; memcpy(&x, s[r] + i, 16); ak[r] += x * kk; aq[r] += x * qq; }
    }
    float d[4];
    for (int r = 0; r < 4; r++) { d[r] = (v[r] - eg * hsum4(ak[r])) * beta; if (o) o[r] = eg * hsum4(aq[r]) + d[r] * kq; }
    for (int i = 0; i < S; i += 4) {
        v4f kk; memcpy(&kk, k + i, 16);
        for (int r = 0; r < 4; r++) { v4f x; memcpy(&x, s[r] + i, 16); x = x * eg + kk * d[r]; memcpy(s[r] + i, &x, 16); }
    }
}
typedef struct { const Model *m; float *state; int N; float *conv; float *ba; const float *dt, *A; float *out; const float *z; int ldz; const float *nw;
                 int spec; const float *pend; int np; } GdnCtx;
enum { GDN_JB = 4 };   // state rows split into GDN_JB blocks per head (rows are independent), so 6 mixed cores balance
static void gdn_norm_unit(void *vc, int u, int tid) {   // gated rms norm with sigmoid(z), one (token, head)
    (void)tid; GdnCtx *c = vc; const Model *m = c->m; const int S = m->ssm_d_state, Hv = m->ssm_dt_rank, t = u / Hv, h = u % Hv;
    float *o = c->out + (size_t)t * Hv * S + h * S;
    const float *z = c->z + (size_t)t * c->ldz + h * S;
    float sc = rms_scale(o, S, m->eps);
    int i = 0;
#ifdef NORD_VSIG
    if (!nord_hc_scalar) for (; i + 4 <= S; i += 4) { vf4 a, w, zz; memcpy(&a, o + i, 16); memcpy(&w, c->nw + i, 16); memcpy(&zz, z + i, 16); a = (a * sc) * w * vsigm4x(zz); memcpy(o + i, &a, 16); }
#endif
    for (; i < S; i++) o[i] = (o[i] * sc) * c->nw[i] * sigm(z[i]);
}
static void gdn_unit(void *vc, int u, int tid) {
    (void)tid; GdnCtx *c = vc; const Model *m = c->m; const int h = u / GDN_JB, jb = u % GDN_JB;
    const int S = m->ssm_d_state, Hk = m->ssm_n_group, Hv = m->ssm_dt_rank, conv_dim = 2 * Hk * S + Hv * S, RB = conv_dim + 2 * Hv;
    const int hk = h % Hk; const float scale = 1.0f / sqrtf((float)S);
    float *st = c->state + (size_t)h * S * S;
    float pbeta[MAXT], peg[MAXT], nbeta[MAXT], neg[MAXT], tmp[4 * 256];
    for (int t = 0; t < c->np; t++) {
        const float *ba = c->pend + (size_t)t * RB + conv_dim;
        pbeta[t] = sigm(ba[h]); peg[t] = expf(softplus(ba[Hv + h] + c->dt[h]) * c->A[h]);
    }
    for (int t = 0; t < c->N; t++) {
        nbeta[t] = sigm(c->ba[t * 2 * Hv + h]); neg[t] = expf(softplus(c->ba[t * 2 * Hv + Hv + h] + c->dt[h]) * c->A[h]);
    }
    float kq[MAXT];
    for (int t = 0; t < c->N; t++) {
        const float *row = c->conv + (size_t)t * conv_dim; const float *q = row + hk * S, *k = row + Hk * S + hk * S;
        float sum = 0; for (int i = 0; i < S; i++) sum += k[i] * q[i]; kq[t] = sum;
    }
    static int g4 = -1; if (g4 < 0) g4 = getenv("NORD_GDN4") != NULL; if (!g4) goto old;
    for (int j = jb * (S / GDN_JB); j < (jb + 1) * (S / GDN_JB); j += 4) {
        float *s4[4]; for (int r = 0; r < 4; r++) s4[r] = st + (size_t)(j + r) * S;
        for (int t = 0; t < c->np; t++) {
            const float *row = c->pend + (size_t)t * RB;
            const float *k = row + Hk * S + hk * S, *v = row + 2 * Hk * S + h * S;
            gdn_step4(s4, k, v + j, peg[t], pbeta[t], NULL, 0, S, NULL);
        }
        float *w4[4];
        if (c->spec) { for (int r = 0; r < 4; r++) { memcpy(tmp + r * S, s4[r], S * 4); w4[r] = tmp + r * S; } }
        else for (int r = 0; r < 4; r++) w4[r] = s4[r];
        for (int t = 0; t < c->N; t++) {
            const float *row = c->conv + (size_t)t * conv_dim;
            const float *q = row + hk * S, *k = row + Hk * S + hk * S, *v = row + 2 * Hk * S + h * S;
            float o[4]; gdn_step4(w4, k, v + j, neg[t], nbeta[t], q, kq[t], S, o);
            for (int r = 0; r < 4; r++) c->out[(size_t)t * Hv * S + h * S + j + r] = o[r] * scale;
        }
    }
    return;
old:
    for (int j = jb * (S / GDN_JB); j < (jb + 1) * (S / GDN_JB); j++) {
        float *s = st + (size_t)j * S;
        for (int t = 0; t < c->np; t++) {
            const float *row = c->pend + (size_t)t * RB;
            const float *k = row + Hk * S + hk * S, *v = row + 2 * Hk * S + h * S;
            gdn_step(s, k, v[j], peg[t], pbeta[t], NULL, S);
        }
        float *w = s;
        if (c->spec) { memcpy(tmp, s, S * 4); w = tmp; }
        for (int t = 0; t < c->N; t++) {
            const float *row = c->conv + (size_t)t * conv_dim;
            const float *q = row + hk * S, *k = row + Hk * S + hk * S, *v = row + 2 * Hk * S + h * S;
            c->out[(size_t)t * Hv * S + h * S + j] = gdn_step(w, k, v[j], neg[t], nbeta[t], q, S) * scale;
        }
    }
}

// ---------------------------------------------------------------- chunked GDN (NORD_GDNC=1)
// The delta-rule recurrence over T = np (pending) + N tokens in closed form, per state row s (length S):
//   s_t = g_t s_{t-1} + d_t k_t,  d_t = b_t (v_t - g_t s_{t-1}.k_t),  o_t = s_t.q_t
//   s_t = G_t s0 + sum_{u<=t} c_{u,t} d_u k_u   with G_t = g_1..g_t, c_{u,t} = g_{u+1}..g_t
// so a row needs only P_t = s0.k_t and R_t = s0.q_t (two small GEMMs against the head's K/Q), a scalar recurrence over
// the head's Gram matrices KK / KQ, and one final write of s_W (W = np in a speculative pass, else T). The state row is
// read twice and written once per pass instead of twice per token. Float order differs from gdn_step (last bits).
enum { GT_MAX = 2 * NORD_MAXV };   // pending (<= NORD_MAXV) + one sub-chunk (<= NORD_MAXV)
typedef struct { float kk[GT_MAX][GT_MAX], kq[GT_MAX][GT_MAX], g[GT_MAX], b[GT_MAX], G[GT_MAX + 1], c[GT_MAX][GT_MAX + 1];
                 const float *k[GT_MAX], *q[GT_MAX], *v[GT_MAX]; } GdnHead;
static GdnHead gdn_heads[64];
static void gdn_gram_unit(void *vc, int h, int tid) {
    (void)tid; GdnCtx *c = vc; const Model *m = c->m;
    const int S = m->ssm_d_state, Hk = m->ssm_n_group, Hv = m->ssm_dt_rank, conv_dim = 2 * Hk * S + Hv * S, RB = conv_dim + 2 * Hv;
    const int hk = h % Hk, T = c->np + c->N; GdnHead *H = &gdn_heads[h];
    for (int t = 0; t < T; t++) {
        const float *row, *ba;
        if (t < c->np) { row = c->pend + (size_t)t * RB; ba = row + conv_dim; H->q[t] = NULL;
                         H->b[t] = sigm(ba[h]); H->g[t] = expf(softplus(ba[Hv + h] + c->dt[h]) * c->A[h]); }
        else { int tn = t - c->np; row = c->conv + (size_t)tn * conv_dim; ba = c->ba + tn * 2 * Hv; H->q[t] = row + hk * S;
               H->b[t] = sigm(ba[h]); H->g[t] = expf(softplus(ba[Hv + h] + c->dt[h]) * c->A[h]); }
        H->k[t] = row + Hk * S + hk * S; H->v[t] = row + 2 * Hk * S + h * S;
    }
    for (int t = 0; t < T; t++) for (int u = 0; u <= t; u++) {
        const float *a = H->k[u], *k = H->k[t], *q = H->q[t]; v4f s0 = { 0 }, s1 = { 0 };
        for (int i = 0; i < S; i += 4) { v4f x, y; memcpy(&x, a + i, 16); memcpy(&y, k + i, 16); s0 += x * y;
                                         if (q) { memcpy(&y, q + i, 16); s1 += x * y; } }
        H->kk[u][t] = hsum4(s0); H->kq[u][t] = q ? hsum4(s1) : 0;
    }
    H->G[0] = 1; for (int t = 0; t < T; t++) H->G[t + 1] = H->G[t] * H->g[t];
    for (int u = 0; u < T; u++) { H->c[u][u + 1] = 1; for (int t = u + 1; t < T; t++) H->c[u][t + 1] = H->c[u][t] * H->g[t]; }
    // c[u][t+1] = product g_{u+1..t} (0-based tokens): weight of d_u k_u in the state after token t
}
static void gdn_chunk_unit(void *vc, int u0, int tid) {
    (void)tid; GdnCtx *c = vc; const Model *m = c->m; const int S = m->ssm_d_state, Hv = m->ssm_dt_rank;
    const int h = u0 / GDN_JB, jb = u0 % GDN_JB, T = c->np + c->N, W = c->spec ? c->np : T;
    const GdnHead *H = &gdn_heads[h]; const float scale = 1.0f / sqrtf((float)S);
    float *st = c->state + (size_t)h * S * S;
    for (int j = jb * (S / GDN_JB); j < (jb + 1) * (S / GDN_JB); j += 4) {
        float *s[4]; for (int r = 0; r < 4; r++) s[r] = st + (size_t)(j + r) * S;
        float P[4][GT_MAX], R[4][GT_MAX];
        for (int t0 = 0; t0 < T; t0 += 4) {   // P = s0 . k_t, R = s0 . q_t: 4 rows x 4 tokens per sweep
            int nt = T - t0 < 4 ? T - t0 : 4;
            v4f ak[4][4] = { { { 0 } } }, aq[4][4] = { { { 0 } } };
            for (int i = 0; i < S; i += 4) {
                v4f x[4]; for (int r = 0; r < 4; r++) memcpy(&x[r], s[r] + i, 16);
                for (int tt = 0; tt < nt; tt++) {
                    v4f kk; memcpy(&kk, H->k[t0 + tt] + i, 16);
                    for (int r = 0; r < 4; r++) ak[r][tt] += x[r] * kk;
                    if (H->q[t0 + tt]) { v4f qq; memcpy(&qq, H->q[t0 + tt] + i, 16); for (int r = 0; r < 4; r++) aq[r][tt] += x[r] * qq; }
                }
            }
            for (int r = 0; r < 4; r++) for (int tt = 0; tt < nt; tt++) { P[r][t0 + tt] = hsum4(ak[r][tt]); R[r][t0 + tt] = hsum4(aq[r][tt]); }
        }
        float d[4][GT_MAX];
        for (int r = 0; r < 4; r++)
            for (int t = 0; t < T; t++) {
                float sk = H->G[t] * P[r][t];   // s_{t-1} . k_t
                for (int u = 0; u < t; u++) sk += H->c[u][t] * d[r][u] * H->kk[u][t];
                d[r][t] = H->b[t] * (H->v[t][j + r] - H->g[t] * sk);
                if (t >= c->np) {
                    float o = H->G[t + 1] * R[r][t];
                    for (int u = 0; u <= t; u++) o += H->c[u][t + 1] * d[r][u] * H->kq[u][t];
                    c->out[(size_t)(t - c->np) * Hv * S + h * S + j + r] = o * scale;
                }
            }
        if (W == 0) continue;
        float cw[4][GT_MAX];
        for (int r = 0; r < 4; r++) for (int u = 0; u < W; u++) cw[r][u] = H->c[u][W] * d[r][u];
        const float GW = H->G[W];
        for (int i = 0; i < S; i += 4) {
            v4f x[4]; for (int r = 0; r < 4; r++) { memcpy(&x[r], s[r] + i, 16); x[r] *= GW; }
            for (int u = 0; u < W; u++) { v4f kk; memcpy(&kk, H->k[u] + i, 16); for (int r = 0; r < 4; r++) x[r] += kk * cw[r][u]; }
            for (int r = 0; r < 4; r++) memcpy(s[r] + i, &x[r], 16);
        }
    }
}

typedef struct { const Model *m; const Layer *L; float *cs; int N; } ConvCtx;
static void conv_unit(void *vc, int u, int tid) {   // one head-sized slice of channels, all tokens (sequential in time)
    (void)tid; ConvCtx *c = vc; const Model *m = c->m;
    const int S = m->ssm_d_state, Hk = m->ssm_n_group, Hv = m->ssm_dt_rank, conv_dim = 2 * Hk * S + Hv * S, KC = m->ssm_d_conv;
    float *cs = c->cs;
    for (int t = 0; t < c->N; t++) {
        const float *xin = W.qkvz + (size_t)t * c->L->qkvz.M; float *o = W.conv + (size_t)t * conv_dim;
        int ch0 = u * S;
        if (KC == 4) {   // 4 channels per step, silu vectorized
            for (; ch0 + 4 <= (u + 1) * S; ch0 += 4) {
                const float *w = c->L->conv_w + ch0 * 4;
                vf4 w0 = { w[0], w[4], w[8], w[12] }, w1 = { w[1], w[5], w[9], w[13] }, w2 = { w[2], w[6], w[10], w[14] }, w3 = { w[3], w[7], w[11], w[15] };
                vf4 c0, c1, c2, xv; memcpy(&c0, cs + ch0, 16); memcpy(&c1, cs + conv_dim + ch0, 16); memcpy(&c2, cs + 2 * conv_dim + ch0, 16);
                memcpy(&xv, xin + ch0, 16);
                vf4 s = c0 * w0 + c1 * w1 + c2 * w2 + xv * w3;   // same order as the scalar loop
                s = s / (1.0f + vexp4(-s)); memcpy(o + ch0, &s, 16);
                memcpy(cs + ch0, &c1, 16); memcpy(cs + conv_dim + ch0, &c2, 16); memcpy(cs + 2 * conv_dim + ch0, &xv, 16);
            }
        }
        for (int ch = ch0; ch < (u + 1) * S; ch++) {
            const float *w = c->L->conv_w + ch * KC;
            float s = 0;
            for (int kk = 0; kk < KC - 1; kk++) s += cs[kk * conv_dim + ch] * w[kk];
            s += xin[ch] * w[KC - 1];
            o[ch] = silu(s);
            for (int kk = 0; kk < KC - 2; kk++) cs[kk * conv_dim + ch] = cs[(kk + 1) * conv_dim + ch];
            cs[(KC - 2) * conv_dim + ch] = xin[ch];
        }
        if (u < 2 * Hk) {   // l2 norm of q and k heads
            float *p = o + u * S; double ss = 0; for (int i = 0; i < S; i++) ss += (double)(p[i] * p[i]);
            float sc = 1.0f / sqrtf((float)(ss / S) + m->eps / S) * (1.0f / sqrtf((float)S));
            for (int i = 0; i < S; i++) p[i] *= sc;
        }
    }
    (void)Hv;
}
static void layer_linear(Model *m, State *st, int il, int N, const float *x, float *out) {
    Layer *L = &m->L[il];
    const int S = m->ssm_d_state, Hk = m->ssm_n_group, Hv = m->ssm_dt_rank, conv_dim = 2 * Hk * S + Hv * S, KC = m->ssm_d_conv;
    double t0 = now_sec();
    Act a; quant_rows(&W.a_ff, mat_act_type(&L->qkvz), x, m->n_embd, N, m->n_embd, &a);
    MMJ j[2] = { { &L->qkvz, &a, W.qkvz, L->qkvz.M, 1.0f }, { &L->ba, &a, W.ba, L->ba.M, 1.0f } };
    prof_bytes[P_LIN_PROJ] += run_mm(j, 2);
    double t1 = now_sec(); prof_t[P_LIN_PROJ] += t1 - t0;
    // causal conv over (state, x), silu, l2 norm of q and k
    const int li = st->lin_idx[il], RB = conv_dim + 2 * Hv;
    float *cs = st->conv_state + (size_t)li * (KC - 1) * conv_dim;
    if (st->spec) {   // keep what a later commit needs: the conv state before this pass and the raw conv inputs
        memcpy(st->conv_save + (size_t)li * (KC - 1) * conv_dim, cs, (size_t)(KC - 1) * conv_dim * 4);
        for (int t = 0; t < N; t++) memcpy(st->conv_in + ((size_t)li * NORD_MAXV + t) * conv_dim, W.qkvz + (size_t)t * L->qkvz.M, conv_dim * 4);
    }
    double tq0 = now_sec();
    ConvCtx cc = { m, L, cs, N };
    pool_run(conv_unit, &cc, conv_dim / S);
    nord_gdn_sub[0] += now_sec() - tq0; tq0 = now_sec();
    float *gbuf = st->gdn_buf + ((size_t)(st->cur_buf * st->n_lin + li) * NORD_MAXV) * RB;
    const float *pbuf = st->gdn_buf + ((size_t)((st->cur_buf ^ 1) * st->n_lin + li) * NORD_MAXV) * RB;
    GdnCtx gc = { m, st->gdn_state + (size_t)li * Hv * S * S, N, W.conv, W.ba, L->dt_bias, L->ssm_a, W.gdn_o,
                  W.qkvz + conv_dim, L->qkvz.M, L->ssm_norm, st->spec, pbuf, st->pending };
    const GdnCtx gall = gc;
    // The chunked GDN's float order depends on how tokens are grouped, so a non-speculative forward runs the recurrence in
    // sub-chunks that end at absolute positions that are multiples of NORD_MAXV (the pending rows go with the first): any
    // prefill whose forwards start at multiples of 16 (any --batch that is a multiple of 16, or a resume from a 16-aligned
    // snapshot) gives the same bits as a fresh --batch 16 prefill. A speculative pass (N <= NORD_MAXV) is one sub-chunk.
    for (int s0 = 0, sl; s0 < N; s0 += sl) {
    sl = st->spec ? N : NORD_MAXV - (int)((st->n_past + s0) % NORD_MAXV); if (sl > N - s0) sl = N - s0;
    gc = gall; gc.N = sl; gc.np = s0 ? 0 : st->pending;
    gc.conv = W.conv + (size_t)s0 * conv_dim; gc.ba = W.ba + (size_t)s0 * 2 * Hv; gc.out = W.gdn_o + (size_t)s0 * Hv * S; gc.z = gall.z + (size_t)s0 * gall.ldz;
    static int gdnc = -1; if (gdnc < 0) gdnc = getenv("NORD_GDNC") ? atoi(getenv("NORD_GDNC")) : 1;   // chunked GDN on by default
    static int chk = -1; if (chk < 0) chk = getenv("NORD_GDNCHK") != NULL;
    if (chk) {   // debug: old path vs chunked on copies of the state; print max abs diffs
        size_t ns = (size_t)Hv * S * S, no = (size_t)gc.N * Hv * S;
        float *s1 = malloc(ns * 4), *s0 = malloc(ns * 4), *o1 = malloc(no * 4);
        memcpy(s0, gc.state, ns * 4); memcpy(s1, gc.state, ns * 4);
        GdnCtx g1 = gc; g1.state = s1; g1.out = o1; pool_run(gdn_unit, &g1, Hv * GDN_JB);
        GdnCtx g2 = gc; g2.state = s0; pool_run(gdn_gram_unit, &g2, Hv); pool_run(gdn_chunk_unit, &g2, Hv * GDN_JB);
        double dmo = 0, dms = 0, mo = 0; int wt = -1;
        for (size_t i = 0; i < no; i++) { double d = fabs(o1[i] - gc.out[i]); if (d > dmo) { dmo = d; wt = (int)(i / ((size_t)Hv * S)); } if (fabs(o1[i]) > mo) mo = fabs(o1[i]); }
        for (size_t i = 0; i < ns; i++) { double d = fabs(s1[i] - s0[i]); if (d > dms) dms = d; }
        fprintf(stderr, "gdnchk layer %d N %d np %d spec %d: out maxdiff %.3g (max |o| %.3g, worst token %d) state maxdiff %.3g\n", il, gc.N, gc.np, st->spec, dmo, mo, wt, dms);
        memcpy(gc.state, s1, ns * 4); memcpy(gc.out, o1, no * 4); free(s1); free(s0); free(o1);
    } else
    if (gdnc && Hv <= 64) { pool_run(gdn_gram_unit, &gc, Hv); pool_run(gdn_chunk_unit, &gc, Hv * GDN_JB); }
    else pool_run(gdn_unit, &gc, Hv * GDN_JB);
    }
    gc = gall;
    nord_gdn_sub[1] += now_sec() - tq0; tq0 = now_sec();
    pool_run(gdn_norm_unit, &gc, N * Hv);
    nord_gdn_sub[2] += now_sec() - tq0;
    if (st->spec)
        for (int t = 0; t < N; t++) { memcpy(gbuf + (size_t)t * RB, W.conv + (size_t)t * conv_dim, conv_dim * 4); memcpy(gbuf + (size_t)t * RB + conv_dim, W.ba + t * 2 * Hv, 2 * Hv * 4); }
    double t2 = now_sec(); prof_t[P_GDN] += t2 - t1;
    Act b; quant_rows(&W.a_mid, mat_act_type(&L->ssm_out), W.gdn_o, Hv * S, N, Hv * S, &b);
    MMJ jo = { &L->ssm_out, &b, out, m->n_embd, 1.0f };
    prof_bytes[P_LIN_PROJ] += run_mm(&jo, 1);
    if (nord_lora_cur >= 0) nord_lora_add(il, NORD_LT_SSMOUT, W.gdn_o, Hv * S, N, out, m->n_embd);
    prof_t[P_LIN_PROJ] += now_sec() - t2;
}

// ------------------------------------------------------------------ full attention
static void rope(float *x, int pos, int n_dims, float base) {
    const float theta_scale = powf(base, -2.0f / n_dims);
    float theta = (float)pos;
    for (int i0 = 0; i0 < n_dims; i0 += 2) {
        float c = cosf(theta), s = sinf(theta);
        int i = i0 / 2; float x0 = x[i], x1 = x[i + n_dims / 2];
        x[i] = x0 * c - x1 * s; x[i + n_dims / 2] = x0 * s + x1 * c;
        theta *= theta_scale;
    }
}
// interleaved M-RoPE (Qwen3-VL style, rope.dimension_sections 11/11/10): rotary pair i turns with position component i % 3
// (t, row, col). For text all three are equal, so this is bit-identical to rope().
static void rope3(float *x, const int p[3], int n_dims, float base) {
    const float theta_scale = powf(base, -2.0f / n_dims);
    float th[3] = { (float)p[0], (float)p[1], (float)p[2] };
    for (int i0 = 0; i0 < n_dims; i0 += 2) {
        float theta = th[(i0 / 2) % 3], c = cosf(theta), s = sinf(theta);
        int i = i0 / 2; float x0 = x[i], x1 = x[i + n_dims / 2];
        x[i] = x0 * c - x1 * s; x[i + n_dims / 2] = x0 * s + x1 * c;
        th[0] *= theta_scale; th[1] *= theta_scale; th[2] *= theta_scale;
    }
}
NordImg nord_img[NORD_MAXIMG]; int nord_nimg;
// rope position (t, row, col) of context index idx under the current image layout
static void rpos3(int idx, int p[3]) {
    static int flat = -1; if (flat < 0) flat = getenv("NORD_IMG_FLATPOS") != NULL;   // test only: plain 1-D positions
    if (flat) { p[0] = p[1] = p[2] = idx; return; }
    int delta = 0;
    for (int k = 0; k < nord_nimg; k++) {
        const NordImg *g = &nord_img[k]; const int n = g->nx * g->ny;
        if (idx < g->start) break;
        if (idx < g->start + n) { int b = g->start - delta, o = idx - g->start; p[0] = b; p[1] = b + o / g->nx; p[2] = b + o % g->nx; return; }
        delta += n - (g->nx > g->ny ? g->nx : g->ny);
    }
    p[0] = p[1] = p[2] = idx - delta;
}
// embedding row of token tok at context index idx: an image row there, else the token embedding
static void embed_row(const Model *m, int tok, int idx, float *r) {
    for (int k = 0; k < nord_nimg; k++) {
        const NordImg *g = &nord_img[k];
        if (idx >= g->start && idx < g->start + g->nx * g->ny) { memcpy(r, g->emb + (size_t)(idx - g->start) * m->n_embd, (size_t)m->n_embd * 4); return; }
    }
    dequant_row(m->tok_embd->type, m->tok_embd->data + (size_t)tok * gt_row_bytes(m->tok_embd->type, m->n_embd), r, m->n_embd);
}
// ------------------------------------------------------------------ QSA: Qwen4 sparse attention (llama.cpp qwen4exp build_qsa_sel)
// Every full-attention layer has an indexer. Cells are grouped in blocks of qsa (4) in sequence order; a block's key is the
// mean of its cells' raw indexer keys, RMS-normed and roped at its first cell. The token at cell r sees the (r+1)/qsa
// complete blocks, scores each as sum over the indexer heads of relu(q.k)/sqrt(idx_dim), q = RMS-normed, roped query, and
// attends only to the cells of its top idx_topk/qsa blocks plus its incomplete tail ((r+1) % qsa cells ending at r).
// Up to idx_topk cells every block is picked, so attention is the plain dense one (that path is kept as is).
static inline float dotf(const float *a, const float *b, int n) {
#if defined(__aarch64__)
    float32x4_t s0 = vdupq_n_f32(0), s1 = s0; int i = 0;
    for (; i + 8 <= n; i += 8) { s0 = vfmaq_f32(s0, vld1q_f32(a + i), vld1q_f32(b + i)); s1 = vfmaq_f32(s1, vld1q_f32(a + i + 4), vld1q_f32(b + i + 4)); }
    float s = vaddvq_f32(vaddq_f32(s0, s1)); for (; i < n; i++) s += a[i] * b[i]; return s;
#else
    float s = 0; for (int i = 0; i < n; i++) s += a[i] * b[i]; return s;
#endif
}
static void rpos3(int idx, int p[3]);
typedef struct {
    const Model *m; const Layer *L; State *st; int ai, N, pos0, R, nblk, ntop, cstride;
    const float *x; float *proj, *score; int *cells, *ncell;
} QsaCtx;
#define QSA_RCH 64
static void qsa_proj_unit(void *vc, int u, int tid) {   // indexer projections, QSA_RCH output rows of one token
    (void)tid; QsaCtx *c = vc; const int E = c->m->n_embd, HQ = c->m->idx_heads * c->m->idx_dim, nch = c->R / QSA_RCH;
    const int t = u / nch, r0 = (u % nch) * QSA_RCH; const float *x = c->x + (size_t)t * E;
    for (int r = r0; r < r0 + QSA_RCH; r++)
        c->proj[(size_t)t * c->R + r] = dotf(r < HQ ? c->L->iq_w + (size_t)r * E : c->L->ik_w + (size_t)(r - HQ) * E, x, E);
}
#define QSA_BCH 256
static void qsa_score_unit(void *vc, int u, int tid) {   // scores of QSA_BCH blocks for one token
    (void)tid; QsaCtx *c = vc; const Model *m = c->m; const int D = m->idx_dim, HI = m->idx_heads, nch = (c->nblk + QSA_BCH - 1) / QSA_BCH;
    const int t = u / nch, b0 = (u % nch) * QSA_BCH, nv = (c->pos0 + t + 1) / m->qsa;
    if (nv <= c->ntop) return;   // dense token: every block is picked
    const float *q = c->proj + (size_t)t * c->R, sc = 1.0f / sqrtf((float)D);
    const uint16_t *kp = c->st->ikp + (size_t)c->ai * (c->st->max_ctx / m->qsa + 1) * D;
    float kb[512];
    for (int b = b0; b < b0 + QSA_BCH && b < nv; b++) {
        const uint16_t *k = kp + (size_t)b * D; int i0 = 0;
#if defined(__AVX2__) && defined(__F16C__) && !defined(__aarch64__)
        for (; i0 + 8 <= D; i0 += 8) _mm256_storeu_ps(kb + i0, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(k + i0))));
#endif
        for (int i = i0; i < D; i++) kb[i] = fp16_to_f32(k[i]);
        float s = 0; for (int h = 0; h < HI; h++) { float d = dotf(q + (size_t)h * D, kb, D); if (d > 0) s += d; }
        c->score[(size_t)t * c->nblk + b] = s * sc;
    }
}
static void qsa_pick_unit(void *vc, int t, int tid) {   // top ntop blocks of one token -> its cell list (ascending)
    (void)tid; QsaCtx *c = vc; const int P = c->m->qsa, pos = c->pos0 + t, nv = (pos + 1) / P;
    if (nv <= c->ntop) { c->ncell[t] = -1; return; }
    const float *sc = c->score + (size_t)t * c->nblk;
    int *ix = malloc((size_t)nv * 4); for (int b = 0; b < nv; b++) ix[b] = b;
    int lo = 0, hi = nv - 1, k = c->ntop - 1;   // quickselect: ix[0..ntop) = the ntop largest scores (any order)
    while (lo < hi) {
        float pv = sc[ix[(lo + hi) / 2]]; int i = lo, j = hi;
        while (i <= j) { while (sc[ix[i]] > pv) i++; while (sc[ix[j]] < pv) j--; if (i <= j) { int tmp = ix[i]; ix[i] = ix[j]; ix[j] = tmp; i++; j--; } }
        if (k <= j) hi = j; else if (k >= i) lo = i; else break;
    }
    // ascending blocks (cache-friendly KV reads): mark, then sweep
    unsigned char *mark = calloc(nv, 1); for (int i = 0; i < c->ntop; i++) mark[ix[i]] = 1;
    int *cl = c->cells + (size_t)t * c->cstride, n = 0;
    for (int b = 0; b < nv; b++) if (mark[b]) for (int i = 0; i < P; i++) cl[n++] = b * P + i;
    for (int i = nv * P; i <= pos; i++) cl[n++] = i;   // the incomplete tail, ending at the token itself
    c->ncell[t] = n; free(ix); free(mark);
}
static void rope(float *x, int pos, int n_dims, float base);
static void rope3(float *x, const int p[3], int n_dims, float base);
// indexer keys of this pass's tokens (raw, and pooled for every block they complete), then the cell lists of the tokens
// past idx_topk cells. Returns 0 when every token of the pass is still dense.
static int qsa_select(const Model *m, const Layer *L, State *st, int ai, int N, const float *x, int **cells, int **ncell, int *cstride) {
    const int D = m->idx_dim, HI = m->idx_heads, P = m->qsa, pos0 = st->n_past, R = (HI + 1) * D;
    static float *proj; static int *cbuf, *nbuf, ccap; static float *sbuf; static size_t scap;
    if (!proj) proj = malloc((size_t)NORD_MAXT * R * 4);
    QsaCtx c = { m, L, st, ai, N, pos0, R, 0, m->idx_topk / P, 0, x, proj, NULL, NULL, NULL };
    pool_run(qsa_proj_unit, &c, N * (R / QSA_RCH));
    uint16_t *ik = st->ik + (size_t)ai * st->max_ctx * D, *ikp = st->ikp + (size_t)ai * (st->max_ctx / P + 1) * D;
    float pk[512];
    for (int t = 0; t < N; t++) {
        const int pos = pos0 + t; float *k = proj + (size_t)t * R + HI * D;
        for (int i = 0; i < D; i++) ik[(size_t)pos * D + i] = f32_to_fp16(k[i]);
        if ((pos + 1) % P) continue;
        const int b = pos / P, first = b * P;   // block b complete: pool, norm, rope at its first cell
        for (int i = 0; i < D; i++) { float a = 0; for (int j = 0; j < P; j++) a += fp16_to_f32(ik[(size_t)(first + j) * D + i]); pk[i] = a / P; }
        float sc = rms_scale(pk, D, m->eps); for (int i = 0; i < D; i++) pk[i] = pk[i] * sc * L->idx_k_norm[i];
        if (nord_nimg) { int rp[3]; rpos3(first, rp); rope3(pk, rp, m->rope_dims, m->rope_base); } else rope(pk, first, m->rope_dims, m->rope_base);
        for (int i = 0; i < D; i++) ikp[(size_t)b * D + i] = f32_to_fp16(pk[i]);
    }
    if ((pos0 + N) / P <= c.ntop) return 0;   // no token of this pass is past the top-k: dense
    for (int t = 0; t < N; t++) {   // indexer queries: per head RMS norm, rope at the token
        const int pos = pos0 + t; int rp[3]; if (nord_nimg) rpos3(pos, rp);
        for (int h = 0; h < HI; h++) {
            float *q = proj + (size_t)t * R + h * D, sc = rms_scale(q, D, m->eps);
            for (int i = 0; i < D; i++) q[i] = q[i] * sc * L->idx_q_norm[i];
            if (nord_nimg) rope3(q, rp, m->rope_dims, m->rope_base); else rope(q, pos, m->rope_dims, m->rope_base);
        }
    }
    c.nblk = (pos0 + N) / P; c.cstride = c.ntop * P + P;
    if ((size_t)N * c.nblk > scap) { free(sbuf); scap = (size_t)N * c.nblk; sbuf = malloc(scap * 4); }
    if (!cbuf || c.cstride > ccap) { free(cbuf); free(nbuf); ccap = c.cstride; cbuf = malloc((size_t)NORD_MAXT * ccap * 4); nbuf = malloc(NORD_MAXT * 4); }
    c.score = sbuf; c.cells = cbuf; c.ncell = nbuf;
    pool_run(qsa_score_unit, &c, N * ((c.nblk + QSA_BCH - 1) / QSA_BCH));
    pool_run(qsa_pick_unit, &c, N);
    *cells = cbuf; *ncell = nbuf; *cstride = c.cstride;
    return 1;
}

typedef struct { const Model *m; const State *st; int ai, N, pos0; const int *cells, *ncell; int cstride; } AttCtx;   // cells: QSA lists (NULL = dense)
static void attn_unit(void *vc, int u, int tid) {
    (void)tid; AttCtx *c = vc; const Model *m = c->m; const State *st = c->st;
    const int H = m->n_head, D = m->head_dim, HKV = m->n_head_kv, t = u / H, h = u % H, kvh = h / (H / HKV);
    const int *cl = c->cells && c->ncell[t] >= 0 ? c->cells + (size_t)t * c->cstride : NULL;   // this token's QSA cells
    const int npos = cl ? c->ncell[t] : c->pos0 + t + 1; const float scale = 1.0f / sqrtf((float)D);
    const float *q = W.q + (size_t)t * 2 * H * D + h * 2 * D;
    const uint16_t *kc = st->kc + (size_t)c->ai * st->max_ctx * HKV * D, *vc2 = st->vc + (size_t)c->ai * st->max_ctx * HKV * D;
    float *sc = malloc(npos * 4), mx = -INFINITY;
    for (int p = 0; p < npos; p++) {
        const uint16_t *k = kc + ((size_t)(cl ? cl[p] : p) * HKV + kvh) * D; float s = 0;
#if defined(__aarch64__)
        float32x4_t a0 = vdupq_n_f32(0), a1 = a0;
        for (int i = 0; i < D; i += 8) {
            float16x8_t kh = vld1q_f16((const __fp16 *)k + i);
            a0 = vfmaq_f32(a0, vld1q_f32(q + i), vcvt_f32_f16(vget_low_f16(kh)));
            a1 = vfmaq_f32(a1, vld1q_f32(q + i + 4), vcvt_high_f32_f16(kh));
        }
        s = vaddvq_f32(vaddq_f32(a0, a1));
#elif defined(__AVX2__) && defined(__F16C__)
        if (D % 16 == 0) {   // x86: fp16 keys -> f32 with F16C, 2 FMA chains
            __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
            for (int i = 0; i < D; i += 16) {
                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(q + i), _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(k + i))), a0);
                a1 = _mm256_fmadd_ps(_mm256_loadu_ps(q + i + 8), _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(k + i + 8))), a1);
            }
            __m256 a = _mm256_add_ps(a0, a1); __m128 r = _mm_add_ps(_mm256_castps256_ps128(a), _mm256_extractf128_ps(a, 1));
            r = _mm_hadd_ps(r, r); r = _mm_hadd_ps(r, r); s = _mm_cvtss_f32(r);
        } else for (int i = 0; i < D; i++) s += q[i] * fp16_to_f32(k[i]);
#else
        for (int i = 0; i < D; i++) s += q[i] * fp16_to_f32(k[i]);
#endif
        sc[p] = s * scale; if (sc[p] > mx) mx = sc[p];
    }
#ifdef NORD_VSIG
    double sum = nord_hc_scalar ? 0 : vexp_sub_sum(sc, npos, mx); if (nord_hc_scalar)
#else
    double sum = 0;
#endif
    for (int p = 0; p < npos; p++) { sc[p] = expf(sc[p] - mx); sum += sc[p]; }
    float inv = 1.0f / (float)sum, acc[512] = { 0 };
    for (int p = 0; p < npos; p++) {
        const uint16_t *v = vc2 + ((size_t)(cl ? cl[p] : p) * HKV + kvh) * D; float w = sc[p] * inv;
#if defined(__aarch64__)
        for (int i = 0; i < D; i += 8) {
            float16x8_t vh = vld1q_f16((const __fp16 *)v + i);
            vst1q_f32(acc + i, vfmaq_n_f32(vld1q_f32(acc + i), vcvt_f32_f16(vget_low_f16(vh)), w));
            vst1q_f32(acc + i + 4, vfmaq_n_f32(vld1q_f32(acc + i + 4), vcvt_high_f32_f16(vh), w));
        }
#elif defined(__AVX2__) && defined(__F16C__)
        if (D % 8 == 0) { const __m256 wv = _mm256_set1_ps(w);
            for (int i = 0; i < D; i += 8) _mm256_storeu_ps(acc + i, _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(v + i))), wv, _mm256_loadu_ps(acc + i)));
        } else for (int i = 0; i < D; i++) acc[i] += w * fp16_to_f32(v[i]);
#else
        for (int i = 0; i < D; i++) acc[i] += w * fp16_to_f32(v[i]);
#endif
    }
    const float *gate = q + D; float *o = W.att + (size_t)t * H * D + h * D;
    int i = 0;
#ifdef NORD_VSIG
    if (!nord_hc_scalar) for (; i + 4 <= D; i += 4) { vf4 a, gg; memcpy(&a, acc + i, 16); memcpy(&gg, gate + i, 16); a = a * vsigm4x(gg); memcpy(o + i, &a, 16); }
#endif
    for (; i < D; i++) o[i] = acc[i] * sigm(gate[i]);
    free(sc);
}
static void layer_attn(Model *m, State *st, int il, int N, const float *x, float *out) {
    Layer *L = &m->L[il];
    const int H = m->n_head, D = m->head_dim, HKV = m->n_head_kv, ai = st->attn_idx[il];
    double t0 = now_sec();
    Act a; quant_rows(&W.a_ff, mat_act_type(&L->wq), x, m->n_embd, N, m->n_embd, &a);
    MMJ j[3] = { { &L->wq, &a, W.q, L->wq.M, 1.0f }, { &L->wk, &a, W.k, L->wk.M, 1.0f }, { &L->wv, &a, W.v, L->wv.M, 1.0f } };
    prof_bytes[P_ATTN_PROJ] += run_mm(j, 3);
    if (nord_lora_cur >= 0) { nord_lora_add(il, NORD_LT_Q, x, m->n_embd, N, W.q, L->wq.M); nord_lora_add(il, NORD_LT_K, x, m->n_embd, N, W.k, L->wk.M);
                              nord_lora_add(il, NORD_LT_V, x, m->n_embd, N, W.v, L->wv.M); }
    double t1 = now_sec(); prof_t[P_ATTN_PROJ] += t1 - t0;
    for (int t = 0; t < N; t++) {
        int pos = st->n_past + t, rp[3]; if (nord_nimg) rpos3(pos, rp);
        for (int h = 0; h < H; h++) {
            float *q = W.q + (size_t)t * 2 * H * D + h * 2 * D; float sc = rms_scale(q, D, m->eps);
            for (int i = 0; i < D; i++) q[i] = (q[i] * sc) * L->q_norm[i];
            if (nord_nimg) rope3(q, rp, m->rope_dims, m->rope_base); else rope(q, pos, m->rope_dims, m->rope_base);
        }
        for (int h = 0; h < HKV; h++) {
            float *k = W.k + (size_t)t * HKV * D + h * D; float sc = rms_scale(k, D, m->eps);
            for (int i = 0; i < D; i++) k[i] = (k[i] * sc) * L->k_norm[i];
            if (nord_nimg) rope3(k, rp, m->rope_dims, m->rope_base); else rope(k, pos, m->rope_dims, m->rope_base);
            uint16_t *kc = st->kc + (((size_t)ai * st->max_ctx + pos) * HKV + h) * D;
            uint16_t *vc = st->vc + (((size_t)ai * st->max_ctx + pos) * HKV + h) * D;
            const float *v = W.v + (size_t)t * HKV * D + h * D;
            for (int i = 0; i < D; i++) { kc[i] = f32_to_fp16(k[i]); vc[i] = f32_to_fp16(v[i]); }
        }
    }
    AttCtx ac = { m, st, ai, N, st->n_past, NULL, NULL, 0 };
    if (st->ik && L->iq_w) { int *cells, *ncell, cs; if (qsa_select(m, L, st, ai, N, x, &cells, &ncell, &cs)) { ac.cells = cells; ac.ncell = ncell; ac.cstride = cs; } }
    pool_run(attn_unit, &ac, N * H);
    double t2 = now_sec(); prof_t[P_ATTN] += t2 - t1;
    Act b; quant_rows(&W.a_mid, mat_act_type(&L->wo), W.att, H * D, N, H * D, &b);
    MMJ jo = { &L->wo, &b, out, m->n_embd, 1.0f };
    prof_bytes[P_ATTN_PROJ] += run_mm(&jo, 1);
    if (nord_lora_cur >= 0) nord_lora_add(il, NORD_LT_O, W.att, H * D, N, out, m->n_embd);
    prof_t[P_ATTN_PROJ] += now_sec() - t2;
}

// ------------------------------------------------------------------ MoE FFN
static float eskip_tau(void) { static float t = -1; if (t < 0) t = getenv("NORD_ESKIP") ? atof(getenv("NORD_ESKIP")) : 0; return t; }
long nord_eskip_drop;
// NORD_ROUTELOG=FILE: count router picks per (layer, expert) and write them at exit (int L=64, int E=512, then counts) for tools/nvqrank -c
static unsigned rl_cnt[64][512]; int nord_rl_pause;   // NORD_ROUTELOG_DEC: main pauses counting during prefill
static void rl_dump(void) { FILE *f = fopen(getenv("NORD_ROUTELOG"), "wb"); if (!f) return; int h[2] = { 64, 512 }; fwrite(h, 4, 2, f); fwrite(rl_cnt, 4, 64 * 512, f); fclose(f); }
static int rl_on(void) { static int on = -1; if (on < 0) { on = getenv("NORD_ROUTELOG") != NULL; if (on) atexit(rl_dump); } return on; }
static void layer_ffn(Model *m, int il, int N, const float *x, float *out) {
    Layer *L = &m->L[il];
    const int E = m->n_embd, NE = L->router.M, KU = m->n_expert_used, FF = m->n_ff_exp, FS = m->n_ff_sh;
    double t0 = now_sec();
    // router (f32) + shared gate
    Act af; quant_rows(&W.a_k, mat_act_type(&L->router), x, E, N, E, &af);
    MMJ jr = { &L->router, &af, W.rlog, NE, 1.0f };
    prof_bytes[P_ROUTER] += run_mm(&jr, 1);
    int sel[MAXT][16]; float wsel[MAXT][16], shg[MAXT];
    for (int t = 0; t < N; t++) {
        float *lg = W.rlog + (size_t)t * NE, mx = -INFINITY;
        for (int e = 0; e < NE; e++) if (lg[e] > mx) mx = lg[e];
#ifdef NORD_VSIG
        double sum = nord_hc_scalar ? 0 : vexp_sub_sum(lg, NE, mx); if (nord_hc_scalar)
#else
        double sum = 0;
#endif
        for (int e = 0; e < NE; e++) { lg[e] = expf(lg[e] - mx); sum += lg[e]; }
        float inv = (float)(1.0 / sum); for (int e = 0; e < NE; e++) lg[e] *= inv;
        uint8_t used[512] = { 0 };
        for (int k = 0; k < KU; k++) {
            int best = -1; for (int e = 0; e < NE; e++) if (!used[e] && (best < 0 || lg[e] > lg[best])) best = e;
            used[best] = 1; sel[t][k] = best; wsel[t][k] = lg[best];
        }
        float ws = 0; for (int k = 0; k < KU; k++) ws += wsel[t][k];
        if (ws < 6.103515625e-5f) ws = 6.103515625e-5f;
        for (int k = 0; k < KU; k++) wsel[t][k] /= ws;
        if (eskip_tau() > 0) {   // NORD_ESKIP=tau: drop routed experts under tau (top-1 always kept), renormalize; a dropped slot
            float kept = 0;      // points at the top-1 expert with weight 0, so it adds no expert read
            for (int k = 0; k < KU; k++) if (k > 0 && wsel[t][k] < eskip_tau()) { sel[t][k] = sel[t][0]; wsel[t][k] = 0; nord_eskip_drop++; } else kept += wsel[t][k];
            for (int k = 0; k < KU; k++) wsel[t][k] /= kept;
        }
        const float *xi = x + (size_t)t * E; float s = 0; for (int i = 0; i < E; i++) s += L->shexp_gate_inp[i] * xi[i];
        shg[t] = sigm(s);
    }
    if (rl_on() && !nord_rl_pause) for (int t = 0; t < N; t++) for (int k = 0; k < KU; k++) if (il < 64 && sel[t][k] < 512) rl_cnt[il][sel[t][k]]++;
    double t1 = now_sec(); prof_t[P_ROUTER] += t1 - t0;
    // unique experts and their token lists
    static int utok[8 * MAXT][MAXT]; int ue[8 * MAXT], un[8 * MAXT], uo[8 * MAXT + 1], slot_u[MAXT][16], slot_i[MAXT][16], U = 0;   // uo: first slot of expert u
    for (int t = 0; t < N; t++)
        for (int k = 0; k < KU; k++) {
            if (k > 0 && wsel[t][k] == 0 && sel[t][k] == sel[t][0]) { slot_u[t][k] = -1; continue; }   // dropped by NORD_ESKIP
            int u = 0; while (u < U && ue[u] != sel[t][k]) u++;
            if (u == U) { ue[U] = sel[t][k]; un[U] = 0; U++; }
            slot_u[t][k] = u; slot_i[t][k] = un[u]; utok[u][un[u]++] = t;
        }
    {   // NORD_COLDLAST: order unique experts hot (in arena) first, flash-backed last, so cold reads land while hot ones compute
        static int cl = -1; if (cl < 0) cl = getenv("NORD_COLDLAST") ? atoi(getenv("NORD_COLDLAST")) : 0;
        if (cl && L->e_gate[0].fmt == NF_NVQ2 && U > 1) {
            int perm[8 * MAXT], np_ = 0, inv[8 * MAXT];
            for (int pass = 0; pass < 2; pass++) for (int u = 0; u < U; u++) if ((nord_ptr_in_arena(L->e_gate[ue[u]].data) != 0) == (pass == 0)) perm[np_++] = u;
            int ue2[8 * MAXT], un2[8 * MAXT]; static int ut2[8 * MAXT][MAXT];
            for (int k = 0; k < U; k++) { ue2[k] = ue[perm[k]]; un2[k] = un[perm[k]]; memcpy(ut2[k], utok[perm[k]], sizeof(int) * un2[k]); inv[perm[k]] = k; }
            for (int k = 0; k < U; k++) { ue[k] = ue2[k]; un[k] = un2[k]; memcpy(utok[k], ut2[k], sizeof(int) * un[k]); }
            for (int t = 0; t < N; t++) for (int k = 0; k < KU; k++) if (slot_u[t][k] >= 0) slot_u[t][k] = inv[slot_u[t][k]];
        }
    }
    if (L->e_gate[0].fmt == NF_NVQ2)   // experts left on flash (--nvq-hot): start reading the picked ones now
        for (int u = 0; u < U; u++) {
            const Mat *ms[3] = { &L->e_gate[ue[u]], &L->e_up[ue[u]], &L->e_down[ue[u]] };
            for (int k = 0; k < 3; k++) if (!nord_ptr_in_arena(ms[k]->data)) {
                uintptr_t a0 = (uintptr_t)ms[k]->data & ~(uintptr_t)4095, a1 = (uintptr_t)ms[k]->data + 512 + (size_t)ms[k]->M * ms[k]->stride;
                madvise((void *)a0, a1 - a0, MADV_WILLNEED); nord_cold_hits++;
            }
        }
    uo[0] = 0; for (int u = 0; u < U; u++) uo[u + 1] = uo[u] + un[u];
    Act aq, ak; quant_rows(&W.a_ff, mat_act_type(&L->sh_gate), x, E, N, E, &aq);
    quant_rows(&W.a_k, mat_act_type(&L->e_gate[0]), x, E, N, E, &ak);
    static Act ax[8 * MAXT];
    static MMJ jg[2 * 8 * MAXT + 2]; int nj = 0;
    for (int u = 0; u < U; u++) {
        Act *a = &ax[u]; *a = ak; a->N = un[u];
        for (int i = 0; i < un[u]; i++) { int t = utok[u][i]; a->q[i] = ak.q[t]; a->d[i] = ak.d[t]; a->s[i] = ak.s[t]; a->f[i] = ak.f[t]; }
        jg[nj++] = (MMJ){ &L->e_gate[ue[u]], a, W.e_g + (size_t)uo[u] * FF, FF, 1.0f };
        jg[nj++] = (MMJ){ &L->e_up[ue[u]], a, W.e_u + (size_t)uo[u] * FF, FF, 1.0f };
    }
    jg[nj++] = (MMJ){ &L->sh_gate, &aq, W.sh_g, FS, 1.0f };
    jg[nj++] = (MMJ){ &L->sh_up, &aq, W.sh_u, FS, 1.0f };
    prof_bytes[P_MOE_UP] += run_mm(jg, nj); nord_uexp += U; nord_ffn_calls++;
    if (nord_lora_cur >= 0) { nord_lora_add(il, NORD_LT_SHG, x, E, N, W.sh_g, FS); nord_lora_add(il, NORD_LT_SHU, x, E, N, W.sh_u, FS); }
    double t2 = now_sec(); prof_t[P_MOE_UP] += t2 - t1;
    // swiglu, quantize, down
    static Act ah[8 * MAXT]; nj = 0;
    for (int u = 0; u < U; u++) {
        float *g = W.e_g + (size_t)uo[u] * FF, *up = W.e_u + (size_t)uo[u] * FF;
        swiglu_rows(g, up, un[u] * FF);
        quant_rows_b(W.ffk + uo[u], mat_act_type(&L->e_down[ue[u]]), g, FF, un[u], FF, &ah[u]);
        jg[nj++] = (MMJ){ &L->e_down[ue[u]], &ah[u], W.e_o + (size_t)uo[u] * E, E, 1.0f };
    }
    swiglu_rows(W.sh_g, W.sh_u, N * FS);
    Act ash; quant_rows(&W.a_shh, mat_act_type(&L->sh_down), W.sh_g, FS, N, FS, &ash);
    jg[nj++] = (MMJ){ &L->sh_down, &ash, W.sh_o, E, 1.0f };
    prof_bytes[P_MOE_DOWN] += run_mm(jg, nj);
    if (nord_lora_cur >= 0) nord_lora_add(il, NORD_LT_SHD, W.sh_g, FS, N, W.sh_o, E);
    for (int t = 0; t < N; t++) {
        float *o = out + (size_t)t * E;
        for (int k = 0; k < KU; k++) {
            if (slot_u[t][k] < 0) continue;
            const float *eo = W.e_o + ((size_t)uo[slot_u[t][k]] + slot_i[t][k]) * E; float w = wsel[t][k];
            if (k == 0) for (int i = 0; i < E; i++) o[i] = eo[i] * w;
            else for (int i = 0; i < E; i++) o[i] += eo[i] * w;
        }
        const float *so = W.sh_o + (size_t)t * E;
        for (int i = 0; i < E; i++) o[i] += so[i] * shg[t];
    }
    prof_t[P_MOE_DOWN] += now_sec() - t2;
}

// ------------------------------------------------------------------ PLE (n-gram hash embeddings) at one layer
// rows are hashed at the start of the step and their flash pages requested asynchronously (the table stays on flash)
static int64_t ple_rows[MAXT][32];
static void ple_prefetch(const Model *m, const State *st, const int *tokens, int N) {
    const int ng = m->ple_ngram; const size_t rowb = gt_row_bytes(m->ple_tab->type, m->ple_dim);
    for (int t = 0; t < N; t++) {
        int pos = st->n_past + t; int64_t ctx[8]; ctx[0] = tokens[t]; bool cut = false;
        for (int s = 1; s < ng; s++) {
            int p = pos - s; int tk = p < 0 ? -1 : (p >= st->n_past ? tokens[p - st->n_past] : st->tok_hist[p]);
            if (cut) tk = -1;
            cut = cut || tk < 0 || tk == m->ple_eos; ctx[s] = cut ? m->ple_eos : tk;
        }
        for (int n = 2; n <= ng; n++) {
            uint64_t mixed = (uint64_t)ctx[0] * m->ple_mult[0];
            for (int j = 1; j < n; j++) mixed ^= (uint64_t)ctx[j] * m->ple_mult[j];
            for (int gi = 0; gi < m->ple_heads_per_ngram; gi++) {
                int h = (n - 2) * m->ple_heads_per_ngram + gi;
                int64_t row = (int64_t)(mixed % m->ple_vocab[h] + m->ple_off[h]);
                ple_rows[t][h] = row;
                uintptr_t s = (uintptr_t)(m->ple_tab->data + row * rowb), a = s & ~(uintptr_t)4095;   // only the page(s) the row spans
                static int wide = -1; if (wide < 0) wide = getenv("NORD_PLE_WIDE") != NULL;
                madvise((void *)a, wide ? 8192 : ((s + rowb - 1) & ~(uintptr_t)4095) + 4096 - a, MADV_WILLNEED);
            }
        }
    }
}
static void layer_ple(Model *m, State *st, int il, int N, const int *tokens) {
    Layer *L = &m->L[il];
    const int E = m->n_embd, hc = m->hc, HE = hc * E, NH = m->ple_n_heads, PD = m->ple_dim, ng = m->ple_ngram;
    const size_t rowb = gt_row_bytes(m->ple_tab->type, PD);
    for (int t = 0; t < N; t++)
        for (int h = 0; h < NH; h++)
            dequant_row(m->ple_tab->type, m->ple_tab->data + ple_rows[t][h] * rowb, W.ple_emb + (size_t)t * NH * PD + h * PD, PD);
    Act a; quant_rows(&W.a_k, mat_act_type(&L->ple_key), W.ple_emb, NH * PD, N, NH * PD, &a);
    MMJ j[2] = { { &L->ple_key, &a, W.ple_key, HE, 1.0f }, { &L->ple_value, &a, W.ple_val, E, 1.0f } };
    prof_bytes[P_PLE] += run_mm(j, 2);
    const int KC = m->ple_conv_k, hist = (KC - 1) * ng;
    if (st->spec) memcpy(st->ple_save, st->ple_state, (size_t)hist * HE * 4);
    for (int t = 0; t < N; t++) {
        float *res = W.res + (size_t)t * HE, *key = W.ple_key + (size_t)t * HE, *val = W.ple_val + (size_t)t * E;
        float gate[8], *gated = W.tmp; // [HE]
        for (int c = 0; c < hc; c++) {
            float sk = rms_scale(key + c * E, E, m->eps), sq = rms_scale(res + c * E, E, m->eps);
            double s = 0;
            for (int i = 0; i < E; i++) s += (double)(((key[c * E + i] * sk) * L->ple_norm_key[c * E + i]) * ((res[c * E + i] * sq) * L->ple_norm_query[c * E + i]));
            float sf = (float)s * (1.0f / sqrtf((float)E));
            float mag = sqrtf(fmaxf(fabsf(sf), 1e-6f)); float sg = sf > 0 ? 1.f : sf < 0 ? -1.f : 0.f;
            gate[c] = sigm(sg * mag);
        }
        for (int c = 0; c < hc; c++) for (int i = 0; i < E; i++) gated[c * E + i] = val[i] * gate[c];
        // normalized (grouped rms) -> conv history
        float *cur = st->ple_state + (size_t)(hist - 1) * HE; // we shift first, then write newest at the end
        float *normd = malloc(HE * 4);
        for (int c = 0; c < hc; c++) {
            float sc = rms_scale(gated + c * E, E, m->eps);
            for (int i = 0; i < E; i++) normd[c * E + i] = (gated[c * E + i] * sc) * L->ple_norm_conv[c * E + i];
        }
        // out[ch] = sum_k w[ch*K+k] * x[t - (K-1-k)*ng]; history holds the last `hist` normalized rows, oldest first
        for (int ch = 0; ch < HE; ch++) {
            const float *w = L->ple_conv_w + ch * KC; float s = 0;
            for (int k = 0; k < KC - 1; k++) s += w[k] * st->ple_state[(size_t)(k * ng) * HE + ch];
            s += w[KC - 1] * normd[ch];
            res[ch] = res[ch] + (gated[ch] + silu(s));
        }
        memmove(st->ple_state, st->ple_state + HE, (size_t)(hist - 1) * HE * 4);
        memcpy(cur, normd, HE * 4);
        if (st->spec) memcpy(st->ple_norm + (size_t)t * HE, normd, HE * 4);
        free(normd);
    }
}

// ------------------------------------------------------------------ forward
int forward(Model *m, State *st, const int *tokens, int N, float *logits, bool all_logits) {
    if (N < 1 || N > MAXT || (st->spec && N > NORD_MAXV) || st->n_past + N > st->max_ctx) return -1;
    work_init(m);
    const int E = m->n_embd, hc = m->hc, HE = hc * E;
    double t0 = now_sec();
    if (m->ple_tab) ple_prefetch(m, st, tokens, N);
    size_t erb = gt_row_bytes(m->tok_embd->type, E);
    for (int t = 0; t < N; t++) {
        float *r = W.res + (size_t)t * HE;
        if (nord_nimg) embed_row(m, tokens[t], st->n_past + t, r);
        else dequant_row(m->tok_embd->type, m->tok_embd->data + (size_t)tokens[t] * erb, r, E);
        for (int c = 1; c < hc; c++) memcpy(r + c * E, r, E * 4);
    }
    prof_t[P_EMB] += now_sec() - t0;
    if (hc_fuse < 0) hc_fuse = !(getenv("NORD_HCFUSE") && atoi(getenv("NORD_HCFUSE")) == 0);
    int pend = 0;   // an hc_combine of the last FFN block still to apply (fused into the next hc_mix's norm units)
    for (int il = 0; il < m->n_layer; il++) {
        Layer *L = &m->L[il];
        if (L->ple) { if (pend) { double tc = now_sec(); hc_combine(m, N, W.res, W.blk, W.inject); pend = 0; prof_t[P_HC] += now_sec() - tc; }
                      double tp = now_sec(); layer_ple(m, st, il, N, tokens); prof_t[P_PLE] += now_sec() - tp; }
        double th = now_sec();
        hc_mix_c(m, N, W.res, L->hc_attn_norm, &L->hc_attn_di, &L->hc_attn_up, 1, W.mixed, W.inject, pend ? W.blk : NULL); pend = 0;
        prof_t[P_HC] += now_sec() - th;
        if (L->recurrent) layer_linear(m, st, il, N, W.mixed, W.blk);
        else layer_attn(m, st, il, N, W.mixed, W.blk);
        th = now_sec();
        if (hc_fuse) hc_mix_c(m, N, W.res, L->hc_ffn_norm, &L->hc_ffn_di, &L->hc_ffn_up, 1, W.mixed, W.inject, W.blk);
        else { hc_combine(m, N, W.res, W.blk, W.inject); hc_mix(m, N, W.res, L->hc_ffn_norm, &L->hc_ffn_di, &L->hc_ffn_up, 1, W.mixed, W.inject); }
        prof_t[P_HC] += now_sec() - th;
        layer_ffn(m, il, N, W.mixed, W.blk);
        if (hc_fuse) pend = 1;
        else { th = now_sec(); hc_combine(m, N, W.res, W.blk, W.inject); prof_t[P_HC] += now_sec() - th; }
    }
    if (pend) { double tc = now_sec(); hc_combine(m, N, W.res, W.blk, W.inject); prof_t[P_HC] += now_sec() - tc; }
    if (st->h_out) memcpy(st->h_out, W.res, (size_t)N * HE * 4);
    for (int t = 0; t < N; t++) st->tok_hist[st->n_past + t] = tokens[t];
    st->n_past += N;
    st->pending = 0;
    if (st->spec) st->spec_N = N;
    // head: final hc mixer is the output norm. logits == NULL (prefill chunks before the last): no head at all; it only
    // writes scratch, and the output matrix (vocab x embd) is the biggest single read of a forward
    if (!logits) return 0;
    double th = now_sec();
    int n0 = all_logits ? 0 : N - 1, nl = N - n0;
    hc_mix(m, nl, W.res + (size_t)n0 * HE, m->head_norm, &m->head_down, &m->head_up, 0, W.mixed, W.inject);
    if (logits) {
        Act a; quant_rows(&W.a_ff, mat_act_type(&m->output), W.mixed, E, nl, E, &a);
        MMJ j = { &m->output, &a, logits, m->n_vocab, 1.0f };
        prof_bytes[P_HEAD] += run_mm(&j, 1);
    }
    prof_t[P_HEAD] += now_sec() - th;
    return 0;
}

// ------------------------------------------------------------------ forward_group: layer-major prompt reading
// N tokens (N <= nord_group_max) in chunks of B (<= MAXT): every layer runs over all chunks, in order, before the next
// layer starts. Each chunk goes through exactly the code and state forward() would give it (same N, positions, GDN and
// KV order), so the result is bit-identical to calling forward() chunk by chunk; but a layer's experts are read once
// per group instead of once per chunk (with experts streamed from the SSD that read is most of the prompt's cost).
// Per token the group keeps the residual (hc x embd), the pending FFN block (embd) and its inject (8): ~40 KB.
// The final residual of token t is forward_group_res(t) until the next call (MTP observe reads it).
static float *G_R, *G_BL, *G_IJ; static int G_cap;
const float *forward_group_res(int t) { return G_R + (size_t)t * m_hc_embd_cache; }
int forward_group(Model *m, State *st, const int *tokens, int N, int B, float *logits) {
    if (N <= B) { int r = forward(m, st, tokens, N, logits, false); if (r) return r;
                  if (N > G_cap) { G_cap = N; G_R = realloc(G_R, (size_t)N * m->hc * m->n_embd * 4); }
                  m_hc_embd_cache = m->hc * m->n_embd; memcpy(G_R, st->h_out ? st->h_out : W.res, (size_t)N * m_hc_embd_cache * 4); return 0; }
    if (B < 1 || B > MAXT || st->spec || st->n_past + N > st->max_ctx) return -1;
    work_init(m);
    const int E = m->n_embd, hc = m->hc, HE = hc * E, base = st->n_past, nch = (N + B - 1) / B;
    m_hc_embd_cache = HE;
    if (N > G_cap) { G_cap = N; G_R = realloc(G_R, (size_t)N * HE * 4); G_BL = realloc(G_BL, (size_t)N * E * 4); G_IJ = realloc(G_IJ, (size_t)N * 8 * 4); }
    if (!G_BL) { G_BL = malloc((size_t)G_cap * E * 4); G_IJ = malloc((size_t)G_cap * 8 * 4); }
    double t0 = now_sec();
    size_t erb = gt_row_bytes(m->tok_embd->type, E);
    for (int t = 0; t < N; t++) {
        float *r = G_R + (size_t)t * HE;
        if (nord_nimg) embed_row(m, tokens[t], base + t, r);
        else dequant_row(m->tok_embd->type, m->tok_embd->data + (size_t)tokens[t] * erb, r, E);
        for (int c = 1; c < hc; c++) memcpy(r + c * E, r, E * 4);
        st->tok_hist[base + t] = tokens[t];   // later chunks' PLE n-grams read earlier chunks' tokens from here
    }
    prof_t[P_EMB] += now_sec() - t0;
    if (hc_fuse < 0) hc_fuse = !(getenv("NORD_HCFUSE") && atoi(getenv("NORD_HCFUSE")) == 0);
    int pendc[NORD_GROUP_MAXCH] = { 0 };
    if (nch > NORD_GROUP_MAXCH) return -1;
    for (int il = 0; il < m->n_layer; il++) {
        Layer *L = &m->L[il];
        for (int c = 0; c < nch; c++) {
            const int n0 = c * B, nb = N - n0 < B ? N - n0 : B; const int *tk = tokens + n0;
            st->n_past = base + n0;
            memcpy(W.res, G_R + (size_t)n0 * HE, (size_t)nb * HE * 4);
            int pend = pendc[c];
            if (pend) { memcpy(W.blk, G_BL + (size_t)n0 * E, (size_t)nb * E * 4); memcpy(W.inject, G_IJ + (size_t)n0 * 8, (size_t)nb * 8 * 4); }
            if (L->ple) { if (pend) { double tc = now_sec(); hc_combine(m, nb, W.res, W.blk, W.inject); pend = 0; prof_t[P_HC] += now_sec() - tc; }
                          double tp = now_sec(); if (m->ple_tab) ple_prefetch(m, st, tk, nb); layer_ple(m, st, il, nb, tk); prof_t[P_PLE] += now_sec() - tp; }
            double th = now_sec();
            hc_mix_c(m, nb, W.res, L->hc_attn_norm, &L->hc_attn_di, &L->hc_attn_up, 1, W.mixed, W.inject, pend ? W.blk : NULL); pend = 0;
            prof_t[P_HC] += now_sec() - th;
            if (L->recurrent) layer_linear(m, st, il, nb, W.mixed, W.blk);
            else layer_attn(m, st, il, nb, W.mixed, W.blk);
            th = now_sec();
            if (hc_fuse) hc_mix_c(m, nb, W.res, L->hc_ffn_norm, &L->hc_ffn_di, &L->hc_ffn_up, 1, W.mixed, W.inject, W.blk);
            else { hc_combine(m, nb, W.res, W.blk, W.inject); hc_mix(m, nb, W.res, L->hc_ffn_norm, &L->hc_ffn_di, &L->hc_ffn_up, 1, W.mixed, W.inject); }
            prof_t[P_HC] += now_sec() - th;
            layer_ffn(m, il, nb, W.mixed, W.blk);
            if (hc_fuse) pend = 1;
            else { th = now_sec(); hc_combine(m, nb, W.res, W.blk, W.inject); prof_t[P_HC] += now_sec() - th; }
            memcpy(G_R + (size_t)n0 * HE, W.res, (size_t)nb * HE * 4);
            if (pend) { memcpy(G_BL + (size_t)n0 * E, W.blk, (size_t)nb * E * 4); memcpy(G_IJ + (size_t)n0 * 8, W.inject, (size_t)nb * 8 * 4); }
            pendc[c] = pend;
        }
    }
    for (int c = 0; c < nch; c++) if (pendc[c]) {
        const int n0 = c * B, nb = N - n0 < B ? N - n0 : B; double tc = now_sec();
        memcpy(W.res, G_R + (size_t)n0 * HE, (size_t)nb * HE * 4); memcpy(W.blk, G_BL + (size_t)n0 * E, (size_t)nb * E * 4); memcpy(W.inject, G_IJ + (size_t)n0 * 8, (size_t)nb * 8 * 4);
        hc_combine(m, nb, W.res, W.blk, W.inject); memcpy(G_R + (size_t)n0 * HE, W.res, (size_t)nb * HE * 4); prof_t[P_HC] += now_sec() - tc;
    }
    st->n_past = base + N; st->pending = 0;
    if (st->h_out) { const int n0 = (nch - 1) * B, nb = N - n0; memcpy(st->h_out, G_R + (size_t)n0 * HE, (size_t)nb * HE * 4); }   // as forward() of the last chunk
    if (!logits) return 0;
    double th = now_sec();
    hc_mix(m, 1, G_R + (size_t)(N - 1) * HE, m->head_norm, &m->head_down, &m->head_up, 0, W.mixed, W.inject);
    Act a; quant_rows(&W.a_ff, mat_act_type(&m->output), W.mixed, E, 1, E, &a);
    MMJ j = { &m->output, &a, logits, m->n_vocab, 1.0f };
    prof_bytes[P_HEAD] += run_mm(&j, 1);
    prof_t[P_HEAD] += now_sec() - th;
    return 0;
}

// ------------------------------------------------------------------ MTP draft head
State *mtp_state_new(const Model *m, int max_ctx) {
    State *s = calloc(1, sizeof *s);
    s->max_ctx = max_ctx;
    s->attn_idx = calloc(m->n_layer + 1, sizeof(int)); s->lin_idx = calloc(m->n_layer + 1, sizeof(int));
    size_t kvn = (size_t)max_ctx * m->n_head_kv * m->head_dim;
    s->kc = calloc(kvn, 2); s->vc = calloc(kvn, 2);
    return s;
}
static float *mtp_logits;
double mtp_prof[9];
int mtp_forward(Model *m, State *ms, const int *tokens, const float *h, int N, int pos0, float *h_out, int want_logits, float *pmax) {
    work_init(m);
    if (!mtp_logits) mtp_logits = malloc((size_t)m->n_draft * 4);
    const int E = m->n_embd, hc = m->hc, HE = hc * E, il = m->n_layer;
    Layer *L = &m->L[il];
    double t0 = now_sec();
    // inputs: [enorm(emb(tok)) | hnorm(h_c)] per stream -> eh_proj -> residual stream c
    size_t erb = gt_row_bytes(m->tok_embd->type, E);
    float *cat = W.tmp;   // [MAXT*hc][2E] would not fit: do 4 tokens (16 rows) at a time
    for (int t0_ = 0; t0_ < N; t0_ += MAXT / 4) {
        int nt = N - t0_ < MAXT / 4 ? N - t0_ : MAXT / 4;
        static float *buf; if (!buf) buf = aligned_alloc(64, (size_t)MAXT * 2 * E * 4);
        for (int t = 0; t < nt; t++) {
            float e[4096];
            if (nord_nimg) embed_row(m, tokens[t0_ + t], pos0 + t0_ + t, e);
            else dequant_row(m->tok_embd->type, m->tok_embd->data + (size_t)tokens[t0_ + t] * erb, e, E);
            float se = rms_scale(e, E, m->eps);
            for (int c = 0; c < hc; c++) {
                float *row = buf + (size_t)(t * hc + c) * 2 * E;
                for (int i = 0; i < E; i++) row[i] = e[i] * se * m->mtp_enorm[i];
                const float *hh = h + (size_t)(t0_ + t) * HE + c * E; float sh = rms_scale(hh, E, m->eps);
                for (int i = 0; i < E; i++) row[E + i] = hh[i] * sh * m->mtp_hnorm[c * E + i];
            }
        }
        Act a; quant_rows(&W.a_mid, mat_act_type(&m->mtp_eh), buf, 2 * E, nt * hc, 2 * E, &a);
        MMJ j = { &m->mtp_eh, &a, W.res + (size_t)t0_ * HE, E, 1.0f };
        prof_bytes[P_MISC] += run_mm(&j, 1);
    }
    (void)cat;
    double ta = now_sec(); mtp_prof[0] += ta - t0;
    int save = ms->n_past; ms->n_past = pos0;
    hc_mix(m, N, W.res, L->hc_attn_norm, &L->hc_attn_di, &L->hc_attn_up, 1, W.mixed, W.inject);
    layer_attn(m, ms, il, N, W.mixed, W.blk);
    hc_combine(m, N, W.res, W.blk, W.inject);
    double tf = now_sec(); mtp_prof[1] += tf - ta;
    hc_mix(m, N, W.res, L->hc_ffn_norm, &L->hc_ffn_di, &L->hc_ffn_up, 1, W.mixed, W.inject);
    layer_ffn(m, il, N, W.mixed, W.blk);
    hc_combine(m, N, W.res, W.blk, W.inject);
    double th = now_sec(); mtp_prof[2] += th - tf;
    ms->n_past = save;
    if (h_out) memcpy(h_out, W.res, (size_t)N * HE * 4);
    int best = -1;
    if (want_logits) {
        hc_mix(m, 1, W.res + (size_t)(N - 1) * HE, m->mtp_head_norm, &m->mtp_head_down, &m->mtp_head_up, 0, W.mixed, W.inject);
        Act a; quant_rows(&W.a_ff, mat_act_type(&m->draft_out), W.mixed, E, 1, E, &a);
        MMJ j = { &m->draft_out, &a, mtp_logits, m->n_draft, 1.0f };
        prof_bytes[P_MISC] += run_mm(&j, 1);
        double ts = now_sec(); mtp_prof[3] += ts - th;
        int bi = 0; float mx = mtp_logits[0];
        for (int i = 1; i < m->n_draft; i++) if (mtp_logits[i] > mx) { mx = mtp_logits[i]; bi = i; }
        best = m->draft_ids[bi];
        if (pmax) {
            double s = 0; int i = 0;
#ifdef NORD_VSIG
            if (!nord_hc_scalar) { vf4 m4 = { mx, mx, mx, mx }; for (; i + 4 <= m->n_draft; i += 4) { vf4 v; memcpy(&v, mtp_logits + i, 16); v = vexpf4x(v - m4); s += v[0]; s += v[1]; s += v[2]; s += v[3]; } }
#endif
            for (; i < m->n_draft; i++) s += expf(mtp_logits[i] - mx);
            *pmax = (float)(1.0 / s);
        }
        mtp_prof[4] += now_sec() - ts;
    }
    prof_t[P_MISC] += now_sec() - t0;
    return best;
}

// copy the decode state (after a prefill) so several decode configs can start from the same point
static void qsa_copy(const Model *m, State *d, const State *s, int na);
// copy s into d where the two may have different max_ctx (only the first s->n_past KV rows); d->max_ctx >= s->n_past
void state_copy_prefix(const Model *m, State *d, const State *s, int is_mtp) {
    int na = 0, nl = 0; for (int i = 0; i < m->n_layer; i++) { if (m->L[i].recurrent) nl++; else na++; }
    if (is_mtp) na = 1, nl = 0;
    const size_t row = (size_t)m->n_head_kv * m->head_dim;
    for (int a = 0; a < na; a++) {
        memcpy(d->kc + (size_t)a * d->max_ctx * row, s->kc + (size_t)a * s->max_ctx * row, (size_t)s->n_past * row * 2);
        memcpy(d->vc + (size_t)a * d->max_ctx * row, s->vc + (size_t)a * s->max_ctx * row, (size_t)s->n_past * row * 2);
    }
    if (!is_mtp && d->ik && s->ik) qsa_copy(m, d, s, na);
    if (!is_mtp) {
        int S = m->ssm_d_state, conv_dim = 2 * m->ssm_n_group * S + m->ssm_dt_rank * S;
        memcpy(d->gdn_state, s->gdn_state, (size_t)nl * m->ssm_dt_rank * S * S * 4);
        memcpy(d->conv_state, s->conv_state, (size_t)nl * (m->ssm_d_conv - 1) * conv_dim * 4);
        memcpy(d->ple_state, s->ple_state, (size_t)(m->ple_conv_k - 1) * m->ple_ngram * m->hc * m->n_embd * 4);
        memcpy(d->tok_hist, s->tok_hist, (size_t)s->n_past * sizeof(int));
    }
    d->n_past = s->n_past; d->pending = 0; d->spec = 0;
}
// Snapshot files (serve: per-role prompt cache on the SSD). The first `len` positions of a state: KV rows and QSA keys
// from `kv` (the live state, whose rows below len are still this prompt's), recurrent GDN/conv/PLE state and token history
// from `rec` (the in-RAM snapshot taken at len). is_mtp: the MTP state (KV rows of its one layer only).
// Restoring into a live state costs no extra RAM; the file is ~20.5 KB/token + 63 MB fixed.
static int fw(FILE *f, const void *p, size_t n) { return fwrite(p, 1, n, f) == n ? 0 : -1; }
static int fr(FILE *f, void *p, size_t n) { return fread(p, 1, n, f) == n ? 0 : -1; }
int state_write_prefix(FILE *f, const Model *m, const State *kv, const State *rec, int len, int is_mtp) {
    int na = 0, nl = 0; for (int i = 0; i < m->n_layer; i++) { if (m->L[i].recurrent) nl++; else na++; }
    if (is_mtp) na = 1, nl = 0;
    const size_t row = (size_t)m->n_head_kv * m->head_dim; int r = 0;
    for (int a = 0; a < na; a++) { r |= fw(f, kv->kc + (size_t)a * kv->max_ctx * row, (size_t)len * row * 2); r |= fw(f, kv->vc + (size_t)a * kv->max_ctx * row, (size_t)len * row * 2); }
    if (!is_mtp) {
        const int has_ik = kv->ik != NULL; r |= fw(f, &has_ik, 4);
        if (has_ik) { const size_t D = m->idx_dim, nb = (size_t)len / m->qsa;
            for (int a = 0; a < na; a++) { r |= fw(f, kv->ik + (size_t)a * kv->max_ctx * D, (size_t)len * D * 2); r |= fw(f, kv->ikp + (size_t)a * (kv->max_ctx / m->qsa + 1) * D, nb * D * 2); } }
        int S = m->ssm_d_state, conv_dim = 2 * m->ssm_n_group * S + m->ssm_dt_rank * S;
        r |= fw(f, rec->gdn_state, (size_t)nl * m->ssm_dt_rank * S * S * 4);
        r |= fw(f, rec->conv_state, (size_t)nl * (m->ssm_d_conv - 1) * conv_dim * 4);
        r |= fw(f, rec->ple_state, (size_t)(m->ple_conv_k - 1) * m->ple_ngram * m->hc * m->n_embd * 4);
        r |= fw(f, kv->tok_hist, (size_t)len * sizeof(int));   /* live history: this prompt's tokens below len */
    }
    return r;
}
int state_read_prefix(FILE *f, const Model *m, State *d, int len, int is_mtp) {
    int na = 0, nl = 0; for (int i = 0; i < m->n_layer; i++) { if (m->L[i].recurrent) nl++; else na++; }
    if (is_mtp) na = 1, nl = 0;
    if (len > d->max_ctx) return -1;
    const size_t row = (size_t)m->n_head_kv * m->head_dim; int r = 0;
    for (int a = 0; a < na; a++) { r |= fr(f, d->kc + (size_t)a * d->max_ctx * row, (size_t)len * row * 2); r |= fr(f, d->vc + (size_t)a * d->max_ctx * row, (size_t)len * row * 2); }
    if (!is_mtp) {
        int has_ik = 0; r |= fr(f, &has_ik, 4);
        if (has_ik != (d->ik != NULL)) return -1;
        if (has_ik) { const size_t D = m->idx_dim, nb = (size_t)len / m->qsa;
            for (int a = 0; a < na; a++) { r |= fr(f, d->ik + (size_t)a * d->max_ctx * D, (size_t)len * D * 2); r |= fr(f, d->ikp + (size_t)a * (d->max_ctx / m->qsa + 1) * D, nb * D * 2); } }
        int S = m->ssm_d_state, conv_dim = 2 * m->ssm_n_group * S + m->ssm_dt_rank * S;
        r |= fr(f, d->gdn_state, (size_t)nl * m->ssm_dt_rank * S * S * 4);
        r |= fr(f, d->conv_state, (size_t)nl * (m->ssm_d_conv - 1) * conv_dim * 4);
        r |= fr(f, d->ple_state, (size_t)(m->ple_conv_k - 1) * m->ple_ngram * m->hc * m->n_embd * 4);
        r |= fr(f, d->tok_hist, (size_t)len * sizeof(int));
    }
    if (!r) { d->n_past = len; d->pending = 0; d->spec = 0; }
    return r;
}
// QSA keys of the first n_past cells (raw) and their complete blocks (pooled); the two states may differ in max_ctx
static void qsa_copy(const Model *m, State *d, const State *s, int na) {
    const size_t D = m->idx_dim, nb = (size_t)s->n_past / m->qsa;
    for (int a = 0; a < na; a++) {
        memcpy(d->ik + (size_t)a * d->max_ctx * D, s->ik + (size_t)a * s->max_ctx * D, (size_t)s->n_past * D * 2);
        memcpy(d->ikp + (size_t)a * (d->max_ctx / m->qsa + 1) * D, s->ikp + (size_t)a * (s->max_ctx / m->qsa + 1) * D, nb * D * 2);
    }
}
// everything but the KV rows (recurrent GDN/conv/PLE states, token history, position): for a snapshot whose KV rows are
// still in the live state, so saving and restoring it costs a few MB whatever the context length
void state_copy_nokv(const Model *m, State *d, const State *s) {
    int nl = 0; for (int i = 0; i < m->n_layer; i++) if (m->L[i].recurrent) nl++;
    int S = m->ssm_d_state, conv_dim = 2 * m->ssm_n_group * S + m->ssm_dt_rank * S;
    memcpy(d->gdn_state, s->gdn_state, (size_t)nl * m->ssm_dt_rank * S * S * 4);
    memcpy(d->conv_state, s->conv_state, (size_t)nl * (m->ssm_d_conv - 1) * conv_dim * 4);
    memcpy(d->ple_state, s->ple_state, (size_t)(m->ple_conv_k - 1) * m->ple_ngram * m->hc * m->n_embd * 4);
    memcpy(d->tok_hist, s->tok_hist, (size_t)s->n_past * sizeof(int));
    d->n_past = s->n_past; d->pending = 0; d->spec = 0;
}
void state_copy(const Model *m, State *d, const State *s, int is_mtp) {
    int na = 0, nl = 0; for (int i = 0; i < m->n_layer; i++) { if (m->L[i].recurrent) nl++; else na++; }
    if (is_mtp) na = 1, nl = 0;
    int S = m->ssm_d_state, conv_dim = 2 * m->ssm_n_group * S + m->ssm_dt_rank * S;
    {   // KV: only the first n_past rows of each layer are live (same max_ctx on both sides)
        const size_t row = (size_t)m->n_head_kv * m->head_dim, lay = (size_t)s->max_ctx * row, used = (size_t)s->n_past * row;
        for (int a = 0; a < na; a++) { memcpy(d->kc + a * lay, s->kc + a * lay, used * 2); memcpy(d->vc + a * lay, s->vc + a * lay, used * 2); }
    }
    if (!is_mtp && d->ik && s->ik) qsa_copy(m, d, s, na);
    if (!is_mtp) {
        memcpy(d->gdn_state, s->gdn_state, (size_t)nl * m->ssm_dt_rank * S * S * 4);
        memcpy(d->conv_state, s->conv_state, (size_t)nl * (m->ssm_d_conv - 1) * conv_dim * 4);
        memcpy(d->ple_state, s->ple_state, (size_t)(m->ple_conv_k - 1) * m->ple_ngram * m->hc * m->n_embd * 4);
        memcpy(d->tok_hist, s->tok_hist, (size_t)(s->max_ctx + MAXT) * sizeof(int));
        memcpy(d->h_out, s->h_out, (size_t)MAXT * m->hc * m->n_embd * 4);
    }
    d->n_past = s->n_past; d->pending = 0; d->spec = 0;
}
