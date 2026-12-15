// lora.c: per-request LoRA adapters (SAM: one adapter per role on Qwen4), applied as y += s * B (A x) right after the
// target matmuls: attn_q/k/v/output, ssm_out (linear-attention out projection) and the shared expert's gate/up/down.
// Same semantics as llama.cpp: s = alpha / rank * the request's scale. Adapters are llama.cpp LoRA GGUFs
// (blk.N.<tensor>.weight.lora_a [K x r], .lora_b [r x M]); A and B are kept as f32 (~3x the file, ~50 MB per role).
// Several adapters load at start (--lora a.gguf,b.gguf,...); each request picks one (nord_lora_set) or none.
#include "nord.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

typedef struct { int r, K, M; float *A, *B; } LoraT;   // A: r rows of K, B: M rows of r
static const char *LT_NAMES[NORD_LORA_NT] = { "attn_q", "attn_k", "attn_v", "attn_output", "ssm_out", "ffn_gate_shexp", "ffn_up_shexp", "ffn_down_shexp" };
static LoraT *lt[NORD_LORA_MAX];   // [adapter][layer * NT + target]
static float lalpha[NORD_LORA_MAX]; static int nlora, nlayer;
int nord_lora_cur = -1; float nord_lora_scale = 1.0f;
const char *nord_lora_paths;

int nord_lora_count(void) { return nlora; }
void nord_lora_set(int idx, float scale) { nord_lora_cur = idx >= 0 && idx < nlora ? idx : -1; nord_lora_scale = scale; }

static int load_one(const Model *m, const char *path) {
    if (nlora >= NORD_LORA_MAX) return -1;
    GGUF g; if (gguf_open(&g, path)) { fprintf(stderr, "lora: cannot open %s\n", path); return -1; }
    LoraT *T = calloc((size_t)m->n_layer * NORD_LORA_NT, sizeof *T); int n = 0, rank = 0; char nm[160];
    for (int il = 0; il < m->n_layer; il++)
        for (int k = 0; k < NORD_LORA_NT; k++) {
            snprintf(nm, sizeof nm, "blk.%d.%s.weight.lora_a", il, LT_NAMES[k]); const GTensor *a = gguf_find(&g, nm);
            snprintf(nm, sizeof nm, "blk.%d.%s.weight.lora_b", il, LT_NAMES[k]); const GTensor *b = gguf_find(&g, nm);
            if (!a || !b) continue;
            LoraT *t = &T[il * NORD_LORA_NT + k]; t->K = (int)a->ne[0]; t->r = (int)a->ne[1]; t->M = (int)b->ne[1];
            if ((int)b->ne[0] != t->r) { fprintf(stderr, "lora: %s rank mismatch\n", nm); continue; }
            t->A = malloc((size_t)t->r * t->K * 4); t->B = malloc((size_t)t->M * t->r * 4);
            size_t ra = gt_row_bytes(a->type, t->K), rb = gt_row_bytes(b->type, t->r);
            for (int i = 0; i < t->r; i++) dequant_row(a->type, a->data + (size_t)i * ra, t->A + (size_t)i * t->K, t->K);
            for (int i = 0; i < t->M; i++) dequant_row(b->type, b->data + (size_t)i * rb, t->B + (size_t)i * t->r, t->r);
            rank = t->r; n++;
        }
    float alpha = gguf_f32(&g, "adapter.lora.alpha", (float)rank);
    gguf_release(&g);
    if (!n) { fprintf(stderr, "lora: %s has no tensors for this model\n", path); free(T); return -1; }
    lt[nlora] = T; lalpha[nlora] = alpha; nlayer = m->n_layer;
    fprintf(stderr, "lora %d: %s, %d tensors, rank %d, alpha %.1f\n", nlora, path, n, rank, alpha);
    return nlora++;
}
void nord_lora_load(const Model *m) {
    if (!nord_lora_paths) return;
    char *s = strdup(nord_lora_paths);
    for (char *p = strtok(s, ","); p; p = strtok(NULL, ",")) load_one(m, p);
    free(s);
}

typedef struct { const LoraT *t; const float *x; int ldx; float *y; int ldy; float s; } LCtx;
static void lora_unit(void *vc, int tok, int tid) {
    (void)tid; const LCtx *c = vc; const LoraT *t = c->t; const float *x = c->x + (size_t)tok * c->ldx; float *y = c->y + (size_t)tok * c->ldy;
    float h[256];
    for (int i = 0; i < t->r; i++) { const float *a = t->A + (size_t)i * t->K; float acc = 0; for (int k = 0; k < t->K; k++) acc += a[k] * x[k]; h[i] = acc * c->s; }
    for (int j = 0; j < t->M; j++) { const float *b = t->B + (size_t)j * t->r; float acc = 0; for (int i = 0; i < t->r; i++) acc += b[i] * h[i]; y[j] += acc; }
}
void nord_lora_add(int il, int tgt, const float *x, int ldx, int N, float *y, int ldy) {
    if (nord_lora_cur < 0 || il >= nlayer) return;
    const LoraT *t = &lt[nord_lora_cur][il * NORD_LORA_NT + tgt];
    if (!t->A || t->r > 256) return;
    LCtx c = { t, x, ldx, y, ldy, lalpha[nord_lora_cur] / t->r * nord_lora_scale };
    // test: NORD_LORA_DUMP="layer:target:file" writes token 0's input row and the delta this call adds, once
    static int dumped; const char *dmp = getenv("NORD_LORA_DUMP"); float *y0 = NULL; int dl = -1, dt = -1; char df[512] = "";
    if (dmp && !dumped && sscanf(dmp, "%d:%d:%511s", &dl, &dt, df) == 3 && dl == il && dt == tgt) { y0 = malloc((size_t)t->M * 4); memcpy(y0, y, (size_t)t->M * 4); }
    pool_run(lora_unit, &c, N);
    if (y0) { FILE *f = fopen(df, "wb"); int h[3] = { t->K, t->M, N };
              if (f) { fwrite(h, 4, 3, f); fwrite(x, 4, t->K, f); for (int j = 0; j < t->M; j++) { float d = y[j] - y0[j]; fwrite(&d, 4, 1, f); } fclose(f); }
              free(y0); dumped = 1; }
}
