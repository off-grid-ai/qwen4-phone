// qwen4exp model: load + repack into hugepage arena, forward pass for N tokens (N <= NORD_MAXT).
#define _GNU_SOURCE
#include "nord.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>

#ifndef MAP_HUGE_1GB
#define MAP_HUGE_1GB (30 << 26)
#endif

double prof_t[P_COUNT], prof_bytes[P_COUNT];
const char *prof_names[P_COUNT] = { "embed", "hc_mix", "lin_proj", "gdn+conv", "attn_proj", "attn", "router",
                                    "moe_gate_up", "moe_down", "ple", "head", "misc" };

// ------------------------------------------------------------------ arena
static uint8_t *huge_base; static size_t huge_size, huge_used;
static uint8_t *norm_base; static size_t norm_size, norm_used;

static void arena_init(size_t total, bool verbose) {
    // whole 1 GB pages only: the remainder goes to normal (THP) memory, so a 1.2 GB arena costs 1 page, not 2
    size_t G = 1ul << 30, ng = getenv("NORD_HUGE_CEIL") ? (total + G - 1) / G : total / G;
    for (size_t n = ng; n > 0; n--) {
        void *p = mmap(0, n * G, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_HUGETLB | MAP_HUGE_1GB, -1, 0);
        if (p != MAP_FAILED) { huge_base = p; huge_size = n * G; break; }
    }
    size_t rest = total + (64ul << 20) > huge_size ? total + (64ul << 20) - huge_size : 0;
    if (rest) {
        norm_base = mmap(0, rest, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (norm_base == MAP_FAILED) { perror("mmap arena"); exit(1); }
        madvise(norm_base, rest, MADV_HUGEPAGE);
        norm_size = rest;
    }
    if (verbose) fprintf(stderr, "arena: need %.2f GB, hugetlb 1G pages %.0f GB, normal %.2f GB\n",
                         total / 1e9, huge_size / (double)G, norm_size / 1e9);
}

// ------------------------------------------------------------------ memory pinning (NORD_MLOCK=1)
// Lock every anonymous private mapping (normal arena, side MTP tensors, states, work buffers) so zram never swaps
// per-token data out. File mappings (model gguf, per-layer table) are left alone: they stay demand-paged (MADV_RANDOM).
#include <sys/mman.h>
size_t nord_lock_anon(void) {
    if (!getenv("NORD_MLOCK")) return 0;
    FILE *f = fopen("/proc/self/maps", "r"); if (!f) return 0;
    char line[512]; size_t tot = 0;
    while (fgets(line, sizeof line, f)) {
        unsigned long a, b, off; char perm[8]; unsigned dmaj, dmin; unsigned long ino; char path[400] = "";
        if (sscanf(line, "%lx-%lx %7s %lx %x:%x %lu %399[^\n]", &a, &b, perm, &off, &dmaj, &dmin, &ino, path) < 7) continue;
        if (perm[0] != 'r' || perm[1] != 'w' || perm[3] != 'p' || ino != 0) continue;
        char *p = path; while (*p == ' ') p++;
        if (*p && strcmp(p, "[heap]") && strncmp(p, "[anon:", 6)) continue;          // skip stacks, vdso, hugetlb files
        if ((uint8_t *)a >= huge_base && (uint8_t *)a < huge_base + huge_size) continue; // hugetlb: already resident
        if (mlock((void *)a, b - a) == 0) tot += b - a;
    }
    fclose(f);
    return tot;
}

int nord_ptr_in_arena(const void *p) {
    const uint8_t *q = p; return (q >= huge_base && q < huge_base + huge_size) || (q >= norm_base && q < norm_base + norm_size);
}
static int arena_side;   // side files (MTP) go to ordinary memory
static void *arena_alloc(size_t n) {
    if (arena_side) { void *p = NULL; if (posix_memalign(&p, 64, (n + 63) & ~(size_t)63)) { perror("side alloc"); exit(1); } return p; }
    n = (n + 127) & ~(size_t)127;
    if (huge_used + n <= huge_size) { void *p = huge_base + huge_used; huge_used += n; return p; }
    if (norm_used + n <= norm_size) { void *p = norm_base + norm_used; norm_used += n; return p; }
    fprintf(stderr, "arena exhausted\n"); exit(1);
}

// ------------------------------------------------------------------ tensor helpers
const char *nord_dense_path;   // --dense: side gguf of requantized dense matrices (tools/dquant), used in place of the model's
static GGUF dgs[8]; static int have_dg;   // --dense a.gguf[,b.gguf..]: first file holding a tensor wins
static const GTensor *dg_find(const char *name) { for (int i = 0; i < have_dg; i++) { const GTensor *t = gguf_find(&dgs[i], name); if (t) return t; } return NULL; }
static const GTensor *T(Model *m, const char *fmt, int il, bool req) {
    char name[128]; snprintf(name, sizeof name, fmt, il);
    const GTensor *t = have_dg && !arena_side ? dg_find(name) : NULL;
    if (!t) t = gguf_find(&m->g, name);
    if (!t && req) { fprintf(stderr, "missing tensor %s\n", name); exit(1); }
    return t;
}
static float *load_f32(const GTensor *t) {
    int64_t n = t->ne[0] * t->ne[1] * t->ne[2];
    float *p = malloc(n * 4);
    dequant_row(t->type, t->data, p, n);
    return p;
}
static size_t mat_bytes(const GTensor *t) { return t->nbytes; }

// repack M rows (K each) of gguf data into a Mat in the arena (dst may be preallocated)
static Mat make_mat_at(int type, const uint8_t *src, int M, int K, uint8_t *dst) {
    Mat w = { 0 }; w.M = M; w.K = K;
    size_t rb = gt_row_bytes(type, K);
    switch (type) {
    case GT_F32: w.fmt = NF_F32; w.stride = rb; memcpy(dst, src, rb * M); break;
    case GT_Q8_0: if (getenv("NORD_Q8S") && K % 256 == 0) {   // 8-bit, one f32 scale per (row, 256): int32 accumulation per superblock
        w.fmt = NF_Q8S; const int SB = atoi(getenv("NORD_Q8S")) == 64 ? 64 : 256, nb = K / SB; w.stride = (size_t)nb * (16 + 4 * SB); float *row = malloc(K * 4);
        if (M % 4) { fprintf(stderr, "rows %d not multiple of 4\n", M); exit(1); }
        for (int r = 0; r < M; r++) {
            dequant_row(GT_Q8_0, src + (size_t)r * rb, row, K);
            for (int b = 0; b < nb; b++) {
                uint8_t *o = dst + (size_t)(r / 4) * w.stride + (size_t)b * (16 + 4 * SB); const float *x = row + SB * b;
                float amax = 0; for (int j = 0; j < SB; j++) amax = fmaxf(amax, fabsf(x[j]));
                float d = amax / 127, id = d ? 1 / d : 0; memcpy(o + 4 * (r & 3), &d, 4);
                for (int j = 0; j < SB; j++) o[16 + 16 * (j >> 2) + 4 * (r & 3) + (j & 3)] = (uint8_t)(int8_t)lrintf(x[j] * id);
            }
        }
        free(row); break;
    } /* fallthrough */
    case GT_Q4_0: case GT_Q4_1: case GT_IQ4_NL: {
        int sb = type == GT_Q8_0 ? 34 : type == GT_Q4_0 || type == GT_IQ4_NL ? 18 : 20;     // gguf block bytes
        int qb = type == GT_Q8_0 ? 32 : 16;                             // quant bytes per row-block
        int hb = type == GT_Q4_1 ? 4 : 2;                               // header bytes per row-block
        int BB = 4 * sb;                                                // interleaved block bytes
        w.fmt = type == GT_Q8_0 ? NF_Q8X4 : type == GT_Q4_0 ? NF_Q4X4 : type == GT_IQ4_NL ? NF_IQ4X4 : NF_Q41X4;
        int nb = K / 32; w.stride = (size_t)nb * BB;
        if (M % 4) { fprintf(stderr, "rows %d not multiple of 4\n", M); exit(1); }
        for (int g = 0; g < M / 4; g++)
            for (int b = 0; b < nb; b++) {
                uint8_t *o = dst + (size_t)g * w.stride + (size_t)b * BB;
                for (int r = 0; r < 4; r++) {
                    const uint8_t *s = src + (size_t)(4 * g + r) * rb + (size_t)b * sb;
                    memcpy(o + 2 * r, s, 2);                                   // d
                    if (hb == 4) memcpy(o + 8 + 2 * r, s + 2, 2);             // m
                    if (type == GT_Q8_0)        // lane layout: group g holds rows 0..3 x k 4g..4g+3
                        for (int gg = 0; gg < 8; gg++) memcpy(o + 8 + 16 * gg + 4 * r, s + 2 + 4 * gg, 4);
                    else if (type == GT_Q4_0)   // chunk c byte 4r+j = gguf byte 4c+j, nibbles made signed
                        for (int c = 0; c < 4; c++) for (int j = 0; j < 4; j++) o[8 + 16 * c + 4 * r + j] = s[2 + 4 * c + j] ^ 0x88;
                    else if (type == GT_IQ4_NL) // same lane layout, nibbles stay table indices
                        for (int c = 0; c < 4; c++) for (int j = 0; j < 4; j++) o[8 + 16 * c + 4 * r + j] = s[2 + 4 * c + j];
                    else memcpy(o + 4 * hb + qb * r, s + hb, qb);              // Q4_1: row-major quants
                }
            }
        break; }
    case GT_IQ2_XXS: case GT_IQ2_XS: case GT_IQ3_XXS: case GT_IQ3_S:
        w.fmt = type == GT_IQ2_XXS ? NF_IQ2XXS : type == GT_IQ2_XS ? NF_IQ2XS : type == GT_IQ3_XXS ? NF_IQ3XXS : NF_IQ3S;
        w.stride = rb; memcpy(dst, src, rb * M); break;
    case GT_Q4T: w.fmt = getenv("NORD_Q4S_A64") ? NF_Q4TA : NF_Q4T; w.stride = (size_t)(K / 256) * 560; memcpy(dst, src, w.stride * (M / 4)); break;
    case GT_Q4S: w.fmt = getenv("NORD_Q4S_A64") ? NF_Q4SA : NF_Q4S; w.stride = (size_t)(K / 256) * 560; memcpy(dst, src, w.stride * (M / 4)); break;   // tools/dquant
    case GT_Q8S: w.fmt = NF_Q8S; w.stride = (size_t)(K / 64) * 272; memcpy(dst, src, w.stride * (M / 4)); break;
    case GT_Q2R: case GT_Q3R:   // already interleaved by tools/requant
        w.fmt = type == GT_Q2R ? NF_Q2R : NF_Q3R; w.stride = rb * 4; memcpy(dst, src, rb * M); break;
    default: fprintf(stderr, "unsupported matrix type %s\n", gt_name(type)); exit(1);
    }
    w.data = dst;
    return w;
}
static Mat make_mat(const GTensor *t) {
    uint8_t *dst = arena_alloc(t->nbytes);
    return make_mat_at(t->type, t->data, t->ne[1], t->ne[0], dst);
}
// optional: requantize a matrix to Q4_0 at load (used to test 4-bit hyper-connection matrices)
static void q4_0_row(const float *x, uint8_t *o, int K) {
    for (int b = 0; b < K / 32; b++, x += 32, o += 18) {
        float amax = 0, mx = 0; for (int j = 0; j < 32; j++) if (fabsf(x[j]) > amax) { amax = fabsf(x[j]); mx = x[j]; }
        float d = mx / -8, id = d ? 1.f / d : 0; uint16_t h = f32_to_fp16(d); memcpy(o, &h, 2);
        for (int j = 0; j < 16; j++) {
            int a = (int)(x[j] * id + 8.5f), c = (int)(x[j + 16] * id + 8.5f); a = a > 15 ? 15 : a; c = c > 15 ? 15 : c;
            o[2 + j] = a | (c << 4);
        }
    }
}
static Mat make_mat_q4(const GTensor *t) {
    int M = t->ne[1], K = t->ne[0]; size_t rb = (size_t)K / 32 * 18;
    uint8_t *tmp = malloc(rb * M); float *row = malloc(K * 4); size_t srb = gt_row_bytes(t->type, K);
    for (int r = 0; r < M; r++) { dequant_row(t->type, t->data + srb * r, row, K); q4_0_row(row, tmp + rb * r, K); }
    Mat w = make_mat_at(GT_Q4_0, tmp, M, K, arena_alloc(rb * M));
    free(tmp); free(row); return w;
}
static void q8_0_row(const float *x, uint8_t *o, int K) {
    for (int b = 0; b < K / 32; b++, x += 32, o += 34) {
        float amax = 0; for (int j = 0; j < 32; j++) amax = fmaxf(amax, fabsf(x[j]));
        float d = amax / 127, id = d ? 1.f / d : 0; uint16_t h = f32_to_fp16(d); memcpy(o, &h, 2);
        for (int j = 0; j < 32; j++) o[2 + j] = (uint8_t)(int8_t)lrintf(x[j] * id);
    }
}
// router: F32 (8-bit with NORD_ROUTER_Q8: measured KL 0.89-1.02 vs 0.86 on 48 positions, and no faster)
static Mat make_mat_router(const GTensor *t) {
    if (!getenv("NORD_ROUTER_Q8") || t->type != GT_F32 || t->ne[1] % 4 || t->ne[0] % 32) return make_mat(t);
    int M = t->ne[1], K = t->ne[0]; size_t rb = (size_t)K / 32 * 34;
    uint8_t *tmp = malloc(rb * M);
    for (int r = 0; r < M; r++) q8_0_row((const float *)t->data + (size_t)K * r, tmp + rb * r, K);
    Mat w = make_mat_at(GT_Q8_0, tmp, M, K, arena_alloc(rb * M));
    free(tmp); return w;
}
static Mat make_mat_hc(const GTensor *t) { return getenv("HC4") ? make_mat_q4(t) : make_mat(t); }
static size_t mat_total_bytes(const Mat *w) { return NF_IS_X4(w->fmt) ? w->stride * (w->M / 4) : w->stride * w->M; }

const char *nord_expmap_path;    // --expmap: int32 L, E, then L*E source expert ids (tools/expmap) for subset loads
// NVQ2 expert side file (quant/nvq_convert.py): "NVQ2" u32 ver, u32 n_layer, u32 n_expert, then per (layer, gate/up/down):
// u32 M, u32 K, u64 offset, u64 bytes_per_expert; expert blob = 512 B codebooks + M rows of (2 + K/64 + K/4) bytes
typedef struct { uint32_t M, K; uint64_t off, bpe; } NvqEnt;
// NVQ3 (mixed bit-widths, quant/nvq3_pack.py): "NVQ3" u32 ver=1, u32 n_layer, u32 n_expert, then n_layer*3 x {u32 M, u32 K}
// (gate, up, down per layer), then n_layer*3*n_expert x Nvq3Exp (tensor-major, expert-minor): each expert has its own format
// code, row stride, offset and byte count. Format codes: 1 = NVQ2 (V2K4-F16, the same blob as an NVQ2 file's expert).
typedef struct { uint8_t fmt, pad[3]; uint32_t stride; uint64_t off, bytes; } Nvq3Exp;
typedef struct { uint32_t M, K; } Nvq3Ten;
const char *nord_nvq_rank_path; int nord_nvq_hot;   // --nvq-rank FILE --nvq-hot N: the N hottest experts per layer in RAM, the rest on flash
static int *nvq_rank, nvq_rank_E;
int nord_ptr_in_arena(const void *p);
static GGUF nvf; static int have_nvq, nvq_L, nvq_E; static const NvqEnt *nvq_ent; static int *nvq_map, nvq_map_E;
static int nvq_ver;   // 2 = NVQ2 (one format per tensor), 3 = NVQ3 (per-expert format)
static const Nvq3Ten *nvq3_ten; static const Nvq3Exp *nvq3_exp;
// one expert matrix (layer il, k = 0 gate / 1 up / 2 down, source expert se) as a Mat whose data points into the file mapping
static Mat nvq_mat(int il, int k, int se, size_t *bytes) {
    if (nvq_ver == 2) {
        const NvqEnt *en = &nvq_ent[il * 3 + k];
        *bytes = en->bpe;
        Mat w = { NF_NVQ2, (int)en->M, (int)en->K, (uint8_t *)nvf.map + en->off + (size_t)se * en->bpe, 2 + en->K / 64 + en->K / 4 };
        return w;
    }
    const Nvq3Ten *tn = &nvq3_ten[il * 3 + k]; const Nvq3Exp *ex = &nvq3_exp[((size_t)il * 3 + k) * nvq_E + se];
    int fmt;
    switch (ex->fmt) {
        case 1: fmt = NF_NVQ2; if (ex->stride != 2 + tn->K / 64 + tn->K / 4) { fprintf(stderr, "NVQ3: bad NVQ2 stride L%d k%d e%d\n", il, k, se); exit(1); } break;
        default: fprintf(stderr, "NVQ3: unknown expert format %d (L%d k%d e%d)\n", ex->fmt, il, k, se); exit(1);
    }
    *bytes = ex->bytes;
    Mat w = { fmt, (int)tn->M, (int)tn->K, (uint8_t *)nvf.map + ex->off, (int)ex->stride };
    return w;
}
static void nvq_hot_mask(int il, int E, uint8_t *hot) {   // 1 = expert e (loaded index) is held in RAM
    memset(hot, 1, E);
    if (nvq_rank && nord_nvq_hot < E) { memset(hot, 0, E); for (int r = 0; r < nord_nvq_hot; r++) hot[nvq_rank[il * nvq_rank_E + r]] = 1; }
}
static int nvq_open(const char *path) {
    if (gguf_open_raw(&nvf, path)) return -1;
    if (!memcmp(nvf.map, "NVQ2", 4)) nvq_ver = 2;
    else if (!memcmp(nvf.map, "NVQ3", 4)) nvq_ver = 3;
    else { fprintf(stderr, "%s: not an NVQ2/NVQ3 file\n", path); return -1; }
    const uint32_t *h = (const uint32_t *)(nvf.map + 4); nvq_L = h[1]; nvq_E = h[2]; nvq_ent = (const NvqEnt *)(nvf.map + 16);
    if (nvq_ver == 3) {
        if (h[0] != 1) { fprintf(stderr, "%s: NVQ3 version %u not supported\n", path, h[0]); return -1; }
        nvq3_ten = (const Nvq3Ten *)(nvf.map + 16); nvq3_exp = (const Nvq3Exp *)(nvf.map + 16 + (size_t)nvq_L * 3 * sizeof(Nvq3Ten));
    }
    if (nord_expmap_path) {
        FILE *f = fopen(nord_expmap_path, "rb"); int hl[2]; if (!f || fread(hl, 4, 2, f) != 2) { perror(nord_expmap_path); return -1; }
        nvq_map_E = hl[1]; nvq_map = malloc(sizeof(int) * hl[0] * hl[1]); if (fread(nvq_map, 4, (size_t)hl[0] * hl[1], f) != (size_t)hl[0] * hl[1]) return -1; fclose(f);
    }
    if (nord_nvq_rank_path && nord_nvq_hot > 0) {   // rank file: int L, int E, then per layer E expert ids hottest first
        FILE *f = fopen(nord_nvq_rank_path, "rb"); int hl[2]; if (!f || fread(hl, 4, 2, f) != 2) { perror(nord_nvq_rank_path); return -1; }
        nvq_rank_E = hl[1]; nvq_rank = malloc(sizeof(int) * hl[0] * hl[1]);
        if (fread(nvq_rank, 4, (size_t)hl[0] * hl[1], f) != (size_t)hl[0] * hl[1]) return -1; fclose(f);
    }
    have_nvq = 1; return 0;
}
// NORD_NVQD=file: dense tensors as NVQ2 (quant/nvq_dense.py, version 2): u32 n, u32 1, then n x {char name[64], u32 M, u32 K, u64 off, u64 bytes}
static GGUF nvd; static int nvd_state;   // 0 unopened, 1 open, -1 none
static int nvd_mat(const char *fmt, int il, Mat *w) {
    if (!nvd_state) { const char *p = getenv("NORD_NVQD"); nvd_state = -1;
        if (p && *p && !gguf_open_raw(&nvd, p) && !memcmp(nvd.map, "NVQ2", 4) && ((const uint32_t *)(nvd.map + 4))[0] == 2) nvd_state = 1;
        else if (p && *p) { fprintf(stderr, "NORD_NVQD %s: not a dense NVQ2 file\n", p); exit(1); } }
    if (nvd_state < 1) return 0;
    char name[128]; snprintf(name, sizeof name, fmt, il);
    const uint32_t n = ((const uint32_t *)(nvd.map + 4))[1];
    for (uint32_t i = 0; i < n; i++) {
        const uint8_t *e = nvd.map + 16 + (size_t)i * 88; if (strncmp((const char *)e, name, 64)) continue;
        uint32_t M, K; uint64_t off, nb; memcpy(&M, e + 64, 4); memcpy(&K, e + 68, 4); memcpy(&off, e + 72, 8); memcpy(&nb, e + 80, 8);
        uint8_t *dst = arena_alloc(nb); memcpy(dst, nvd.map + off, nb);
        Mat m = { NF_NVQ2, (int)M, (int)K, dst, 2 + K / 64 + K / 4 }; *w = m; return 1;
    }
    return 0;
}
const char *nord_experts_path;   // optional side file with requantized experts (tools/requant)
static GGUF xg; static int have_xg;
// NORD_EXP_KINDS="gate,up" takes only those expert matrices from the side file (default: all three)
static int xg_kind(const char *name) {
    const char *k = getenv("NORD_EXP_KINDS"); if (!k) return 1;
    return (strstr(name, "ffn_gate_exps") && strstr(k, "gate")) || (strstr(name, "ffn_up_exps") && strstr(k, "up")) ||
           (strstr(name, "ffn_down_exps") && strstr(k, "down"));
}
int model_load(Model *m, const char *path, bool verbose) {
    memset(m, 0, sizeof *m);
    if (gguf_open(&m->g, path)) return -1;
    GGUF *g = &m->g;
#define U(k) gguf_u32(g, "qwen4exp." k, 0)
    m->n_embd = U("embedding_length"); m->n_layer = U("block_count"); m->n_head = U("attention.head_count");
    m->n_head_kv = U("attention.head_count_kv"); m->head_dim = U("attention.key_length");
    m->n_expert = U("expert_count"); m->n_expert_used = U("expert_used_count");
    if (getenv("NORD_TOPK")) m->n_expert_used = atoi(getenv("NORD_TOPK"));   // routed experts per token (held-out: 8 = 90.46%, 7 = 90.22%, 6 = 89.88%)
    m->n_ff_exp = U("expert_feed_forward_length"); m->n_ff_sh = U("expert_shared_feed_forward_length");
    m->hc = U("hyper_connection.count"); m->hc_lr = U("hyper_connection.low_rank");
    m->rope_dims = U("rope.dimension_count"); m->rope_base = gguf_f32(g, "qwen4exp.rope.freq_base", 1e7f);
    m->eps = gguf_f32(g, "qwen4exp.attention.layer_norm_rms_epsilon", 1e-6f);
    m->ssm_d_conv = U("ssm.conv_kernel"); m->ssm_d_state = U("ssm.state_size"); m->ssm_n_group = U("ssm.group_count");
    m->ssm_dt_rank = U("ssm.time_step_rank"); m->ssm_d_inner = U("ssm.inner_size");
    m->idx_heads = U("attention.indexer.head_count"); m->idx_dim = U("attention.indexer.key_length"); m->idx_topk = U("attention.indexer.top_k");
    if (getenv("NORD_QSA_TOPK")) m->idx_topk = atoi(getenv("NORD_QSA_TOPK"));   // test only: QSA past fewer cells (llama.cpp --override-kv ...indexer.top_k)
    int64_t cr[128] = { 0 }; int ncr = gguf_arr_i64(g, "qwen4exp.attention.compress_ratios", cr, 128);
    for (int i = 0; i < ncr && i < 128; i++) if (cr[i] > 1) m->qsa = (int)cr[i];   // QSA block size; set back to 0 if the indexer is missing
    int64_t pl[4]; m->ple_layer = gguf_arr_i64(g, "qwen4exp.ple.layers", pl, 4) ? (int)pl[0] : -1;
    m->ple_ngram = U("ple.ngram_size"); m->ple_heads_per_ngram = U("ple.heads_per_ngram"); m->ple_conv_k = U("ple.conv_kernel");
    m->ple_eos = U("ple.eos_token_id"); m->ple_dim = U("embedding_length_per_layer_input");
    m->ple_n_heads = (m->ple_ngram - 1) * m->ple_heads_per_ngram;
    gguf_arr_u64(g, "qwen4exp.ple.layer_multipliers", m->ple_mult, 8);
    gguf_arr_u64(g, "qwen4exp.ple.head_offsets", m->ple_off, 32);
    gguf_arr_u64(g, "qwen4exp.ple.head_vocab_sizes", m->ple_vocab, 32);
    int64_t rec[128]; gguf_arr_i64(g, "qwen4exp.attention.recurrent_layers", rec, 128);

    m->tok_embd = T(m, "token_embd.weight", 0, true);
    m->n_vocab = m->tok_embd->ne[1];

    // size the arena: every matrix we repack
    if (nord_dense_path) {
        char buf[1024]; snprintf(buf, sizeof buf, "%s", nord_dense_path);
        for (char *p = strtok(buf, ","); p && have_dg < 8; p = strtok(NULL, ",")) { if (gguf_open(&dgs[have_dg], p)) return -1; have_dg++; }
    }
    // PLE table: stays in its file mapping (a --dense side gguf may hold it, e.g. PLEVQ rows + codebook from tools/ple_vq.py)
    m->ple_tab = T(m, "per_layer_token_embd.weight", 0, false);
    if (m->ple_tab && (m->ple_tab->type == GT_PLEVQ8 || m->ple_tab->type == GT_PLEVQ10 || m->ple_tab->type == GT_PLEVQ12)) {
        const GTensor *cb = T(m, "per_layer_token_embd.codebook", 0, true);
        int k = m->ple_tab->type == GT_PLEVQ8 ? 8 : m->ple_tab->type == GT_PLEVQ10 ? 10 : 12;
        if (cb->ne[0] != 4 || cb->ne[1] != (1 << k)) { fprintf(stderr, "PLE codebook shape %lldx%lld, want 4x%d\n", (long long)cb->ne[0], (long long)cb->ne[1], 1 << k); return -1; }
        nord_ple_cb = load_f32(cb);
    }
    if (nord_experts_path && strstr(nord_experts_path, ".nvq")) { if (nvq_open(nord_experts_path)) return -1; }
    else if (nord_experts_path) { if (gguf_open(&xg, nord_experts_path)) return -1; have_xg = 1; }
    size_t total = 0;
    for (int i = 0; i < m->g.n_t; i++) {
        const GTensor *t = &m->g.t[i];
        if (t == m->tok_embd || t == m->ple_tab || !strncmp(t->name, "per_layer_token_embd", 20) || t->ndim < 2 || t->ne[1] == 1) continue;
        if (strstr(t->name, "indexer") || strstr(t->name, "conv1d")) continue;
        if (have_xg && strstr(t->name, "_exps.") && xg_kind(t->name)) continue;
        if (have_nvq && strstr(t->name, "_exps.")) continue;
        const GTensor *o = have_dg ? dg_find(t->name) : NULL;
        total += (o ? o->nbytes : t->nbytes) + 128;
    }
    if (have_xg) for (int i = 0; i < xg.n_t; i++) if (xg_kind(xg.t[i].name)) total += xg.t[i].nbytes + 128;
    if (have_nvq) {
        int E = nvq_map ? nvq_map_E : nvq_E;   // cold experts stay in the file mapping and take no arena
        uint8_t hot[1024];
        for (int il = 0; il < nvq_L; il++) {
            nvq_hot_mask(il, E, hot);
            for (int k = 0; k < 3; k++) {
                for (int e = 0; e < E; e++) if (hot[e]) { size_t b; nvq_mat(il, k, nvq_map ? nvq_map[il * nvq_map_E + e] : e, &b); total += b + 128; }
                total += 128;
            }
        }
    }
    arena_init(total, verbose);

    double t0 = now_sec();
    // dense first (read every token), experts last
    m->output = make_mat(T(m, "output.weight", 0, true));
    m->head_down = make_mat(T(m, "output_hc_down.weight", 0, true));
    m->head_up = make_mat(T(m, "output_hc_up.weight", 0, true));
    m->head_norm = load_f32(T(m, "output_hc_norm.weight", 0, true));
    m->L = calloc(m->n_layer, sizeof(Layer));
    for (int il = 0; il < m->n_layer; il++) {
        Layer *L = &m->L[il];
        L->recurrent = (int)rec[il];
        L->hc_attn_di = make_mat_hc(T(m, "blk.%d.hc_attn_down_inject.weight", il, true));
        L->hc_attn_up = make_mat_hc(T(m, "blk.%d.hc_attn_up.weight", il, true));
        L->hc_ffn_di = make_mat_hc(T(m, "blk.%d.hc_ffn_down_inject.weight", il, true));
        L->hc_ffn_up = make_mat_hc(T(m, "blk.%d.hc_ffn_up.weight", il, true));
        L->hc_attn_norm = load_f32(T(m, "blk.%d.hc_attn_norm.weight", il, true));
        L->hc_ffn_norm = load_f32(T(m, "blk.%d.hc_ffn_norm.weight", il, true));
        if (L->recurrent) {
            if (!nvd_mat("blk.%d.attn_qkv_gate.weight", il, &L->qkvz)) L->qkvz = make_mat(T(m, "blk.%d.attn_qkv_gate.weight", il, true));
            L->ba = make_mat(T(m, "blk.%d.ssm_beta_alpha.weight", il, true));
            L->ssm_out = make_mat(T(m, "blk.%d.ssm_out.weight", il, true));
            L->conv_w = load_f32(T(m, "blk.%d.ssm_conv1d.weight", il, true));
            L->dt_bias = load_f32(T(m, "blk.%d.ssm_dt.bias", il, true));
            L->ssm_a = load_f32(T(m, "blk.%d.ssm_a", il, true));
            L->ssm_norm = load_f32(T(m, "blk.%d.ssm_norm.weight", il, true));
        } else {
            L->wq = make_mat(T(m, "blk.%d.attn_q.weight", il, true));
            L->wk = make_mat(T(m, "blk.%d.attn_k.weight", il, true));
            L->wv = make_mat(T(m, "blk.%d.attn_v.weight", il, true));
            L->wo = make_mat(T(m, "blk.%d.attn_output.weight", il, true));
            L->q_norm = load_f32(T(m, "blk.%d.attn_q_norm.weight", il, true));
            L->k_norm = load_f32(T(m, "blk.%d.attn_k_norm.weight", il, true));
            // QSA indexer (Qwen4 sparse attention): past idx_topk cells each token attends to its top blocks only.
            // f32 copies, ~5 MB a layer. NORD_DENSE=1 = the old dense attention (A/B only: off-model past idx_topk).
            const GTensor *iq = T(m, "blk.%d.indexer.q_proj.weight", il, false), *ik = T(m, "blk.%d.indexer.k_proj.weight", il, false);
            if (m->qsa && m->idx_heads && m->idx_dim && m->idx_topk && iq && ik && !getenv("NORD_DENSE")) {
                L->iq_w = load_f32(iq); L->ik_w = load_f32(ik);
                L->idx_q_norm = load_f32(T(m, "blk.%d.indexer.q_norm.weight", il, true));
                L->idx_k_norm = load_f32(T(m, "blk.%d.indexer.k_norm.weight", il, true));
            }
        }
        if (il == m->ple_layer) {
            L->ple = 1;
            L->ple_key = make_mat(T(m, "blk.%d.ple_key.weight", il, true));
            L->ple_value = make_mat(T(m, "blk.%d.ple_value.weight", il, true));
            L->ple_norm_key = load_f32(T(m, "blk.%d.ple_norm_key.weight", il, true));
            L->ple_norm_query = load_f32(T(m, "blk.%d.ple_norm_query.weight", il, true));
            L->ple_norm_conv = load_f32(T(m, "blk.%d.ple_norm_conv.weight", il, true));
            L->ple_conv_w = load_f32(T(m, "blk.%d.ple_conv1d.weight", il, true));
        }
        L->router = make_mat_router(T(m, "blk.%d.ffn_gate_inp.weight", il, true));
        L->shexp_gate_inp = load_f32(T(m, "blk.%d.ffn_gate_inp_shexp.weight", il, true));
        L->sh_gate = make_mat(T(m, "blk.%d.ffn_gate_shexp.weight", il, true));
        L->sh_up = make_mat(T(m, "blk.%d.ffn_up_shexp.weight", il, true));
        L->sh_down = make_mat(T(m, "blk.%d.ffn_down_shexp.weight", il, true));
    }
    { int any = 0; for (int il = 0; il < m->n_layer; il++) any |= m->L[il].iq_w != NULL; if (!any) m->qsa = 0;
      if (verbose) fprintf(stderr, "attention: %s\n", m->qsa ? "QSA (indexer top blocks past the top-k cells)" : "dense"); }
    for (int il = 0; il < m->n_layer; il++) {
        Layer *L = &m->L[il];
        if (have_nvq) {
            int E = nvq_map ? nvq_map_E : nvq_E; m->n_expert = E;
            L->e_gate = calloc(E, sizeof(Mat)); L->e_up = calloc(E, sizeof(Mat)); L->e_down = calloc(E, sizeof(Mat));
            Mat *ms[3] = { L->e_gate, L->e_up, L->e_down };
            uint8_t hot[1024]; nvq_hot_mask(il, E, hot);
            L->nvq_exps = 1;
            for (int k = 0; k < 3; k++) {
                for (int e = 0; e < E; e++) {
                    int se = nvq_map ? nvq_map[il * nvq_map_E + e] : e;
                    size_t b; Mat w = nvq_mat(il, k, se, &b);   // cold: data stays in the file mapping, read from flash on use
                    if (hot[e]) { uint8_t *dst = arena_alloc(b); memcpy(dst, w.data, b); w.data = dst; }
                    ms[k][e] = w;
                }
            }
            // gate/up share one activation quantization per layer (forward.c quantizes x for e_gate[0]'s type)
            for (int e = 1; e < E; e++)
                if (mat_act_type(&L->e_gate[e]) != mat_act_type(&L->e_gate[0]) || mat_act_type(&L->e_up[e]) != mat_act_type(&L->e_gate[0])) {
                    fprintf(stderr, "NVQ3: L%d expert %d gate/up activation type differs from expert 0\n", il, e); exit(1); }
            if (verbose && il % 10 == 9) fprintf(stderr, "  loaded %d layers (%.1fs)\n", il + 1, now_sec() - t0);
            continue;
        }
        const GTensor *tg = T(m, "blk.%d.ffn_gate_exps.weight", il, true), *tu = T(m, "blk.%d.ffn_up_exps.weight", il, true),
                      *td = T(m, "blk.%d.ffn_down_exps.weight", il, true);
        if (have_xg) {
            GGUF save = m->g; m->g = xg;
            if (xg_kind("ffn_gate_exps")) tg = T(m, "blk.%d.ffn_gate_exps.weight", il, true);
            if (xg_kind("ffn_up_exps")) tu = T(m, "blk.%d.ffn_up_exps.weight", il, true);
            if (xg_kind("ffn_down_exps")) td = T(m, "blk.%d.ffn_down_exps.weight", il, true);
            m->g = save;
        }
        int E = tg->ne[2]; m->n_expert = E;
        L->e_gate = calloc(E, sizeof(Mat)); L->e_up = calloc(E, sizeof(Mat)); L->e_down = calloc(E, sizeof(Mat));
        const GTensor *ts[3] = { tg, tu, td }; Mat *ms[3] = { L->e_gate, L->e_up, L->e_down };
        for (int k = 0; k < 3; k++) {
            uint8_t *dst = arena_alloc(mat_bytes(ts[k]));
            size_t per = ts[k]->nbytes / E;
            for (int e = 0; e < E; e++) ms[k][e] = make_mat_at(ts[k]->type, ts[k]->data + e * per, ts[k]->ne[1], ts[k]->ne[0], dst + e * per);
        }
        if (verbose && il % 10 == 9) fprintf(stderr, "  loaded %d layers (%.1fs)\n", il + 1, now_sec() - t0);
    }
    if (verbose) {
        const Layer *L0 = &m->L[0];
        fprintf(stderr, "model: %d layers, embd %d, experts %d/%d, vocab %d, hc %d, ple layer %d; experts %s/%s, out fmt %d; arena used %.2f GB huge + %.2f GB normal; load %.1fs\n",
                m->n_layer, m->n_embd, m->n_expert_used, m->n_expert, m->n_vocab, m->hc, m->ple_layer,
                have_nvq ? "nvq2" : gt_name(T(m, "blk.%d.ffn_gate_exps.weight", 0, true)->type),
                have_nvq ? "nvq2" : gt_name(T(m, "blk.%d.ffn_down_exps.weight", 0, true)->type),   // a slim trunk (no *_exps) is fine with NVQ experts
                m->output.fmt, huge_used / 1e9, norm_used / 1e9, now_sec() - t0);
        (void)L0;
    }
    gguf_release(&m->g); if (have_xg) gguf_release(&xg); if (have_nvq) gguf_release(&nvf); for (int i = 0; i < have_dg; i++) gguf_release(&dgs[i]);   // weights now live in the arena: drop the file pages
    return 0;
}

// ------------------------------------------------------------------ MTP side file
const char *nord_mtp_experts_path;   // --mtp-experts
int model_load_mtp(Model *m, const char *path, const char *vocab_path) {
    GGUF main = m->g;
    if (gguf_open(&m->mg, path)) return -1;
    m->g = m->mg; arena_side = 1;
    int il = m->n_layer;
    m->L = realloc(m->L, (m->n_layer + 1) * sizeof(Layer));
    Layer *L = &m->L[il]; memset(L, 0, sizeof *L);
    L->hc_attn_di = make_mat(T(m, "blk.%d.hc_attn_down_inject.weight", il, true));
    L->hc_attn_up = make_mat(T(m, "blk.%d.hc_attn_up.weight", il, true));
    L->hc_ffn_di = make_mat(T(m, "blk.%d.hc_ffn_down_inject.weight", il, true));
    L->hc_ffn_up = make_mat(T(m, "blk.%d.hc_ffn_up.weight", il, true));
    L->hc_attn_norm = load_f32(T(m, "blk.%d.hc_attn_norm.weight", il, true));
    L->hc_ffn_norm = load_f32(T(m, "blk.%d.hc_ffn_norm.weight", il, true));
    L->wq = make_mat(T(m, "blk.%d.attn_q.weight", il, true));
    L->wk = make_mat(T(m, "blk.%d.attn_k.weight", il, true));
    L->wv = make_mat(T(m, "blk.%d.attn_v.weight", il, true));
    L->wo = make_mat(T(m, "blk.%d.attn_output.weight", il, true));
    L->q_norm = load_f32(T(m, "blk.%d.attn_q_norm.weight", il, true));
    L->k_norm = load_f32(T(m, "blk.%d.attn_k_norm.weight", il, true));
    L->router = make_mat_router(T(m, "blk.%d.ffn_gate_inp.weight", il, true));
    L->shexp_gate_inp = load_f32(T(m, "blk.%d.ffn_gate_inp_shexp.weight", il, true));
    L->sh_gate = make_mat(T(m, "blk.%d.ffn_gate_shexp.weight", il, true));
    L->sh_up = make_mat(T(m, "blk.%d.ffn_up_shexp.weight", il, true));
    L->sh_down = make_mat(T(m, "blk.%d.ffn_down_shexp.weight", il, true));
    const GTensor *tg = T(m, "blk.%d.ffn_gate_exps.weight", il, true), *tu = T(m, "blk.%d.ffn_up_exps.weight", il, true),
                  *td = T(m, "blk.%d.ffn_down_exps.weight", il, true);
    static GGUF mx; int have_mx = 0;
    if (nord_mtp_experts_path) {   // requantized MTP experts (tools/requant with REQ_L0/REQ_L1): smaller normal-memory footprint
        if (gguf_open(&mx, nord_mtp_experts_path)) return -1;
        char n[96]; have_mx = 1;
        snprintf(n, sizeof n, "blk.%d.ffn_gate_exps.weight", il); if (gguf_find(&mx, n)) tg = gguf_find(&mx, n);
        snprintf(n, sizeof n, "blk.%d.ffn_up_exps.weight", il); if (gguf_find(&mx, n)) tu = gguf_find(&mx, n);
        snprintf(n, sizeof n, "blk.%d.ffn_down_exps.weight", il); if (gguf_find(&mx, n)) td = gguf_find(&mx, n);
    }
    int E = tg->ne[2];
    L->e_gate = calloc(E, sizeof(Mat)); L->e_up = calloc(E, sizeof(Mat)); L->e_down = calloc(E, sizeof(Mat));
    const GTensor *ts[3] = { tg, tu, td }; Mat *ms[3] = { L->e_gate, L->e_up, L->e_down };
    for (int k = 0; k < 3; k++) {
        uint8_t *dst = arena_alloc(mat_bytes(ts[k]));
        size_t per = ts[k]->nbytes / E;
        for (int e = 0; e < E; e++) ms[k][e] = make_mat_at(ts[k]->type, ts[k]->data + e * per, ts[k]->ne[1], ts[k]->ne[0], dst + e * per);
    }
    if (have_mx) gguf_release(&mx);
    m->mtp_eh = make_mat(T(m, "blk.%d.nextn.eh_proj.weight", il, true));
    m->mtp_enorm = load_f32(T(m, "blk.%d.nextn.enorm.weight", il, true));
    m->mtp_hnorm = load_f32(T(m, "blk.%d.nextn.hnorm.weight", il, true));
    m->mtp_head_norm = load_f32(T(m, "blk.%d.nextn.hc_head_norm.weight", il, true));
    m->mtp_head_down = make_mat(T(m, "blk.%d.nextn.hc_head_down.weight", il, true));
    m->mtp_head_up = make_mat(T(m, "blk.%d.nextn.hc_head_up.weight", il, true));
    m->g = main;
    // reduced-vocab draft head: rows of the main output matrix for the listed tokens
    const GTensor *to = T(m, "output.weight", 0, true);
    size_t rb = gt_row_bytes(to->type, to->ne[0]);
    FILE *f = vocab_path ? fopen(vocab_path, "rb") : NULL;
    if (f) {
        fseek(f, 0, SEEK_END); long n = ftell(f) / 4; fseek(f, 0, SEEK_SET);
        n &= ~3L; m->draft_ids = malloc(n * 4); fread(m->draft_ids, 4, n, f); fclose(f); m->n_draft = n;
    } else {
        m->n_draft = m->n_vocab & ~3; m->draft_ids = malloc(m->n_draft * 4); for (int i = 0; i < m->n_draft; i++) m->draft_ids[i] = i;
    }
    uint8_t *tmp = malloc(rb * m->n_draft);
    for (int i = 0; i < m->n_draft; i++) memcpy(tmp + rb * i, to->data + rb * m->draft_ids[i], rb);
    m->draft_out = make_mat_at(to->type, tmp, m->n_draft, to->ne[0], arena_alloc(rb * m->n_draft));
    free(tmp);
    arena_side = 0;
    m->has_mtp = 1;
    fprintf(stderr, "mtp: loaded %s, %d experts, draft vocab %d\n", path, E, m->n_draft);
    gguf_release(&m->mg);
    return 0;
}
