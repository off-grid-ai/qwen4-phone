// Minimal GGUF v3 reader (mmap).
#define _GNU_SOURCE
#include "nord.h"
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

enum { KV_U8, KV_I8, KV_U16, KV_I16, KV_U32, KV_I32, KV_F32, KV_BOOL, KV_STR, KV_ARR, KV_U64, KV_I64, KV_F64 };
static size_t kv_scalar_size(int t) {
    switch (t) { case KV_U8: case KV_I8: case KV_BOOL: return 1; case KV_U16: case KV_I16: return 2;
                 case KV_U32: case KV_I32: case KV_F32: return 4; case KV_U64: case KV_I64: case KV_F64: return 8; }
    return 0;
}
static const uint8_t *skip_val(int t, const uint8_t *p) {
    if (t == KV_STR) { uint64_t n; memcpy(&n, p, 8); return p + 8 + n; }
    if (t == KV_ARR) {
        uint32_t at; uint64_t n; memcpy(&at, p, 4); memcpy(&n, p + 4, 8); p += 12;
        if (at == KV_STR) { for (uint64_t i = 0; i < n; i++) { uint64_t l; memcpy(&l, p, 8); p += 8 + l; } return p; }
        return p + n * kv_scalar_size(at);
    }
    return p + kv_scalar_size(t);
}

size_t gt_row_bytes(int type, int64_t n) {
    switch (type) {
        case GT_F32: return n * 4; case GT_F16: case GT_BF16: return n * 2;
        case GT_Q4_0: return n / 32 * 18; case GT_Q4_1: return n / 32 * 20; case GT_Q8_0: return n / 32 * 34;
        case GT_IQ4_NL: return n / 32 * 18;
        case GT_IQ2_XXS: return n / 256 * 66; case GT_IQ2_XS: return n / 256 * 74;
        case GT_IQ3_XXS: return n / 256 * 98; case GT_IQ3_S: return n / 256 * 110;
        case GT_Q2R: return n / 64 * 20; case GT_Q3R: return n / 64 * 28;
        case GT_PLEVQ8: return 2 + n / 4; case GT_PLEVQ10: return 2 + n / 16 * 5; case GT_PLEVQ12: return 2 + n / 8 * 3;
        case GT_Q4S: case GT_Q4T: return n / 256 * 140; case GT_Q8S: return n / 64 * 68;   // per row (4-row groups interleaved)
    }
    fprintf(stderr, "unsupported gguf type %d\n", type); exit(1);
}
const char *gt_name(int t) {
    switch (t) { case GT_F32: return "F32"; case GT_F16: return "F16"; case GT_BF16: return "BF16"; case GT_Q4_0: return "Q4_0";
        case GT_Q4_1: return "Q4_1"; case GT_Q8_0: return "Q8_0"; case GT_IQ4_NL: return "IQ4_NL"; case GT_IQ2_XXS: return "IQ2_XXS";
        case GT_IQ2_XS: return "IQ2_XS"; case GT_IQ3_XXS: return "IQ3_XXS"; case GT_IQ3_S: return "IQ3_S";
        case GT_PLEVQ8: return "PLEVQ8"; case GT_PLEVQ10: return "PLEVQ10"; case GT_PLEVQ12: return "PLEVQ12"; }
    return "?";
}

int gguf_open_raw(GGUF *g, const char *path) {   // just map the file (non-gguf side files)
    memset(g, 0, sizeof *g);
    g->fd = open(path, O_RDONLY);
    if (g->fd < 0) { perror(path); return -1; }
    struct stat st; fstat(g->fd, &st); g->size = st.st_size;
    g->map = mmap(0, g->size, PROT_READ, MAP_SHARED, g->fd, 0);
    if (g->map == MAP_FAILED) { perror("mmap"); return -1; }
    return 0;
}
int gguf_open(GGUF *g, const char *path) {
    memset(g, 0, sizeof *g);
    g->fd = open(path, O_RDONLY);
    if (g->fd < 0) { perror(path); return -1; }
    struct stat st; fstat(g->fd, &st); g->size = st.st_size;
    g->map = mmap(0, g->size, PROT_READ, MAP_SHARED, g->fd, 0);
    if (g->map == MAP_FAILED) { perror("mmap"); return -1; }
    const uint8_t *p = g->map;
    if (memcmp(p, "GGUF", 4)) { fprintf(stderr, "not gguf\n"); return -1; }
    uint32_t ver; memcpy(&ver, p + 4, 4);
    uint64_t nt, nkv; memcpy(&nt, p + 8, 8); memcpy(&nkv, p + 16, 8); p += 24;
    g->n_kv = nkv; g->kv = calloc(nkv, sizeof(GKV));
    uint32_t align = 32;
    for (uint64_t i = 0; i < nkv; i++) {
        uint64_t kl; memcpy(&kl, p, 8); g->kv[i].key = (const char *)p + 8; g->kv[i].klen = kl; p += 8 + kl;
        uint32_t t; memcpy(&t, p, 4); p += 4; g->kv[i].type = t; g->kv[i].val = p;
        if (kl == 17 && !memcmp(g->kv[i].key, "general.alignment", 17)) memcpy(&align, p, 4);
        p = skip_val(t, p);
    }
    g->n_t = nt; g->t = calloc(nt, sizeof(GTensor));
    uint64_t *offs = calloc(nt, 8);
    for (uint64_t i = 0; i < nt; i++) {
        GTensor *t = &g->t[i];
        uint64_t nl; memcpy(&nl, p, 8); t->name = (const char *)p + 8; t->nlen = nl; p += 8 + nl;
        uint32_t nd; memcpy(&nd, p, 4); p += 4; t->ndim = nd;
        int64_t nel = 1;
        for (int d = 0; d < 4; d++) t->ne[d] = 1;
        for (uint32_t d = 0; d < nd; d++) { memcpy(&t->ne[d], p, 8); p += 8; nel *= t->ne[d]; }
        uint32_t ty; memcpy(&ty, p, 4); p += 4; t->type = ty;
        memcpy(&offs[i], p, 8); p += 8;
        t->nbytes = gt_row_bytes(ty, t->ne[0]) * (nel / t->ne[0]);
    }
    size_t data0 = ((size_t)(p - g->map) + align - 1) / align * align;
    for (uint64_t i = 0; i < nt; i++) g->t[i].data = g->map + data0 + offs[i];
    free(offs);
    return 0;
}

const GTensor *gguf_find(const GGUF *g, const char *name) {
    int l = strlen(name);
    for (int i = 0; i < g->n_t; i++) if (g->t[i].nlen == l && !memcmp(g->t[i].name, name, l)) return &g->t[i];
    return NULL;
}
const GKV *gguf_kv(const GGUF *g, const char *key) {
    int l = strlen(key);
    for (int i = 0; i < g->n_kv; i++) if (g->kv[i].klen == l && !memcmp(g->kv[i].key, key, l)) return &g->kv[i];
    return NULL;
}
static int64_t read_int(int t, const uint8_t *p) {
    switch (t) {
        case KV_U8: case KV_BOOL: return *p; case KV_I8: return (int8_t)*p;
        case KV_U16: { uint16_t v; memcpy(&v, p, 2); return v; } case KV_I16: { int16_t v; memcpy(&v, p, 2); return v; }
        case KV_U32: { uint32_t v; memcpy(&v, p, 4); return v; } case KV_I32: { int32_t v; memcpy(&v, p, 4); return v; }
        case KV_U64: case KV_I64: { int64_t v; memcpy(&v, p, 8); return v; }
    }
    return 0;
}
uint32_t gguf_u32(const GGUF *g, const char *key, uint32_t def) {
    const GKV *kv = gguf_kv(g, key); if (!kv) return def;
    return (uint32_t)read_int(kv->type, kv->val);
}
float gguf_f32(const GGUF *g, const char *key, float def) {
    const GKV *kv = gguf_kv(g, key); if (!kv) return def;
    if (kv->type == KV_F32) { float f; memcpy(&f, kv->val, 4); return f; }
    return (float)read_int(kv->type, kv->val);
}
const uint8_t *gguf_arr_raw(const GGUF *g, const char *key, int *type, uint64_t *n) {
    const GKV *kv = gguf_kv(g, key); if (!kv || kv->type != KV_ARR) return NULL;
    uint32_t at; memcpy(&at, kv->val, 4); memcpy(n, kv->val + 4, 8); *type = at; return kv->val + 12;
}
int gguf_arr_i64(const GGUF *g, const char *key, int64_t *out, int max) {
    int t; uint64_t n; const uint8_t *p = gguf_arr_raw(g, key, &t, &n); if (!p) return 0;
    size_t sz = kv_scalar_size(t);
    for (uint64_t i = 0; i < n && (int)i < max; i++) out[i] = read_int(t, p + i * sz);
    return (int)n;
}
int gguf_arr_u64(const GGUF *g, const char *key, uint64_t *out, int max) {
    int64_t tmp[64]; int n = gguf_arr_i64(g, key, tmp, max < 64 ? max : 64);
    for (int i = 0; i < n && i < max; i++) out[i] = (uint64_t)tmp[i];
    return n;
}

// After load: the file mapping is only used for embedding / per-layer-table row lookups. Drop its resident pages and the
// file's page cache (the arena holds the weights), and turn off readahead so lookups fault in single pages.
void gguf_release(GGUF *g) {
    if (!g->map) return;
    madvise(g->map, g->size, MADV_DONTNEED);
    posix_fadvise(g->fd, 0, 0, POSIX_FADV_DONTNEED);
    madvise(g->map, g->size, MADV_RANDOM);
}
