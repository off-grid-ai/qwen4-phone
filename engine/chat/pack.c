// pack.c: an OGAI-E model pack, a folder holding manifest.json and the files it lists. Included by nordchat.c.
// The manifest is the one source of truth: the engine's arguments and the tokenizer come straight from it and from the
// pack's own GGUF (tokenizer.ggml.tokens / tokenizer.ggml.merges), so a pack needs no scripts or extra files on any OS.
// Hot experts are sized from this machine's RAM the way phone/mkargs.py sizes them on a phone.
#include "../nord/gguf.c"

typedef struct { char dir[512], trunk[700], buf[16384]; char *argv[64]; int argc; } Pack;

static char *pack_slurp(const char *path) {
    FILE *f = fopen(path, "rb"); if (!f) return NULL;
    fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
    char *b = malloc(n + 1); if (fread(b, 1, n, f) != (size_t)n) { fclose(f); free(b); return NULL; }
    b[n] = 0; fclose(f); return b;
}
// PATH may be the pack folder, its manifest.json, or any file inside it (llama-server style -m FILE).
static int pack_dir(const char *path, char *out, size_t cap) {
    struct stat st; if (stat(path, &st)) return -1;
    snprintf(out, cap, "%s", path);
    if (!S_ISDIR(st.st_mode)) { char *s = strrchr(out, '/'); if (s) *s = 0; else snprintf(out, cap, "."); }
    char m[600]; snprintf(m, sizeof m, "%s/manifest.json", out); return access(m, R_OK) ? -1 : 0;
}
static double pack_num(J *o, const char *k, double def) { J *v = jget(o, k); return v && v->type == 2 ? v->num : def; }
static const char *pack_str(J *o, const char *k) { J *v = jget(o, k); return v && v->type == 3 ? v->s : NULL; }
static double ram_gb(void) { return (double)sysconf(_SC_PHYS_PAGES) * sysconf(_SC_PAGESIZE) / 1e9; }

// Build the engine command line. bin: engine binary; threads 0 = engine default; ctx: tokens of context.
static int pack_load(Pack *p, const char *path, const char *bin, int threads, int ctx) {
    memset(p, 0, sizeof *p);
    if (pack_dir(path, p->dir, sizeof p->dir)) { fprintf(stderr, "%s: not an OGAI-E pack (no manifest.json)\n", path); return -1; }
    char mp[600]; snprintf(mp, sizeof mp, "%s/manifest.json", p->dir);
    char *txt = pack_slurp(mp); if (!txt) { perror(mp); return -1; }
    const char *q = txt; J *man = jparse(&q); J *files = jget(man, "files");
    const char *trunk = pack_str(files, "trunk");
    if (!trunk) { fprintf(stderr, "%s: no files.trunk\n", mp); return -1; }
    snprintf(p->trunk, sizeof p->trunk, "%s/%s", p->dir, trunk);
    // hot experts: RAM after the fixed part and the context, one slot = one more expert in every layer (phone/mkargs.py)
    int experts = (int)pack_num(man, "experts", 256), layers = (int)pack_num(man, "layers", 40);
    double slot = pack_num(man, "expert_bytes", 0) * layers / 1e9, bpt = pack_num(man, "ctx_bytes_per_token", 0) / 1e9;
    double budget = ram_gb() - pack_num(man, "fixed_gb", 0) - ctx * bpt;
    int hot = slot > 0 ? (int)(budget / slot) / 8 * 8 : experts; if (hot > experts) hot = experts;
    if (hot < 1) hot = 1;   // the engine reads --nvq-hot 0 as "no rank file: every expert in RAM"; 1 = stream nearly all
    if (pack_num(man, "nvq_hot", 0) >= 1) hot = (int)pack_num(man, "nvq_hot", 0);   // desktop 3.5 GB packs: 1, the kernel's page cache keeps the busy experts (beats a fixed hot set under a cap)
    size_t o = 0; char *b = p->buf; const size_t cap = sizeof p->buf;
    #define ARG(...) do { p->argv[p->argc++] = b + o; o += snprintf(b + o, cap - o, __VA_ARGS__) + 1; } while (0)
    #define FILEARG(flag, key) do { const char *f_ = pack_str(files, key); if (f_) { ARG(flag); ARG("%s/%s", p->dir, f_); } } while (0)
    ARG("%s", bin); ARG("-m"); ARG("%s", p->trunk);
    FILEARG("--experts", "experts"); FILEARG("--nvq-rank", "rank");
    ARG("--nvq-hot"); ARG("%d", hot);
    FILEARG("--mtp", "mtp"); FILEARG("--mtp-experts", "mtp_experts"); FILEARG("--vocab", "draft_vocab");
    J *lora = jget(files, "lora");   // role adapters, in id order (requests pick one with llama-server's "lora" field)
    if (lora && lora->type == 4 && lora->kid) {
        ARG("--lora"); char *d = b + o; size_t k = 0;
        for (J *e = lora->kid; e; e = e->next) if (e->type == 3) {
            if (e->s[0] == '/') k += snprintf(d + k, cap - o - k, "%s%s", k ? "," : "", e->s);
            else k += snprintf(d + k, cap - o - k, "%s%s/%s", k ? "," : "", p->dir, e->s);
        }
        p->argv[p->argc++] = d; o += k + 1;
    }
    J *dense = jget(files, "dense");
    if (dense && dense->type == 4 && dense->kid) {
        ARG("--dense"); char *d = b + o; size_t k = 0;
        for (J *e = dense->kid; e; e = e->next) if (e->type == 3) k += snprintf(d + k, cap - o - k, "%s%s/%s", k ? "," : "", p->dir, e->s);
        p->argv[p->argc++] = d; o += k + 1;
    }
    if (threads > 0) { ARG("-t"); ARG("%d", threads); }
    ARG("--batch"); ARG("%d", (int)pack_num(man, "batch", 64));   /* desktop packs: 512 with a -DNORD_MAXT=512 engine */ ARG("--ctx"); ARG("%d", ctx);
    ARG("--stop"); ARG("%d", (int)pack_num(man, "stop_token", 0));
    if (pack_str(man, "draft")) { ARG("--sweep"); ARG("%s", pack_str(man, "draft")); }
    ARG("--serve");
    #undef ARG
    #undef FILEARG
    p->argv[p->argc] = NULL;
    J *env = jget(man, "env");   // the pack's engine settings (e.g. NORD_TOPK); the engine process inherits them
    if (env && env->type == 5) for (J *e = env->kid; e; e = e->next) if (e->type == 3 && e->key) setenv(e->key, e->s, 1);
    fprintf(stderr, "pack %s: %.1f GB RAM -> %d of %d experts per layer in RAM\n", pack_str(man, "name") ? pack_str(man, "name") : p->dir, ram_gb(), hot, experts);
    jfree(man); free(txt); return 0;
}

// A GGUF string array as a NULL-terminated list (the tokenizer reads tokens and merges from the pack's own GGUF).
static char **pack_gguf_strings(const char *path, const char *key, int *n) {
    GGUF g; if (gguf_open(&g, path)) return NULL;
    int t; uint64_t cnt; const uint8_t *a = gguf_arr_raw(&g, key, &t, &cnt);
    if (!a || t != KV_STR) { fprintf(stderr, "%s: no %s\n", path, key); return NULL; }
    char **out = malloc(sizeof(char *) * (cnt + 1));
    for (uint64_t i = 0; i < cnt; i++) { uint64_t l; memcpy(&l, a, 8); out[i] = malloc(l + 1); memcpy(out[i], a + 8, l); out[i][l] = 0; a += 8 + l; }
    out[cnt] = NULL; *n = (int)cnt; return out;   // the mapping stays open: the engine reads the same file
}
