// nord CLI.
//   nord -m MODEL --ref REF.bin            teacher-forced check vs llama.cpp logits (tools/ref)
//   nord -m MODEL --bench NGEN [--ref R]   greedy decode NGEN tokens after the ref prompt (or token 760), tok/s + per-op profile
// options: -t THREADS, --cpus 7,6,0,1,2,3,4,5, --ctx N, --batch N (tokens per forward for the prompt)
#define _GNU_SOURCE
#include <poll.h>
#include "nord.h"
#include "draft.h"
#include "nord_api.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
static long majflt_now(void) { struct rusage r; getrusage(RUSAGE_SELF, &r); return r.ru_majflt; }
static long pswpin_now(void) { FILE *f = fopen("/proc/vmstat", "r"); char k[64]; long v, out = -1; if (!f) return -1; while (fscanf(f, "%63s %ld", k, &v) == 2) if (!strcmp(k, "pswpin")) out = v; fclose(f); return out; }
static long memavail_kb(void) { FILE *f = fopen("/proc/meminfo", "r"); char k[64], u[16]; long v, out = -1; if (!f) return -1; while (fscanf(f, "%63s %ld %15s", k, &v, u) >= 2) if (!strcmp(k, "MemAvailable:")) out = v; fclose(f); return out; }

static void noop_unit(void *c, int u, int t) { (void)c; (void)u; (void)t; }
static int argmax(const float *x, int n) { int b = 0; for (int i = 1; i < n; i++) if (x[i] > x[b]) b = i; return b; }

// --serve: the resident engine for nordchat, a thin adapter over libnord (nord_api.h). stdin, one request per line:
//   "I <start> <nx> <ny> <key hex> <file>"  an image for the next G (rows from nordvis)
//   "S <temp> <top_p> <top_k> <min_p> <rep_pen> <rep_last> [seed]"  sampling for the following G's (S 0 = greedy, the default)
//   "G <max_new> <n> <id_1> ... <id_n>"  the whole conversation
// stdout, one flushed line each: "R <n_vocab>" once after load; "P <n_prompt> <n_reused> <prefill_s>"; "T <ids>" per verify
// pass; "D <n_gen> <decode_s> <passes> <drafted> <accepted>"; "E <message>" before a "D 0 0 0 0 0" on failure.
// Prompt cache, drafting and their environment switches: engine.c.
static void sv_prefill(void *u, int n, int keep, double s) { (void)u; printf("P %d %d %.2f\n", n, keep, s); }
static int sv_tokens(void *u, const int *ids, int n) {
    (void)u; printf("T"); for (int i = 0; i < n; i++) printf(" %d", ids[i]); printf("\n"); fflush(stdout);
    struct pollfd pf = { 0, POLLIN, 0 }; char cl[16];   // X from the server = the client left: stop this reply now
    return poll(&pf, 1, 0) > 0 && (!fgets(cl, sizeof cl, stdin) || cl[0] == 'X');
}
static void sv_error(void *u, const char *msg) { (void)u; printf("E %s\n", msg); }
static int serve_main(const NordConfig *c) {
    char err[300]; NordEngine *e = nord_open(c, err, sizeof err);
    if (!e) { fprintf(stderr, "%s\n", err); return 1; }
    NordSampling smp = { 0 }; NordEvents ev = { NULL, sv_prefill, sv_tokens, sv_error };
    char *line = NULL; size_t cap = 0; int *ids = NULL, idcap = 0;
    printf("R %d\n", nord_vocab(e)); fflush(stdout);
    while (getline(&line, &cap, stdin) > 0) {
        if (line[0] == 'I' && line[1] == ' ') {
            int start, nx, ny; unsigned long long key = 0; char path[1024];
            if (sscanf(line + 2, "%d %d %d %llx %1023s", &start, &nx, &ny, &key, path) == 5 && nx > 0 && ny > 0 && nord_image(e, start, nx, ny, key, path, err, sizeof err))
                fprintf(stderr, "serve: %s\n", err);
            continue;
        }
        if (line[0] == 'L' && line[1] == ' ') {   // LoRA for the next G: "L <idx> <scale>" (idx -1: none)
            int idx = -1; float sc = 1.0f; if (sscanf(line + 2, "%d %f", &idx, &sc) >= 1) nord_lora_set(idx, sc);
            continue;
        }
        if (line[0] == 'S' && line[1] == ' ') {
            NordSampling t = { 0 }; t.top_p = 1; t.rep_pen = 1; t.rep_last = 64;
            int got = sscanf(line + 2, "%f %f %d %f %f %d %llu", &t.temp, &t.top_p, &t.top_k, &t.min_p, &t.rep_pen, &t.rep_last, &t.seed);
            if (got >= 1) { t.seeded = got >= 7; smp = t; }
            continue;
        }
        int max, n, off; if (sscanf(line, "G %d %d%n", &max, &n, &off) != 2 || n < 1) continue;
        if (n > idcap) { idcap = n; ids = realloc(ids, (size_t)idcap * sizeof(int)); }
        char *s = line + off; for (int i = 0; i < n; i++) ids[i] = strtol(s, &s, 10);
        NordStats r;
        if (nord_generate(e, ids, n, max, &smp, &ev, &r)) printf("D 0 0 0 0 0\n");
        else printf("D %d %.2f %d %d %d\n", r.ngen, r.decode_s, r.passes, r.drafted, r.accepted);
        fflush(stdout);
    }
    nord_close(e);
    return 0;
}

int main(int argc, char **argv) {
    const char *mpath = NULL, *ref = NULL, *pfile = NULL; int nth = 8, ngen = 0, ctx = 2048, batch = 1; int cpus[64], ncpu = 0;
    int serve = 0, spec = 0, check = 0, stop = -1, maxng = 4, ngmin = 1, mtpk = 0; float pth = 0, pskip = 0; int skipped = 0; const char *sweep = NULL; const char *mtpf = NULL, *vocf = NULL;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "-m")) mpath = argv[++i];
        else if (!strcmp(argv[i], "--ref")) ref = argv[++i];
        else if (!strcmp(argv[i], "-t")) nth = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--bench")) ngen = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--ctx")) ctx = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--prompt")) pfile = argv[++i];     // whitespace-separated token ids
        else if (!strcmp(argv[i], "--spec")) { spec = atoi(argv[++i]); if (spec > NORD_MAXV - 1) spec = NORD_MAXV - 1; }
        else if (!strcmp(argv[i], "--maxng")) maxng = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--ngmin")) ngmin = atoi(argv[++i]);   // shortest n-gram match that counts
        else if (!strcmp(argv[i], "--mtp")) mtpf = argv[++i];
        else if (!strcmp(argv[i], "--sweep")) sweep = argv[++i];
        else if (!strcmp(argv[i], "--experts")) { extern const char *nord_experts_path; nord_experts_path = argv[++i]; }
        else if (!strcmp(argv[i], "--vocab")) vocf = argv[++i];
        else if (!strcmp(argv[i], "--mtp-experts")) { extern const char *nord_mtp_experts_path; nord_mtp_experts_path = argv[++i]; }
        else if (!strcmp(argv[i], "--dense")) { extern const char *nord_dense_path; nord_dense_path = argv[++i]; }
        else if (!strcmp(argv[i], "--lora")) nord_lora_paths = argv[++i];   // a.gguf,b.gguf: per-request adapters (serve: "L <idx> <scale>")
        else if (!strcmp(argv[i], "--nvq-rank")) { extern const char *nord_nvq_rank_path; nord_nvq_rank_path = argv[++i]; }
        else if (!strcmp(argv[i], "--nvq-hot")) { extern int nord_nvq_hot; nord_nvq_hot = atoi(argv[++i]); }
        else if (!strcmp(argv[i], "--expmap")) { extern const char *nord_expmap_path; nord_expmap_path = argv[++i]; }
        else if (!strcmp(argv[i], "--mtpk")) mtpk = atoi(argv[++i]);     // MTP chain length when n-gram finds nothing
        else if (!strcmp(argv[i], "--pth")) pth = atof(argv[++i]);
        else if (!strcmp(argv[i], "--pskip")) pskip = atof(argv[++i]);  // no draft at all if the first MTP draft prob is below this      // stop the MTP chain below this draft prob
        else if (!strcmp(argv[i], "--serve")) serve = 1;            // resident chat engine, protocol on stdin/stdout (see below)
        else if (!strcmp(argv[i], "--check")) check = 1;              // also run plain greedy decode and compare
        else if (!strcmp(argv[i], "--stop")) stop = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--batch")) batch = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--cpus")) { char *s = argv[++i]; while (*s) { cpus[ncpu++] = strtol(s, &s, 10); if (*s == ',') s++; } }
    }
    if (ncpu) nth = ncpu;
    if (batch < 1) batch = 1;
    if (batch > NORD_MAXT) { fprintf(stderr, "--batch %d capped to NORD_MAXT %d\n", batch, NORD_MAXT); batch = NORD_MAXT; }
    if (serve) {
        NordConfig c = { .model = mpath, .mtp = mtpf, .vocab = vocf, .threads = nth, .cpus = cpus, .ncpus = ncpu,
                         .ctx = ctx, .batch = batch, .stop = stop, .maxng = maxng, .draft = sweep };   // side files: already set by their flags
        return serve_main(&c);
    }
    pool_init(nth, ncpu ? cpus : NULL);
    if (getenv("NORD_PREFILL_CPUS")) {   // e.g. 4,5: cores that join prefill chunks only
        int xc[16], nx = 0; const char *q = getenv("NORD_PREFILL_CPUS");
        while (*q && nx < 16) { xc[nx++] = atoi(q); while (*q && *q != ',') q++; if (*q) q++; }
        pool_add_extra(nx, xc); fprintf(stderr, "pool: %d extra prefill cores\n", nx);
    }
    if (getenv("POOLTEST")) {
        double t = now_sec(); for (int i = 0; i < 10000; i++) pool_run(noop_unit, NULL, 64);
        printf("pool_run(64 empty units): %.2f us\n", (now_sec() - t) / 10000 * 1e6);
        // matmul microbench: 2048 x 8192 q8x4-like via random Q8_0 data
        return 0;
    }
    if (getenv("KBENCH")) {   // single-matrix kernel throughput: KBENCH=fmt (4=IQ2XXS... see nord.h), N tokens via --batch
        int fmt = atoi(getenv("KBENCH")); int fmt_in = fmt; if (fmt == 12) fmt = NF_Q8S; if (fmt == 13) fmt = NF_Q4S; if (fmt == 15) fmt = NF_Q4T; int M = getenv("KBM") ? atoi(getenv("KBM")) : 512 * 16, K = getenv("KBK") ? atoi(getenv("KBK")) : 2048;
        size_t rb = fmt == NF_Q4S || fmt == NF_Q4T ? 140 * 8 : fmt_in == 12 ? 68 * 32 : fmt == NF_Q8S ? 260 * 8 : fmt == NF_Q2R ? 20 * 32 : fmt == NF_Q3R ? 28 * 32 : fmt == NF_IQ2XXS ? 66 * 8 : fmt == NF_IQ2XS ? 74 * 8 : fmt == NF_IQ3XXS ? 98 * 8 : fmt == NF_IQ3S ? 110 * 8 : fmt == NF_Q8X4 ? 34 * 64 : 18 * 64; rb = rb * K / 2048;
        uint8_t *d = malloc(rb * M); for (size_t i = 0; i < rb * M; i++) d[i] = (uint8_t)(i * 2654435761u >> 13);
        for (size_t r = 0; r < (size_t)M; r++) { uint16_t one = 0x2000; memcpy(d + r * rb, &one, 2); }
        Mat w = { fmt, M, K, d, NF_IS_X4(fmt) ? rb * 4 : rb };
        ActBuf b[16]; Act a = { 0 }; a.type = mat_act_type(&w); a.K = K; a.N = batch;
        float *xf = malloc(K * 4); for (int i = 0; i < K; i++) xf[i] = sinf(i);
        for (int n = 0; n < batch; n++) { b[n].q = malloc(K); b[n].d = malloc(K); b[n].s = malloc(K); b[n].f = malloc(K * 4); act_quant(a.type, xf, K, &b[n]); a.q[n] = b[n].q; a.d[n] = b[n].d; a.s[n] = b[n].s; a.f[n] = b[n].f; }
        float *y = malloc((size_t)M * 4 * batch);
        int rows = fmt == NF_Q8X4 || fmt == NF_Q4X4 ? M : M;
        mat_mul_rows(&w, &a, y, M, 1.f, 0, rows);
        double t = now_sec(); int it = getenv("KBM") ? 400 : 10; for (int i = 0; i < it; i++) mat_mul_rows(&w, &a, y, M, 1.f, 0, rows);
        t = now_sec() - t; printf("fmt %d N=%d: %.2f GB/s single thread (%.2f ms per %.1f MB)\n", fmt, batch, rb * M * it / t / 1e9, t / it * 1e3, rb * M / 1e6);
        return 0;
    }
    if (!mpath) { fprintf(stderr, "need -m\n"); return 1; }
    Model m; double t0 = now_sec();
    if (model_load(&m, mpath, true)) return 1;
    nord_lora_load(&m); if (getenv("NORD_LORA_IDX")) nord_lora_set(atoi(getenv("NORD_LORA_IDX")), 1.0f);   // bench: one adapter for the whole run
    fprintf(stderr, "loaded in %.1fs, %d threads\n", now_sec() - t0, nth);
    State *st = state_new(&m, ctx);
    int ms = 0;
    if (mtpf) { if (model_load_mtp(&m, mtpf, vocf)) return 1; ms = 1; }
    nord_gpu_setup(&m);
    nord_dsp_setup(&m);
    const int V = m.n_vocab;
    float *logits = malloc((size_t)V * 4 * NORD_MAXV);   // all-row logits only in verify passes (N <= NORD_MAXV)

    int nref = 0, nprompt = 0, rv = 0; int *rtok = NULL; FILE *rf = NULL;
    if (ref) {
        rf = fopen(ref, "rb"); if (!rf) { perror(ref); return 1; }
        fread(&nref, 4, 1, rf); fread(&nprompt, 4, 1, rf); fread(&rv, 4, 1, rf);
        rtok = malloc(nref * 4); fread(rtok, 4, nref, rf);
    }
    if (getenv("KLDBASE")) {
        // KLDBASE=llama-perplexity --kl-divergence-base file [KLDN=chunks]: score like llama-perplexity --kl-divergence
        // (each n_ctx chunk from an empty state, second half scored): PPL, mean KLD(base||ours), same top token
        FILE *kf = fopen(getenv("KLDBASE"), "rb"); char mg[8]; uint32_t nctx; int nvb, nch;
        if (!kf || fread(mg, 1, 8, kf) != 8 || memcmp(mg, "_logits_", 8) || fread(&nctx, 4, 1, kf) != 1 || fread(&nvb, 4, 1, kf) != 1 || fread(&nch, 4, 1, kf) != 1) { fprintf(stderr, "bad KLDBASE\n"); return 1; }
        int *kt = malloc((size_t)nctx * nch * 4); if (fread(kt, 4, (size_t)nctx * nch, kf) != (size_t)nctx * nch) return 1;
        int nuse = getenv("KLDN") ? atoi(getenv("KLDN")) : nch; if (nuse > nch) nuse = nch;
        const int nv = 2 * ((nvb + 1) / 2) + 4, first = nctx / 2, nsc = nctx - 1 - first, VV = V < nvb ? V : nvb;
        uint16_t *bp0 = malloc((size_t)nv * 2); float *lb = malloc((size_t)NORD_MAXT * V * 4);   // stream: one ref row at a time
        double snll = 0, skld = 0; long same = 0, cnt = 0; double t0 = now_sec();
        FILE *ktop = getenv("KLDTOP") ? fopen(getenv("KLDTOP"), "wb") : NULL;   // test: per scored position, our top token and the base's
        for (int c = 0; c < nuse; c++) {
            state_reset(&m, st); const int *tk = kt + (size_t)c * nctx;
            for (int i = 0; i < (int)nctx - 1; i += batch) {
                int n = (int)nctx - 1 - i < batch ? (int)nctx - 1 - i : batch, want = i + n > first;
                forward(&m, st, tk + i, n, want ? lb : logits, want);
                if (!want) continue;
                for (int k = 0; k < n; k++) {
                    int pos = i + k; if (pos < first) continue;
                    if (fread(bp0, 2, nv, kf) != (size_t)nv) { fprintf(stderr, "short KLDBASE\n"); return 1; }
                    const float *lg = lb + (size_t)k * V; const uint16_t *bp = bp0; float sc, mn; memcpy(&sc, bp, 4); memcpy(&mn, bp + 2, 4); bp += 4;
                    int im = 0; float mx = lg[0]; for (int v = 1; v < VV; v++) if (lg[v] > mx) { mx = lg[v]; im = v; }
                    double se = 0; for (int v = 0; v < VV; v++) se += exp(lg[v] - mx); double lse = mx + log(se);
                    snll += lse - lg[tk[pos + 1]];
                    double kl = 0; int ib = 0; float pb = -1e30f;
                    for (int v = 0; v < VV; v++) { float plb = sc * bp[v] + mn; if (plb > pb) { pb = plb; ib = v; } if (plb > -16.f) kl += exp(plb) * (plb - (lg[v] - lse)); }
                    skld += kl; same += ib == im; cnt++;
                    if (ktop) { int pr[2] = { im, ib }; fwrite(pr, 4, 2, ktop); }
                }
            }
            printf("chunk %3d  PPL %.4f  KLD %.5f  same top %.2f%%  (%.0f s)\n", c + 1, exp(snll / cnt), skld / cnt, 100.0 * same / cnt, now_sec() - t0); fflush(stdout);
        }
        if (ktop) fclose(ktop);
        printf("KLDSUMMARY: chunks %d  PPL %.4f  mean KLD %.5f  same top %.2f%%\n", nuse, exp(snll / cnt), skld / cnt, 100.0 * same / cnt);
        return 0;
    }
    if (ref && !ngen) {
        // teacher forcing: feed ref tokens one at a time, compare logits at every position
        float *rl = malloc((size_t)rv * 4); int match = 0, gen_match = 0, gen_n = 0; double worst = 0, sum_rel = 0, sum_kl = 0;
        if (getenv("REFN") && atoi(getenv("REFN")) < nref) nref = atoi(getenv("REFN"));
        int refb = getenv("REFB") ? atoi(getenv("REFB")) : 1; if (refb < 1) refb = 1; if (refb > NORD_MAXT) refb = NORD_MAXT;
        float *lbuf = refb > 1 ? malloc((size_t)refb * V * 4) : NULL;   // REFB=n: score n tokens per forward (batched path)
        for (int i = 0; i < nref; i++) {
            if (refb == 1) forward(&m, st, &rtok[i], 1, logits, false);
            else { int k = i % refb; if (!k) { int n = nref - i < refb ? nref - i : refb; forward(&m, st, &rtok[i], n, lbuf, true); }
                   memcpy(logits, lbuf + (size_t)k * V, (size_t)V * 4); }
            fread(rl, 4, rv, rf);
            int a = argmax(logits, V), b = argmax(rl, rv);
            double md = 0, mx = 0, num = 0, den = 0;
            for (int j = 0; j < V; j++) { double d = fabs(logits[j] - rl[j]); if (d > md) md = d; if (fabs(rl[j]) > mx) mx = fabs(rl[j]); num += d * d; den += (double)rl[j] * rl[j]; }
            // KL(ref || ours)
            double mr = -1e30, mo = -1e30; for (int j = 0; j < V; j++) { if (rl[j] > mr) mr = rl[j]; if (logits[j] > mo) mo = logits[j]; }
            double zr = 0, zo = 0; for (int j = 0; j < V; j++) { zr += exp(rl[j] - mr); zo += exp(logits[j] - mo); }
            double kl = 0; for (int j = 0; j < V; j++) { double pr = exp(rl[j] - mr) / zr; if (pr > 1e-12) kl += pr * ((rl[j] - mr - log(zr)) - (logits[j] - mo - log(zo))); }
            double rel = sqrt(num / den); sum_rel += rel; sum_kl += kl; if (md > worst) worst = md;
            match += a == b;
            if (i >= nprompt - 1 && i + 1 < nref) { gen_n++; gen_match += a == rtok[i + 1]; }
            printf("pos %3d tok %6d  top1 ours %6d ref %6d %s  maxdiff %.3f  rel_rms %.4f  KL %.5f\n", i, rtok[i], a, b, a == b ? "ok" : "MISMATCH", md, rel, kl);
        }
        printf("SUMMARY: top1 agree %d/%d, greedy-continuation tokens matching ref %d/%d, mean rel_rms %.4f, mean KL %.5f, worst maxdiff %.3f\n",
               match, nref, gen_match, gen_n, sum_rel / nref, sum_kl / nref, worst);
        return 0;
    }
    if (getenv("NBENCH")) {   // cost of one forward vs N (verification width)
        int toks[48]; for (int i = 0; i < 48; i++) toks[i] = 760 + 37 * i;
        if (pfile) { FILE *pf = fopen(pfile, "r"); for (int i = 0; pf && i < 48 && fscanf(pf, "%d", &toks[i]) == 1; i++); if (pf) fclose(pf); }
        extern double nord_uexp, nord_ffn_calls;
        int bs[16] = { 1, 2, 3, 4, 8, 16 }, nbs = 6;
        if (getenv("NBN")) { nbs = 0; for (char *s = getenv("NBN"); *s && nbs < 16; ) { bs[nbs++] = strtol(s, &s, 10); if (*s == ',') s++; } }
        for (int r = 0; r < 2; r++)
            for (int bi = 0; bi < nbs; bi++) {
                int b = bs[bi]; state_reset(&m, st);
                memset(prof_t, 0, sizeof prof_t); memset(prof_bytes, 0, sizeof prof_bytes); nord_uexp = nord_ffn_calls = 0; { extern double nord_gdn_sub[4]; memset(nord_gdn_sub, 0, sizeof(double) * 4); }
                double t = now_sec(); int nf = 0;
                for (int i = 0; i + b <= 48; i += b, nf++) forward(&m, st, toks + i, b, logits, b > 1 && b <= NORD_MAXV);
                t = now_sec() - t;
                if (r) {
                    printf("N=%2d: %.1f ms per forward, %.1f ms per token, %.1f distinct experts/layer |", b, 1e3 * t / nf, 1e3 * t / (nf * b), nord_uexp / nord_ffn_calls);
                    for (int i = 0; i < P_COUNT; i++) if (prof_t[i] > 0) printf(" %s %.1f/%.0fMB", prof_names[i], 1e3 * prof_t[i] / nf, prof_bytes[i] / nf / 1e6);
                    { extern double nord_gdn_sub[4]; printf(" | gdn: conv %.1f rec %.1f norm %.1f", 1e3 * nord_gdn_sub[0] / nf, 1e3 * nord_gdn_sub[1] / nf, 1e3 * nord_gdn_sub[2] / nf); }
                    printf("\n");
                    nord_dsp_report();
                }
            }
        return 0;
    }
    if (ngen && pfile) {
      // --prompt a.txt,b.txt,...: run the bench on each prompt in turn (one model load); state is reset between prompts
      static char plist[8192]; snprintf(plist, sizeof plist, "%s", pfile); char *psave = NULL; int pfirst = 1;
      for (char *pf1 = strtok_r(plist, ",", &psave); pf1; pf1 = strtok_r(NULL, ",", &psave)) {
        pfile = pf1; if (!pfirst) state_reset(&m, st); pfirst = 0;
        if (strchr(plist, ',') || psave) printf("== %s\n", pfile);
        // the prompt may fill the whole context, less the reply and the draft room (it was capped at 8192 tokens)
        static int *ctxt; if (!ctxt) ctxt = malloc((size_t)(ctx + NORD_MAXT + 1) * sizeof(int)); int np = 0;
        const int npmax = ctx - ngen - NORD_MAXV - 1;
        FILE *f = fopen(pfile, "r"); if (!f) { perror(pfile); return 1; }
        while (np < npmax && fscanf(f, "%d", &ctxt[np]) == 1) np++;
        { int extra; if (fscanf(f, "%d", &extra) == 1) fprintf(stderr, "prompt longer than the %d-token context less the reply: cut to %d tokens\n", ctx, np); }
        fclose(f);
        // configs "K:mtpk:ngmin:pskip:pth", comma separated; K = n-gram draft length (0 = off), mtpk = MTP chain when
        // the n-gram finds nothing (0 = off). The first config is the reference (use 0:0 for plain decode).
        char cfgs[512]; snprintf(cfgs, sizeof cfgs, "%s", sweep ? sweep : "0:0");
        int CK[32], CM[32], CN[32], nc = 0; float CP[32], CT[32];
        for (char *tk = strtok(cfgs, ","); tk && nc < 32; tk = strtok(NULL, ",")) { CK[nc] = 0; CM[nc] = 0; CN[nc] = ngmin; CP[nc] = pskip; CT[nc] = pth; sscanf(tk, "%d:%d:%d:%f:%f", &CK[nc], &CM[nc], &CN[nc], &CP[nc], &CT[nc]); if (CK[nc] > NORD_MAXV - 1) CK[nc] = NORD_MAXV - 1; if (CM[nc] > NORD_MAXV - 1) CM[nc] = NORD_MAXV - 1; nc++; }
        Drafter *dm = ms ? drafter_mtp(&m, ctx, 1, 0, 0) : NULL;
        long mf0 = majflt_now(), sw0 = pswpin_now(); extern int nord_rl_pause; nord_rl_pause = getenv("NORD_ROUTELOG_DEC") != NULL;
        double pf0[P_COUNT], pfb0[P_COUNT], gs0[4]; extern double nord_gdn_sub[4], nord_uexp, nord_ffn_calls; double ue0 = nord_uexp, fc0 = nord_ffn_calls; memcpy(pf0, prof_t, sizeof pf0); memcpy(pfb0, prof_bytes, sizeof pfb0); memcpy(gs0, nord_gdn_sub, sizeof gs0);
        double tp = now_sec();
        const int grp = nord_group();   // NORD_GROUP=G: layer-major prompt reading over G chunks (same bits)
        for (int i = 0; i < np; ) {
            if (grp > 1) {
                int n = np - i < grp * batch ? np - i : grp * batch; forward_group(&m, st, ctxt + i, n, batch, i + n >= np ? logits : NULL);
                if (dm) for (int c0 = 0; c0 < n; c0 += batch) dm->observe(dm, ctxt + i + c0, forward_group_res(c0), i + c0, n - c0 < batch ? n - c0 : batch);
                i += n; continue;
            }
            int n = np - i < batch ? np - i : batch; forward(&m, st, ctxt + i, n, i + n >= np ? logits : NULL, false);
            if (dm) dm->observe(dm, ctxt + i, st->h_out, i, n);
            i += n;
        }
        double tpm = now_sec();
        if (dm) drafter_mtp_prefill(dm, ctxt, np);
        tpm = now_sec() - tpm;
        tp = now_sec() - tp; nord_rl_pause = 0;
        if (getenv("NORD_PROF")) {   // where prefill time goes (ms per prompt token); mtp = MTP catch-up over the prompt
            double k = 1e3 / np, vs = 0; for (int i = 0; i < P_COUNT; i++) vs += prof_t[i] - pf0[i];
            printf("PREFILLPROF np %d batch %d total %.2f ms/tok | target %.2f [", np, batch, tp * k, (tp - tpm) * k);
            for (int i = 0; i < P_COUNT; i++) if (prof_t[i] - pf0[i] > 0) printf(" %s %.2f", prof_names[i], (prof_t[i] - pf0[i]) * k);
            printf(" ] gdn: conv %.2f rec %.2f norm %.2f | mtp %.2f | MB/tok:", (nord_gdn_sub[0] - gs0[0]) * k, (nord_gdn_sub[1] - gs0[1]) * k, (nord_gdn_sub[2] - gs0[2]) * k, tpm * k);
            for (int i = 0; i < P_COUNT; i++) if (prof_bytes[i] - pfb0[i] > 0) printf(" %s %.0f", prof_names[i], (prof_bytes[i] - pfb0[i]) / np / 1e6);
            printf(" | distinct experts/layer-call %.1f (incl. MTP)\n", (nord_uexp - ue0) / (nord_ffn_calls - fc0 + 1e-9));
        }
        { size_t lk = nord_lock_anon(); if (lk) fprintf(stderr, "mlocked %.2f GB anonymous\n", lk / 1e9); }
        int tok0 = argmax(logits, V);
        printf("prompt %d tokens prefill %.2fs (%.2f tok/s, batch %d)%s | majflt %ld pswpin %ld MemAvailable %ld MB\n", np, tp, np / tp, batch, dm ? " incl. MTP catch-up" : "", majflt_now() - mf0, pswpin_now() - sw0, memavail_kb() / 1024);
        State *st0 = state_new(&m, ctx); state_copy(&m, st0, st, 0);
        if (dm) dm->reset(dm);   // first call snapshots
        static int *base; if (!base) base = malloc((size_t)(ngen + NORD_MAXT + 1) * sizeof(int)); int nbase = 0; double tbase = 0;
        for (int ci = 0; ci < nc; ci++) {
            int K = CK[ci], mtpk = CM[ci];
            Drafter *dn = drafter_ngram(maxng, CN[ci]);
            state_copy(&m, st, st0, 0);
            if (dm) { dm->reset(dm); drafter_mtp_set(dm, mtpk, CT[ci], CP[ci]); dm->t_draft = 0; dm->n_calls = 0; }
            int len = np, tok = tok0; ctxt[len++] = tok; int ngot = 1, passes = 0, drafted = 0, accepted = 0, nmtp = 0, accmtp = 0, dmtp = 0;
            int dep[NORD_MAXT] = { 0 }, depn[NORD_MAXT] = { 0 }, nh[NORD_MAXT + 1] = { 0 }, dsteps = 0;   // nh: passes by width N; dsteps: MTP draft steps
            long mf1 = majflt_now(), sw1 = pswpin_now(); extern long nord_cold_hits; long ch1 = nord_cold_hits;
            const int PRF = getenv("NORD_PROF") != NULL; double pv[P_COUNT] = { 0 }, pb[P_COUNT] = { 0 }, pT[8] = { 0 };   // pT: 0 ngram, 1 mtp draft, 2 verify fwd, 3 verify argmax, 4 observe+commit
            memset(mtp_prof, 0, sizeof mtp_prof); extern double nord_hc_sub[5]; double hcs0[5] = { 0 }, hcv[5];
            double tg = now_sec();
            while (ngot < ngen && tok != stop) {
                int draft[NORD_MAXT], nd = 0, from_mtp = 0;
                double q0 = now_sec();
                if (K > 0) nd = dn->draft(dn, ctxt, len, K, draft);
                double q1 = now_sec(); pT[0] += q1 - q0;
                if (!nd && dm && mtpk > 0) { nd = dm->draft(dm, ctxt, len, mtpk, draft); from_mtp = nd > 0; }
                double q2 = now_sec(); pT[1] += q2 - q1; double ps[P_COUNT], psb[P_COUNT]; if (PRF) { memcpy(ps, prof_t, sizeof ps); memcpy(psb, prof_bytes, sizeof psb); memcpy(hcv, nord_hc_sub, sizeof hcv); }
                if (nd > ngen - ngot) nd = ngen - ngot;
                int in[NORD_MAXT]; in[0] = tok; for (int i = 0; i < nd; i++) in[i + 1] = draft[i];
                int P0 = len - 1; passes++; nh[nd + 1]++; if (from_mtp) dsteps += nd;
                st->spec = nd > 0;
                forward(&m, st, in, nd + 1, logits, nd > 0);
                st->spec = 0;
                double q3 = now_sec(); pT[2] += q3 - q2; if (PRF) { for (int i = 0; i < P_COUNT; i++) { pv[i] += prof_t[i] - ps[i]; pb[i] += prof_bytes[i] - psb[i]; } for (int i = 0; i < 5; i++) hcs0[i] += nord_hc_sub[i] - hcv[i]; }
                int a = 0;
                for (int i = 0; i <= nd; i++) {
                    int p = argmax(logits + (size_t)i * V, V); a = i + 1;
                    ctxt[len++] = p; ngot++; tok = p;
                    if (i < nd && p == draft[i]) { accepted++; if (p == stop || ngot >= ngen) break; continue; }
                    break;
                }
                double q4 = now_sec(); pT[3] += q4 - q3;
                drafted += nd;
                for (int i = 0; i < nd; i++) { depn[i]++; dep[i] += i < a - 1; }
                if (from_mtp) { nmtp++; dmtp += nd; accmtp += a - 1; }
                if (dm) dm->observe(dm, ctxt + P0, st->h_out, P0, a);
                if (nd) spec_commit(&m, st, a);
                pT[4] += now_sec() - q4;
            }
            tg = now_sec() - tg;
            if (getenv("GENIDS")) { printf("GENIDS"); for (int i = np; i < len; i++) printf(" %d", ctxt[i]); printf("\n"); }   // test: the generated tokens
            if (PRF) {   // ms per generated token
                double k = 1e3 / ngot, vs = 0; for (int i = 0; i < P_COUNT; i++) vs += pv[i];
                printf("PROF ngot %d passes %d tg_ms_tok %.2f | verify %.2f [", ngot, passes, tg * k, pT[2] * k);
                for (int i = 0; i < P_COUNT; i++) if (pv[i] > 0) printf(" %s %.2f", prof_names[i], pv[i] * k);
                printf(" unattributed %.2f ] vargmax %.2f | ngram %.2f | mtp %.2f [catchup %.2f (%d calls) chain %.2f (%d steps) | eh %.2f attn %.2f ffn %.2f head %.2f smax %.2f] | obs+commit %.2f | rest %.2f\n",
                       (pT[2] - vs) * k, pT[3] * k, pT[0] * k, pT[1] * k, mtp_prof[5] * k, (int)mtp_prof[8], mtp_prof[6] * k, (int)mtp_prof[7],
                       mtp_prof[0] * k, mtp_prof[1] * k, mtp_prof[2] * k, mtp_prof[3] * k, mtp_prof[4] * k, pT[4] * k,
                       (tg - pT[0] - pT[1] - pT[2] - pT[3] - pT[4]) * k);
                printf("PROFHC calls/pass %.1f norm %.3f down %.3f silu+q %.3f post %.3f ms/pass\n", hcs0[4] / passes, 1e3 * hcs0[0] / passes, 1e3 * hcs0[1] / passes, 1e3 * hcs0[2] / passes, 1e3 * hcs0[3] / passes);
                printf("PROFBW"); for (int i = 0; i < P_COUNT; i++) if (pv[i] > 0 && pb[i] > 0) printf(" %s %.1fMB/pass %.2fGB/s", prof_names[i], pb[i] / passes / 1e6, pb[i] / pv[i] / 1e9); printf("\n");
            }
            printf("[K=%d mtp=%d ngmin=%d pskip=%.2f pth=%.2f] %d tok in %.2fs = %.2f tok/s | %d passes, %.2f tok/pass | drafted %d accepted %d (%.0f%%)",
                   K, mtpk, CN[ci], CP[ci], CT[ci], ngot, tg, ngot / tg, passes, (double)ngot / passes, drafted, accepted, drafted ? 100.0 * accepted / drafted : 0);
            if (dm && dm->n_calls) printf(" | mtp: %d drafts, accepted %d/%d, %.1f ms per draft call", nmtp, accmtp, dmtp, 1e3 * dm->t_draft / dm->n_calls);
            { long mf = majflt_now() - mf1, sw = pswpin_now() - sw1; printf(" | majflt %ld (%.1f/tok) pswpin %ld (%.1f/tok) avail %ld MB", mf, (double)mf / ngot, sw, (double)sw / ngot, memavail_kb() / 1024);
              printf(" | cold experts %.2f/tok", (double)(nord_cold_hits - ch1) / ngot); }
            printf(" | Nhist"); for (int i = 1; i <= NORD_MAXT; i++) if (nh[i]) printf(" %d:%d", i, nh[i]); printf(" dsteps %d", dsteps);
            printf(" | accepted by depth:"); for (int i = 0; i < NORD_MAXT && depn[i]; i++) printf(" %d/%d", dep[i], depn[i]);
            printf("\n");
            if (ci == 0) { nbase = ngot; memcpy(base, ctxt + np, ngot * 4); tbase = tg; }
            else {
                int fd = -1; for (int i = 0; i < (nbase < ngot ? nbase : ngot); i++) if (base[i] != ctxt[np + i]) { fd = i; break; }
                printf("    identical to first config: %s (first diff %d), speedup %.2fx\n", fd < 0 && nbase == ngot ? "YES" : "NO", fd, (tbase / nbase) / (tg / ngot));
            }
            if (ci == 0 || getenv("SHOWTOK")) { printf("    tokens:"); for (int i = 0; i < ngot; i++) printf(" %d", ctxt[np + i]); printf("\n"); }
            fflush(stdout);
        }
      }
        return 0;
    }
    if (ngen) {
        int prompt[4096], np = 0;
        if (ref) { for (int i = 0; i < nprompt; i++) prompt[np++] = rtok[i]; } else prompt[np++] = 760;
        double tp = now_sec();
        for (int i = 0; i < np; i += batch) {
            int n = np - i < batch ? np - i : batch;
            forward(&m, st, prompt + i, n, logits, false);
        }
        tp = now_sec() - tp;
        int tok = argmax(logits, V);
        memset(prof_t, 0, sizeof prof_t); memset(prof_bytes, 0, sizeof prof_bytes);
        int out[4096], no = 0; out[no++] = tok;
        double tg = now_sec();
        for (int i = 0; i < ngen; i++) {
            forward(&m, st, &tok, 1, logits, false);
            tok = argmax(logits, V); out[no++] = tok;
        }
        tg = now_sec() - tg;
        printf("prompt %d tokens in %.2fs (%.2f tok/s, batch %d)\n", np, tp, np / tp, batch);
        printf("decode %d tokens in %.2fs: %.2f tok/s\n", ngen, tg, ngen / tg);
        printf("tokens:"); for (int i = 0; i < no; i++) printf(" %d", out[i]); printf("\n");
        if (ref) { int ok = 0, n = 0; for (int i = 0; i < no && nprompt + i < nref; i++, n++) ok += out[i] == rtok[nprompt + i]; printf("greedy tokens matching ref: %d/%d\n", ok, n); }
        double tot = 0, totb = 0; for (int i = 0; i < P_COUNT; i++) { tot += prof_t[i]; totb += prof_bytes[i]; }
        printf("per token: %.1f ms, weights read %.1f MB -> %.2f GB/s effective\n", 1e3 * tg / ngen, totb / ngen / 1e6, totb / tg / 1e9);
        for (int i = 0; i < P_COUNT; i++)
            if (prof_t[i] > 0) printf("  %-12s %7.2f ms/tok %5.1f%%  %7.1f MB/tok  %6.2f GB/s\n", prof_names[i], 1e3 * prof_t[i] / ngen,
                                      100 * prof_t[i] / tot, prof_bytes[i] / ngen / 1e6, prof_t[i] > 0 ? prof_bytes[i] / prof_t[i] / 1e9 : 0);
    }
    return 0;
}
