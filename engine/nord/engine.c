// engine.c: OGAI-E core (libnord), the resident engine behind nord_api.h (serve mode of the CLI, OGAD's server, the llama.rn lane).
// One engine per process: the model's per-request image layout (nord_img) is process-wide in forward.c already.
#define _GNU_SOURCE
#include "nord.h"
#include "draft.h"
#include "sample.h"
#include "nord_api.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { SNAPMAX = 2048 };
typedef struct { State *st; void *mt; int *tok; int len, cap, nokv; NordImg img[NORD_MAXIMG]; int nimg; } Snap;   // img: images inside tok[0..len)
struct NordEngine { int open; };
static struct NordEngine the_engine;
static Model m; static State *st; static int V, ctx, batch, stop, maxng, ms;
static float *logits; static int *ctxt, *in, len;   // state holds ctxt[0..len-1); ctxt[len-1] pending
static int K, mk, ng; static float pk, pt; static Drafter *dm, *dn;
static int lim, nocache, live, kv_clean;
static Snap ss, ps, *sn[2];   // ss: system turn (max SNAPMAX tokens), ps: previous prompt (max ctx)
static NordImg prev_img[NORD_MAXIMG]; static int prev_nimg;   // layout of the request in ctxt (live reuse)

// serve images: "I <start> <nx> <ny> <key hex> <file>" lines before a "G" (file from nordvis: 'NVE1' nx ny n_embd + rows).
// Loaded rows are kept per key so a follow-up turn with the same picture does not reread it.
static NordImg img_pend[NORD_MAXIMG]; static int n_img_pend;
static struct { uint64_t key; float *emb; int nx, ny; } img_have[NORD_MAXIMG]; static int img_have_i;
static float *img_load(const char *path, int nx, int ny, int E, uint64_t key, char *err) {
    for (int k = 0; k < NORD_MAXIMG; k++) if (img_have[k].emb && img_have[k].key == key && img_have[k].nx == nx && img_have[k].ny == ny) return img_have[k].emb;
    FILE *f = fopen(path, "rb"); if (!f) { sprintf(err, "cannot open image embeddings %.200s", path); return NULL; }
    int32_t h[4]; float *e = NULL; size_t n = (size_t)nx * ny * E;
    if (fread(h, 4, 4, f) != 4 || h[0] != 0x3145564e || h[1] != nx || h[2] != ny || h[3] != E) sprintf(err, "bad image embeddings header in %.200s", path);
    else if (!(e = malloc(n * 4)) || fread(e, 4, n, f) != n) { sprintf(err, "short image embeddings %.200s", path); free(e); e = NULL; }
    fclose(f); if (!e) return NULL;
    int k = 0;
    for (int tries = 0; tries < NORD_MAXIMG; tries++) {   // evict a slot this request does not use (the live layout is replaced at "G")
        k = img_have_i++ % NORD_MAXIMG; int used = 0;
        for (int i = 0; i < n_img_pend; i++) used |= img_pend[i].emb && img_pend[i].emb == img_have[k].emb;
        if (!used) break;
    }
    free(img_have[k].emb); img_have[k].emb = e; img_have[k].key = key; img_have[k].nx = nx; img_have[k].ny = ny;
    return e;
}
// do images a, b agree on every image that starts before position lim (same start, grid and picture)?
static int img_same(const NordImg *a, int na, const NordImg *b, int nb, int lim) {
    int i = 0, j = 0;
    for (;;) {
        int ea = i < na && a[i].start < lim, eb = j < nb && b[j].start < lim;
        if (!ea || !eb) return ea == eb;
        if (a[i].start != b[j].start || a[i].key != b[j].key || a[i].nx != b[j].nx || a[i].ny != b[j].ny) return 0;
        i++; j++;
    }
}


static int emit(const NordEvents *ev, const int *ids, int n) { return ev && ev->on_tokens ? ev->on_tokens(ev->u, ids, n) : 0; }
static void fail(const NordEvents *ev, const char *msg) { if (ev && ev->on_error) ev->on_error(ev->u, msg); }

NordEngine *nord_open(const NordConfig *c, char *err, int errlen) {
    if (the_engine.open) { snprintf(err, errlen, "an engine is already open in this process"); return NULL; }
    extern const char *nord_experts_path, *nord_mtp_experts_path, *nord_dense_path, *nord_nvq_rank_path, *nord_expmap_path; extern int nord_nvq_hot;
    if (c->experts) nord_experts_path = c->experts;
    if (c->mtp_experts) nord_mtp_experts_path = c->mtp_experts;
    if (c->dense) nord_dense_path = c->dense;
    if (c->nvq_rank) nord_nvq_rank_path = c->nvq_rank;
    if (c->nvq_hot) nord_nvq_hot = c->nvq_hot;
    if (c->expmap) nord_expmap_path = c->expmap;
    ctx = c->ctx > 0 ? c->ctx : 2048; batch = c->batch < 1 ? 1 : c->batch > NORD_MAXT ? NORD_MAXT : c->batch;
    stop = c->stop; maxng = c->maxng > 0 ? c->maxng : 4;
    pool_init(c->ncpus ? c->ncpus : c->threads > 0 ? c->threads : 8, c->ncpus ? c->cpus : NULL);
    if (getenv("NORD_PREFILL_CPUS")) {   // e.g. 4,5: cores that join prefill chunks only
        int xc[16], nx = 0; const char *q = getenv("NORD_PREFILL_CPUS");
        while (*q && nx < 16) { xc[nx++] = atoi(q); while (*q && *q != ',') q++; if (*q) q++; }
        pool_add_extra(nx, xc); fprintf(stderr, "pool: %d extra prefill cores\n", nx);
    }
    double t0 = now_sec();
    if (!c->model || model_load(&m, c->model, true)) { snprintf(err, errlen, "cannot load model %s", c->model ? c->model : "(none)"); return NULL; }
    fprintf(stderr, "loaded in %.1fs\n", now_sec() - t0);
    st = state_new(&m, ctx);
    ms = 0;
    if (c->mtp) { if (model_load_mtp(&m, c->mtp, c->vocab)) { snprintf(err, errlen, "cannot load draft head %s", c->mtp); return NULL; } ms = 1; }
    nord_gpu_setup(&m);
    nord_dsp_setup(&m);
    V = m.n_vocab;
    logits = malloc((size_t)V * 4 * NORD_MAXV);   // all-row logits only in verify passes (N <= NORD_MAXV)
    ctxt = malloc((size_t)(ctx + NORD_MAXT) * 4); in = malloc((size_t)(ctx + NORD_MAXT) * 4); len = 0;   // state holds ctxt[0..len-1); ctxt[len-1] pending
    K = 0; mk = 2; ng = 3; pk = 0; pt = 0.8f;
    if (c->draft) sscanf(c->draft, "%d:%d:%d:%f:%f", &K, &mk, &ng, &pk, &pt);
    if (K > NORD_MAXV - 1) K = NORD_MAXV - 1; if (mk > NORD_MAXV - 1) mk = NORD_MAXV - 1;
    dm = ms ? drafter_mtp(&m, ctx, mk, pt, pk) : NULL; dn = drafter_ngram(maxng, ng);
    lim = ctx - NORD_MAXV - 1;   // prompt + reply, with room for the last verify pass
    nocache = getenv("NORD_NOCACHE") != NULL; live = getenv("NORD_CACHE_LIVE") != NULL;
    if (batch % NORD_MAXV) fprintf(stderr, "serve: --batch %d is not a multiple of %d: prompt-cache snapshots are exact only for multiples\n", batch, NORD_MAXV);
    // ps keeps no KV rows of its own (nokv): they are the live state's rows [0, ps.len), unchanged as long as nothing
    // writes below ps.len. kv_clean = the lowest row written since ps was taken; ps is usable while ps.len <= kv_clean.
    // So a long context costs its KV once, not twice.
    kv_clean = 0;
    sn[0] = &ps; sn[1] = &ss;
    const int caps[2] = { ctx, SNAPMAX };
    for (int k = 0; k < 2; k++) sn[k]->cap = caps[k];
    the_engine.open = 1;
    return &the_engine;
}

int nord_vocab(const NordEngine *e) { (void)e; return V; }
int nord_embd(const NordEngine *e) { (void)e; return m.n_embd; }

int nord_image(NordEngine *e, int start, int nx, int ny, unsigned long long key, const char *path, char *err, int errlen) {
    (void)e; NordImg g = { 0 }; char why[300] = "";
    if (n_img_pend >= NORD_MAXIMG) { snprintf(err, errlen, "too many images"); return -1; }
    g.start = start; g.nx = nx; g.ny = ny; g.key = key;
    if (nx > 0 && ny > 0) g.emb = img_load(path, nx, ny, m.n_embd, key, why);
    if (!g.emb) { snprintf(err, errlen, "%s", why[0] ? why : "bad image"); g.nx = -1; img_pend[n_img_pend++] = g; return -1; }
    img_pend[n_img_pend++] = g; return 0;
}

int nord_generate(NordEngine *e, const int *ids, int n, int max, const NordSampling *sp, const NordEvents *ev, NordStats *out) {
    (void)e; if (out) memset(out, 0, sizeof *out);
    Sampler smp_v, *smp = &smp_v; sampler_init(smp);
    if (sp && sp->temp > 0) { smp->temp = sp->temp; smp->top_p = sp->top_p > 0 ? sp->top_p : 1; smp->top_k = sp->top_k; smp->min_p = sp->min_p;
                              smp->rep_pen = sp->rep_pen > 0 ? sp->rep_pen : 1; smp->rep_last = sp->rep_last; if (sp->seeded) sampler_seed(smp, sp->seed); }
    if (n < 1) { fail(ev, "empty prompt"); return -1; }
    {   // this request's image layout (sorted by start); a failed image fails the request
        int bad = 0; for (int i = 0; i < n_img_pend; i++) bad |= img_pend[i].nx < 0 || img_pend[i].start < 0 || img_pend[i].start + img_pend[i].nx * img_pend[i].ny > n || (i && img_pend[i].start < img_pend[i - 1].start + img_pend[i - 1].nx * img_pend[i - 1].ny);
        nord_nimg = 0; int ni = n_img_pend; n_img_pend = 0;
        if (bad) { fail(ev, "image could not be loaded"); len = 0; return -1; }
        memcpy(nord_img, img_pend, sizeof(NordImg) * ni); nord_nimg = ni;
    }
    if (n > lim) { char b[96]; snprintf(b, sizeof b, "context too long (%d > %d tokens)", n, lim); fail(ev, b); return -1; }
    memcpy(in, ids, (size_t)n * 4);
    if (max > lim - n) max = lim - n; if (max < 1) max = 1;
    int keep = (live && !nocache && len && n > len - 1 && !memcmp(in, ctxt, (size_t)(len - 1) * 4) && img_same(prev_img, prev_nimg, nord_img, nord_nimg, len - 1)) ? len - 1 : 0;
    {   // drafting config may be changed between requests: DRAFTCFG file "K:mtpk:ngmin:pskip:pth"
        FILE *cf = fopen(getenv("NORD_DRAFTCFG") ? getenv("NORD_DRAFTCFG") : "/data/local/tmp/chat/draft.cfg", "r");
        if (cf) { if (fscanf(cf, "%d:%d:%d:%f:%f", &K, &mk, &ng, &pk, &pt) >= 2) { if (K > NORD_MAXV - 1) K = NORD_MAXV - 1; if (mk > NORD_MAXV - 1) mk = NORD_MAXV - 1;
                  if (dm) drafter_mtp_set(dm, mk, pt, pk); free(dn->self); free(dn); dn = drafter_ngram(maxng, ng); } fclose(cf); }
    }
    const char *how = keep ? "live" : "none";
    if (!keep) {   // the longest snapshot that is a prefix of the request (and leaves at least one token to prefill)
        state_reset(&m, st); if (dm) drafter_mtp_clear(dm);
        Snap *best = NULL;
        for (int k = 0; k < 2 && !nocache; k++) { Snap *x = sn[k]; if (x->len && x->len < n && (!x->nokv || x->len <= kv_clean) && !memcmp(in, x->tok, (size_t)x->len * 4) && img_same(x->img, x->nimg, nord_img, nord_nimg, x->len) && (!best || x->len > best->len)) best = x; }
        if (best) { if (best->nokv) state_copy_nokv(&m, st, best->st); else { state_copy_prefix(&m, st, best->st, 0); kv_clean = 0; }
                    if (dm) drafter_mtp_restore(dm, best->mt); keep = best->len; how = best == &ps ? "prompt" : "system"; }
    }
    // snapshot points of this prefill (16-aligned, after keep): A_s inside the system turn (first <|im_end|> + newline),
    // A_p the last multiple of 16 before n. Taken only from a clean (fresh or snapshot-restored) state.
    int As = -1, Ap = -1;
    if (!nocache && strcmp(how, "live")) {
        if (stop >= 0) { int sp = 0; for (int i = 0; i < n && i < SNAPMAX; i++) if (in[i] == stop) { sp = i + 1 + (i + 1 < n && in[i + 1] == 198); break; }
                         As = sp / NORD_MAXV * NORD_MAXV; if (As <= keep || As > SNAPMAX || As >= n) As = -1; }
        Ap = (n - 1) / NORD_MAXV * NORD_MAXV; if (Ap < keep || Ap <= 0 || Ap > ctx) Ap = -1;
    }
    pool_wide = 1;   // prefill + MTP catch-up may use the extra (NORD_PREFILL_CPUS) cores
    double tp = now_sec(), tsnap = 0;
    for (int i = keep; ; ) {
        for (int k = 0; k < 2; k++) {
            Snap *x = sn[k]; int at = x == &ps ? Ap : As;
            if (at != i || (x->len == i && i == keep && !memcmp(in, x->tok, (size_t)i * 4) && img_same(x->img, x->nimg, nord_img, nord_nimg, i))) continue;   // (already holds this state)
            double t0 = now_sec();
            if (!x->st) { x->nokv = x == &ps; x->st = state_new(&m, x->nokv ? 1 : x->cap); x->tok = malloc((size_t)x->cap * 4);
                          if (x->nokv) { free(x->st->tok_hist); x->st->tok_hist = calloc((size_t)x->cap + NORD_MAXT, sizeof(int)); }
                          free(x->st->gdn_buf); free(x->st->conv_save); free(x->st->conv_in); free(x->st->ple_save); free(x->st->ple_norm); free(x->st->h_out);
                          x->st->gdn_buf = x->st->conv_save = x->st->conv_in = x->st->ple_save = x->st->ple_norm = x->st->h_out = NULL;   // spec scratch: unused by a snapshot
                          if (x == &ps) { int na = 0, nl = 0; for (int l = 0; l < m.n_layer; l++) { if (m.L[l].recurrent) nl++; else na++; }
                              const int S = m.ssm_d_state, cd = 2 * m.ssm_n_group * S + m.ssm_dt_rank * S;
                              fprintf(stderr, "prompt cache: %.1f MB fixed per snapshot (GDN %.1f, conv %.1f, PLE %.1f); its target KV (%.1f KB/token) is the live state's, + %.1f KB/token MTP (pages touched only)\n",
                                  ((double)nl * m.ssm_dt_rank * S * S * 4 + (double)nl * (m.ssm_d_conv - 1) * cd * 4 + (double)(m.ple_conv_k - 1) * m.ple_ngram * m.hc * m.n_embd * 4) / 1e6,
                                  (double)nl * m.ssm_dt_rank * S * S * 4 / 1e6, (double)nl * (m.ssm_d_conv - 1) * cd * 4 / 1e6, (double)(m.ple_conv_k - 1) * m.ple_ngram * m.hc * m.n_embd * 4 / 1e6,
                                  (double)na * m.n_head_kv * m.head_dim * 4 / 1e3, (double)m.n_head_kv * m.head_dim * 4 / 1e3); } }
            if (x->nokv) { state_copy_nokv(&m, x->st, st); kv_clean = st->n_past; } else state_copy_prefix(&m, x->st, st, 0);
            if (dm) { drafter_mtp_prefill(dm, in, i); x->mt = drafter_mtp_save(dm, x->mt, x->cap); }
            memcpy(x->tok, in, (size_t)i * 4); x->len = i;
            x->nimg = 0; for (int g = 0; g < nord_nimg; g++) if (nord_img[g].start < i) x->img[x->nimg++] = nord_img[g];
            tsnap += now_sec() - t0;
        }
        if (i >= n) break;
        if (nord_group() > 1) {   // layer-major over up to G chunks, ending at the next snapshot point (same bits as below)
            int gE = n; if (As > i && As < gE) gE = As; if (Ap > i && Ap < gE) gE = Ap;
            if (gE - i > nord_group() * batch) gE = i + nord_group() * batch;
            if (st->n_past < kv_clean) kv_clean = st->n_past;
            forward_group(&m, st, in + i, gE - i, batch, gE >= n ? logits : NULL);
            if (dm) for (int c0 = 0; c0 < gE - i; c0 += batch) dm->observe(dm, in + i + c0, forward_group_res(c0), i + c0, gE - i - c0 < batch ? gE - i - c0 : batch);
            i = gE; continue;
        }
        int b = n - i < batch ? n - i : batch;
        if (As > i && As < i + b) b = As - i;
        if (Ap > i && Ap < i + b) b = Ap - i;
        if (st->n_past < kv_clean) kv_clean = st->n_past;
        forward(&m, st, in + i, b, i + b >= n ? logits : NULL, false);   // logits of the last chunk only
        if (dm) dm->observe(dm, in + i, st->h_out, i, b);
        i += b;
    }
    memcpy(ctxt, in, (size_t)n * 4); len = n; memcpy(prev_img, nord_img, sizeof(NordImg) * nord_nimg); prev_nimg = nord_nimg;
    double tpre = now_sec() - tp;   // target prefill (incl. snapshot copies): the first token is known now
    int tok = sample_token(smp, logits, V, in, n), ngot = 1, passes = 0, drafted = 0, accepted = 0;
    ctxt[len++] = tok; if (ev && ev->on_prefill) ev->on_prefill(ev->u, n, keep, tpre); int halt = emit(ev, &tok, 1);
    double tx = now_sec();
    if (dm) drafter_mtp_prefill(dm, in, n);   // MTP catch-up after the first token is out
    pool_wide = 0;
    if (getenv("NORD_SERVE_LOG")) fprintf(stderr, "serve: prompt %d reused %d (%s) prefill %.2fs (snapshots %.3fs), then MTP catch-up %.2fs\n", n, keep, how, tpre, tsnap, now_sec() - tx);
    double tg = tx;   // decode time includes the MTP catch-up (it would otherwise run at the first draft)
    while (ngot < max && tok != stop && !halt) {
        int draft[NORD_MAXT], nd = 0;
        if (K > 0) nd = dn->draft(dn, ctxt, len, K, draft);
        if (!nd && dm && mk > 0) nd = dm->draft(dm, ctxt, len, mk, draft);
        if (nd > max - ngot) nd = max - ngot;
        int vin[NORD_MAXT]; vin[0] = tok; for (int i = 0; i < nd; i++) vin[i + 1] = draft[i];
        int P0 = len - 1; passes++;
        if (st->n_past < kv_clean) kv_clean = st->n_past;
        st->spec = nd > 0; forward(&m, st, vin, nd + 1, logits, nd > 0); st->spec = 0;
        int a = 0;
        for (int i = 0; i <= nd; i++) {   // greedy: argmax; sampled: exact speculative sampling (sample.h)
            int ok = 0, p = i < nd ? sample_verify(smp, logits + (size_t)i * V, V, ctxt, len, draft[i], &ok)
                                   : sample_token(smp, logits + (size_t)i * V, V, ctxt, len);
            a = i + 1; ctxt[len++] = p; ngot++; tok = p;
            if (ok) { accepted++; if (p == stop || ngot >= max) break; continue; }
            break;
        }
        drafted += nd;
        if (dm) dm->observe(dm, ctxt + P0, st->h_out, P0, a);
        if (nd) spec_commit(&m, st, a);
        halt = emit(ev, ctxt + len - a, a);
    }
    if (out) { out->ngen = ngot; out->decode_s = now_sec() - tg; out->passes = passes; out->drafted = drafted; out->accepted = accepted; }
    return 0;
}

void nord_close(NordEngine *e) { (void)e; }   // the process exits with the engine; nothing to hand back early
