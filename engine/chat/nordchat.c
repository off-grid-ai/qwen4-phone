// nordchat: tiny OpenAI-compatible server for the nord engine, on the phone (127.0.0.1:8080).
//   nordchat [-p 8080] [-d /data/local/tmp/chat]
// Off Grid AI (and any OpenAI client) talks to it as a remote server:
//   GET  /v1/models, /props (llama.cpp-style capabilities), /health
//   POST /v1/chat/completions  {messages, stream, max_tokens, temperature, top_p, top_k, min_p, repeat_penalty, repeat_last_n, seed}  -> OpenAI SSE chunks (+ usage, timings)
// Also: GET / (debug chat page), POST /chat?max=N (raw token ids, debug page), POST /unload.
// The server applies the Qwen4 chat template and does the byte-level BPE itself (DIR/vocab.txt, DIR/merges.txt).
// OGAI-E pack mode (desktop, OGAD): nordchat -m PACK [--host H] [--port P] [-c CTX] [-t N] [any other llama-server flag]
//   PACK is the pack folder, its manifest.json or any file in it. The engine (NORD_BIN, else "nord" beside nordchat) runs
//   resident with arguments built from manifest.json (pack.c); the tokenizer comes from the pack's GGUF; state goes to
//   NORDCHAT_STATE or ~/.cache/ogai-e. Same flags as llama-server, so OGAD launches it the same way.
//   Host build: gcc -O2 -o nordchat nordchat.c -lpthread -lm
// Engine modes:
//   resident (DIR/serve exists and nord knows --serve): one engine process kept loaded; protocol on its stdin/stdout:
//     -> G <max> <n> ids...   <- P <n> <reused> <prefill_s> / T ids... (per pass) / D <n> <s> <passes> <drafted> <accepted>
//   one-shot (default, works with today's nord): `sh DIR/engine.sh PROMPTFILE MAX` per request (reloads the model).
#define _GNU_SOURCE
#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <pthread.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#define MODEL_ID "qwen4-35b-a3b-nord"
static int n_ctx = 32768;   // tokens per conversation: -c/--ctx N, start with the --ctx the engine runs with (chat.sh passes CTX from engine.args)
static const char *dir = "/data/local/tmp/chat";
static const char *pack_path = NULL;   // -m: an OGAI-E pack (manifest.json); engine and tokenizer come from it
static int n_threads = 0;               // -t: engine threads (0 = engine default)
static pid_t res_pid = 0; static int res_in = -1; static FILE *res_out = NULL;
static pthread_mutex_t eng_mu = PTHREAD_MUTEX_INITIALIZER;
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }

// ---------------------------------------------------------------- tokenizer (Qwen4: qwen35 regex, ignore_merges)
static char **vtok; static int nvocab; static int *vh; static int vhn;       // vocab hash: string -> id
static char **mstr; static int nmerge; static int *mh; static int mhn;      // merge hash: "a b" -> rank
static uint32_t hs(const char *s, size_t n) { uint32_t h = 2166136261u; for (size_t i = 0; i < n; i++) h = (h ^ (uint8_t)s[i]) * 16777619u; return h; }
static int hget(int *h, int hn, char **keys, const char *s, size_t n) {
    for (uint32_t i = hs(s, n) & (hn - 1);; i = (i + 1) & (hn - 1)) { int k = h[i]; if (k < 0) return -1; if (!strncmp(keys[k], s, n) && keys[k][n] == 0) return k; }
}
static void hput(int *h, int hn, char **keys, int k) { size_t n = strlen(keys[k]); uint32_t i = hs(keys[k], n) & (hn - 1); while (h[i] >= 0) i = (i + 1) & (hn - 1); h[i] = k; }
static char **load_lines(const char *name, int *n) {
    char p[512]; snprintf(p, sizeof p, "%s/%s", dir, name); FILE *f = fopen(p, "rb"); if (!f) { perror(p); exit(1); }
    fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET); char *b = malloc(sz + 1); fread(b, 1, sz, f); b[sz] = 0; fclose(f);
    int c = 0; for (long i = 0; i < sz; i++) c += b[i] == '\n';
    char **l = malloc(sizeof(char *) * (c + 1)); int k = 0; char *s = b;
    for (long i = 0; i < sz; i++) if (b[i] == '\n') { b[i] = 0; l[k++] = s; s = b + i + 1; }
    *n = k; return l;
}
static char b2u[256][3]; static int u2b[512];                    // GPT-2 byte <-> unicode (all cps < 324)
static char **tok_source(const char *file, const char *gguf_key, int *n);   // the pack's GGUF, else DIR/<file>
static void tok_init(void) {
    vtok = tok_source("vocab.txt", "tokenizer.ggml.tokens", &nvocab); mstr = tok_source("merges.txt", "tokenizer.ggml.merges", &nmerge);
    for (vhn = 1; vhn < nvocab * 2; vhn <<= 1); vh = malloc(4 * vhn); memset(vh, 0xff, 4 * vhn); for (int i = 0; i < nvocab; i++) hput(vh, vhn, vtok, i);
    for (mhn = 1; mhn < nmerge * 2; mhn <<= 1); mh = malloc(4 * mhn); memset(mh, 0xff, 4 * mhn); for (int i = 0; i < nmerge; i++) hput(mh, mhn, mstr, i);
    int n = 0; for (int i = 0; i < 512; i++) u2b[i] = -1;
    for (int b = 0; b < 256; b++) {
        int cp = ((b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255)) ? b : 256 + n++;
        if (cp < 128) { b2u[b][0] = cp; b2u[b][1] = 0; } else { b2u[b][0] = 0xC0 | (cp >> 6); b2u[b][1] = 0x80 | (cp & 63); b2u[b][2] = 0; }
        u2b[cp] = b;
    }
    fprintf(stderr, "tokenizer: %d tokens, %d merges\n", nvocab, nmerge);
}
static int u8dec(const unsigned char *s, int n, int *len) {   // decode one codepoint
    int c = s[0];
    if (c < 0x80 || n < 2) { *len = 1; return c; }
    if ((c & 0xE0) == 0xC0) { *len = 2; return ((c & 31) << 6) | (s[1] & 63); }
    if ((c & 0xF0) == 0xE0 && n >= 3) { *len = 3; return ((c & 15) << 12) | ((s[1] & 63) << 6) | (s[2] & 63); }
    if (n >= 4) { *len = 4; return ((c & 7) << 18) | ((s[1] & 63) << 12) | ((s[2] & 63) << 6) | (s[3] & 63); }
    *len = 1; return c;
}
static int is_sp(int c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == 11 || c == 12 || c == 0x85 || c == 0xA0 || c == 0x1680 || (c >= 0x2000 && c <= 0x200A) || c == 0x2028 || c == 0x2029 || c == 0x202F || c == 0x205F || c == 0x3000; }
static int is_nl(int c) { return c == '\n' || c == '\r'; }
static int is_n(int c) { return (c >= '0' && c <= '9') || (c >= 0x660 && c <= 0x669) || (c >= 0xFF10 && c <= 0xFF19) || (c >= 0xB2 && c <= 0xB3) || c == 0xB9 || (c >= 0xBC && c <= 0xBE); }
static int is_punct_hi(int c) {   // non-ASCII symbols/punctuation (approximation of not-L/M/N)
    return (c >= 0x80 && c <= 0xBF) || c == 0xD7 || c == 0xF7 || (c >= 0x2000 && c <= 0x2BFF) || (c >= 0x3000 && c <= 0x303F) ||
           (c >= 0xFE30 && c <= 0xFE4F) || (c >= 0xFF00 && c <= 0xFF0F) || (c >= 0xFF1A && c <= 0xFF20) || (c >= 0xFF3B && c <= 0xFF40) ||
           (c >= 0xFF5B && c <= 0xFF65) || (c >= 0x1F000 && c <= 0x1FAFF) || (c >= 0xE000 && c <= 0xF8FF);
}
static int is_l(int c) { if (c < 128) return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z'); return !is_sp(c) && !is_n(c) && !is_punct_hi(c); }
static void bpe_piece(const unsigned char *s, int n, int *out, int *no) {
    char *w = malloc(n * 2 + 1); int wl = 0;
    for (int i = 0; i < n; i++) { const char *u = b2u[s[i]]; while (*u) w[wl++] = *u++; } w[wl] = 0;
    int id = hget(vh, vhn, vtok, w, wl); if (id >= 0) { out[(*no)++] = id; free(w); return; }
    int np = 0, *ps = malloc(sizeof(int) * (wl + 1)), *pl = malloc(sizeof(int) * (wl + 1));   // symbols as (start,len) in w
    for (int i = 0; i < wl;) { int l = ((unsigned char)w[i] < 0x80) ? 1 : 2; ps[np] = i; pl[np++] = l; i += l; }
    char key[1024];
    while (np > 1) {
        int best = -1, br = 1 << 30;
        for (int i = 0; i + 1 < np; i++) {
            if (pl[i] + pl[i + 1] + 2 > (int)sizeof key) continue;
            memcpy(key, w + ps[i], pl[i]); key[pl[i]] = ' '; memcpy(key + pl[i] + 1, w + ps[i + 1], pl[i + 1]);
            int r = hget(mh, mhn, mstr, key, pl[i] + pl[i + 1] + 1); if (r >= 0 && r < br) { br = r; best = i; }
        }
        if (best < 0) break;
        pl[best] += pl[best + 1]; memmove(ps + best + 1, ps + best + 2, sizeof(int) * (np - best - 2)); memmove(pl + best + 1, pl + best + 2, sizeof(int) * (np - best - 2)); np--;
    }
    for (int i = 0; i < np; i++) { int t = hget(vh, vhn, vtok, w + ps[i], pl[i]); if (t >= 0) out[(*no)++] = t; }
    free(w); free(ps); free(pl);
}
// encode plain text (never produces control tokens). out must hold >= strlen(text) ids.
static int encode(const char *text, int *out) {
    const unsigned char *s = (const unsigned char *)text; int n = strlen(text), no = 0, i = 0;
    int *cp = malloc(sizeof(int) * (n + 1)), *off = malloc(sizeof(int) * (n + 2)), m = 0;
    for (int k = 0; k < n;) { int l; cp[m] = u8dec(s + k, n - k, &l); off[m++] = k; k += l; } off[m] = n;
    while (i < m) {
        int c = cp[i], e = i;
        if (c == '\'' && i + 1 < m) {   // contractions
            int a = cp[i + 1] | 32, b = i + 2 < m ? cp[i + 2] | 32 : 0;
            if (a == 's' || a == 't' || a == 'm' || a == 'd') e = i + 2;
            else if ((a == 'r' && b == 'e') || (a == 'v' && b == 'e') || (a == 'l' && b == 'l')) e = i + 3;
        }
        if (e == i && is_l(c)) { e = i + 1; while (e < m && is_l(cp[e])) e++; }
        else if (e == i && !is_nl(c) && !is_n(c) && i + 1 < m && is_l(cp[i + 1])) { e = i + 2; while (e < m && is_l(cp[e])) e++; }
        if (e == i && is_n(c)) e = i + 1;
        if (e == i) {   // ' ?[^\s\p{L}\p{N}]+[\r\n]*'
            int j = i + (c == ' '); int k = j;
            while (k < m && !is_sp(cp[k]) && !is_l(cp[k]) && !is_n(cp[k])) k++;
            if (k > j) { while (k < m && is_nl(cp[k])) k++; e = k; }
        }
        if (e == i && is_sp(c)) {
            int r = i; while (r < m && is_sp(cp[r])) r++;
            int lastnl = -1; for (int k = i; k < r; k++) if (is_nl(cp[k])) lastnl = k;
            if (lastnl >= 0) e = lastnl + 1;                           // \s*[\r\n]+
            else if (r == m || r - i == 1) e = r;                      // \s+(?!\S) at end / single \s+
            else e = r - 1;                                            // leave one space for the next word
        }
        if (e == i) e = i + 1;
        bpe_piece(s + off[i], off[e] - off[i], out, &no); i = e;
    }
    free(cp); free(off); return no;
}
static int tok_bytes(int id, unsigned char *b) {   // token -> raw bytes
    if (id < 0 || id >= nvocab) return 0;
    const unsigned char *s = (const unsigned char *)vtok[id]; int n = strlen((const char *)s), o = 0;
    if (id >= 248044) { memcpy(b, s, n); return n; }   // control/special tokens are literal text
    for (int i = 0; i < n;) { int l, c = u8dec(s + i, n - i, &l); i += l; if (c < 512 && u2b[c] >= 0) b[o++] = u2b[c]; }
    return o;
}

// ---------------------------------------------------------------- minimal JSON
typedef struct J { int type; char *s; double num; struct J *kid, *next; char *key; } J;   // type: 0 null 1 bool 2 num 3 str 4 arr 5 obj
static const char *jws(const char *p) { while (*p == ' ' || *p == '\n' || *p == '\r' || *p == '\t') p++; return p; }
static char *jstr(const char **pp) {
    const char *p = *pp + 1; size_t cap = 64, n = 0; char *o = malloc(cap);
    while (*p && *p != '"') {
        if (n + 8 > cap) o = realloc(o, cap *= 2);
        if (*p == '\\') {
            p++; char c = *p++;
            if (c == 'n') o[n++] = '\n'; else if (c == 't') o[n++] = '\t'; else if (c == 'r') o[n++] = '\r'; else if (c == 'b') o[n++] = 8; else if (c == 'f') o[n++] = 12;
            else if (c == 'u') {
                unsigned u = strtoul((char[5]){ p[0], p[1], p[2], p[3], 0 }, NULL, 16); p += 4;
                if (u >= 0xD800 && u < 0xDC00 && p[0] == '\\' && p[1] == 'u') { unsigned l = strtoul((char[5]){ p[2], p[3], p[4], p[5], 0 }, NULL, 16); p += 6; u = 0x10000 + ((u - 0xD800) << 10) + (l - 0xDC00); }
                if (u < 0x80) o[n++] = u; else if (u < 0x800) { o[n++] = 0xC0 | (u >> 6); o[n++] = 0x80 | (u & 63); }
                else if (u < 0x10000) { o[n++] = 0xE0 | (u >> 12); o[n++] = 0x80 | ((u >> 6) & 63); o[n++] = 0x80 | (u & 63); }
                else { o[n++] = 0xF0 | (u >> 18); o[n++] = 0x80 | ((u >> 12) & 63); o[n++] = 0x80 | ((u >> 6) & 63); o[n++] = 0x80 | (u & 63); }
            } else o[n++] = c;
        } else o[n++] = *p++;
    }
    o[n] = 0; *pp = *p ? p + 1 : p; return o;
}
static J *jparse(const char **pp) {
    const char *p = jws(*pp); J *j = calloc(1, sizeof(J));
    if (*p == '{' || *p == '[') {
        int obj = *p == '{'; j->type = obj ? 5 : 4; p = jws(p + 1); J **tail = &j->kid;
        while (*p && *p != (obj ? '}' : ']')) {
            char *key = NULL; if (obj) { key = jstr(&p); p = jws(p); if (*p == ':') p++; }
            J *k = jparse(&p); k->key = key; *tail = k; tail = &k->next; p = jws(p); if (*p == ',') p = jws(p + 1);
        }
        if (*p) p++;
    } else if (*p == '"') { j->type = 3; j->s = jstr(&p); }
    else if (*p == 't' || *p == 'f') { j->type = 1; j->num = *p == 't'; p += *p == 't' ? 4 : 5; }
    else if (*p == 'n') { p += 4; }
    else { j->type = 2; char *e; j->num = strtod(p, &e); p = e > p ? e : p + 1; }
    *pp = p; return j;
}
static J *jget(J *o, const char *k) { if (!o || o->type != 5) return NULL; for (J *c = o->kid; c; c = c->next) if (c->key && !strcmp(c->key, k)) return c; return NULL; }
static void jfree(J *j) { while (j) { J *n = j->next; jfree(j->kid); free(j->s); free(j->key); free(j); j = n; } }
#include "pack.c"
static Pack pack;
static char **tok_source(const char *file, const char *gguf_key, int *n) {
    if (!pack_path) return load_lines(file, n);
    char **l = pack_gguf_strings(pack.trunk, gguf_key, n); if (!l) exit(1); return l;
}
static void jesc(char *o, size_t cap, const unsigned char *s, int n) {   // JSON-escape bytes into o
    size_t k = 0;
    for (int i = 0; i < n && k + 8 < cap; i++) {
        unsigned char c = s[i];
        if (c == '"' || c == '\\') { o[k++] = '\\'; o[k++] = c; }
        else if (c == '\n') { o[k++] = '\\'; o[k++] = 'n'; } else if (c == '\r') { o[k++] = '\\'; o[k++] = 'r'; } else if (c == '\t') { o[k++] = '\\'; o[k++] = 't'; }
        else if (c < 0x20) k += sprintf(o + k, "\\u%04x", c);
        else o[k++] = c;
    }
    o[k] = 0;
}

// ---------------------------------------------------------------- http helpers
static int wall(int fd, const void *b, size_t n) {
    const char *p = b; while (n) { ssize_t k = write(fd, p, n); if (k <= 0) { if (k < 0 && errno == EINTR) continue; return -1; } p += k; n -= k; } return 0;
}
static int wstr(int fd, const char *s) { return wall(fd, s, strlen(s)); }
static int event(int fd, const char *line) { size_t n = strlen(line); char *b = malloc(n + 16); sprintf(b, "data: %s\n\n", line); int r = wall(fd, b, n + 8); free(b); return r; }
// ---------------------------------------------------------------- /watch: live mirror of every generation (for the on-phone screen)
#define MAXW 8
static int wfd[MAXW] = { -1, -1, -1, -1, -1, -1, -1, -1 };
static pthread_mutex_t w_mu = PTHREAD_MUTEX_INITIALIZER;
static void wcast(const char *line) {
    pthread_mutex_lock(&w_mu);
    for (int i = 0; i < MAXW; i++) if (wfd[i] >= 0 && event(wfd[i], line)) { shutdown(wfd[i], SHUT_RDWR); wfd[i] = -1; }
    pthread_mutex_unlock(&w_mu);
}
static void wcast_ids(char tag, const int *t, int k) {
    char *b = malloc(k * 8 + 8); int o = sprintf(b, "%c", tag); for (int i = 0; i < k; i++) o += sprintf(b + o, " %d", t[i]); wcast(b); free(b);
}
static void watch(int fd) {
    struct timeval tv = { 2, 0 }; setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof tv);
    wstr(fd, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n");
    int slot = -1;
    pthread_mutex_lock(&w_mu); for (int i = 0; i < MAXW; i++) if (wfd[i] < 0) { wfd[i] = fd; slot = i; break; } pthread_mutex_unlock(&w_mu);
    if (slot < 0) return;
    for (;;) {
        struct timespec ts = { 15, 0 }; nanosleep(&ts, NULL);
        pthread_mutex_lock(&w_mu);
        int alive = wfd[slot] == fd && wstr(fd, ": ping\n\n") == 0;
        if (!alive && wfd[slot] == fd) wfd[slot] = -1;
        pthread_mutex_unlock(&w_mu);
        if (!alive) return;
    }
}
static void respond(int fd, int code, const char *type, const char *body) {
    char h[512]; snprintf(h, sizeof h, "HTTP/1.1 %d %s\r\nContent-Type: %s\r\nContent-Length: %zu\r\nConnection: close\r\n\r\n", code, code == 200 ? "OK" : code == 503 ? "Service Unavailable" : code == 404 ? "Not Found" : "Bad Request", type, strlen(body));
    wstr(fd, h); wstr(fd, body);
}
static void send_file(int fd, const char *name, const char *type, int gz) {
    char path[512]; snprintf(path, sizeof path, "%s/%s", dir, name);
    int f = open(path, O_RDONLY); struct stat st;
    if (f < 0 || fstat(f, &st)) { respond(fd, 404, "text/plain", ""); if (f >= 0) close(f); return; }
    char h[512]; snprintf(h, sizeof h, "HTTP/1.1 200 OK\r\nContent-Type: %s\r\nContent-Length: %lld\r\n%sCache-Control: no-cache\r\nConnection: close\r\n\r\n",
                          type, (long long)st.st_size, gz ? "Content-Encoding: gzip\r\n" : "");
    if (wstr(fd, h) == 0) { char b[65536]; ssize_t k; while ((k = read(f, b, sizeof b)) > 0) if (wall(fd, b, k)) break; }
    close(f);
}

// ---------------------------------------------------------------- engine
typedef struct { int start, nx, ny; unsigned long long key; char path[512]; double enc_s; int cached; } Img;   // a picture in the prompt (see images below)
static int has_serve(void) {   // resident mode only if asked for (DIR/serve) and the binary knows --serve; always for a pack
    if (pack_path) return 1;
    char p[512]; snprintf(p, sizeof p, "%s/serve", dir); if (access(p, F_OK)) return 0;
    const char *nb = getenv("NORD_BIN"); FILE *f = fopen(nb ? nb : "/data/local/tmp/nord/nord", "rb"); if (!f) return 0;
    static char buf[1 << 20]; size_t n = fread(buf, 1, sizeof buf, f); fclose(f);
    for (size_t i = 0; i + 7 <= n; i++) if (!memcmp(buf + i, "--serve", 7)) return 1;
    return 0;
}
static pid_t spawn(char *const argv[], int *in_fd, int *out_fd) {   // stdout+stderr -> *out_fd
    int pi[2], po[2]; if (pipe(po)) return -1; if (in_fd && pipe(pi)) return -1;
    pid_t p = fork();
    if (p == 0) {
        setpgid(0, 0);
        if (in_fd) { dup2(pi[0], 0); close(pi[0]); close(pi[1]); } else { int z = open("/dev/null", O_RDONLY); dup2(z, 0); close(z); }
        dup2(po[1], 1); dup2(po[1], 2); close(po[0]); close(po[1]);
        for (int fd = 3; fd < 4096; fd++) close(fd);   // never leak client sockets / listeners into the engine
        execv(argv[0], argv); _exit(127);
    }
    close(po[1]); *out_fd = po[0];
    if (in_fd) { close(pi[0]); *in_fd = pi[1]; }
    return p;
}
static void res_kill(void) {
    if (res_pid > 0) { kill(-res_pid, SIGTERM); waitpid(res_pid, NULL, 0); }
    res_pid = 0; if (res_in >= 0) close(res_in); res_in = -1; if (res_out) fclose(res_out); res_out = NULL;
}
static const char *shell(void) { return access("/system/bin/sh", X_OK) ? "/bin/sh" : "/system/bin/sh"; }

// Run the engine on ids[0..n). Callbacks: on_line(raw line) for status, on_toks(ids, k) per pass.
// Returns 0 ok, -1 engine error (msg in err), -2 client gone.
typedef struct { int fd; int (*on_toks)(void *, const int *, int); int (*on_status)(void *, const char *); int (*on_prefill)(void *, int, int, double); void *u;
                 int ngen, passes, drafted, accepted, n_reused; double prefill_s, decode_s, load_s; char err[256];  char samp[200];   /* "S ..." line for the engine (sampling), empty = greedy */ char lora[48];   /* "L <id> <scale>": the request's adapter (llama-server "lora" field), -1 = none */} Run;
static int parse_ids(const char *s, int *out, int max) { int n = 0; char *e; while (*s && n < max) { long v = strtol(s, &e, 10); if (e == s) { s++; continue; } out[n++] = v; s = e; } return n; }
static int engine_run(Run *r, const int *ids, int n, int max, const Img *img, int nimg) {
    char line[65536]; int gone = 0, told = 0;
    if (has_serve()) {
        if (res_pid <= 0 || waitpid(res_pid, NULL, WNOHANG) != 0) {
            res_kill(); r->on_status(r->u, "loading the model (resident engine)");
            char sh[32], scr[512]; strcpy(sh, shell()); snprintf(scr, sizeof scr, "%s/engine.sh", dir);
            char *argv[] = { sh, scr, "--serve", NULL }; int of; double t0 = now();
            res_pid = spawn(pack_path ? pack.argv : argv, &res_in, &of); res_out = fdopen(of, "r");
            while (fgets(line, sizeof line, res_out)) { line[strcspn(line, "\n")] = 0; if (line[0] == 'R' && line[1] == ' ') break; if (line[0] == 'E' && line[1] == ' ') snprintf(r->err, sizeof r->err, "%s", line + 2); }
            r->load_s = now() - t0;
            if (feof(res_out)) { if (!r->err[0]) snprintf(r->err, sizeof r->err, "engine exited while loading"); res_kill(); return -1; }
        }
        char *req = malloc(n * 8 + 64 + nimg * 700 + 256); int o = 0;
        for (int k = 0; k < nimg; k++) o += sprintf(req + o, "I %d %d %d %016llx %s\n", img[k].start, img[k].nx, img[k].ny, img[k].key, img[k].path);
        if (r->samp[0]) o += sprintf(req + o, "%s\n", r->samp);
        o += sprintf(req + o, "%s\n", r->lora[0] ? r->lora : "L -1 1");
        o += sprintf(req + o, "G %d %d", max, n); for (int i = 0; i < n; i++) o += sprintf(req + o, " %d", ids[i]); req[o++] = '\n';
        if (wall(res_in, req, o)) { free(req); res_kill(); snprintf(r->err, sizeof r->err, "engine pipe closed"); return -1; }
        free(req); wcast_ids('Q', ids, n);
        static int t[4096];
        while (fgets(line, sizeof line, res_out)) {
            line[strcspn(line, "\n")] = 0;
            if (line[0] == 'P' && line[1] == ' ') { int np = n; sscanf(line + 2, "%d %d %lf", &np, &r->n_reused, &r->prefill_s); if (r->on_prefill && !gone && r->on_prefill(r->u, np, r->n_reused, r->prefill_s)) gone = 1; { char wb[96]; snprintf(wb, sizeof wb, "P %d %d %.2f", np, r->n_reused, r->prefill_s); wcast(wb); } }
            else if (line[0] == 'T' && line[1] == ' ') { int k = parse_ids(line + 2, t, 4096); r->ngen += k; r->passes++; wcast_ids('T', t, k); if (!gone && r->on_toks(r->u, t, k)) gone = 1; }   // keep draining
            else if (line[0] == 'E' && line[1] == ' ') snprintf(r->err, sizeof r->err, "%s", line + 2);
            if (gone && !told) { told = 1; wall(res_in, "X\n", 2); }   // client left: tell the engine to stop this reply
            if (line[0] == 'D' && line[1] == ' ') { int ng; sscanf(line + 2, "%d %lf %d %d %d", &ng, &r->decode_s, &r->passes, &r->drafted, &r->accepted); { char wb[128]; snprintf(wb, sizeof wb, "D %d %.2f %d", r->ngen, r->decode_s, r->passes); wcast(wb); } break; }
        }
        if (feof(res_out)) { res_kill(); snprintf(r->err, sizeof r->err, "engine exited"); return -1; }
        if (!r->ngen && r->err[0]) return -1;
        return gone ? -2 : 0;
    }
    if (nimg) { snprintf(r->err, sizeof r->err, "pictures need the resident engine"); return -1; }
    char pf[512]; snprintf(pf, sizeof pf, "%s/prompt.txt", dir);
    FILE *f = fopen(pf, "w"); if (!f) { snprintf(r->err, sizeof r->err, "cannot write prompt file"); return -1; }
    for (int i = 0; i < n; i++) fprintf(f, "%d ", ids[i]); fputc('\n', f); fclose(f);
    char sh[32], scr[512], mx[16]; strcpy(sh, shell()); snprintf(scr, sizeof scr, "%s/engine.sh", dir); snprintf(mx, sizeof mx, "%d", max);
    char *argv[] = { sh, scr, pf, mx, NULL }; int of; double t0 = now();
    pid_t p = spawn(argv, NULL, &of); FILE *out = fdopen(of, "r");
    r->on_status(r->u, "loading the model (one-shot run)");
    static int t[8192];
    while (fgets(line, sizeof line, out)) {
        line[strcspn(line, "\n")] = 0; double x; int a, b, c, d; char *q;
        if (!strncmp(line, "E ", 2)) snprintf(r->err, sizeof r->err, "%s", line + 2);
        else if (sscanf(line, "loaded in %lfs", &x) == 1) { r->load_s = x; if (r->on_status(r->u, "prefill")) { gone = 1; break; } }
        else if (sscanf(line, "prompt %d tokens prefill %lfs", &a, &x) == 2) { r->prefill_s = x; if (r->on_prefill ? r->on_prefill(r->u, a, 0, x) : r->on_status(r->u, "decoding")) { gone = 1; break; } }
        else if ((q = strstr(line, "] ")) && line[0] == '[' && sscanf(q + 2, "%d tok in %lfs = %*f tok/s | %d passes, %*f tok/pass | drafted %d accepted %d", &a, &x, &b, &c, &d) == 5) {
            r->decode_s = x; r->passes = b; r->drafted = c; r->accepted = d;
        }
        else if ((q = strstr(line, "tokens:")) && q - line < 8) { int k = parse_ids(q + 7, t, 8192); r->ngen = k; if (r->on_toks(r->u, t, k)) { gone = 1; break; } }
    }
    if (gone) kill(-p, SIGTERM);
    fclose(out); int stt = 0; waitpid(p, &stt, 0); (void)t0;
    if (gone) return -2;
    if (!r->ngen) { if (!r->err[0]) snprintf(r->err, sizeof r->err, "engine exited (%d) without output", WIFEXITED(stt) ? WEXITSTATUS(stt) : 128 + WTERMSIG(stt)); return -1; }
    return 0;
}

// ---------------------------------------------------------------- images (Qwen4 vision through DIR/nordvis)
// A data: URI picture is decoded, hashed, and encoded once by the short-lived nordvis helper (vision tower on the little
// cores, exits after) into DIR/img/<hash>-<cap>.emb; the prompt gets <|vision_start|> <|image_pad|> x nx*ny <|vision_end|>
// and the engine gets an "I start nx ny hash file" line per picture before the "G". NORD_IMG_TOKENS caps the tokens.
#define VISION_START 248053
#define VISION_END 248054
#define IMAGE_PAD 248056
#define MAXIMG 4
static int img_cap(void) { const char *e = getenv("NORD_IMG_TOKENS"); int v = e ? atoi(e) : 0; return v >= 16 ? v : 256; }
static unsigned char *b64dec(const char *s, size_t *n) {
    static signed char t[256]; static int init; if (!init) { memset(t, -1, sizeof t); for (int i = 0; i < 64; i++) t[(unsigned char)"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"[i]] = i; t['-'] = 62; t['_'] = 63; init = 1; }
    size_t L = strlen(s); unsigned char *o = malloc(L / 4 * 3 + 4); size_t k = 0; unsigned v = 0; int bits = 0;
    for (size_t i = 0; i < L; i++) { int c = t[(unsigned char)s[i]]; if (c < 0) continue; v = (v << 6) | c; bits += 6; if (bits >= 8) { bits -= 8; o[k++] = (v >> bits) & 255; } }
    *n = k; return o;
}
// picture of an image_url / image part -> embeddings file; returns 0 ok, else err set
static int img_prepare(J *part, Img *g, char *err, size_t errn) {
    J *iu = jget(part, "image_url"); const char *url = NULL;
    if (iu && iu->type == 3) url = iu->s; else if (iu && iu->type == 5) { J *u = jget(iu, "url"); if (u && u->type == 3) url = u->s; }
    if (!url) { J *im = jget(part, "image"); if (im && im->type == 3) url = im->s; }
    if (!url) { snprintf(err, errn, "image part without image_url.url"); return -1; }
    const char *b = NULL;
    if (!strncmp(url, "data:", 5)) { const char *c = strstr(url, ";base64,"); if (c) b = c + 8; }
    if (!b) { snprintf(err, errn, "only data: URIs with base64 pictures are supported (no http image URLs)"); return -1; }
    size_t n; unsigned char *bytes = b64dec(b, &n);
    int ok = n > 8 && ((bytes[0] == 0xFF && bytes[1] == 0xD8) || !memcmp(bytes, "\x89PNG", 4) || !memcmp(bytes, "GIF8", 4) || !memcmp(bytes, "BM", 2));
    if (!ok) { free(bytes); snprintf(err, errn, "unsupported picture format (send JPEG or PNG)"); return -1; }
    { char lp[600]; snprintf(lp, sizeof lp, "%s/last-photo", dir); FILE *lf = fopen(lp, "wb"); if (lf) { fwrite(bytes, 1, n, lf); fclose(lf); } wcast("S photo"); }   // on-phone screen shows the picture
    unsigned long long h = 1469598103934665603ULL; for (size_t i = 0; i < n; i++) h = (h ^ bytes[i]) * 1099511628211ULL;
    int cap = img_cap(); g->key = h ^ ((unsigned long long)cap << 48);
    char d[512]; snprintf(d, sizeof d, "%s/img", dir); mkdir(d, 0755);
    snprintf(g->path, sizeof g->path, "%s/%016llx-%d.emb", d, h, cap);
    FILE *f = fopen(g->path, "rb"); int32_t hd[4] = { 0 };
    if (f && fread(hd, 4, 4, f) == 4 && hd[0] == 0x3145564e) { fclose(f); free(bytes); g->nx = hd[1]; g->ny = hd[2]; g->cached = 1; return 0; }
    if (f) fclose(f);
    char ip[600]; snprintf(ip, sizeof ip, "%s/%016llx.pic", d, h);
    f = fopen(ip, "wb"); if (!f) { free(bytes); snprintf(err, errn, "cannot write %s", ip); return -1; }
    fwrite(bytes, 1, n, f); fclose(f); free(bytes);
    const char *vb = getenv("NORDVIS_BIN"), *mm = getenv("NORDVIS_MMPROJ");
    char bin[512], voc[512], mmp[512], caps[16], line[512] = "";
    snprintf(bin, sizeof bin, "%s", vb ? vb : "/data/local/tmp/chat/nordvis");
    snprintf(voc, sizeof voc, "%s/vocab-qwen4.gguf", dir); snprintf(mmp, sizeof mmp, "%s", mm ? mm : "/data/local/tmp/chat/mmproj-qwen4.gguf"); snprintf(caps, sizeof caps, "%d", cap);
    const char *th = getenv("NORDVIS_THREADS"), *cpus = getenv("NORDVIS_CPUS");
    char *argv[] = { bin, voc, mmp, ip, g->path, caps, (char *)(th ? th : "4"), (char *)(cpus ? cpus : "0-3"), NULL };
    int of; double t0 = now(); pid_t p = spawn(argv, NULL, &of); FILE *o = fdopen(of, "r");
    char msg[512] = "";
    while (fgets(line, sizeof line, o)) { if (!strncmp(line, "OK ", 3) || !strncmp(line, "ERR", 3)) snprintf(msg, sizeof msg, "%s", line); }
    fclose(o); int stt; waitpid(p, &stt, 0); g->enc_s = now() - t0; unlink(ip);
    msg[strcspn(msg, "\n")] = 0;
    if (sscanf(msg, "OK %d %d", &g->nx, &g->ny) != 2) { snprintf(err, errn, "vision encoder failed: %.300s", msg[0] ? msg : "no output"); unlink(g->path); return -1; }
    fprintf(stderr, "image %016llx: %dx%d tokens, encoded in %.2fs\n", h, g->nx, g->ny, g->enc_s);
    return 0;
}

// ---------------------------------------------------------------- chat template
#define IM_START 248045
#define IM_END 248046
// remember the ids we generated for recent replies, so re-sent history keeps the exact ids (engine prefix reuse)
static struct { char *text; int *ids; int n; } memo[16]; static int memo_i;
static void memo_put(const char *text, const int *ids, int n) {
    int k = memo_i++ % 16; free(memo[k].text); free(memo[k].ids);
    memo[k].text = strdup(text); memo[k].ids = malloc(4 * (n + 1)); memcpy(memo[k].ids, ids, 4 * n); memo[k].n = n;
}
static char *content_text(J *c) {   // string or [{type:text,text}] -> malloc'd text
    if (!c) return strdup("");
    if (c->type == 3) return strdup(c->s);
    size_t cap = 256, n = 0; char *o = malloc(cap); o[0] = 0;
    if (c->type == 4) for (J *p = c->kid; p; p = p->next) {
        J *t = p->type == 3 ? p : jget(p, "text"); if (!t || t->type != 3) continue;
        size_t l = strlen(t->s); while (n + l + 1 > cap) o = realloc(o, cap *= 2); memcpy(o + n, t->s, l + 1); n += l;
    }
    return o;
}
static int push_text(int *ids, int n, const char *s) {   // special-token strings in text become their single ids (as the HF tokenizer does)
    static const struct { const char *t; int id; } sp[] = { { "<tool_call>", 248058 }, { "</tool_call>", 248059 }, { "<think>", 248068 }, { "</think>", 248069 } };
    while (*s) {
        const char *best = NULL; int bi = -1;
        for (int k = 0; k < 4; k++) { const char *f = strstr(s, sp[k].t); if (f && (!best || f < best)) { best = f; bi = k; } }
        if (!best) return n + encode(s, ids + n);
        if (best > s) { char *pre = strndup(s, best - s); n += encode(pre, ids + n); free(pre); }
        ids[n++] = sp[bi].id; s = best + strlen(sp[bi].t);
    }
    return n;
}
// Qwen4 template, thinking off (same layout the benches use): <|im_start|>role\n...<|im_end|>\n ... <|im_start|>assistant\n<think>\n\n</think>\n\n
// pictures (image_url parts) become <|vision_start|> <|image_pad|> x nx*ny <|vision_end|> where they appear; *nimg / img
// get their positions. Returns -1 (err set) if a picture cannot be used.
// ---------------------------------------------------------------- tools (Qwen4 template: <tools> JSON in the system turn, XML <tool_call> out)
typedef struct { char *s; size_t n, cap; } Sb;
static void sb_put(Sb *b, const char *s, size_t n) { if (b->n + n + 1 > b->cap) { while (b->n + n + 1 > b->cap) b->cap = b->cap ? b->cap * 2 : 256; b->s = realloc(b->s, b->cap); } memcpy(b->s + b->n, s, n); b->n += n; b->s[b->n] = 0; }
static void sb_str(Sb *b, const char *s) { sb_put(b, s, strlen(s)); }
static void sb_jstr(Sb *b, const char *s, size_t n) {   // JSON string; non-ASCII kept as is (like tojson / ensure_ascii=False)
    sb_put(b, "\"", 1);
    for (size_t i = 0; i < n; i++) { unsigned char c = s[i]; char e[8];
        if (c == '"' || c == '\\') { e[0] = '\\'; e[1] = c; sb_put(b, e, 2); } else if (c == '\n') sb_put(b, "\\n", 2); else if (c == '\r') sb_put(b, "\\r", 2);
        else if (c == '\t') sb_put(b, "\\t", 2); else if (c < 0x20) { snprintf(e, sizeof e, "\\u%04x", c); sb_put(b, e, 6); } else sb_put(b, (const char *)&s[i], 1); }
    sb_put(b, "\"", 1);
}
static void jdump(Sb *b, J *j) {   // same separators as jinja tojson: ", " and ": "
    if (!j) { sb_str(b, "null"); return; }
    if (j->type == 0) sb_str(b, "null");
    else if (j->type == 1) sb_str(b, j->num ? "true" : "false");
    else if (j->type == 2) { char t[64]; long long v = (long long)j->num; if ((double)v == j->num && v < 1000000000000000LL && v > -1000000000000000LL) snprintf(t, sizeof t, "%lld", v); else snprintf(t, sizeof t, "%.17g", j->num); sb_str(b, t); }
    else if (j->type == 3) sb_jstr(b, j->s, strlen(j->s));
    else if (j->type == 4) { sb_str(b, "["); for (J *c = j->kid; c; c = c->next) { jdump(b, c); if (c->next) sb_str(b, ", "); } sb_str(b, "]"); }
    else { sb_str(b, "{"); for (J *c = j->kid; c; c = c->next) { sb_jstr(b, c->key ? c->key : "", c->key ? strlen(c->key) : 0); sb_str(b, ": "); jdump(b, c); if (c->next) sb_str(b, ", "); } sb_str(b, "}"); }
}
static char *tools_text(J *tools) {   // render_tools() of the model's template
    if (!tools || tools->type != 4 || !tools->kid) return NULL;
    Sb b = { 0 };
    sb_str(&b, "# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n");
    for (J *t = tools->kid; t; t = t->next) {
        J *ty = jget(t, "type"), *fn = jget(t, "function");
        if (ty && ty->type == 3 && !strcmp(ty->s, "function") && fn) jdump(&b, t);
        else { sb_str(&b, "{\"type\": \"function\", \"function\": "); jdump(&b, fn ? fn : t); sb_str(&b, "}"); }
        sb_str(&b, "\n");
    }
    sb_str(&b, "</tools>\n\nIf you choose to call a function, use exactly this format:\n<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>");
    return b.s;
}
static void render_calls(Sb *b, J *calls) {   // render_tool_calls(): history of an assistant turn that called tools
    for (J *c = calls ? calls->kid : NULL; c; c = c->next) {
        J *fn = jget(c, "function"), *src = fn ? fn : c, *nm = jget(src, "name"), *ar = jget(src, "arguments"), *own = NULL;
        sb_str(b, "<tool_call>\n<function="); sb_str(b, nm && nm->type == 3 ? nm->s : ""); sb_str(b, ">\n");
        if (ar && ar->type == 3) { const char *q = ar->s; own = jparse(&q); ar = own; }
        if (ar && ar->type == 5) for (J *a = ar->kid; a; a = a->next) {
            sb_str(b, "<parameter="); sb_str(b, a->key ? a->key : ""); sb_str(b, ">\n");
            if (a->type == 3) sb_str(b, a->s); else jdump(b, a);
            sb_str(b, "\n</parameter>\n");
        }
        sb_str(b, "</function>\n</tool_call>");
        jfree(own);
    }
}
static int is_json_value(const char *v) {   // a parameter value that is already JSON (number, bool, null, object, array)
    while (*v == ' ') v++;
    if (!*v) return 0;
    if (*v == '{' || *v == '[') return 1;
    if (!strcmp(v, "true") || !strcmp(v, "false") || !strcmp(v, "null")) return 1;
    char *e; strtod(v, &e); return e != v && !*e;
}
// model output -> OpenAI tool_calls array (JSON text) and the text before the first <tool_call>; returns number of calls
static int parse_calls(const char *all, Sb *out, size_t *content_len) {
    const char *t = strstr(all, "<tool_call>"); if (!t) return 0;
    size_t cl = t - all; while (cl && (all[cl - 1] == '\n' || all[cl - 1] == ' ')) cl--; *content_len = cl;
    int nc = 0; sb_str(out, "[");
    for (const char *p = t; (p = strstr(p, "<tool_call>")); ) {
        p += 11; const char *end = strstr(p, "</tool_call>"); size_t len = end ? (size_t)(end - p) : strlen(p);
        char *blk = strndup(p, len); Sb args = { 0 }; char name[256] = "";
        char *f = strstr(blk, "<function=");
        if (f) {
            f += 10; char *gt = strchr(f, '>'); if (gt) { size_t k = gt - f; if (k > 255) k = 255; memcpy(name, f, k); name[k] = 0; }
            sb_str(&args, "{"); int na = 0;
            for (char *q = blk; (q = strstr(q, "<parameter=")); ) {
                q += 11; char *g2 = strchr(q, '>'); if (!g2) break;
                char *pe = strstr(g2 + 1, "</parameter>"); char *v0 = g2 + 1, *v1 = pe ? pe : v0 + strlen(v0);
                if (*v0 == '\n') v0++; if (v1 > v0 && v1[-1] == '\n') v1--;
                if (na++) sb_str(&args, ", ");
                sb_jstr(&args, q, g2 - q); sb_str(&args, ": ");
                char *val = strndup(v0, v1 - v0); if (is_json_value(val)) sb_str(&args, val); else sb_jstr(&args, val, strlen(val)); free(val);
                q = pe ? pe + 12 : v1;
            }
            sb_str(&args, "}");
        } else {   // JSON style {"name": ..., "arguments": {...}}
            const char *q = blk; J *o = jparse(&q); J *nm = jget(o, "name"), *ar = jget(o, "arguments");
            if (nm && nm->type == 3) snprintf(name, sizeof name, "%s", nm->s);
            if (ar && ar->type == 3) sb_str(&args, ar->s); else if (ar) jdump(&args, ar); else sb_str(&args, "{}");
            jfree(o);
        }
        if (name[0]) {
            char id[48]; snprintf(id, sizeof id, "call_%ld_%d", (long)time(NULL), nc);
            if (nc++) sb_str(out, ",");
            sb_str(out, "{\"index\":"); char ix[16]; snprintf(ix, sizeof ix, "%d", nc - 1); sb_str(out, ix);
            sb_str(out, ",\"id\":\""); sb_str(out, id); sb_str(out, "\",\"type\":\"function\",\"function\":{\"name\":"); sb_jstr(out, name, strlen(name));
            sb_str(out, ",\"arguments\":"); sb_jstr(out, args.s ? args.s : "{}", args.s ? args.n : 2); sb_str(out, "}}");
        }
        free(args.s); free(blk);
        p = end ? end + 12 : p + len;
    }
    sb_str(out, "]"); return nc;
}
static int g_think;   // request asked for thinking (chat_template_kwargs.enable_thinking or enable_thinking)
static int build_prompt(J *msgs, J *tools, int *ids, int cap, Img *img, int *nimg, char *err, size_t errn) {
    int n = 0; static const int nl = 198; (void)cap; *nimg = 0;
    char *tt = tools_text(tools); int first = 1;
    if (tt) { J *r0 = msgs && msgs->kid ? jget(msgs->kid, "role") : NULL;   // no system message: the tools get a system turn of their own
        if (!(r0 && r0->type == 3 && (!strcmp(r0->s, "system") || !strcmp(r0->s, "developer")))) { ids[n++] = IM_START; n = push_text(ids, n, "system"); ids[n++] = nl; n = push_text(ids, n, tt); ids[n++] = IM_END; ids[n++] = nl; first = 0; } }
    for (J *m = msgs ? msgs->kid : NULL; m; m = m->next) {
        J *r = jget(m, "role"); const char *role = r && r->type == 3 ? r->s : "user";
        if (!strcmp(role, "developer")) role = "system";
        char *txt = content_text(jget(m, "content"));
        if (tt && first && !strcmp(role, "system")) { size_t a = strlen(txt), b2 = strlen(tt); txt = realloc(txt, a + b2 + 3); if (a) { memcpy(txt + a, "\n\n", 2); a += 2; } memcpy(txt + a, tt, b2 + 1); }
        first = 0;
        J *calls = jget(m, "tool_calls");
        if (!strcmp(role, "assistant") && calls && calls->type == 4 && calls->kid) {   // content + rendered calls, as the model wrote them
            Sb b = { 0 }; sb_str(&b, txt); render_calls(&b, calls); free(txt); txt = b.s ? b.s : strdup("");
        }
        if (!strcmp(role, "tool")) { size_t a = strlen(txt); txt = realloc(txt, a + 2); txt[a] = '\n'; txt[a + 1] = 0; }
        ids[n++] = IM_START; n = push_text(ids, n, role); ids[n++] = nl;
        if (!strcmp(role, "assistant")) {
            int hit = -1; for (int k = 0; k < 16; k++) if (memo[k].text && !strcmp(memo[k].text, txt)) hit = k;
            ids[n++] = 248068; ids[n++] = 271; ids[n++] = 248069; ids[n++] = 271;   // <think>\n\n</think>\n\n
            if (hit >= 0) { memcpy(ids + n, memo[hit].ids, 4 * memo[hit].n); n += memo[hit].n; }
            else n = push_text(ids, n, txt);
        } else {
            J *c = jget(m, "content"); int pics = 0;
            if (c && c->type == 4) for (J *p = c->kid; p; p = p->next) { J *ty = jget(p, "type"); pics |= ty && ty->type == 3 && (!strcmp(ty->s, "image_url") || !strcmp(ty->s, "image")); }
            if (!pics) n = push_text(ids, n, txt);
            else for (J *p = c->kid; p; p = p->next) {   // in order: text parts as text, pictures as vision tokens
                J *ty = jget(p, "type");
                if (p->type == 3) { n = push_text(ids, n, p->s); continue; }
                if (ty && ty->type == 3 && (!strcmp(ty->s, "image_url") || !strcmp(ty->s, "image"))) {
                    if (*nimg >= MAXIMG) { snprintf(err, errn, "at most %d pictures per conversation", MAXIMG); free(txt); return -1; }
                    Img *g = &img[*nimg]; memset(g, 0, sizeof *g);
                    if (img_prepare(p, g, err, errn)) { free(txt); return -1; }
                    if (n + g->nx * g->ny + 2 + 4096 > cap) { snprintf(err, errn, "picture does not fit"); free(txt); return -1; }
                    ids[n++] = VISION_START; g->start = n; for (int k = 0; k < g->nx * g->ny; k++) ids[n++] = IMAGE_PAD; ids[n++] = VISION_END;
                    (*nimg)++;
                } else { J *t = jget(p, "text"); if (t && t->type == 3) n = push_text(ids, n, t->s); }
            }
        }
        ids[n++] = IM_END; ids[n++] = nl; free(txt);
    }
    free(tt);
    ids[n++] = IM_START; ids[n++] = 74455; ids[n++] = nl; ids[n++] = 248068;
    if (g_think) ids[n++] = nl;                                  // <think>\n : the model thinks, then closes </think>
    else { ids[n++] = 271; ids[n++] = 248069; ids[n++] = 271; }   // <think>\n\n</think>\n\n : thinking off
    return n;
}

// ---------------------------------------------------------------- /v1/chat/completions
typedef struct { int fd, stream, nout; size_t sent; int intool; unsigned char pend[8]; int npend; char *all; size_t alen, acap; int *gen; int ngen; long created; double t0, tfirst; } Oai;
static int oai_chunk(Oai *o, const char *delta_json, const char *finish, const char *extra) {
    char *b = malloc(strlen(delta_json) + 1024);
    sprintf(b, "{\"id\":\"chatcmpl-nord\",\"object\":\"chat.completion.chunk\",\"created\":%ld,\"model\":\"" MODEL_ID "\",\"choices\":[{\"index\":0,\"delta\":%s,\"finish_reason\":%s}]%s}",
            o->created, delta_json, finish ? finish : "null", extra ? extra : "");
    int r = event(o->fd, b); free(b); return r;
}
static int oai_toks(void *u, const int *t, int k) {
    Oai *o = u; unsigned char buf[16384]; int n = 0;
    if (!o->tfirst) o->tfirst = now();
    { char c; if (recv(o->fd, &c, 1, MSG_PEEK | MSG_DONTWAIT) == 0) return 1; }   // client closed the connection: stop
    for (int i = 0; i < k; i++) {
        o->gen[o->ngen++] = t[i];
        if (t[i] == IM_END || t[i] == 248044) continue;
        if (o->npend) { memcpy(buf + n, o->pend, o->npend); n += o->npend; o->npend = 0; }
        n += tok_bytes(t[i], buf + n);
    }
    // hold back an incomplete UTF-8 tail
    int cut = n; for (int i = n - 1; i >= 0 && i >= n - 4; i--) { unsigned char c = buf[i]; if ((c & 0xC0) == 0x80) continue; int need = c >= 0xF0 ? 4 : c >= 0xE0 ? 3 : c >= 0xC0 ? 2 : 1; if (i + need > n) cut = i; break; }
    memcpy(o->pend, buf + cut, n - cut); o->npend = n - cut; n = cut;
    if (!n) return 0;
    while (o->alen + n + 1 > o->acap) o->all = realloc(o->all, o->acap *= 2);
    memcpy(o->all + o->alen, buf, n); o->alen += n; o->all[o->alen] = 0;
    if (!o->stream || o->intool) return 0;
    size_t safe = o->alen; const char *tc = strstr(o->all + o->sent, "<tool_call>");   // stream text only up to a (possible) tool call
    if (tc) { o->intool = 1; safe = tc - o->all; }
    else for (size_t k = 10; k > 0; k--) if (o->alen >= k && !memcmp(o->all + o->alen - k, "<tool_call>", k)) { safe = o->alen - k; break; }
    if (safe <= o->sent) return 0;
    n = safe - o->sent; const unsigned char *src = (const unsigned char *)o->all + o->sent; o->sent = safe;
    char *e = malloc(n * 6 + 64), *d = malloc(n * 6 + 128); jesc(e, n * 6 + 64, src, n);
    sprintf(d, o->nout++ ? "{\"content\":\"%s\"}" : "{\"role\":\"assistant\",\"content\":\"%s\"}", e);
    int r = oai_chunk(o, d, NULL, NULL); free(e); free(d); return r;
}
static int oai_status(void *u, const char *s) { (void)u; (void)s; return 0; }   // SSE comments would be fine too, but keep the stream pure
static void chat_completions(int fd, const char *body) {
    const char *p = body; J *req = jparse(&p);
    J *msgs = jget(req, "messages"), *st = jget(req, "stream"), *mx = jget(req, "max_tokens"), *mx2 = jget(req, "max_completion_tokens");
    int stream = st && st->type == 1 && st->num, max = mx && mx->type == 2 ? (int)mx->num : mx2 && mx2->type == 2 ? (int)mx2->num : n_ctx;
    if (!msgs || msgs->type != 4) { respond(fd, 400, "application/json", "{\"error\":{\"message\":\"messages required\"}}"); jfree(req); return; }
    // one engine: requests take turns (SAM's planner, actor and checker share it). NORDCHAT_BUSY503=1: refuse instead (phone UI)
    if (getenv("NORDCHAT_BUSY503") ? pthread_mutex_trylock(&eng_mu) : pthread_mutex_lock(&eng_mu)) { respond(fd, 503, "application/json", "{\"error\":{\"message\":\"nord is busy with another reply\"}}"); jfree(req); return; }
    int cap = strlen(body) + 4096 + MAXIMG * 4096; int *ids = malloc(4 * cap); Img img[MAXIMG]; int nimg = 0; char ierr[400] = "";
    { J *kw = jget(req, "chat_template_kwargs"), *et = kw ? jget(kw, "enable_thinking") : NULL; if (!et) et = jget(req, "enable_thinking"); g_think = et && et->type == 1 && et->num; }
    double ti = now(); int n = build_prompt(msgs, jget(req, "tools"), ids, cap, img, &nimg, ierr, sizeof ierr); double img_s = now() - ti; int img_tok = 0;
    for (int k = 0; k < nimg; k++) img_tok += img[k].nx * img[k].ny;
    if (n < 0) { pthread_mutex_unlock(&eng_mu); char e[700], m[500]; jesc(m, sizeof m, (unsigned char *)ierr, strlen(ierr)); snprintf(e, sizeof e, "{\"error\":{\"message\":\"%s\",\"type\":\"invalid_request_error\"}}", m); respond(fd, 400, "application/json", e); free(ids); jfree(req); return; }
    if (n + max > n_ctx) max = n_ctx - n;
    { char lp[512]; snprintf(lp, sizeof lp, "%s/last_request.json", dir); FILE *lf = fopen(lp, "w"); if (lf) { fputs(body, lf); fclose(lf); } }
    if (max < 1) { pthread_mutex_unlock(&eng_mu); char e[160]; snprintf(e, sizeof e, "{\"error\":{\"message\":\"conversation is longer than the %d-token context\"}}", n_ctx); respond(fd, 400, "application/json", e); free(ids); jfree(req); return; }
    Oai o = { .fd = fd, .stream = stream, .acap = 1024, .created = time(NULL), .t0 = now() }; o.all = malloc(o.acap); o.all[0] = 0; o.gen = malloc(4 * (max + 64));
    Run r = { .fd = fd, .on_toks = oai_toks, .on_status = oai_status, .u = &o };
    {   // OpenAI / llama.cpp sampling fields -> one engine S line; none given = greedy, as before
        static const char *key[] = { "temperature", "top_p", "top_k", "min_p", "repeat_penalty", "repeat_last_n", "seed" };
        double v[7] = { 0, 1, 0, 0, 1, 64, 0 }; int any = 0, seeded = 0;
        for (int k = 0; k < 7; k++) { J *x = jget(req, key[k]); if (x && x->type == 2) { v[k] = x->num; any |= k < 5; seeded |= k == 6; } }
        if (any && v[0] > 0) snprintf(r.samp, sizeof r.samp, seeded ? "S %g %g %d %g %g %d %llu" : "S %g %g %d %g %g %d", v[0], v[1], (int)v[2], v[3], v[4], (int)v[5], (unsigned long long)v[6]);
        {   // llama-server style per-request adapter: "lora": [{"id": N, "scale": s}, ...]; the first with scale != 0 wins
            J *lr = jget(req, "lora");
            if (lr && lr->type == 4) for (J *e = lr->kid; e; e = e->next) { J *id = jget(e, "id"), *sc = jget(e, "scale");
                double s_ = sc && sc->type == 2 ? sc->num : 1.0; if (id && id->type == 2 && s_ != 0) { snprintf(r.lora, sizeof r.lora, "L %d %g", (int)id->num, s_); break; } }
        }
    }
    if (stream) wstr(fd, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n");
    int rc = engine_run(&r, ids, n, max, img, nimg);
    pthread_mutex_unlock(&eng_mu);
    if (rc == 0) {   // memo without the closing <|im_end|> (build_prompt adds <|im_end|>\n itself): re-sent history is then the engine's
        int ng = o.ngen; while (ng && (o.gen[ng - 1] == IM_END || o.gen[ng - 1] == 248044)) ng--;   // exact context + "\n", not a doubled <|im_end|>
        memo_put(o.all, o.gen, ng);
    }
    fprintf(stderr, "chat: prompt %d tok (%d pictures, %d picture tokens, %.2fs to encode), gen %d tok, rc %d, prefill %.2fs, decode %.2fs, %s\n", n, nimg, img_tok, img_s, r.ngen, rc, r.prefill_s, r.decode_s, r.err);
    {   // every reply also goes to replies.log next to the server log, so a dropped connection never loses an answer
        char lp[512]; snprintf(lp, sizeof lp, "%s/replies.log", dir); FILE *lf = fopen(lp, "a");
        if (lf) { time_t now = time(NULL); char ts[32]; strftime(ts, sizeof ts, "%Y-%m-%d %H:%M:%S", localtime(&now));
                  fprintf(lf, "=== %s prompt %d tok, gen %d tok, prefill %.2fs, decode %.2fs, rc %d\n", ts, n, r.ngen, r.prefill_s, r.decode_s, rc);
                  if (o.all) fwrite(o.all, 1, o.alen, lf); fputs("\n", lf); fclose(lf); } }
    int stopped = o.ngen && o.gen[o.ngen - 1] == IM_END;
    double tps = r.decode_s > 0 ? r.ngen / r.decode_s : 0, tpp = r.passes ? (double)r.ngen / r.passes : 0;
    char extra[1024];
    snprintf(extra, sizeof extra, ",\"usage\":{\"prompt_tokens\":%d,\"completion_tokens\":%d,\"total_tokens\":%d},"
             "\"timings\":{\"prompt_n\":%d,\"prompt_ms\":%.1f,\"prompt_cache_n\":%d,\"predicted_n\":%d,\"predicted_ms\":%.1f,\"predicted_per_second\":%.2f,\"tokens_per_pass\":%.2f,\"draft_n\":%d,\"draft_n_accepted\":%d,\"load_ms\":%.0f,\"image_n\":%d,\"image_tokens\":%d,\"image_encode_ms\":%.0f}",
             n, r.ngen, n + r.ngen, n, r.prefill_s * 1e3, r.n_reused, r.ngen, r.decode_s * 1e3, tps, tpp, r.drafted, r.accepted, r.load_s * 1e3, nimg, img_tok, img_s * 1e3);
    if (rc == -1) {
        char e[512], m[300]; jesc(m, sizeof m, (unsigned char *)r.err, strlen(r.err)); snprintf(e, sizeof e, "{\"error\":{\"message\":\"nord: %s\",\"type\":\"server_error\"}}", m);
        if (stream) event(fd, e); else respond(fd, 503, "application/json", e);
    } else if (rc == 0) {
        char *reason = NULL;   // thinking on: text before </think> goes to reasoning_content, the rest is the reply
        if (g_think && !stream) {
            char *ce = strstr(o.all, "</think>"); size_t rl = ce ? (size_t)(ce - o.all) : o.alen; const char *rest = ce ? ce + 8 : o.all + o.alen;
            while (rl && (o.all[rl - 1] == '\n' || o.all[rl - 1] == ' ')) rl--;
            reason = malloc(rl * 6 + 16); jesc(reason, rl * 6 + 16, (unsigned char *)o.all, rl);
            while (*rest == '\n' || *rest == ' ') rest++;
            size_t k = strlen(rest); memmove(o.all, rest, k + 1); o.alen = k;
        }
        Sb calls = { 0 }; size_t clen = o.alen; int ncall = parse_calls(o.all, &calls, &clen);
        const char *fin = ncall ? "tool_calls" : stopped ? "stop" : "length";
        if (stream) {
            if (!ncall && o.sent < o.alen) {   // held-back tail that never became a tool call
                size_t k = o.alen - o.sent; char *e = malloc(k * 6 + 64), *d = malloc(k * 6 + 128); jesc(e, k * 6 + 64, (unsigned char *)o.all + o.sent, k);
                sprintf(d, o.nout++ ? "{\"content\":\"%s\"}" : "{\"role\":\"assistant\",\"content\":\"%s\"}", e); oai_chunk(&o, d, NULL, NULL); free(e); free(d);
            }
            if (ncall) { char *d = malloc(calls.n + 64); sprintf(d, o.nout++ ? "{\"tool_calls\":%s}" : "{\"role\":\"assistant\",\"tool_calls\":%s}", calls.s); oai_chunk(&o, d, NULL, NULL); free(d); }
            char f[32]; snprintf(f, sizeof f, "\"%s\"", fin); oai_chunk(&o, "{}", f, extra); event(fd, "[DONE]");
        } else {
            char *e = malloc(clen * 6 + 64); jesc(e, clen * 6 + 64, (unsigned char *)o.all, clen);
            char *b = malloc(clen * 6 + calls.n + 2048 + (reason ? strlen(reason) : 0));
            if (ncall) sprintf(b, "{\"id\":\"chatcmpl-nord\",\"object\":\"chat.completion\",\"created\":%ld,\"model\":\"" MODEL_ID "\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\"%s%s%s,\"content\":%s%s%s,\"tool_calls\":%s},\"finish_reason\":\"tool_calls\"}]%s}",
                    o.created, reason ? ",\"reasoning_content\":\"" : "", reason ? reason : "", reason ? "\"" : "", clen ? "\"" : "null", clen ? e : "", clen ? "\"" : "", calls.s, extra);
            else sprintf(b, "{\"id\":\"chatcmpl-nord\",\"object\":\"chat.completion\",\"created\":%ld,\"model\":\"" MODEL_ID "\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\"%s%s%s,\"content\":\"%s\"},\"finish_reason\":\"%s\"}]%s}",
                    o.created, reason ? ",\"reasoning_content\":\"" : "", reason ? reason : "", reason ? "\"" : "", e, fin, extra);
            respond(fd, 200, "application/json", b); free(e); free(b); free(reason);
        }
        free(calls.s);
    }
    free(o.all); free(o.gen); free(ids); jfree(req);
}

// ---------------------------------------------------------------- debug page endpoint (raw ids)
static int dbg_toks(void *u, const int *t, int k) { int fd = *(int *)u; char *b = malloc(k * 8 + 8); int o = sprintf(b, "T"); for (int i = 0; i < k; i++) o += sprintf(b + o, " %d", t[i]); int r = event(fd, b); free(b); return r; }
static int dbg_status(void *u, const char *s) { char b[300]; snprintf(b, sizeof b, "S %s", s); return event(*(int *)u, b); }
static int dbg_prefill(void *u, int np, int reused, double s) { char b[128]; snprintf(b, sizeof b, "P %d %d %.2f", np, reused, s); return event(*(int *)u, b); }
static void chat_ids(int fd, int max, const char *body) {
    wstr(fd, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n");
    int cap = strlen(body) / 2 + 16, *ids = malloc(4 * cap), n = parse_ids(body, ids, cap);
    if (n + max > n_ctx) max = n_ctx - n; if (max < 1) max = 1;
    // B = busy (retry later), E = error, X = end
    if (pthread_mutex_trylock(&eng_mu)) { event(fd, "B busy with another reply"); event(fd, "X 3"); free(ids); return; }
    Run r = { .fd = fd, .on_toks = dbg_toks, .on_status = dbg_status, .on_prefill = dbg_prefill, .u = &fd };
    int rc = engine_run(&r, ids, n, max, NULL, 0);
    pthread_mutex_unlock(&eng_mu);
    fprintf(stderr, "page chat: prompt %d tok, gen %d tok, rc %d, reused %d, prefill %.2fs, decode %.2fs, %s\n", n, r.ngen, rc, r.n_reused, r.prefill_s, r.decode_s, r.err);
    char b[512];
    if (rc == -1) { snprintf(b, sizeof b, "%c %s", strstr(r.err, "busy") ? 'B' : 'E', r.err); event(fd, b); event(fd, "X 1"); free(ids); return; }
    if (rc == 0) { snprintf(b, sizeof b, "D %d %.2f %d %d %d", r.ngen, r.decode_s, r.passes ? r.passes : 1, r.drafted, r.accepted); event(fd, b); event(fd, "X 0"); }
    free(ids);
}


// ---------------------------------------------------------------- /stats: temps, clock, free memory for the screen
static long rd_long(const char *p) { FILE *f = fopen(p, "r"); long v = -1; if (f) { if (fscanf(f, "%ld", &v) != 1) v = -1; fclose(f); } return v; }
static void stats(int fd) {
    long cpu = rd_long("/sys/class/thermal/thermal_zone25/temp"), skin = rd_long("/sys/class/thermal/thermal_zone93/temp");
    long f7 = rd_long("/sys/devices/system/cpu/cpu7/cpufreq/scaling_cur_freq"), avail = -1;
    FILE *m = fopen("/proc/meminfo", "r"); char ln[256];
    if (m) { while (fgets(ln, sizeof ln, m)) if (sscanf(ln, "MemAvailable: %ld", &avail) == 1) break; fclose(m); }
    char b[256]; snprintf(b, sizeof b, "{\"cpu_c\":%.1f,\"skin_c\":%.1f,\"mhz\":%ld,\"avail_mb\":%ld}", cpu / 1000.0, skin / 1000.0, f7 / 1000, avail / 1024);
    respond(fd, 200, "application/json", b);
}
// ---------------------------------------------------------------- server
static void *handle(void *arg) {
    int c = (int)(intptr_t)arg;
    struct timeval tv = { 10, 0 }; setsockopt(c, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
    size_t cap = 1 << 16, n = 0; char *req = malloc(cap), *he = NULL;
    for (;;) { if (n + 1 >= cap) req = realloc(req, cap *= 2); ssize_t k = read(c, req + n, cap - 1 - n); if (k <= 0) break; n += k; req[n] = 0; if ((he = strstr(req, "\r\n\r\n"))) break; }
    if (!he) { close(c); free(req); return NULL; }
    size_t hl = he + 4 - req; char *cl = strcasestr(req, "content-length:"); size_t blen = cl && cl < he ? strtoul(cl + 15, NULL, 10) : 0;
    if (blen > (64u << 20)) blen = 0;
    if (hl + blen + 1 > cap) { req = realloc(req, hl + blen + 1); cap = hl + blen + 1; he = req + hl - 4; }
    while (n < hl + blen) { ssize_t k = read(c, req + n, hl + blen - n); if (k <= 0) break; n += k; }
    req[n] = 0;
    char meth[8] = "", path[256] = ""; sscanf(req, "%7s %255s", meth, path);
    char *body = req + hl; char *qs = strchr(path, '?'); char full[256]; strcpy(full, path); if (qs) *qs = 0;
    size_t pl = strlen(path); while (pl > 1 && path[pl - 1] == '/') path[--pl] = 0;
    fprintf(stderr, "%s %s\n", meth, full);
    if (!strcmp(meth, "GET") && (!strcmp(path, "/v1/models") || !strcmp(path, "/models")))
    { char j[700]; snprintf(j, sizeof j, "{\"object\":\"list\",\"data\":[{\"id\":\"" MODEL_ID "\",\"object\":\"model\",\"created\":0,\"owned_by\":\"nord\",\"name\":\"Qwen4 35B-A3B (nord, on-device)\","
                "\"context_length\":%d,\"architecture\":{\"input_modalities\":[\"text\",\"image\"],\"output_modalities\":[\"text\"]},\"supported_parameters\":[\"max_tokens\",\"tools\",\"tool_choice\",\"temperature\",\"top_p\",\"top_k\",\"min_p\",\"repeat_penalty\",\"repeat_last_n\",\"seed\"]}]}", n_ctx); respond(c, 200, "application/json", j); }
    else if (!strcmp(meth, "GET") && !strcmp(path, "/props"))
    { char j[700]; snprintf(j, sizeof j, "{\"model_path\":\"nord-v0-e192.gguf\",\"modalities\":{\"vision\":true,\"audio\":false},\"chat_template_caps\":{\"supports_tools\":true,\"supports_preserve_reasoning\":false},"
                "\"default_generation_settings\":{\"n_ctx\":%d,\"params\":{\"reasoning_format\":\"none\"}},\"chat_template\":\"\",\"total_slots\":1,\"build_info\":\"nord\"}", n_ctx); respond(c, 200, "application/json", j); }
    else if (!strcmp(meth, "GET") && (!strcmp(path, "/health") || !strcmp(path, "/v1/health"))) respond(c, 200, "application/json", "{\"status\":\"ok\"}");
    else if (!strcmp(meth, "POST") && (!strcmp(path, "/v1/chat/completions") || !strcmp(path, "/chat/completions"))) chat_completions(c, body);
    else if (!strcmp(meth, "GET") && !strcmp(path, "/")) send_file(c, "index.html", "text/html; charset=utf-8", 0);
    else if (!strcmp(meth, "GET") && !strcmp(path, "/watch")) watch(c);
    else if (!strcmp(meth, "GET") && !strcmp(path, "/stats")) stats(c);
    else if (!strcmp(meth, "GET") && !strcmp(path, "/screen")) send_file(c, "screen.html", "text/html; charset=utf-8", 0);
    else if (!strcmp(meth, "GET") && !strcmp(path, "/photo")) send_file(c, "last-photo", "image/jpeg", 0);
    else if (!strcmp(meth, "GET") && !strcmp(path, "/tok.js")) send_file(c, "tok.js", "application/javascript", 0);
    else if (!strcmp(meth, "GET") && !strcmp(path, "/vocab.json")) send_file(c, "vocab.json.gz", "application/json", 1);
    else if (!strcmp(meth, "POST") && !strcmp(path, "/chat")) { char *q = qs ? strstr(full, "max=") : NULL; int max = q ? atoi(q + 4) : n_ctx; if (max < 1) max = n_ctx; chat_ids(c, max, body); }
    else if (!strcmp(meth, "POST") && !strcmp(path, "/unload")) { pthread_mutex_lock(&eng_mu); res_kill(); pthread_mutex_unlock(&eng_mu); respond(c, 200, "text/plain", "ok"); }
    else respond(c, 404, "application/json", "{\"error\":{\"message\":\"not found\"}}");
    close(c); free(req); return NULL;
}
static void *listener(void *arg) {
    int s = (int)(intptr_t)arg;
    for (;;) {
        int c = accept(s, NULL, NULL); if (c < 0) continue;
        pthread_t th; pthread_attr_t at; pthread_attr_init(&at); pthread_attr_setdetachstate(&at, PTHREAD_CREATE_DETACHED); pthread_attr_setstacksize(&at, 1 << 20);
        if (pthread_create(&th, &at, handle, (void *)(intptr_t)c)) close(c);
    }
    return NULL;
}
// nordchat [-p 8080[,1234...]] [-H 127.0.0.1|0.0.0.0] [-d DIR] [-c|--ctx N] [--encode TEXT]
// Port 1234 is where Off Grid AI's "Scan network" looks for LM Studio-style servers (GET /v1/models), so listening
// there on 0.0.0.0 makes the phone show up in the app's LAN scan.
int main(int argc, char **argv) {
    const char *ports = "8080", *host = "127.0.0.1", *test = NULL;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "-p")) ports = argv[++i];
        else if (!strcmp(argv[i], "-H")) host = argv[++i];
        else if (!strcmp(argv[i], "-d")) dir = argv[++i];
        else if ((!strcmp(argv[i], "-c") || !strcmp(argv[i], "--ctx")) && i + 1 < argc) { n_ctx = atoi(argv[++i]); if (n_ctx < 512) { fprintf(stderr, "--ctx %d: need at least 512\n", n_ctx); return 1; } }
        else if (!strcmp(argv[i], "--encode")) test = argv[++i];   // tokenizer check: print ids for a text
        // llama-server's flags, so OGAD launches OGAI-E exactly as it launches llama-server
        else if (!strcmp(argv[i], "-m") && i + 1 < argc) pack_path = argv[++i];
        else if (!strcmp(argv[i], "--port") && i + 1 < argc) ports = argv[++i];
        else if (!strcmp(argv[i], "--host") && i + 1 < argc) host = argv[++i];
        else if ((!strcmp(argv[i], "-t") || !strcmp(argv[i], "--threads")) && i + 1 < argc) n_threads = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--mmproj") && i + 1 < argc) setenv("NORDVIS_MMPROJ", argv[++i], 1);
        else if (argv[i][0] == '-' && i + 1 < argc && (argv[i + 1][0] != '-' || (argv[i + 1][1] >= '0' && argv[i + 1][1] <= '9'))) i++;   // other llama-server flag + value: not ours
    }
    if (pack_path) {   // engine binary: NORD_BIN, else "nord" next to this executable
        char bin[600]; const char *nb = getenv("NORD_BIN");
        if (nb) snprintf(bin, sizeof bin, "%s", nb);
        else { ssize_t k = readlink("/proc/self/exe", bin, sizeof bin - 8); if (k < 0) k = 0; bin[k] = 0; char *s = strrchr(bin, '/'); snprintf(s ? s + 1 : bin, 8, "nord"); }
        if (pack_load(&pack, pack_path, bin, n_threads, n_ctx)) return 1;
        // state (picture cache, request log) goes to a cache folder, never into the pack: NORDCHAT_STATE, else XDG cache
        static char st[600]; const char *e = getenv("NORDCHAT_STATE"), *xc = getenv("XDG_CACHE_HOME"), *home = getenv("HOME");
        if (e) snprintf(st, sizeof st, "%s", e);
        else if (xc) snprintf(st, sizeof st, "%s/ogai-e", xc);
        else snprintf(st, sizeof st, "%s/.cache/ogai-e", home ? home : "/tmp");
        { char mk[620]; snprintf(mk, sizeof mk, "%s", st); for (char *q = mk + 1; *q; q++) if (*q == '/') { *q = 0; mkdir(mk, 0755); *q = '/'; } mkdir(mk, 0755); }
        dir = st;
    }
    signal(SIGPIPE, SIG_IGN);
    tok_init();
    if (test) { int *ids = malloc(4 * (strlen(test) + 1)), n = encode(test, ids); for (int i = 0; i < n; i++) printf("%d ", ids[i]); printf("\n"); return 0; }
    int nl = 0; char pb[128]; snprintf(pb, sizeof pb, "%s", ports);
    for (char *t = strtok(pb, ","); t; t = strtok(NULL, ",")) {
        int port = atoi(t), s = socket(AF_INET, SOCK_STREAM, 0), one = 1;
        setsockopt(s, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
        struct sockaddr_in a = { 0 }; a.sin_family = AF_INET; a.sin_port = htons(port);
        if (inet_pton(AF_INET, host, &a.sin_addr) != 1) { fprintf(stderr, "bad host %s\n", host); return 1; }
        if (bind(s, (struct sockaddr *)&a, sizeof a) || listen(s, 16)) { perror("bind"); return 1; }
        fprintf(stderr, "nordchat on %s:%d, dir %s, context %d tokens\n", host, port, dir, n_ctx);
        pthread_t th; pthread_create(&th, NULL, listener, (void *)(intptr_t)s); nl++;
    }
    if (!nl) return 1;
    for (;;) pause();
}
