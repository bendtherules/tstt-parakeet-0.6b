/* Minimal HTTP/1.1 + WebSocket (RFC 6455) + JSON helpers for `tstt serve` (see ws.h). No I/O, no allocation except
 * the WebSocket message buffer and the string builder. */
#include "ws.h"
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ================================================================ SHA-1 (FIPS 180-4) */
#define ROL(x, n) (((x) << (n)) | ((x) >> (32 - (n))))
static void sha1_block(uint32_t h[5], const uint8_t *p) {
    uint32_t w[80];
    for (int i = 0; i < 16; i++) w[i] = (uint32_t)p[4 * i] << 24 | (uint32_t)p[4 * i + 1] << 16 | (uint32_t)p[4 * i + 2] << 8 | p[4 * i + 3];
    for (int i = 16; i < 80; i++) w[i] = ROL(w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16], 1);
    uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4];
    for (int i = 0; i < 80; i++) {
        uint32_t f, k;
        if (i < 20) { f = (b & c) | (~b & d); k = 0x5A827999u; }
        else if (i < 40) { f = b ^ c ^ d; k = 0x6ED9EBA1u; }
        else if (i < 60) { f = (b & c) | (b & d) | (c & d); k = 0x8F1BBCDCu; }
        else { f = b ^ c ^ d; k = 0xCA62C1D6u; }
        uint32_t t = ROL(a, 5) + f + e + k + w[i];
        e = d; d = c; c = ROL(b, 30); b = a; a = t;
    }
    h[0] += a; h[1] += b; h[2] += c; h[3] += d; h[4] += e;
}

void ws_sha1(const void *data, size_t n, uint8_t out[20]) {
    uint32_t h[5] = {0x67452301u, 0xEFCDAB89u, 0x98BADCFEu, 0x10325476u, 0xC3D2E1F0u};
    const uint8_t *p = (const uint8_t *)data;
    size_t full = n / 64 * 64;
    for (size_t i = 0; i < full; i += 64) sha1_block(h, p + i);
    uint8_t tail[128] = {0};
    size_t r = n - full;
    if (r) memcpy(tail, p + full, r);
    tail[r] = 0x80;
    size_t tl = r + 1 + 8 <= 64 ? 64 : 128;
    uint64_t bits = (uint64_t)n * 8;
    for (int i = 0; i < 8; i++) tail[tl - 1 - i] = (uint8_t)(bits >> (8 * i));
    sha1_block(h, tail);
    if (tl == 128) sha1_block(h, tail + 64);
    for (int i = 0; i < 5; i++) {
        out[4 * i] = (uint8_t)(h[i] >> 24); out[4 * i + 1] = (uint8_t)(h[i] >> 16);
        out[4 * i + 2] = (uint8_t)(h[i] >> 8); out[4 * i + 3] = (uint8_t)h[i];
    }
}

static const char B64[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

size_t ws_base64(const uint8_t *in, size_t n, char *out) {
    size_t o = 0;
    for (size_t i = 0; i < n; i += 3) {
        uint32_t v = (uint32_t)in[i] << 16 | (i + 1 < n ? (uint32_t)in[i + 1] << 8 : 0) | (i + 2 < n ? in[i + 2] : 0);
        out[o++] = B64[v >> 18 & 63];
        out[o++] = B64[v >> 12 & 63];
        out[o++] = i + 1 < n ? B64[v >> 6 & 63] : '=';
        out[o++] = i + 2 < n ? B64[v & 63] : '=';
    }
    out[o] = 0;
    return o;
}

int ws_accept_key(const char *key, char out[29]) {
    static const char GUID[] = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11";
    if (strlen(key) != 24 || key[22] != '=' || key[23] != '=') return -1;
    for (int i = 0; i < 22; i++)
        if (!key[i] || !strchr(B64, key[i])) return -1;
    char buf[24 + sizeof GUID];
    memcpy(buf, key, 24);
    memcpy(buf + 24, GUID, sizeof GUID);
    uint8_t d[20];
    ws_sha1(buf, 24 + sizeof GUID - 1, d);
    ws_base64(d, 20, out);
    return 0;
}

/* ================================================================ HTTP request head */
static int lower(int c) { return c >= 'A' && c <= 'Z' ? c + 32 : c; }
static int ieq(const char *a, size_t an, const char *b) {
    size_t bn = strlen(b);
    if (an != bn) return 0;
    for (size_t i = 0; i < an; i++)
        if (lower((unsigned char)a[i]) != lower((unsigned char)b[i])) return 0;
    return 1;
}
static int is_tchar(int c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || (c && strchr("!#$%&'*+-.^_`|~", c));
}

/* copy value into dst (cap incl. NUL); -2 if too long */
static int setv(char *dst, size_t cap, const char *v, size_t n) {
    if (n >= cap) return -2;
    memcpy(dst, v, n);
    dst[n] = 0;
    return 0;
}

int http_parse(const char *buf, size_t n, http_req *r) {
    memset(r, 0, sizeof *r);
    size_t lim = n < HTTP_MAX_HEAD ? n : HTTP_MAX_HEAD, end = 0;
    for (size_t i = 0; i + 3 < lim; i++)
        if (buf[i] == '\r' && buf[i + 1] == '\n' && buf[i + 2] == '\r' && buf[i + 3] == '\n') { end = i + 4; break; }
    if (!end) {
        /* reject obvious garbage early: the request line must start with a method token */
        for (size_t i = 0; i < lim && buf[i] != ' '; i++)
            if (!is_tchar((unsigned char)buf[i]) || i >= sizeof r->method - 1) return -1;
        return n >= HTTP_MAX_HEAD ? -2 : 0;
    }
    /* request line: METHOD SP target SP HTTP/1.x CRLF */
    size_t i = 0, s;
    while (i < end && is_tchar((unsigned char)buf[i])) i++;
    if (i == 0 || buf[i] != ' ' || setv(r->method, sizeof r->method, buf, i)) return -1;
    s = ++i;
    while (i < end && buf[i] != ' ') {
        unsigned char c = (unsigned char)buf[i];
        if (c <= 0x20 || c == 0x7f) return -1;
        i++;
    }
    if (i == s || buf[i] != ' ') return -1;
    size_t plen = 0;
    while (s + plen < i && buf[s + plen] != '?' && buf[s + plen] != '#') plen++;
    if (setv(r->path, sizeof r->path, buf + s, plen)) return -2;
    i++;
    if (end - i < 10 || memcmp(buf + i, "HTTP/1.", 7) || (buf[i + 7] != '1' && buf[i + 7] != '0') || buf[i + 8] != '\r' ||
        buf[i + 9] != '\n')
        return -1;
    i += 10;
    /* header lines until the blank line */
    while (i < end - 2) {
        size_t ns = i;
        while (i < end && is_tchar((unsigned char)buf[i])) i++;
        if (i == ns || buf[i] != ':') return -1; /* also rejects obs-fold (line starting with SP/HT) */
        size_t nn = i - ns;
        i++;
        while (buf[i] == ' ' || buf[i] == '\t') i++;
        size_t vs = i;
        while (buf[i] != '\r') {
            unsigned char c = (unsigned char)buf[i];
            if ((c < 0x20 && c != '\t') || c == 0x7f) return -1; /* bare LF, NUL, ... */
            i++;
        }
        if (buf[i + 1] != '\n') return -1;
        size_t ve = i;
        while (ve > vs && (buf[ve - 1] == ' ' || buf[ve - 1] == '\t')) ve--;
        const char *name = buf + ns, *v = buf + vs;
        size_t vn = ve - vs;
        int rc = 0;
        if (ieq(name, nn, "host")) { if (r->has_host++) return -1; rc = setv(r->host, sizeof r->host, v, vn); }
        else if (ieq(name, nn, "origin")) { if (r->has_origin++) return -1; rc = setv(r->origin, sizeof r->origin, v, vn); }
        else if (ieq(name, nn, "sec-websocket-key")) { if (r->has_key++) return -1; rc = setv(r->key, sizeof r->key, v, vn); }
        else if (ieq(name, nn, "sec-websocket-version")) { if (r->has_version++) return -1; rc = setv(r->version, sizeof r->version, v, vn); }
        else if (ieq(name, nn, "upgrade")) { if (r->has_upgrade++) return -1; rc = setv(r->upgrade, sizeof r->upgrade, v, vn); }
        else if (ieq(name, nn, "connection")) {
            /* repeated Connection headers are one comma-separated list */
            size_t cl = strlen(r->connection);
            if (cl + 2 + vn >= sizeof r->connection) return -2;
            if (r->has_connection++) { memcpy(r->connection + cl, ", ", 2); cl += 2; }
            memcpy(r->connection + cl, v, vn);
            r->connection[cl + vn] = 0;
        }
        if (rc) return rc;
        i += 2;
    }
    return (int)end;
}

int http_has_token(const char *value, const char *token) {
    const char *p = value;
    while (*p) {
        while (*p == ' ' || *p == '\t' || *p == ',') p++;
        const char *s = p;
        while (*p && *p != ',') p++;
        const char *e = p;
        while (e > s && (e[-1] == ' ' || e[-1] == '\t')) e--;
        if (e > s && ieq(s, (size_t)(e - s), token)) return 1;
    }
    return 0;
}

/* ================================================================ UTF-8 */
/* length of the valid UTF-8 sequence at s (1..4), or 0 if invalid / truncated */
static size_t utf8_seq(const uint8_t *s, size_t n) {
    uint8_t c = s[0];
    if (c < 0x80) return 1;
    size_t len;
    uint8_t lo = 0x80, hi = 0xBF;
    if (c >= 0xC2 && c <= 0xDF) len = 2;
    else if (c >= 0xE0 && c <= 0xEF) { len = 3; if (c == 0xE0) lo = 0xA0; if (c == 0xED) hi = 0x9F; }
    else if (c >= 0xF0 && c <= 0xF4) { len = 4; if (c == 0xF0) lo = 0x90; if (c == 0xF4) hi = 0x8F; }
    else return 0;
    if (n < len) return 0;
    if (s[1] < lo || s[1] > hi) return 0;
    for (size_t i = 2; i < len; i++)
        if (s[i] < 0x80 || s[i] > 0xBF) return 0;
    return len;
}

int utf8_valid(const uint8_t *s, size_t n) {
    for (size_t i = 0; i < n;) {
        size_t k = utf8_seq(s + i, n - i);
        if (!k) return 0;
        i += k;
    }
    return 1;
}

/* ================================================================ WebSocket frames */
void ws_reader_init(ws_reader *r, size_t max_text, size_t max_binary) {
    memset(r, 0, sizeof *r);
    r->max_text = max_text;
    r->max_binary = max_binary;
    r->hdr_need = 2;
}

void ws_reader_free(ws_reader *r) {
    free(r->msg);
    r->msg = NULL;
    r->msg_cap = r->msg_len = 0;
}

uint8_t *ws_take_message(ws_reader *r, size_t *len) {
    uint8_t *m = r->msg;
    *len = r->msg_len;
    r->msg = NULL;
    r->msg_cap = r->msg_len = 0;
    if (*len == 0) { free(m); return NULL; }
    return m;
}

size_t ws_frame_header(uint8_t out[10], int opcode, uint64_t len) {
    out[0] = (uint8_t)(0x80 | (opcode & 15));
    if (len < 126) { out[1] = (uint8_t)len; return 2; }
    if (len < 65536) { out[1] = 126; out[2] = (uint8_t)(len >> 8); out[3] = (uint8_t)len; return 4; }
    out[1] = 127;
    for (int i = 0; i < 8; i++) out[2 + i] = (uint8_t)(len >> (56 - 8 * i));
    return 10;
}

static int close_code_ok(int c) {
    return (c >= 1000 && c <= 1003) || (c >= 1007 && c <= 1011) || (c >= 3000 && c <= 4999);
}

size_t ws_feed(ws_reader *r, const uint8_t *p, size_t n, ws_event *ev, int *status) {
    *status = 0;
    if (r->ready) { /* the previous call returned a complete message */
        r->ready = 0;
        r->msg_op = 0;
        r->msg_len = 0;
        if (r->msg_cap > (1u << 20)) { free(r->msg); r->msg = NULL; r->msg_cap = 0; } /* don't keep a big buffer */
    }
    size_t i = 0;
    while (i < n || (r->in_payload && r->remaining == 0)) {
        if (!r->in_payload) {
            r->hdr[r->hdr_len++] = p[i++];
            if (r->hdr_len == 2) {
                uint8_t b0 = r->hdr[0], b1 = r->hdr[1];
                int op = b0 & 15, len7 = b1 & 127;
                if (b0 & 0x70) { *status = 1002; return i; }                 /* RSV bits: no extensions negotiated */
                if (!(op <= 2 || (op >= 8 && op <= 10))) { *status = 1002; return i; }
                if (op >= 8 && (!(b0 & 0x80) || len7 > 125)) { *status = 1002; return i; } /* control: FIN, <= 125 */
                if (!(b1 & 0x80)) { *status = 1002; return i; }              /* client frames must be masked */
                r->hdr_need = 2 + (len7 == 126 ? 2 : len7 == 127 ? 8 : 0) + 4;
            }
            if (r->hdr_len < r->hdr_need) continue;
            /* header complete */
            uint8_t *h = r->hdr;
            int len7 = h[1] & 127, k = 2;
            uint64_t len = (uint64_t)len7;
            if (len7 == 126) { len = (uint64_t)h[2] << 8 | h[3]; k = 4; }
            else if (len7 == 127) {
                len = 0;
                for (int j = 0; j < 8; j++) len = len << 8 | h[2 + j];
                if (len >> 63) { *status = 1002; return i; }
                k = 10;
            }
            memcpy(r->mask, h + k, 4);
            r->fin = h[0] >> 7;
            r->opcode = h[0] & 15;
            r->hdr_len = 0;
            r->hdr_need = 2;
            if (r->opcode >= 8) {
                r->ctrl_len = 0;
            } else {
                if (r->opcode == WS_CONT) {
                    if (!r->msg_op) { *status = 1002; return i; }  /* continuation without a message */
                } else {
                    if (r->msg_op) { *status = 1002; return i; }   /* new message before the last one ended */
                    r->msg_op = r->opcode;
                    r->msg_len = 0;
                }
                size_t lim = r->msg_op == WS_TEXT ? r->max_text : r->max_binary;
                if (len > lim || r->msg_len > lim - len) { *status = 1009; return i; }
            }
            r->remaining = len;
            r->mask_pos = 0;
            r->in_payload = 1;
            continue; /* (an empty payload completes below without input) */
        }
        /* payload */
        size_t take = n - i;
        if ((uint64_t)take > r->remaining) take = (size_t)r->remaining;
        uint8_t *dst;
        if (take == 0) goto frame_check;
        if (r->opcode >= 8) {
            dst = r->ctrl + r->ctrl_len;
            r->ctrl_len += take;
        } else {
            if (r->msg_len + take > r->msg_cap) {
                size_t need = r->msg_len + take, cap = r->msg_cap ? r->msg_cap * 2 : 4096;
                size_t most = r->msg_len + (size_t)r->remaining; /* never more than this frame needs */
                if (cap > most) cap = most;
                if (cap < need) cap = need;
                uint8_t *nb = (uint8_t *)realloc(r->msg, cap);
                if (!nb) { *status = 1011; return i; }
                r->msg = nb;
                r->msg_cap = cap;
            }
            dst = r->msg + r->msg_len;
            r->msg_len += take;
        }
        for (size_t j = 0; j < take; j++) dst[j] = p[i + j] ^ r->mask[(r->mask_pos + j) & 3];
        r->mask_pos += take;
        r->remaining -= take;
        i += take;
    frame_check:
        if (r->remaining) continue;
        /* frame complete */
        r->in_payload = 0;
        if (r->opcode >= 8) {
            ev->opcode = r->opcode;
            ev->data = r->ctrl;
            ev->len = r->ctrl_len;
            ev->close_code = 0;
            if (r->opcode == WS_CLOSE) {
                if (r->ctrl_len == 1) { *status = 1002; return i; }
                ev->close_code = 1005;
                if (r->ctrl_len >= 2) {
                    ev->close_code = r->ctrl[0] << 8 | r->ctrl[1];
                    if (!close_code_ok(ev->close_code)) { *status = 1002; return i; }
                    if (!utf8_valid(r->ctrl + 2, r->ctrl_len - 2)) { *status = 1007; return i; }
                }
            }
            *status = 1;
            return i;
        }
        if (r->fin) {
            if (r->msg_op == WS_TEXT && !utf8_valid(r->msg, r->msg_len)) { *status = 1007; return i; }
            ev->opcode = r->msg_op;
            ev->data = r->msg;
            ev->len = r->msg_len;
            ev->close_code = 0;
            r->ready = 1;
            *status = 1;
            return i;
        }
    }
    return i;
}

/* ================================================================ string builder + JSON */
void sb_init(sbuf *b) { memset(b, 0, sizeof *b); }
void sb_free(sbuf *b) { free(b->p); memset(b, 0, sizeof *b); }

static int sb_grow(sbuf *b, size_t extra) {
    if (b->oom) return -1;
    if (b->len + extra + 1 <= b->cap) return 0;
    size_t cap = b->cap ? b->cap : 256;
    while (cap < b->len + extra + 1) cap *= 2;
    char *np = (char *)realloc(b->p, cap);
    if (!np) { b->oom = 1; return -1; }
    b->p = np;
    b->cap = cap;
    return 0;
}

void sb_put(sbuf *b, const char *s, size_t n) {
    if (sb_grow(b, n)) return;
    memcpy(b->p + b->len, s, n);
    b->len += n;
    b->p[b->len] = 0;
}
void sb_puts(sbuf *b, const char *s) { sb_put(b, s, strlen(s)); }

void sb_printf(sbuf *b, const char *fmt, ...) {
    char tmp[512];
    va_list ap;
    va_start(ap, fmt);
    int k = vsnprintf(tmp, sizeof tmp, fmt, ap);
    va_end(ap);
    if (k < 0) return;
    if ((size_t)k < sizeof tmp) { sb_put(b, tmp, (size_t)k); return; }
    if (sb_grow(b, (size_t)k)) return;
    va_start(ap, fmt);
    vsnprintf(b->p + b->len, (size_t)k + 1, fmt, ap);
    va_end(ap);
    b->len += (size_t)k;
}

void sb_json_str(sbuf *b, const char *s, size_t n) {
    const uint8_t *u = (const uint8_t *)s;
    sb_put(b, "\"", 1);
    size_t run = 0; /* bytes copied verbatim, flushed in one go */
    for (size_t i = 0; i < n;) {
        uint8_t c = u[i];
        const char *esc = NULL;
        char tmp[8];
        size_t k = 1;
        if (c == '"') esc = "\\\"";
        else if (c == '\\') esc = "\\\\";
        else if (c == '\n') esc = "\\n";
        else if (c == '\r') esc = "\\r";
        else if (c == '\t') esc = "\\t";
        else if (c < 0x20) { snprintf(tmp, sizeof tmp, "\\u%04x", c); esc = tmp; }
        else if (c >= 0x80) {
            k = utf8_seq(u + i, n - i);
            if (!k) { esc = "\xEF\xBF\xBD"; k = 1; } /* U+FFFD for a byte that is not valid UTF-8 */
        }
        if (esc) {
            sb_put(b, s + i - run, run);
            run = 0;
            sb_puts(b, esc);
        } else run += k;
        i += k;
    }
    sb_put(b, s + n - run, run);
    sb_put(b, "\"", 1);
}

void sb_json_num(sbuf *b, double x, int digits) {
    char tmp[64];
    if (!isfinite(x)) x = 0;
    snprintf(tmp, sizeof tmp, "%.*f", digits, x);
    size_t k = strlen(tmp);
    if (strchr(tmp, '.')) {
        while (k > 0 && tmp[k - 1] == '0') k--;
        if (k > 0 && tmp[k - 1] == '.') k--;
    }
    tmp[k] = 0;
    if (!strcmp(tmp, "-0")) { tmp[0] = '0'; tmp[1] = 0; k = 1; }
    sb_put(b, tmp, k);
}

/* ---- JSON parser (validating; captures selected top-level string fields) */
typedef struct { const char *s; size_t n, i; } jctx;

static void jws(jctx *c) {
    while (c->i < c->n && (c->s[c->i] == ' ' || c->s[c->i] == '\t' || c->s[c->i] == '\n' || c->s[c->i] == '\r')) c->i++;
}
static int hexv(int ch) {
    if (ch >= '0' && ch <= '9') return ch - '0';
    if (ch >= 'a' && ch <= 'f') return ch - 'a' + 10;
    if (ch >= 'A' && ch <= 'F') return ch - 'A' + 10;
    return -1;
}
static int jhex4(jctx *c, unsigned *v) {
    if (c->n - c->i < 4) return -1;
    *v = 0;
    for (int k = 0; k < 4; k++) {
        int h = hexv((unsigned char)c->s[c->i + k]);
        if (h < 0) return -1;
        *v = *v << 4 | (unsigned)h;
    }
    c->i += 4;
    return 0;
}
/* append code point / bytes to out (cap 255), never splitting a code point */
static void jout(char *out, size_t *len, int *trunc, const char *bytes, size_t k) {
    if (!out) return;
    if (*len + k > 255) { *trunc = 1; return; }
    if (*trunc) return;
    memcpy(out + *len, bytes, k);
    *len += k;
    out[*len] = 0;
}
static size_t cp_utf8(unsigned cp, char *o) {
    if (cp < 0x80) { o[0] = (char)cp; return 1; }
    if (cp < 0x800) { o[0] = (char)(0xC0 | cp >> 6); o[1] = (char)(0x80 | (cp & 63)); return 2; }
    if (cp < 0x10000) { o[0] = (char)(0xE0 | cp >> 12); o[1] = (char)(0x80 | (cp >> 6 & 63)); o[2] = (char)(0x80 | (cp & 63)); return 3; }
    o[0] = (char)(0xF0 | cp >> 18); o[1] = (char)(0x80 | (cp >> 12 & 63)); o[2] = (char)(0x80 | (cp >> 6 & 63)); o[3] = (char)(0x80 | (cp & 63));
    return 4;
}

/* string at c->i (opening quote); decoded into out (may be NULL) */
static int jstring(jctx *c, char *out, int *trunc) {
    size_t len = 0;
    int t = 0;
    if (out) out[0] = 0;
    if (c->i >= c->n || c->s[c->i] != '"') return -1;
    c->i++;
    for (;;) {
        if (c->i >= c->n) return -1;
        uint8_t ch = (uint8_t)c->s[c->i];
        if (ch == '"') { c->i++; break; }
        if (ch < 0x20) return -1;
        if (ch == '\\') {
            if (++c->i >= c->n) return -1;
            char e = c->s[c->i++], o[4];
            const char *m = NULL;
            switch (e) {
            case '"': m = "\""; break; case '\\': m = "\\"; break; case '/': m = "/"; break;
            case 'b': m = "\b"; break; case 'f': m = "\f"; break; case 'n': m = "\n"; break;
            case 'r': m = "\r"; break; case 't': m = "\t"; break;
            case 'u': {
                unsigned cp;
                if (jhex4(c, &cp)) return -1;
                if (cp >= 0xD800 && cp <= 0xDBFF && c->n - c->i >= 6 && c->s[c->i] == '\\' && c->s[c->i + 1] == 'u') {
                    size_t save = c->i;
                    unsigned lo;
                    c->i += 2;
                    if (jhex4(c, &lo)) return -1;
                    if (lo >= 0xDC00 && lo <= 0xDFFF) cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                    else c->i = save; /* not a pair: the second escape is parsed on its own */
                }
                if (cp >= 0xD800 && cp <= 0xDFFF) cp = 0xFFFD; /* lone surrogate */
                jout(out, &len, &t, o, cp_utf8(cp, o));
                continue;
            }
            default: return -1;
            }
            jout(out, &len, &t, m, 1);
            continue;
        }
        size_t k = utf8_seq((const uint8_t *)c->s + c->i, c->n - c->i);
        if (!k) return -1;
        jout(out, &len, &t, c->s + c->i, k);
        c->i += k;
    }
    if (trunc) *trunc = t;
    return 0;
}

static int jlit(jctx *c, const char *w) {
    size_t k = strlen(w);
    if (c->n - c->i < k || memcmp(c->s + c->i, w, k)) return -1;
    c->i += k;
    return 0;
}

static int jnumber(jctx *c) {
    size_t s = c->i;
    if (c->i < c->n && c->s[c->i] == '-') c->i++;
    if (c->i >= c->n) return -1;
    if (c->s[c->i] == '0') c->i++;
    else if (c->s[c->i] >= '1' && c->s[c->i] <= '9') while (c->i < c->n && c->s[c->i] >= '0' && c->s[c->i] <= '9') c->i++;
    else return -1;
    if (c->i < c->n && c->s[c->i] == '.') {
        c->i++;
        size_t d = c->i;
        while (c->i < c->n && c->s[c->i] >= '0' && c->s[c->i] <= '9') c->i++;
        if (c->i == d) return -1;
    }
    if (c->i < c->n && (c->s[c->i] == 'e' || c->s[c->i] == 'E')) {
        c->i++;
        if (c->i < c->n && (c->s[c->i] == '+' || c->s[c->i] == '-')) c->i++;
        size_t d = c->i;
        while (c->i < c->n && c->s[c->i] >= '0' && c->s[c->i] <= '9') c->i++;
        if (c->i == d) return -1;
    }
    return c->i > s ? 0 : -1;
}

static int jvalue(jctx *c, int depth, json_field *fld);

static int jcontainer(jctx *c, int depth, json_field *f, int nf, int top) {
    char open = c->s[c->i], close = open == '{' ? '}' : ']';
    if (depth > 64) return -1;
    c->i++;
    jws(c);
    if (c->i < c->n && c->s[c->i] == close) { c->i++; return 0; }
    for (;;) {
        json_field *target = NULL;
        if (open == '{') {
            jws(c);
            char key[256];
            int kt = 0;
            if (jstring(c, key, &kt)) return -1;
            if (top && !kt)
                for (int k = 0; k < nf; k++)
                    if (!strcmp(f[k].key, key)) target = &f[k];
            jws(c);
            if (c->i >= c->n || c->s[c->i] != ':') return -1;
            c->i++;
        }
        if (jvalue(c, depth + 1, target)) return -1;
        jws(c);
        if (c->i >= c->n) return -1;
        if (c->s[c->i] == ',') { c->i++; continue; }
        if (c->s[c->i] == close) { c->i++; return 0; }
        return -1;
    }
}

static int jvalue(jctx *c, int depth, json_field *fld) {
    jws(c);
    if (c->i >= c->n) return -1;
    char ch = c->s[c->i];
    int type = JF_OTHER, rc;
    if (ch == '{' || ch == '[') rc = jcontainer(c, depth, NULL, 0, 0);
    else if (ch == '"') {
        type = JF_STRING;
        int t = 0;
        rc = jstring(c, fld ? fld->str : NULL, &t);
        if (fld) fld->truncated = t;
    } else if (ch == 't') rc = jlit(c, "true");
    else if (ch == 'f') { rc = jlit(c, "false"); type = JF_FALSE; }
    else if (ch == 'n') { rc = jlit(c, "null"); type = JF_NULL; }
    else rc = jnumber(c);
    if (!rc && fld) fld->type = type;
    return rc;
}

int json_get_fields(const char *s, size_t n, json_field *f, int nf) {
    for (int k = 0; k < nf; k++) { f[k].type = JF_ABSENT; f[k].str[0] = 0; f[k].truncated = 0; }
    jctx c = {s, n, 0};
    jws(&c);
    if (c.i >= c.n || s[c.i] != '{') return -1;
    if (jcontainer(&c, 1, f, nf, 1)) return -1;
    jws(&c);
    return c.i == c.n ? 0 : -1;
}
