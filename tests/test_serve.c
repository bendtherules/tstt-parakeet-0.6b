/* Unit tests and fuzzing for the `tstt serve` protocol code (cli/ws.c, cli/segmenter.c). Run by `make test`, also
 * under ASan + UBSan.
 *   build/test_serve [--fuzz N]              unit tests, then N random fuzz iterations per parser (default 20000)
 *   build/test_serve --segdump FILE.f32 CHUNK  print the segmenter's cuts for a raw float32 stream fed in CHUNK-sample
 *                                              pieces (tests/test_segmenter_parity.py compares with segmenter.py) */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "../cli/segmenter.h"
#include "../cli/ws.h"

static int fails = 0, checks = 0;
#define CHECK(c, ...) do { checks++; if (!(c)) { fails++; printf("FAIL %s:%d: ", __FILE__, __LINE__); printf(__VA_ARGS__); printf("\n"); } } while (0)

static unsigned long long rng = 0x9E3779B97F4A7C15ull;
static unsigned rnd(void) { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return (unsigned)(rng >> 16); }

static void hex(const uint8_t *d, int n, char *out) { for (int i = 0; i < n; i++) sprintf(out + 2 * i, "%02x", d[i]); }

/* ---------------------------------------------------------------- SHA-1 / base64 / accept */
static void test_sha1(void) {
    static const struct { const char *in; int rep; const char *hex; } v[] = {
        {"abc", 1, "a9993e364706816aba3e25717850c26c9cd0d89d"},
        {"", 1, "da39a3ee5e6b4b0d3255bfef95601890afd80709"},
        {"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq", 1, "84983e441c3bd26ebaae4aa1f95129e5e54670f1"},
        {"a", 1000000, "34aa973cd4c4daa4f61eeb2bdbad27316534016f"},
        {"a", 55, "c1c8bbdc22796e28c0e15163d20899b65621d65a"}, {"a", 56, "c2db330f6083854c99d4b5bfb6e8f29f201be699"},
        {"a", 63, "03f09f5b158a7a8cdad920bddc29b81c18a551f5"}, {"a", 64, "0098ba824b5c16427bd7a1122a5a442a25ec644d"},
        {"a", 65, "11655326c708d70319be2610e8a57d9a5b959d3b"}, {"a", 119, "ee971065aaa017e0632a8ca6c77bb3bf8b1dfc56"},
        {"a", 120, "f34c1488385346a55709ba056ddd08280dd4c6d6"},
    };
    for (size_t i = 0; i < sizeof v / sizeof *v; i++) {
        size_t n = strlen(v[i].in) * (size_t)v[i].rep;
        char *buf = (char *)malloc(n + 1);
        for (int r = 0; r < v[i].rep; r++) memcpy(buf + r * strlen(v[i].in), v[i].in, strlen(v[i].in));
        uint8_t d[20];
        char h[41];
        ws_sha1(buf, n, d);
        hex(d, 20, h);
        CHECK(!strcmp(h, v[i].hex), "sha1 vector %zu: %s != %s", i, h, v[i].hex);
        free(buf);
    }
}

static void test_base64(void) {
    static const char *in[] = {"", "f", "fo", "foo", "foob", "fooba", "foobar"};
    static const char *out[] = {"", "Zg==", "Zm8=", "Zm9v", "Zm9vYg==", "Zm9vYmE=", "Zm9vYmFy"}; /* RFC 4648 section 10 */
    for (int i = 0; i < 7; i++) {
        char b[16];
        ws_base64((const uint8_t *)in[i], strlen(in[i]), b);
        CHECK(!strcmp(b, out[i]), "base64(%s) = %s, want %s", in[i], b, out[i]);
    }
    char acc[29];
    CHECK(ws_accept_key("dGhlIHNhbXBsZSBub25jZQ==", acc) == 0 && !strcmp(acc, "s3pPLMBiTxaQ9kYGzzhZRbK+xOo="),
          "RFC 6455 accept example: %s", acc); /* RFC 6455 section 1.3 */
    static const char *bad[] = {"", "dGhlIHNhbXBsZSBub25jZQ=", "dGhlIHNhbXBsZSBub25jZQ===", "dGhlIHNhbXBsZSBub25j!Q==",
                                "dGhlIHNhbXBsZSBub25jZQAA", "dGhlIHNhbXBsZSBub25jZ\x01=="};
    for (size_t i = 0; i < sizeof bad / sizeof *bad; i++) CHECK(ws_accept_key(bad[i], acc) == -1, "bad key %zu accepted", i);
}

/* ---------------------------------------------------------------- HTTP */
static const char REQ[] = "GET /ws?x=1 HTTP/1.1\r\nHost: 127.0.0.1:8765\r\nUpgrade: websocket\r\nConnection: keep-alive, Upgrade\r\n"
                          "Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\nOrigin: http://localhost:8000\r\n"
                          "Sec-WebSocket-Version: 13\r\nUser-Agent: test\r\n\r\n";

static void test_http(void) {
    http_req r;
    int rc = http_parse(REQ, strlen(REQ), &r);
    CHECK(rc == (int)strlen(REQ), "valid request: rc %d", rc);
    CHECK(!strcmp(r.method, "GET") && !strcmp(r.path, "/ws") && !strcmp(r.host, "127.0.0.1:8765") &&
              !strcmp(r.origin, "http://localhost:8000") && !strcmp(r.key, "dGhlIHNhbXBsZSBub25jZQ==") &&
              !strcmp(r.version, "13") && http_has_token(r.connection, "upgrade") && http_has_token(r.upgrade, "WebSocket"),
          "parsed fields");
    for (size_t k = 0; k < strlen(REQ); k++) { /* every prefix: need more, never an error */
        rc = http_parse(REQ, k, &r);
        CHECK(rc == 0, "prefix %zu: rc %d", k, rc);
        if (rc) break;
    }
    CHECK(http_has_token("a, b ,c", "b") && !http_has_token("ab, cd", "b") && http_has_token("Upgrade", "upgrade") &&
              !http_has_token("", "x"), "tokens");
    static const struct { const char *s; int want; } v[] = {
        {"\x16\x03\x01\x02\x00\x01", -1},  /* TLS hello: garbage early */
        {"GET / HTTP/1.1\r\nHost: a\r\n\r\n", 1},
        {"GET / HTTP/1.0\r\n\r\n", 1},
        {"GET / HTTP/2.0\r\n\r\n", -1},
        {"GET  / HTTP/1.1\r\n\r\n", -1},
        {"GET / HTTP/1.1\r\nHost: a\r\n folded\r\n\r\n", -1},
        {"GET / HTTP/1.1\r\nHost: a\nX: b\r\n\r\n", -1},
        {"GET / HTTP/1.1\r\nOrigin: a\r\nOrigin: b\r\n\r\n", -1},
        {"GET / HTTP/1.1\r\nHost: a\r\nHost: a\r\n\r\n", -1},
        {"GET / HTTP/1.1\r\nBad Header: a\r\n\r\n", -1},
        {"GET / HTTP/1.1\r\n: a\r\n\r\n", -1},
        {"GET / HTTP/1.1\r\nX: a\0b\r\n\r\n", -1},
        {"GET /\x01 HTTP/1.1\r\n\r\n", -1},
        {"G\xff / HTTP/1.1\r\n\r\n", -1},
    };
    for (size_t i = 0; i < sizeof v / sizeof *v; i++) {
        size_t n = strlen(v[i].s);
        if (i == 11) n = 30; /* embedded NUL */
        rc = http_parse(v[i].s, n, &r);
        CHECK(v[i].want == 1 ? rc > 0 : rc == v[i].want, "http case %zu: rc %d want %d", i, rc, v[i].want);
    }
    /* too large: a header line longer than any buffer, and a head with no end */
    char *big = (char *)malloc(HTTP_MAX_HEAD + 64);
    memset(big, 'a', HTTP_MAX_HEAD + 64);
    memcpy(big, "GET / HTTP/1.1\r\nX: ", 19);
    CHECK(http_parse(big, HTTP_MAX_HEAD + 64, &r) == -2, "no end of head within the limit");
    char origin[600];
    memset(origin, 'o', sizeof origin);
    snprintf(big, HTTP_MAX_HEAD, "GET / HTTP/1.1\r\nOrigin: %.*s\r\n\r\n", 400, origin);
    CHECK(http_parse(big, strlen(big), &r) == -2, "origin longer than its buffer");
    free(big);
}

/* ---------------------------------------------------------------- WebSocket frames */
static size_t mkframe(uint8_t *out, int fin, int op, const void *payload, size_t n, int masked, int len_form) {
    size_t k = 0;
    out[k++] = (uint8_t)((fin ? 0x80 : 0) | op);
    uint8_t m = masked ? 0x80 : 0;
    if (len_form == 0 && n < 126) out[k++] = m | (uint8_t)n;
    else if (len_form <= 1 && n < 65536) { out[k++] = m | 126; out[k++] = (uint8_t)(n >> 8); out[k++] = (uint8_t)n; }
    else { out[k++] = m | 127; for (int i = 0; i < 8; i++) out[k++] = (uint8_t)((uint64_t)n >> (56 - 8 * i)); }
    uint8_t mask[4] = {(uint8_t)rnd(), (uint8_t)rnd(), (uint8_t)rnd(), (uint8_t)rnd()};
    if (masked) { memcpy(out + k, mask, 4); k += 4; }
    for (size_t i = 0; i < n; i++) out[k + i] = ((const uint8_t *)payload)[i] ^ (masked ? mask[i & 3] : 0);
    return k + n;
}

typedef struct { int n; int op[16]; size_t len[16]; char data[16][128]; int code[16]; int status; } feed_result;

/* feed buf in chunks of `chunk` bytes (0 = all at once) and collect events */
static feed_result feed_all(ws_reader *r, const uint8_t *buf, size_t n, size_t chunk) {
    feed_result fr;
    memset(&fr, 0, sizeof fr);
    size_t off = 0;
    while (off < n) {
        size_t end = chunk ? (off + chunk < n ? off + chunk : n) : n;
        while (off < end) {
            ws_event ev;
            int st;
            off += ws_feed(r, buf + off, end - off, &ev, &st);
            if (st == 0) break;
            if (st != 1) { fr.status = st; return fr; }
            if (fr.n < 16) {
                fr.op[fr.n] = ev.opcode;
                fr.len[fr.n] = ev.len;
                fr.code[fr.n] = ev.close_code;
                memcpy(fr.data[fr.n], ev.data, ev.len < 127 ? ev.len : 127);
                fr.n++;
            }
        }
    }
    return fr;
}

static void test_frames(void) {
    ws_reader r;
    uint8_t buf[200000];
    /* RFC 6455 5.7: a single-frame masked text message "Hello" */
    static const uint8_t hello[] = {0x81, 0x85, 0x37, 0xfa, 0x21, 0x3d, 0x7f, 0x9f, 0x4d, 0x51, 0x58};
    for (size_t chunk = 0; chunk <= 3; chunk++) {
        ws_reader_init(&r, 1000, 1000);
        feed_result fr = feed_all(&r, hello, sizeof hello, chunk);
        CHECK(fr.status == 0 && fr.n == 1 && fr.op[0] == WS_TEXT && fr.len[0] == 5 && !memcmp(fr.data[0], "Hello", 5),
              "RFC hello, chunk %zu", chunk);
        ws_reader_free(&r);
    }
    /* fragmented text with a ping in the middle; two messages; byte by byte */
    size_t n = 0;
    n += mkframe(buf + n, 0, WS_TEXT, "Hel", 3, 1, 0);
    n += mkframe(buf + n, 1, WS_PING, "p!", 2, 1, 0);
    n += mkframe(buf + n, 0, WS_CONT, "l", 1, 1, 1);  /* 16-bit length form for a short payload is accepted */
    n += mkframe(buf + n, 1, WS_CONT, "o", 1, 1, 2);  /* 64-bit form too */
    n += mkframe(buf + n, 1, WS_BINARY, "", 0, 1, 0); /* empty binary message */
    n += mkframe(buf + n, 1, WS_PONG, "", 0, 1, 0);
    n += mkframe(buf + n, 1, WS_CLOSE, "\x03\xe8" "bye", 5, 1, 0);
    for (size_t chunk = 0; chunk <= 2; chunk++) {
        ws_reader_init(&r, 1000, 1000);
        feed_result fr = feed_all(&r, buf, n, chunk);
        CHECK(fr.status == 0 && fr.n == 5, "fragmented: status %d events %d (chunk %zu)", fr.status, fr.n, chunk);
        CHECK(fr.op[0] == WS_PING && fr.len[0] == 2 && fr.op[1] == WS_TEXT && fr.len[1] == 5 &&
                  !memcmp(fr.data[1], "Hello", 5) && fr.op[2] == WS_BINARY && fr.len[2] == 0 && fr.op[3] == WS_PONG &&
                  fr.op[4] == WS_CLOSE && fr.code[4] == 1000,
              "fragmented events (chunk %zu)", chunk);
        ws_reader_free(&r);
    }
    /* a 70000-byte binary message (64-bit length), taken by the caller */
    static uint8_t payload[70000];
    for (size_t i = 0; i < sizeof payload; i++) payload[i] = (uint8_t)(i * 7);
    n = mkframe(buf, 1, WS_BINARY, payload, sizeof payload, 1, 0);
    ws_reader_init(&r, 100, 100000);
    {
        ws_event ev;
        int st;
        size_t off = 0, got = 0;
        while (off < n) {
            size_t end = off + 4096 < n ? off + 4096 : n;
            off += ws_feed(&r, buf + off, end - off, &ev, &st);
            if (st == 1) got = 1;
            CHECK(st == 0 || st == 1, "big binary status %d", st);
        }
        size_t len;
        uint8_t *m = ws_take_message(&r, &len);
        CHECK(got && len == sizeof payload && m && !memcmp(m, payload, len), "big binary message");
        free(m);
    }
    ws_reader_free(&r);

    /* protocol violations */
    struct { const char *what; int want; } cases[] = {
        {"unmasked", 1002}, {"rsv", 1002}, {"opcode 3", 1002}, {"opcode 11", 1002}, {"fragmented ping", 1002},
        {"ping 126", 1002}, {"cont without start", 1002}, {"text during fragmented", 1002}, {"text too big", 1009},
        {"binary huge length", 1009}, {"64-bit msb", 1002}, {"invalid utf8", 1007}, {"close 1 byte", 1002},
        {"close code 999", 1002}, {"close code 1005", 1002}, {"close reason bad utf8", 1007},
        {"fragments sum too big", 1009},
    };
    for (size_t c = 0; c < sizeof cases / sizeof *cases; c++) {
        n = 0;
        switch (c) {
        case 0: n = mkframe(buf, 1, WS_TEXT, "x", 1, 0, 0); break;
        case 1: n = mkframe(buf, 1, WS_TEXT, "x", 1, 1, 0); buf[0] |= 0x40; break;
        case 2: n = mkframe(buf, 1, 3, "x", 1, 1, 0); break;
        case 3: n = mkframe(buf, 1, 11, "x", 1, 1, 0); break;
        case 4: n = mkframe(buf, 0, WS_PING, "x", 1, 1, 0); break;
        case 5: { static uint8_t p[126]; n = mkframe(buf, 1, WS_PING, p, 126, 1, 0); break; }
        case 6: n = mkframe(buf, 1, WS_CONT, "x", 1, 1, 0); break;
        case 7: n = mkframe(buf, 0, WS_TEXT, "x", 1, 1, 0); n += mkframe(buf + n, 1, WS_TEXT, "y", 1, 1, 0); break;
        case 8: { static uint8_t p[101]; memset(p, 'a', sizeof p); n = mkframe(buf, 1, WS_TEXT, p, 101, 1, 0); break; }
        case 9: buf[0] = 0x82; buf[1] = 0xff; for (int i = 0; i < 8; i++) buf[2 + i] = i == 3 ? 1 : 0; n = 14; break;
        case 10: buf[0] = 0x82; buf[1] = 0xff; buf[2] = 0x80; memset(buf + 3, 0, 11); n = 14; break;
        case 11: n = mkframe(buf, 1, WS_TEXT, "\xc0\x80", 2, 1, 0); break;
        case 12: n = mkframe(buf, 1, WS_CLOSE, "\x03", 1, 1, 0); break;
        case 13: n = mkframe(buf, 1, WS_CLOSE, "\x03\xe7", 2, 1, 0); break;
        case 14: n = mkframe(buf, 1, WS_CLOSE, "\x03\xed", 2, 1, 0); break;
        case 15: n = mkframe(buf, 1, WS_CLOSE, "\x03\xe8\xff", 3, 1, 0); break;
        case 16: { static uint8_t p[60]; n = mkframe(buf, 0, WS_TEXT, p, 60, 1, 0); n += mkframe(buf + n, 1, WS_CONT, p, 60, 1, 0); break; }
        }
        ws_reader_init(&r, 100, 1000);
        feed_result fr = feed_all(&r, buf, n, 0);
        CHECK(fr.status == cases[c].want, "%s: status %d want %d", cases[c].what, fr.status, cases[c].want);
        ws_reader_free(&r);
    }
    /* UTF-8 split across fragments is fine */
    n = mkframe(buf, 0, WS_TEXT, "\xe2\x82", 2, 1, 0);
    n += mkframe(buf + n, 1, WS_CONT, "\xac", 1, 1, 0);
    ws_reader_init(&r, 100, 100);
    feed_result fr = feed_all(&r, buf, n, 1);
    CHECK(fr.status == 0 && fr.n == 1 && fr.len[0] == 3, "utf-8 split across fragments");
    ws_reader_free(&r);
    /* server frame header */
    uint8_t h[10];
    CHECK(ws_frame_header(h, WS_TEXT, 5) == 2 && h[0] == 0x81 && h[1] == 5, "header 5");
    CHECK(ws_frame_header(h, WS_BINARY, 300) == 4 && h[1] == 126 && h[2] == 1 && h[3] == 44, "header 300");
    CHECK(ws_frame_header(h, WS_TEXT, 70000) == 10 && h[1] == 127 && h[7] == 1 && h[8] == 0x11 && h[9] == 0x70, "header 70000");
}

/* ---------------------------------------------------------------- UTF-8, JSON */
static void test_utf8_json(void) {
    static const struct { const char *s; int ok; } u[] = {
        {"hello", 1}, {"\xc3\xa9", 1}, {"\xe2\x82\xac", 1}, {"\xf0\x9f\x98\x80", 1}, {"\xc0\x80", 0}, {"\xe0\x80\x80", 0},
        {"\xed\xa0\x80", 0}, {"\xf4\x90\x80\x80", 0}, {"\xf5\x80\x80\x80", 0}, {"\xe2\x82", 0}, {"\x80", 0}, {"\xff", 0},
        {"\xef\xbf\xbf", 1}, {"\xf4\x8f\xbf\xbf", 1},
    };
    for (size_t i = 0; i < sizeof u / sizeof *u; i++)
        CHECK(utf8_valid((const uint8_t *)u[i].s, strlen(u[i].s)) == u[i].ok, "utf8 case %zu", i);

    sbuf b;
    sb_init(&b);
    sb_json_str(&b, "a\"b\\c\n\x01\xff\xc3\xa9", 10);
    CHECK(!strcmp(b.p, "\"a\\\"b\\\\c\\n\\u0001\xef\xbf\xbd\xc3\xa9\""), "json escape: %s", b.p);
    sb_free(&b);
    sb_init(&b);
    sb_json_num(&b, 12.30, 1); sb_puts(&b, " "); sb_json_num(&b, 1.2, 3); sb_puts(&b, " "); sb_json_num(&b, -0.0001, 2);
    sb_puts(&b, " "); sb_json_num(&b, NAN, 2); sb_puts(&b, " "); sb_json_num(&b, 250, 3);
    CHECK(!strcmp(b.p, "12.3 1.2 0 0 250"), "json numbers: %s", b.p);
    sb_free(&b);

    json_field f[3] = {{"type", 0, "", 0}, {"model", 0, "", 0}, {"name", 0, "", 0}};
    const char *ok1 = " {\"type\" : \"start\", \"x\":[1,2,{\"type\":\"no\"}], \"model\":\"acc\\u00e9\\ud83d\\ude00.q8\", \"n\":-1.5e3,"
                      "\"t\":true,\"name\":null} ";
    CHECK(json_get_fields(ok1, strlen(ok1), f, 3) == 0 && f[0].type == JF_STRING && !strcmp(f[0].str, "start") &&
              f[1].type == JF_STRING && !strcmp(f[1].str, "acc\xc3\xa9\xf0\x9f\x98\x80.q8") && f[2].type == JF_NULL,
          "json object: %s / %s", f[0].str, f[1].str);
    const char *ok2 = "{\"model\":5,\"type\":\"a\",\"type\":\"b\",\"name\":false}";
    CHECK(json_get_fields(ok2, strlen(ok2), f, 3) == 0 && f[1].type == JF_OTHER && !strcmp(f[0].str, "b") && f[2].type == JF_FALSE,
          "json types / duplicate keys");
    static const char *bad[] = {"", "[]", "\"x\"", "{", "{\"a\":}", "{\"a\":1,}", "{\"a\":1} x", "{\"a\" 1}", "{'a':1}",
                                "{\"a\":01}", "{\"a\":1.}", "{\"a\":\"\\x\"}", "{\"a\":\"\x01\"}", "{\"a\":tru}", "{\"a\":\"\xff\"}",
                                "{\"a\":\"\\u12\"}", "{a:1}", "{\"a\":-}", "{\"a\":1e}"};
    for (size_t i = 0; i < sizeof bad / sizeof *bad; i++)
        CHECK(json_get_fields(bad[i], strlen(bad[i]), f, 3) == -1, "bad json %zu accepted: %s", i, bad[i]);
    /* deep nesting is rejected, not a stack overflow */
    char deep[3000];
    size_t k = 0;
    k += (size_t)sprintf(deep, "{\"a\":");
    for (int i = 0; i < 1000; i++) deep[k++] = '[';
    for (int i = 0; i < 1000; i++) deep[k++] = ']';
    deep[k++] = '}';
    CHECK(json_get_fields(deep, k, f, 3) == -1, "deep nesting rejected");
    /* long strings are truncated at a code point boundary */
    char lng[700];
    k = (size_t)sprintf(lng, "{\"type\":\"");
    for (int i = 0; i < 200; i++) { memcpy(lng + k, "\xc3\xa9", 2); k += 2; }
    k += (size_t)sprintf(lng + k, "\"}");
    CHECK(json_get_fields(lng, k, f, 3) == 0 && f[0].truncated && strlen(f[0].str) == 254 &&
              utf8_valid((const uint8_t *)f[0].str, strlen(f[0].str)), "long string truncated (%zu)", strlen(f[0].str));
}

/* ---------------------------------------------------------------- segmenter (behaviour; parity is in the .py test) */
typedef struct { int n; long long start[64], end[64]; char reason[64][10]; } segs_t;
static void collect(void *ud, const float *a, long long n, long long s, long long e, const char *reason) {
    (void)a;
    segs_t *g = (segs_t *)ud;
    CHECK(e - s == n, "segment length");
    if (g->n < 64) { g->start[g->n] = s; g->end[g->n] = e; snprintf(g->reason[g->n], 10, "%s", reason); g->n++; }
}
static void test_segmenter(void) {
    seg_params p;
    seg_default_params(&p);
    long long n = 16000 * 30;
    float *x = (float *)calloc((size_t)n, sizeof(float));
    for (long long i = 0; i < n; i++) x[i] = 0.001f * (float)((int)(rnd() % 2001) - 1000) / 1000;
    for (long long i = 16000; i < 16000 * 3; i++) x[i] += 0.3f * sinf((float)i * 0.05f);       /* 2 s tone */
    for (long long i = 16000 * 5; i < 16000 * 29; i++) x[i] += 0.3f * sinf((float)i * 0.03f); /* 24 s tone */
    segs_t g = {0};
    CHECK(seg_offline(&p, x, n, collect, &g) == 0, "seg_offline");
    CHECK(g.n == 3 && !strcmp(g.reason[0], "silence") && !strcmp(g.reason[1], "max_len") && !strcmp(g.reason[2], "silence"),
          "segments: %d (%s %s %s)", g.n, g.reason[0], g.reason[1], g.reason[2]);
    if (g.n == 3) {
        CHECK(g.start[0] > 16000 - 6000 && g.start[0] < 16000 && g.end[0] > 3 * 16000 && g.end[0] < 3 * 16000 + 6000,
              "first segment %lld..%lld", g.start[0], g.end[0]);
        CHECK(g.end[1] == g.start[2] && g.end[1] - g.start[1] <= 20 * 16000, "max_len cut carries over");
    }
    segmenter *s = seg_new(&p);
    segs_t h = {0};
    for (long long i = 0; i < n; i += 799) seg_feed(s, x + i, n - i < 799 ? n - i : 799, collect, &h); /* odd chunks */
    seg_flush(s, collect, &h);
    CHECK(h.n == g.n && !memcmp(h.start, g.start, sizeof g.start) && !memcmp(h.end, g.end, sizeof g.end),
          "chunking does not change the cuts");
    seg_free(s);
    free(x);
}

/* ---------------------------------------------------------------- fuzz */
static void fuzz(int iters) {
    uint8_t valid[4096], buf[8192];
    int events = 0, errors = 0;
    for (int it = 0; it < iters; it++) {
        /* a valid stream of random frames, then mutated */
        size_t n = 0;
        int nf = 1 + (int)(rnd() % 6), open = 0;
        for (int f = 0; f < nf && n < 3000; f++) {
            char p[300];
            size_t pl = rnd() % (rnd() % 4 ? 20 : 300);
            for (size_t i = 0; i < pl; i++) p[i] = (char)(rnd() % 3 ? 'a' + rnd() % 26 : rnd());
            int kind = (int)(rnd() % 5), op;
            if (kind == 0) op = WS_PING, pl = pl > 125 ? 125 : pl;
            else op = open ? WS_CONT : (rnd() & 1 ? WS_TEXT : WS_BINARY);
            int fin = op == WS_PING ? 1 : (int)(rnd() % 3 != 0);
            if (op != WS_PING) open = !fin;
            n += mkframe(valid + n, fin, op, p, pl, 1, (int)(rnd() % 3));
        }
        memcpy(buf, valid, n);
        int muts = (int)(rnd() % 4);
        for (int m = 0; m < muts && n; m++) {
            int t = (int)(rnd() % 4);
            if (t == 0) buf[rnd() % n] ^= (uint8_t)(1u << (rnd() % 8));
            else if (t == 1) buf[rnd() % n] = (uint8_t)rnd();
            else if (t == 2) n = rnd() % n;  /* truncate */
            else { size_t extra = rnd() % 64; for (size_t i = 0; i < extra && n < sizeof buf; i++) buf[n++] = (uint8_t)rnd(); }
        }
        if (it % 7 == 0) { n = rnd() % 512; for (size_t i = 0; i < n; i++) buf[i] = (uint8_t)rnd(); } /* pure noise */
        ws_reader r;
        ws_reader_init(&r, 64 + rnd() % 256, 64 + rnd() % 2048);
        size_t off = 0;
        while (off < n) {
            size_t chunk = 1 + rnd() % 40, end = off + chunk < n ? off + chunk : n;
            int stop = 0;
            while (off < end) {
                ws_event ev;
                int st;
                size_t used = ws_feed(&r, buf + off, end - off, &ev, &st);
                off += used;
                if (st == 0) break;
                if (st != 1) { errors++; stop = 1; break; }
                events++;
                if (ev.opcode == WS_TEXT) CHECK(ev.len <= r.max_text && utf8_valid(ev.data, ev.len), "fuzz: text event invalid");
                else if (ev.opcode == WS_BINARY) CHECK(ev.len <= r.max_binary, "fuzz: binary too big");
                else CHECK(ev.len <= 125, "fuzz: control too big");
                if (ev.opcode == WS_BINARY && rnd() % 2) { size_t l; free(ws_take_message(&r, &l)); }
            }
            if (stop) break;
        }
        ws_reader_free(&r);

        /* HTTP: mutated valid request */
        char req[sizeof REQ + 64];
        size_t rl = strlen(REQ);
        memcpy(req, REQ, rl);
        for (int m = 0, mm = (int)(rnd() % 4); m < mm; m++) req[rnd() % rl] = rnd() % 3 ? (char)rnd() : "\r\n: "[rnd() % 4];
        if (rnd() % 4 == 0) rl = rnd() % rl;
        http_req hr;
        int rc = http_parse(req, rl, &hr);
        CHECK(rc <= (int)rl && rc >= -2, "fuzz: http rc %d", rc);
        if (rc > 0) CHECK(strlen(hr.path) < sizeof hr.path && strlen(hr.origin) < sizeof hr.origin, "fuzz: http fields");

        /* JSON: mutated valid message */
        char js[256];
        const char *base = "{\"type\":\"file\",\"name\":\"a\\u00e9.wav\",\"model\":\"tiny.q8.tstt\",\"x\":[1,{\"y\":null}]}";
        size_t jl = strlen(base);
        memcpy(js, base, jl);
        for (int m = 0, mm = 1 + (int)(rnd() % 3); m < mm; m++) js[rnd() % jl] = rnd() % 2 ? (char)rnd() : "{}[]\",:\\u0"[rnd() % 11];
        json_field f[3] = {{"type", 0, "", 0}, {"model", 0, "", 0}, {"name", 0, "", 0}};
        if (json_get_fields(js, jl, f, 3) == 0)
            for (int k = 0; k < 3; k++) CHECK(utf8_valid((const uint8_t *)f[k].str, strlen(f[k].str)), "fuzz: json string not utf-8");

        /* JSON escape of random bytes is always valid UTF-8 without raw control characters */
        uint8_t raw[64];
        size_t nl = rnd() % 64;
        for (size_t i = 0; i < nl; i++) raw[i] = (uint8_t)rnd();
        sbuf b;
        sb_init(&b);
        sb_json_str(&b, (const char *)raw, nl);
        int ctl = 0;
        for (size_t i = 0; i < b.len; i++) ctl |= (uint8_t)b.p[i] < 0x20;
        CHECK(!ctl && utf8_valid((const uint8_t *)b.p, b.len), "fuzz: json escape output");
        sb_free(&b);
    }
    printf("fuzz: %d iterations (ws frames: %d events, %d protocol errors; http; json), no crash\n", iters, events, errors);
}

/* ---------------------------------------------------------------- segdump (parity with segmenter.py) */
static void dump_cb(void *ud, const float *a, long long n, long long s, long long e, const char *reason) {
    (void)a; (void)n; (void)ud;
    printf("final %lld %lld %s\n", s, e, reason);
}
static int segdump(const char *path, long chunk) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); return 1; }
    fseek(f, 0, SEEK_END);
    long bytes = ftell(f);
    fseek(f, 0, SEEK_SET);
    long long n = bytes / 4;
    float *x = (float *)malloc(sizeof(float) * (size_t)(n ? n : 1));
    if (fread(x, 4, (size_t)n, f) != (size_t)n) { fclose(f); return 1; }
    fclose(f);
    seg_params p;
    seg_default_params(&p);
    segmenter *s = seg_new(&p);
    for (long long i = 0; i < n; i += chunk) {
        seg_feed(s, x + i, n - i < chunk ? n - i : chunk, dump_cb, NULL);
        long long cn, cs;
        seg_current(s, &cn, &cs);
        printf("state %d %ld %lld %lld\n", seg_has_speech(s), seg_version(s), cs, cn); /* what a partial would decode */
    }
    seg_flush(s, dump_cb, NULL);
    printf("stats %lld %.6f %.6f\n", seg_total_samples(s), seg_peak_db(s), seg_floor_db(s));
    seg_free(s);
    printf("offline\n");
    seg_offline(&p, x, n, dump_cb, NULL);
    free(x);
    return 0;
}

int main(int argc, char **argv) {
    if (argc == 4 && !strcmp(argv[1], "--segdump")) return segdump(argv[2], atol(argv[3]));
    int iters = 20000;
    if (argc == 3 && !strcmp(argv[1], "--fuzz")) iters = atoi(argv[2]);
    test_sha1();
    test_base64();
    test_http();
    test_frames();
    test_utf8_json();
    test_segmenter();
    fuzz(iters);
    printf("%s: %d checks, %d failed\n", fails ? "FAIL" : "PASS", checks, fails);
    return fails != 0;
}
