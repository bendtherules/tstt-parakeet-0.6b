/* Minimal HTTP/1.1 + WebSocket (RFC 6455) + JSON helpers for `tstt serve`. Pure C99, no I/O: every function works on
 * memory buffers, so tests/test_serve.c can test (and fuzz) them directly. */
#ifndef TSTT_WS_H
#define TSTT_WS_H
#include <stddef.h>
#include <stdint.h>

/* ---------------------------------------------------------------- SHA-1, base64, handshake */
void ws_sha1(const void *data, size_t n, uint8_t out[20]);
/* Writes 4*ceil(n/3) chars + NUL. Returns the length written (without the NUL). */
size_t ws_base64(const uint8_t *in, size_t n, char *out);
/* Sec-WebSocket-Accept for a Sec-WebSocket-Key. The key must be 24 base64 chars that decode to 16 bytes
 * (RFC 6455 4.2.1); returns -1 otherwise. out: 28 chars + NUL. */
int ws_accept_key(const char *key, char out[29]);

/* ---------------------------------------------------------------- HTTP request head */
#define HTTP_MAX_HEAD 8192
typedef struct {
    char method[16];
    char path[512];   /* request target, query string stripped */
    char host[256];
    char origin[256];
    char upgrade[64];
    char connection[256];
    char key[64];
    char version[16];
    int has_origin, has_host, has_key, has_version, has_upgrade, has_connection;
} http_req;
/* Parse a request head from buf[0..n). Returns the head length (bytes up to and including the blank line) when the
 * head is complete and valid, 0 if more bytes are needed, -1 if malformed (400), -2 if a header value is too long
 * or the head exceeds HTTP_MAX_HEAD (431). A repeated Host / Origin / Sec-WebSocket-Key header is malformed. */
int http_parse(const char *buf, size_t n, http_req *r);
/* 1 if the comma-separated header value contains token (case-insensitive). */
int http_has_token(const char *value, const char *token);

/* ---------------------------------------------------------------- WebSocket frames (server side) */
enum { WS_CONT = 0, WS_TEXT = 1, WS_BINARY = 2, WS_CLOSE = 8, WS_PING = 9, WS_PONG = 10 };
typedef struct {
    int opcode;            /* WS_TEXT / WS_BINARY (complete message), WS_CLOSE, WS_PING, WS_PONG */
    const uint8_t *data;   /* payload (valid until the next ws_feed call; WS_TEXT/BINARY: see ws_take_message) */
    size_t len;
    int close_code;        /* WS_CLOSE: status code from the payload, 1005 if none */
} ws_event;
typedef struct {
    size_t max_text, max_binary;  /* message size limits (whole message, after reassembly) */
    /* frame header being parsed */
    uint8_t hdr[14];
    int hdr_len, hdr_need;
    int fin, opcode, in_payload;
    uint64_t remaining;      /* payload bytes still to read for the current frame */
    uint8_t mask[4];
    uint64_t mask_pos;
    /* control frame payload */
    uint8_t ctrl[125];
    size_t ctrl_len;
    /* data message being reassembled */
    int msg_op;              /* 0: none in progress */
    uint8_t *msg;
    size_t msg_len, msg_cap;
    int ready;               /* a complete message is in msg (returned as an event); cleared on the next feed */
} ws_reader;
void ws_reader_init(ws_reader *r, size_t max_text, size_t max_binary);
void ws_reader_free(ws_reader *r);
/* Feed bytes from the socket. Consumes bytes until one event is complete, the input is exhausted, or a protocol
 * error. Returns the number of bytes consumed. *status: 1 = *ev holds an event, 0 = need more bytes, or a close code
 * for a protocol violation (1002 protocol error, 1007 invalid UTF-8, 1009 too big, 1011 out of memory): the caller
 * should send that close code and drop the connection. Call again with the rest of the input after an event. */
size_t ws_feed(ws_reader *r, const uint8_t *p, size_t n, ws_event *ev, int *status);
/* After a WS_TEXT/WS_BINARY event: take ownership of the message buffer (free() it). Returns NULL for empty. */
uint8_t *ws_take_message(ws_reader *r, size_t *len);
/* Server frame header (unmasked, FIN set). Returns the header length (2, 4 or 10). */
size_t ws_frame_header(uint8_t out[10], int opcode, uint64_t len);

/* ---------------------------------------------------------------- UTF-8 */
int utf8_valid(const uint8_t *s, size_t n);

/* ---------------------------------------------------------------- string builder + JSON */
typedef struct { char *p; size_t len, cap; int oom; } sbuf;
void sb_init(sbuf *b);
void sb_free(sbuf *b);
void sb_put(sbuf *b, const char *s, size_t n);
void sb_puts(sbuf *b, const char *s);
void sb_printf(sbuf *b, const char *fmt, ...);
/* JSON string literal (with quotes). Invalid UTF-8 bytes become U+FFFD, so the output is always valid UTF-8. */
void sb_json_str(sbuf *b, const char *s, size_t n);
/* JSON number: finite doubles with up to `digits` decimals, trailing zeros trimmed; NaN/Inf -> 0. */
void sb_json_num(sbuf *b, double x, int digits);

enum { JF_ABSENT = 0, JF_STRING, JF_NULL, JF_FALSE, JF_OTHER };
typedef struct {
    const char *key;
    int type;          /* JF_* */
    char str[256];     /* JF_STRING: decoded UTF-8 value, truncated at a code point boundary to 255 bytes */
    int truncated;
} json_field;
/* Parse a JSON text that must be an object; fills the requested top-level fields. Returns 0, or -1 if the text is not
 * valid JSON or not an object (nesting deeper than 64 is treated as invalid). Duplicate keys: the last one wins. */
int json_get_fields(const char *s, size_t n, json_field *f, int nf);

#endif
