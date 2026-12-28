#include "esp_cpu.h"
#include "esp_app_desc.h"
#if CONFIG_IDF_TARGET_ESP32S3 && CONFIG_SPIRAM
#include "esp_heap_caps.h"
#endif
#include "xray_kernels.h"
#include <inttypes.h>
#include <stdio.h>
#include <string.h>

int32_t ref_q4(const uint8_t *, const int8_t *, unsigned);
int ref_s16(const int16_t *, const int16_t *, int16_t *, int, int8_t);
#if CONFIG_IDF_TARGET_ESP32S3
int32_t ref_s8_pie(const int8_t *, const int8_t *, unsigned);
#endif

enum { N = 1024, REPS = 16 };
static _Alignas(16) uint8_t w[N/2 + 16];
static _Alignas(16) int8_t x[N + 16], expanded[N];
static _Alignas(16) int16_t a[N + 1], b[N + 1];
static volatile int32_t sink;
static unsigned checks;

static uint32_t random_word(void)
{
    static uint32_t state = 721;
    state = 1664525u * state + 1013904223u;
    return state;
}

static void fill(void)
{
    for (unsigned i = 0; i < sizeof(w); ++i)
        w[i] = random_word() >> 24;
    for (unsigned i = 0; i < sizeof(x); ++i)
        x[i] = random_word() >> 24;
    for (int i = 0; i <= N; ++i) {
        a[i] = random_word() >> 16;
        b[i] = random_word() >> 16;
    }
    for (int i = 0; i < N; ++i) {
        int pair = w[(i / 32) * 16 + i % 16];
        expanded[i] = ((pair >> ((i & 16) ? 4 : 0)) & 15) - 8;
    }
}

// Entry PC delimits each single-call sample in QEMU's filtered trace.
__attribute__((noipa)) void xray_marker(void)
{
    __asm__ volatile ("" ::: "memory");
}

#define CHECK(actual, expected) do { \
    int32_t got = (actual), want = (expected); \
    ++checks; \
    if (got != want) { \
        printf("XRAY_FAIL line=%d check=%u got=%"PRId32" want=%"PRId32"\n", \
               __LINE__, checks, got, want); \
        return 0; \
    } \
} while (0)

typedef int (*dot_fn)(const int16_t *, const int16_t *, int16_t *, int, int8_t);
static const dot_fn candidates[] = {
    xray_dot_s16,
#ifdef XRAY_SWEEP
    xray_s16_u1, xray_s16_u2, xray_s16_u8, xray_s16_u16,
#endif
};
#define COUNT(arr) (sizeof(arr) / sizeof((arr)[0]))

static int validate(void)
{
    static const int lengths[] = {0,1,2,3,4,5,7,8,15,16,17,31,32,33,127,257,1023,N};
    int16_t out, gold;
    fill();
    static const int sizes[] = {32, 256, N};
    for (unsigned i = 0; i < COUNT(sizes); ++i) {
        int n = sizes[i];
        xray_marker();
        int32_t dot = ref_q4(w, x, n / 32);
        CHECK(xray_dot_q4_s8(w, x, n / 32), dot);
#if CONFIG_IDF_TARGET_ESP32S3
        CHECK(ref_s8_pie(expanded, x, n / 32), dot);
#endif
        ref_s16(a, b, &gold, n, 0);
        for (unsigned j = 0; j < COUNT(candidates); ++j) {
            CHECK(candidates[j](a, b, &out, n, 0), 0);
            CHECK(out, gold);
        }
    }
    xray_marker();
    puts("XRAY_TRACED");

    CHECK(xray_dot_s16(a, b, &out, -1, 0), -1);
    CHECK(xray_dot_s16(a, b, &out, 1, -1), -1);
    CHECK(xray_dot_s16(a, b, &out, 1, 16), -1);

    // All byte encodings and activation extremes, with lane-varying input.
    for (int pair = 0; pair < 256; ++pair) {
        memset(w, pair, 16);
        x[0] = INT8_MIN;
        x[31] = INT8_MAX;
        CHECK(xray_dot_q4_s8(w, x, 1), ref_q4(w, x, 1));
    }
    for (int pass = 0; pass < 4; ++pass) {
        fill();
        if (pass < 2) {
            memset(w, pass ? 255 : 0, sizeof(w));
            memset(x, 128, sizeof(x));
            for (int i = 0; i <= N; ++i) {
                a[i] = INT16_MIN;
                b[i] = pass ? INT16_MAX : INT16_MIN;
            }
        }
        for (unsigned k = 0; k <= N/32; ++k) {
            CHECK(xray_dot_q4_s8(w, x, k), ref_q4(w, x, k));
            CHECK(xray_dot_q4_s8(w + 1, x, k), ref_q4(w + 1, x, k));
            CHECK(xray_dot_q4_s8(w, x + 3, k), ref_q4(w, x + 3, k));
        }
        for (unsigned i = 0; i < COUNT(lengths); ++i) {
            for (int shift = 0; shift <= 15; ++shift) {
                ref_s16(a + 1, b, &gold, lengths[i], shift);
                for (unsigned j = 0; j < COUNT(candidates); ++j) {
                    out = (int16_t)~gold;
                    CHECK(candidates[j](a + 1, b, &out, lengths[i], shift), 0);
                    CHECK(out, gold);
                }
            }
        }
    }
    printf("XRAY_PASS checks=%u\n", checks);
    return 1;
}

// On-board cycles only. Use identical call boundaries, warm up, then ABBA.
// Keep the counter and sink overhead in both sides of each measurement.
static int32_t q4_c(void) { return ref_q4(w, x, N/32); }
static int32_t q4_opt(void) { return xray_dot_q4_s8(w, x, N/32); }
#if CONFIG_IDF_TARGET_ESP32S3
static int32_t s8_pie(void) { return ref_s8_pie(expanded, x, N/32); }
#endif
static int32_t dsp_c(void) { int16_t y; ref_s16(a, b, &y, N, 0); return y; }
#define DSP_WRAPPER(name, function) \
    static int32_t name(void) { int16_t y; function(a, b, &y, N, 0); return y; }
DSP_WRAPPER(dsp_opt, xray_dot_s16)
#ifdef XRAY_SWEEP
DSP_WRAPPER(dsp1, xray_s16_u1)
DSP_WRAPPER(dsp2, xray_s16_u2)
DSP_WRAPPER(dsp8, xray_s16_u8)
DSP_WRAPPER(dsp16, xray_s16_u16)
#endif

typedef int32_t (*kernel)(void);

static uint32_t measure(kernel f, int reps)
{
    uint32_t start = esp_cpu_get_cycle_count();
    for (int i = 0; i < reps; ++i)
        sink = f();
    return esp_cpu_get_cycle_count() - start;
}

static void report(const char *label, kernel base, kernel opt, int reps)
{
    measure(base, reps);
    measure(opt, reps);
    for (int round = 0; round < 9; ++round) {
        // Alternate the order of A/A controls and paired A/B batches.
        for (int batch = 0; batch < 2; ++batch) {
            int control = (round + batch) & 1;
            kernel middle = control ? base : opt;
            uint32_t a1 = measure(base, reps);
            uint32_t b1 = measure(middle, reps);
            uint32_t b2 = measure(middle, reps);
            uint32_t a2 = measure(base, reps);
            printf("%s %s n=%d reps=%d %"PRIu32" %"PRIu32" %"PRIu32" %"PRIu32"\n",
                   control ? "AAAA" : "ABBA", label, N, reps, a1, b1, b2, a2);
        }
    }
}

#if CONFIG_IDF_TARGET_ESP32S3 && CONFIG_SPIRAM
// Two representations of the same 128 x 1024 matrix, with x in internal RAM.
enum { ROWS = 128 };
static uint8_t *packed;
static int8_t *unpacked;
static int32_t y4[ROWS], y8[ROWS];

static int32_t gemv4(void)
{
    for (int r = 0; r < ROWS; ++r)
        y4[r] = xray_dot_q4_s8(packed + r * (N / 2), x, N / 32);
    return y4[0];
}

static int32_t gemv8(void)
{
    for (int r = 0; r < ROWS; ++r)
        y8[r] = ref_s8_pie(unpacked + r * N, x, N / 32);
    return y8[0];
}

static int compare_psram(void)
{
    packed = heap_caps_aligned_alloc(16, ROWS * N / 2, MALLOC_CAP_SPIRAM);
    unpacked = heap_caps_aligned_alloc(16, ROWS * N, MALLOC_CAP_SPIRAM);
    int ok = 0;
    if (!packed || !unpacked) {
        puts("XRAY_FAIL PSRAM allocation");
        goto done;
    }
    for (int r = 0; r < ROWS; ++r) {
        fill();
        memcpy(packed + r * (N / 2), w, N / 2);
        memcpy(unpacked + r * N, expanded, N);
    }
    gemv4();
    gemv8();
    for (int r = 0; r < ROWS; ++r) {
        int32_t expected = ref_q4(packed + r * (N / 2), x, N / 32);
        if (y4[r] != expected || y8[r] != expected) {
            printf("XRAY_FAIL PSRAM row=%d\n", r);
            goto done;
        }
    }
    printf("XRAY_PSRAM rows=%d\n", ROWS);
    report("psram_s8/psram_q4", gemv8, gemv4, 1);
    ok = 1;
done:
    heap_caps_free(packed);
    heap_caps_free(unpacked);
    return ok;
}
#endif

void app_main(void)
{
    const esp_app_desc_t *app = esp_app_get_description();
    printf("XRAY_ELF %s ", CONFIG_IDF_TARGET);
    for (int i = 0; i < 32; ++i)
        printf("%02x", app->app_elf_sha256[i]);
    putchar('\n');
    if (!validate()) return;
    fill();
    report("q4_c/q4_opt", q4_c, q4_opt, REPS);
    report("s16_c/s16_opt", dsp_c, dsp_opt, REPS);
#ifdef XRAY_SWEEP
    report("s16_c/u1", dsp_c, dsp1, REPS);
    report("s16_c/u2", dsp_c, dsp2, REPS);
    report("s16_c/u8", dsp_c, dsp8, REPS);
    report("s16_c/u16", dsp_c, dsp16, REPS);
#endif
#if CONFIG_IDF_TARGET_ESP32S3
    report("s8_pie/q4_opt", s8_pie, q4_opt, REPS);
#endif
#if CONFIG_IDF_TARGET_ESP32S3 && CONFIG_SPIRAM
    if (!compare_psram()) return;
#endif
    puts("XRAY_DONE");
}
