#pragma once
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// One row of up to 65535 blocks. Each 16-byte block holds 32 weights:
// byte i holds weight i (low nibble) and i+16 (high), both biased by 8.
// x has 32 signed bytes per block. No scales, zero point correction or bias.
// Align both arrays to 16 bytes for S3 PIE. Other alignments use C.
int32_t xray_dot_q4_s8(const uint8_t *w, const int8_t *x, unsigned blocks);

// Like dsps_dotprod_s16_ansi for len >= 0 and shift in [0,15].
// Natural int16_t alignment. Output wraps, without saturation.
// Returns 0 on success, -1 for unsupported lengths or shifts.
int xray_dot_s16(const int16_t *a, const int16_t *b, int16_t *out,
                 int len, int8_t shift);

#ifdef XRAY_SWEEP
int xray_s16_u1(const int16_t *, const int16_t *, int16_t *, int, int8_t);
int xray_s16_u2(const int16_t *, const int16_t *, int16_t *, int, int8_t);
#define XRAY_HAS_U16 1
int xray_s16_u16(const int16_t *, const int16_t *, int16_t *, int, int8_t);
int xray_s16_u8(const int16_t *, const int16_t *, int16_t *, int, int8_t);
#endif

#ifdef __cplusplus
}
#endif
