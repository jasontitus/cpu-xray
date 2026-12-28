// Freestanding Linux user-mode executable. No target sysroot is needed.
#include "fixture.h"
static _Alignas(64) uint8_t a[MAX_N / TILE * A_BYTES + ALIGNMENT];
static _Alignas(64) uint8_t b[MAX_N / TILE * B_BYTES + ALIGNMENT];
static _Alignas(64) uint8_t scratch[MAX_N * SCRATCH + 1];

// The entry of this separate function proves the last call was fully traced.
__attribute__((noinline)) void end_trace(void)
{
    __asm__ volatile("" ::: "memory");
}

__attribute__((noreturn, used)) void guest(void)
{
    fill(a, sizeof(a), 142);
    fill(b, sizeof(b), 231);
    unsigned bad = 0;
    for (unsigned i = 0; i < COUNT(train)+COUNT(holdout); ++i) {
        int held = i >= COUNT(train);
        unsigned j = held ? i - COUNT(train) : i;
        unsigned n = held ? holdout[j] : train[j];
        unsigned param = argument(j, held);
        unsigned offset = held ? ALIGNMENT : 0;
        uint32_t gold = reference(a+offset, b+offset, n, param, 0);
        bad |= kernel(a+offset, b+offset, n, param, SCRATCH ? scratch : 0) != gold;
    }
    end_trace();
#if defined(__aarch64__)
    __asm__ volatile("mov w0, %w0\nmov x8, #93\nsvc #0" :: "r"(bad) : "x0", "x8", "memory");
#else
    __asm__ volatile("syscall" :: "a"(60), "D"(bad) : "rcx", "r11", "memory");
#endif
    __builtin_unreachable();
}

#if defined(__x86_64__)
__asm__(".global _start\n_start:\ncall guest");
#else
__asm__(".global _start\n_start:\nbl guest");
#endif
