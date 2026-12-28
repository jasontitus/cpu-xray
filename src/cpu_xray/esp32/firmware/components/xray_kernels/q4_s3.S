// Xtensa windowed ABI. Called only for aligned, nonempty, whole blocks.
// a2 = weights, a3 = activations, a4 = block count.
#ifdef XRAY_IRAM
    .section .iram1.xray,"ax",@progbits
#else
    .text
#endif
    .align 4
    .global xray_q4_aligned
    .type xray_q4_aligned, @function
xray_q4_aligned:
    entry   a1, 32
    movi    a5, 15
    s32i    a5, a1, 0
    ee.vldbc.8.ip q6, a1, 0
    movi    a5, 8
    s32i    a5, a1, 0
    ee.vldbc.8.ip q7, a1, 0
    movi    a5, 4
    wsr.sar a5
    ee.zero.accx
    // Load block zero once. The last MAC also fetches the next packed
    // block, except in the peeled final iteration. Never load past the row.
    ee.vld.128.ip q0, a2, 16
    addi    a4, a4, -1
    loopnez a4, .Ltail
        ee.vld.128.ip q1, a3, 16
        ee.andq q3, q0, q6
        ee.vsr.32 q4, q0
        ee.vsubs.s8 q3, q3, q7
        ee.andq q4, q4, q6
        ee.vmulas.s8.accx.ld.ip q2, a3, 16, q3, q1
        ee.vsubs.s8 q4, q4, q7
        ee.vmulas.s8.accx.ld.ip q0, a2, 16, q4, q2
.Ltail:
        ee.vld.128.ip q1, a3, 16
        ee.andq q3, q0, q6
        ee.vsr.32 q4, q0
        ee.vsubs.s8 q3, q3, q7
        ee.andq q4, q4, q6
        ee.vmulas.s8.accx.ld.ip q2, a3, 16, q3, q1
        ee.vsubs.s8 q4, q4, q7
        ee.vmulas.s8.accx q4, q2
    rur.accx_0 a2
    retw.n
    .size xray_q4_aligned, .-xray_q4_aligned
