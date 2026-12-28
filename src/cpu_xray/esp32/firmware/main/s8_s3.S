// Comparison only. Aligned, already expanded INT8 weights, 32 values/block.
    .text
    .align 4
    .global ref_s8_pie
    .type ref_s8_pie, @function
ref_s8_pie:
    entry   a1, 32
    ee.zero.accx
    loop    a4, .Lend
        ee.vld.128.ip q0, a2, 16
        ee.vld.128.ip q1, a3, 16
        ee.vmulas.s8.accx.ld.ip q2, a2, 16, q0, q1
        ee.vld.128.ip q3, a3, 16
        ee.vmulas.s8.accx q2, q3
.Lend:
    rur.accx_0 a2
    retw.n
    .size ref_s8_pie, .-ref_s8_pie
