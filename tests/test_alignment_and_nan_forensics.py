"""Regression tests for LLVM-IR over-aligned SIMD/word cast forensics, `-ffast-math` NaN-swallow detection,
and sub-16B unaligned / 2-pass `0xA5`/`0x5A` output-poison / read-only input-mutation canaries in `cpu-xray`.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from typing import Any
import unittest

from cpu_xray.c_harness import run_c_api_harness
from cpu_xray.cost_model import _render_static_evidence, evaluate_cpu_cost
from cpu_xray.cpu_profiles import resolve_cpu_profile
from cpu_xray.diff_tester import run_differential_micro_fuzz
from cpu_xray.ir_asm_analyzer import StaticCodeProfile, analyze_ir_function, analyze_source_function


REPO_ROOT = Path(__file__).resolve().parents[1]
CLI_SCRIPT = REPO_ROOT / "scripts" / "cpu-xray"


class TestIRAlignmentAndNaNForensics(unittest.TestCase):
    def test_synthetic_ir_overaligned_load_and_store_vs_cfg_guard(self) -> None:
        bad_ir = """
define i32 @bad_vec_sum(ptr readonly %p, ptr %out, i64 %n) {
entry:
  %gep = getelementptr inbounds i8, ptr %p, i64 4
  %v = load <4 x i32>, ptr %gep, align 16
  store <4 x i32> %v, ptr %out, align 16
  %e = extractelement <4 x i32> %v, i32 0
  ret i32 %e
}
"""
        info = analyze_ir_function(bad_ir, "bad_vec_sum", c_param_aligns={0: 1, 1: 4})
        self.assertTrue(info["found"])
        oa = info["unaligned_vec_accesses"]
        self.assertEqual(len(oa), 2)
        by_param = {item["parameter"]: item for item in oa}
        self.assertEqual(by_param["p"]["op"], "load")
        self.assertEqual(by_param["p"]["required_align"], 16)
        self.assertEqual(by_param["p"]["declared_elem_bytes"], 1)
        self.assertEqual(by_param["out"]["op"], "store")
        self.assertEqual(by_param["out"]["required_align"], 16)
        self.assertEqual(by_param["out"]["declared_elem_bytes"], 4)

    def test_synthetic_ir_dominating_alignment_guard_clears_warning_while_insufficient_mask_flags(self) -> None:
        guarded_ir = """
define i32 @guarded_vec_sum(ptr align 1 %p) {
entry:
  %ip = ptrtoint ptr %p to i64
  %rem = and i64 %ip, 15
  %ok = icmp eq i64 %rem, 0
  br i1 %ok, label %fast, label %slow

fast:
  %v = load <4 x i32>, ptr %p, align 16
  %e = extractelement <4 x i32> %v, i32 0
  ret i32 %e

slow:
  %v_u = load <4 x i32>, ptr %p, align 1
  %e_u = extractelement <4 x i32> %v_u, i32 0
  ret i32 %e_u
}
"""
        info_ok = analyze_ir_function(guarded_ir, "guarded_vec_sum")
        self.assertEqual(info_ok["unaligned_vec_accesses"], [])

        # Mask `& 3 == 0` only proves 4B alignment, NOT 16B alignment -> must still flag!
        weak_guard_ir = guarded_ir.replace("and i64 %ip, 15", "and i64 %ip, 3")
        info_weak = analyze_ir_function(weak_guard_ir, "guarded_vec_sum")
        self.assertEqual(len(info_weak["unaligned_vec_accesses"]), 1)
        self.assertEqual(info_weak["unaligned_vec_accesses"][0]["required_align"], 16)

        # Unguarded `ptrtoint -> add -> inttoptr` bypass must still trace back to `%p` and flag!
        inttoptr_bypass_ir = """
define i32 @bypass_ptr(ptr align 1 %p) {
entry:
  %ip = ptrtoint ptr %p to i64
  %ip2 = add i64 %ip, 16
  %q = inttoptr i64 %ip2 to ptr
  %v = load <4 x i32>, ptr %q, align 16
  %e = extractelement <4 x i32> %v, i32 0
  ret i32 %e
}
"""
        info_bypass = analyze_ir_function(inttoptr_bypass_ir, "bypass_ptr")
        self.assertEqual(len(info_bypass["unaligned_vec_accesses"]), 1)
        self.assertEqual(info_bypass["unaligned_vec_accesses"][0]["parameter"], "p")

        # Page-safe `and i64 %ip, -16` -> `inttoptr` (`strlen`/`memchr` idiom) clears low 4 bits -> safe!
        page_safe_ir = """
define i32 @page_safe_ptr(ptr align 1 %p) {
entry:
  %ip = ptrtoint ptr %p to i64, !dbg !10
  %al = and i64 %ip, -16, !dbg !11
  %q = inttoptr i64 %al to ptr, !dbg !12
  %v = load <4 x i32>, ptr %q, align 16, !dbg !13
  %e = extractelement <4 x i32> %v, i32 0
  ret i32 %e
}
"""
        self.assertEqual(analyze_ir_function(page_safe_ir, "page_safe_ptr")["unaligned_vec_accesses"], [])

        # Adversarial `(p - q) & 15 == 0` does NOT prove `p` is 16B-aligned (`p=0x1001, q=0x2001`) -> must flag!
        diff_guard_ir = """
define i32 @diff_guard_bad(ptr align 1 %p, ptr align 1 %q) {
entry:
  %ip = ptrtoint ptr %p to i64
  %iq = ptrtoint ptr %q to i64
  %d = sub i64 %ip, %iq
  %rem = and i64 %d, 15
  %ok = icmp eq i64 %rem, 0
  br i1 %ok, label %fast, label %slow
fast:
  %v = load <4 x i32>, ptr %p, align 16
  %e = extractelement <4 x i32> %v, i32 0
  ret i32 %e
slow:
  ret i32 0
}
"""
        self.assertEqual(len(analyze_ir_function(diff_guard_ir, "diff_guard_bad")["unaligned_vec_accesses"]), 1)

        # Base alignment `(p & 15) == 0` does NOT guard `p + 4` (`align 16` at constant +4B offset) -> must flag!
        const_off_bad_ir = """
define i32 @const_off_bad(ptr align 1 %p) {
entry:
  %ip = ptrtoint ptr %p to i64
  %rem = and i64 %ip, 15
  %ok = icmp eq i64 %rem, 0
  br i1 %ok, label %fast, label %slow
fast:
  %p4 = getelementptr inbounds i8, ptr %p, i64 4
  %v = load <4 x i32>, ptr %p4, align 16
  %e = extractelement <4 x i32> %v, i32 0
  ret i32 %e
slow:
  ret i32 0
}
"""
        self.assertEqual(len(analyze_ir_function(const_off_bad_ir, "const_off_bad")["unaligned_vec_accesses"]), 1)

    def test_synthetic_ir_struct_gep_does_not_confuse_struct_type_with_base_register(self) -> None:
        struct_gep_ir = """
%struct.Header = type { i32, i32 }
define i32 @struct_gep_bad(ptr align 4 %hdr) {
entry:
  %p2 = getelementptr inbounds %struct.Header, ptr %hdr, i64 1
  %v = load <4 x i32>, ptr %p2, align 16
  %e = extractelement <4 x i32> %v, i32 0
  ret i32 %e
}
"""
        info = analyze_ir_function(struct_gep_ir, "struct_gep_bad")
        self.assertEqual(len(info["unaligned_vec_accesses"]), 1)
        self.assertEqual(info["unaligned_vec_accesses"][0]["parameter"], "hdr")

    def test_synthetic_ir_nan_swallow_per_operand_and_fast_fcmp_rejection(self) -> None:
        # `fcmp fast uno` is folded to `false` by backend under `-ffast-math` -> MUST NOT count as a NaN guard!
        fast_fcmp_ir = """
declare float @llvm.maxnum.f32(float, float)
define float @bad_fast_fcmp(float %x) {
entry:
  %nan = fcmp fast uno float %x, 0.0
  %m = call fast float @llvm.maxnum.f32(float %x, float 0.0)
  %r = select i1 %nan, float %x, float %m
  ret float %r
}
"""
        self.assertEqual(analyze_ir_function(fast_fcmp_ir, "bad_fast_fcmp")["nan_swallow_ops"], ["fmax"])

        # Non-`nnan`/`fast` `fcmp uno` (emitted by `__builtin_isnan`) on `%x` -> safe!
        safe_fcmp_ir = fast_fcmp_ir.replace("fcmp fast uno", "fcmp uno")
        self.assertEqual(analyze_ir_function(safe_fcmp_ir, "bad_fast_fcmp")["nan_swallow_ops"], [])

        # Cross-variable NaN check: `isnan(%a)` does NOT guard `maxnum(%b, 0.0)`!
        cross_var_ir = """
declare float @llvm.maxnum.f32(float, float)
define float @cross_var(float %a, float %b) {
entry:
  %nan_a = fcmp uno float %a, 0.0
  %m = call float @llvm.maxnum.f32(float %b, float 0.0)
  %r = select i1 %nan_a, float %a, float %m
  ret float %r
}
"""
        self.assertEqual(analyze_ir_function(cross_var_ir, "cross_var")["nan_swallow_ops"], ["fmax"])

        # `@llvm.is.fpclass` with `516` (`isinf`, bits 0..1 == 0) does NOT guard NaNs, whereas mask `3` (`isnan`) DOES!
        fpclass_inf_ir = """
declare i1 @llvm.is.fpclass.f32(float, i32)
declare float @llvm.maxnum.f32(float, float)
define float @isinf_not_isnan(float %x) {
entry:
  %inf = call i1 @llvm.is.fpclass.f32(float %x, i32 516)
  %m = call float @llvm.maxnum.f32(float %x, float 0.0)
  %r = select i1 %inf, float %x, float %m
  ret float %r
}
"""
        self.assertEqual(analyze_ir_function(fpclass_inf_ir, "isinf_not_isnan")["nan_swallow_ops"], ["fmax"])
        fpclass_nan_ir = fpclass_inf_ir.replace("i32 516", "i32 3")
        self.assertEqual(analyze_ir_function(fpclass_nan_ir, "isinf_not_isnan")["nan_swallow_ops"], [])

        # Vectorized scalar splat (`insertelement` into `poison` + `shufflevector`) preserves `nan_checked`,
        # whereas 2-input `shufflevector` with an unchecked 2nd vector must NOT suppress `nan_swallow_ops`!
        splat_ok_ir = """
declare <4 x float> @llvm.maxnum.v4f32(<4 x float>, <4 x float>)
define <4 x float> @splat_checked(<4 x float> %v, float %th) {
entry:
  %vn = fcmp uno <4 x float> %v, zeroinitializer
  %tn = fcmp uno float %th, 0.0
  %ins = insertelement <4 x float> poison, float %th, i64 0
  %sp = shufflevector <4 x float> %ins, <4 x float> poison, <4 x i32> zeroinitializer
  %m = call <4 x float> @llvm.maxnum.v4f32(<4 x float> %v, <4 x float> %sp)
  ret <4 x float> %m
}
"""
        self.assertEqual(analyze_ir_function(splat_ok_ir, "splat_checked")["nan_swallow_ops"], [])

        shuf_unchecked_ir = """
declare <4 x float> @llvm.maxnum.v4f32(<4 x float>, <4 x float>)
define <4 x float> @shuf_unchecked(<4 x float> %v_ok, <4 x float> %v_bad) {
entry:
  %vn = fcmp uno <4 x float> %v_ok, zeroinitializer
  %mix = shufflevector <4 x float> %v_ok, <4 x float> %v_bad, <4 x i32> <i32 0, i32 4, i32 1, i32 5>
  %m = call <4 x float> @llvm.maxnum.v4f32(<4 x float> %mix, <4 x float> zeroinitializer)
  ret <4 x float> %m
}
"""
        self.assertEqual(analyze_ir_function(shuf_unchecked_ir, "shuf_unchecked")["nan_swallow_ops"], ["fmax"])

    def test_strictest_alignment_is_reported_first(self) -> None:
        # Clang 18 emits the vectorized loads (align 4) before the remainder's align 16 load.
        ir = """
define void @f(ptr noundef %p) {
entry:
  %a = load <32 x i32>, ptr %p, align 4
  %b = load <4 x i32>, ptr %p, align 16
  ret void
}
"""
        found = analyze_ir_function(ir, "f", c_param_aligns={0: 1})["unaligned_vec_accesses"]
        self.assertEqual([u["required_align"] for u in found], [16, 4])

    def test_report_line_shows_every_parameter(self) -> None:
        ir = """
define void @f(ptr noundef %q, ptr noundef %p) {
entry:
  %a = load i64, ptr %q, align 8
  %b = load <2 x i32>, ptr %p, align 4
  %c = load <4 x i32>, ptr %p, align 16
  %d = load <2 x i64>, ptr %p, align 16
  %e = load <8 x i16>, ptr %p, align 16
  %g = load <4 x float>, ptr %p, align 16
  ret void
}
"""
        found = analyze_ir_function(ir, "f", c_param_aligns={0: 1, 1: 1})["unaligned_vec_accesses"]
        self.assertEqual([u["required_align"] for u in found], [16, 16, 16, 16, 8, 4])
        cpu = resolve_cpu_profile("intel_tigerlake")
        profile = StaticCodeProfile(function_name="f", matched_symbol="f", compile_backend="clang", isa=cpu.isa,
                                    unaligned_vec_accesses=found)
        line = next(x for x in _render_static_evidence(profile) if "Overaligned Vector Accesses" in x)
        self.assertLess(line.index("p:load(<4 x i32>, align=16 > 1B)"), line.index("q:load(i64, align=8 > 1B)"))
        self.assertIn("(+2 more)", line)
        self.assertNotIn("align=4", line)

    def _aligns(self, signature: str, body: str, **hints: Any) -> list[int]:
        ir = f"define void @f({signature}) {{\nentry:\n{body}\n}}\n"
        info = analyze_ir_function(ir, "f", c_param_aligns={0: 1, 1: 1, **hints.get("hints", {})})
        self.assertTrue(info["found"])
        return [u["required_align"] for u in info["unaligned_vec_accesses"]]

    def test_guard_on_combined_pointers(self) -> None:
        body = """  %a = ptrtoint ptr %p to i64
  %b = ptrtoint ptr %q to i64
  %o = OP i64 %b, %a
  %m = and i64 %o, MASK
  %c = icmp eq i64 %m, 0
  br i1 %c, label %yes, label %no
yes:
  %v = load <4 x i32>, ptr %p, align 16
  %w = load <2 x i64>, ptr %q, align 16
  br label %no
no:
  ret void"""
        for op, mask, expected in (("or", "15", []), ("or disjoint", "15", []), ("or", "7", [16, 16]),
                                   ("xor", "15", [16, 16]), ("add", "15", [16, 16])):
            with self.subTest(op=op, mask=mask):
                text = body.replace("OP", op).replace("MASK", mask)
                self.assertEqual(self._aligns("ptr %p, ptr %q", text), expected)

    def test_assumed_alignment_is_a_guard_only_where_it_holds(self) -> None:
        load = "  %v = load <4 x i32>, ptr %p, align 16\n"
        assume = '  call void @llvm.assume(i1 true) [ "align"(ptr %p, i64 {}) ]\n'
        self.assertEqual(self._aligns("ptr %p", assume.format(16) + load + "  ret void"), [])
        self.assertEqual(self._aligns("ptr %p", assume.format("16, i64 0") + load + "  ret void"), [])
        self.assertEqual(self._aligns("ptr %p", assume.format(4) + load + "  ret void"), [16])
        self.assertEqual(self._aligns("ptr %p", assume.format("16, i64 4") + load + "  ret void"), [16])
        one_arm = "  br i1 %k, label %yes, label %no\nyes:\n" + assume.format(16) + "  br label %no\nno:\n" + load
        self.assertEqual(self._aligns("ptr %p, i1 %k", one_arm + "  ret void"), [16])

    def test_vector_load_narrowed_to_one_lane(self) -> None:
        body = "  %v = load {}, ptr %p, align {}\n  ret void"
        self.assertEqual(self._aligns("ptr %p", body.format("i32", 16)), [16])
        self.assertEqual(self._aligns("ptr %p", body.format("float", 16), hints={0: 4}), [16])
        self.assertEqual(self._aligns("ptr %p", body.format("i32", 4)), [])
        # Unknown element type: may be a field of an over-aligned struct.
        self.assertEqual(self._aligns("ptr %p", body.format("i32", 16), hints={0: None}), [])

    def test_hidden_return_pointer_does_not_shift_names(self) -> None:
        ir = """
define void @f(ptr sret(%struct.Big) align 8 %0, ptr noundef %1, ptr noundef %2) {
  %4 = load <4 x i32>, ptr %1, align 16
  ret void
}
"""
        found = analyze_ir_function(ir, "f", c_param_aligns={0: 1, 1: 1})["unaligned_vec_accesses"]
        self.assertEqual([u["parameter"] for u in found], ["arg0"])

    @unittest.skipUnless(shutil.which("clang"), "clang required")
    def test_live_clang_overaligned_vec_cast_and_ffast_math_nan_swallow(self) -> None:
        c_src = """
#include <stdint.h>
#include <stddef.h>
#include <string.h>

typedef uint32_t u32x4 __attribute__((vector_size(16)));

uint32_t overaligned_cast_c(const uint8_t *p, size_t n) {
    uint32_t acc = 0;
    for (size_t i = 0; i + 16 <= n; i += 16) {
        u32x4 v = *(const u32x4 *)(p + i);
        acc += v[0] + v[1] + v[2] + v[3];
    }
    return acc;
}

uint32_t safe_memcpy_vec_c(const uint8_t *p, size_t n) {
    uint32_t acc = 0;
    for (size_t i = 0; i + 16 <= n; i += 16) {
        u32x4 v;
        memcpy(&v, p + i, sizeof(v));
        acc += v[0] + v[1] + v[2] + v[3];
    }
    return acc;
}

uint32_t runtime_align_guarded_vec_c(const uint8_t *p, size_t n) {
    if (n >= 16 && (((uintptr_t)p & 15u) == 0)) {
        uint32_t acc = 0;
        for (size_t i = 0; i + 16 <= n; i += 16) {
            u32x4 v = *(const u32x4 *)(p + i);
            acc += v[0] + v[1] + v[2] + v[3];
        }
        return acc;
    }
    uint32_t s = 0;
    for (size_t i = 0; i < n; i++) s += p[i];
    return s;
}

typedef struct { uint64_t total; int a; int b; } CtxStruct;
uint64_t struct_ptr_access_ok(const CtxStruct *ctx) {
    return ctx->total + (uint64_t)ctx->b;
}

void fast_math_relu_bad(const float *x, float *y, size_t n) {
    for (size_t i = 0; i < n; i++) {
        float v = x[i];
        y[i] = (v != v) ? v : __builtin_fmaxf(v, 0.0f);
    }
}

void fast_math_relu_safe(const float *x, float *y, size_t n) {
    for (size_t i = 0; i < n; i++) {
        float v = x[i];
        y[i] = __builtin_isnan(v) ? v : __builtin_fmaxf(v, 0.0f);
    }
}
"""
        with tempfile.TemporaryDirectory() as tmpd:
            f_c = Path(tmpd) / "kernels.c"
            f_c.write_text(c_src, encoding="utf-8")

            p_bad = analyze_source_function(f_c, "overaligned_cast_c", cpu="local")
            self.assertTrue(p_bad.available, p_bad.unavailable_reason)
            self.assertTrue(p_bad.unaligned_vec_accesses)
            self.assertEqual(p_bad.unaligned_vec_accesses[0]["required_align"], 16)
            self.assertEqual(p_bad.unaligned_vec_accesses[0]["declared_elem_bytes"], 1)

            p_safe = analyze_source_function(f_c, "safe_memcpy_vec_c", cpu="local")
            self.assertTrue(p_safe.available, p_safe.unavailable_reason)
            self.assertEqual(p_safe.unaligned_vec_accesses, [])

            # Real Clang `-O3 -gline-tables-only` `!dbg` + `SimplifyCFG` `select i1` compound guard must clear warning!
            p_guarded = analyze_source_function(f_c, "runtime_align_guarded_vec_c", cpu="local")
            self.assertTrue(p_guarded.available, p_guarded.unavailable_reason)
            self.assertEqual(p_guarded.unaligned_vec_accesses, [])

            # Ordinary struct pointer with 8B + 4B fields must NEVER trigger `OVERALIGNED_SLICE_VEC_CAST`!
            p_struct = analyze_source_function(f_c, "struct_ptr_access_ok", cpu="local")
            self.assertTrue(p_struct.available, p_struct.unavailable_reason)
            self.assertEqual(p_struct.unaligned_vec_accesses, [])

            p_nan_bad = analyze_source_function(f_c, "fast_math_relu_bad", cpu="local", extra_cflags=["-ffast-math"])
            self.assertTrue(p_nan_bad.available, p_nan_bad.unavailable_reason)
            self.assertEqual(p_nan_bad.unaligned_vec_accesses, [])
            self.assertIn("fmax", p_nan_bad.nan_swallow_ops)

            p_nan_safe = analyze_source_function(f_c, "fast_math_relu_safe", cpu="local", extra_cflags=["-ffast-math"])
            self.assertTrue(p_nan_safe.available, p_nan_safe.unavailable_reason)
            self.assertEqual(p_nan_safe.nan_swallow_ops, [])

            cpu = resolve_cpu_profile("local")
            est_bad = evaluate_cpu_cost(p_bad, cpu)
            self.assertTrue(any(fl.startswith("OVERALIGNED_SLICE_VEC_CAST(") for fl in est_bad.bottleneck_flags))
            est_nan = evaluate_cpu_cost(p_nan_bad, cpu)
            self.assertTrue(any(fl.startswith("NAN_SWALLOW_INTRINSIC(") for fl in est_nan.bottleneck_flags))
            ev_text = "\n".join(_render_static_evidence(StaticCodeProfile(
                function_name="demo", matched_symbol="demo", compile_backend="clang", isa=cpu.isa,
                unaligned_vec_accesses=p_bad.unaligned_vec_accesses,
                nan_swallow_ops=p_nan_bad.nan_swallow_ops,
            )))
            self.assertIn("Overaligned Vector Accesses:", ev_text)
            self.assertIn("NaN-Absorbing Intrinsics:", ev_text)

    @unittest.skipUnless(shutil.which("rustc"), "rustc required")
    def test_live_rustc_slice_and_raw_ptr_overaligned_cast_vs_read_unaligned(self) -> None:
        rs_src = """
pub fn bad_slice_u128(inp: &[u8]) -> u128 {
    if inp.len() < 16 { return 0; }
    unsafe { *(inp.as_ptr() as *const u128) }
}

pub fn safe_slice_u128(inp: &[u8]) -> u128 {
    if inp.len() < 16 { return 0; }
    unsafe { (inp.as_ptr() as *const u128).read_unaligned() }
}

pub unsafe fn bad_raw_u8_to_u128(p: *const u8, n: usize) -> u128 {
    if n < 16 { return 0; }
    *(p as *const u128)
}

pub unsafe fn ok_raw_u128(p: *const u128) -> u128 {
    *p
}
"""
        with tempfile.TemporaryDirectory() as tmpd:
            f_rs = Path(tmpd) / "lib.rs"
            f_rs.write_text(rs_src, encoding="utf-8")

            p_bad_s = analyze_source_function(f_rs, "bad_slice_u128", cpu="local")
            if not p_bad_s.available and "demangled" in (p_bad_s.unavailable_reason or ""):
                self.skipTest(p_bad_s.unavailable_reason)
            self.assertTrue(p_bad_s.available, p_bad_s.unavailable_reason)
            self.assertEqual(len(p_bad_s.unaligned_vec_accesses), 1)
            self.assertEqual(p_bad_s.unaligned_vec_accesses[0]["declared_elem_bytes"], 1)

            p_safe_s = analyze_source_function(f_rs, "safe_slice_u128", cpu="local")
            self.assertTrue(p_safe_s.available, p_safe_s.unavailable_reason)
            self.assertEqual(p_safe_s.unaligned_vec_accesses, [])

            p_bad_raw = analyze_source_function(f_rs, "bad_raw_u8_to_u128", cpu="local")
            self.assertTrue(p_bad_raw.available, p_bad_raw.unavailable_reason)
            self.assertEqual(len(p_bad_raw.unaligned_vec_accesses), 1)

            p_ok_raw = analyze_source_function(f_rs, "ok_raw_u128", cpu="local")
            self.assertTrue(p_ok_raw.available, p_ok_raw.unavailable_reason)
            self.assertEqual(p_ok_raw.unaligned_vec_accesses, [])

            # Even when `num_loops == 0` / `straight_line_fallback`, `evaluate_cpu_cost` must surface safety flags first!
            cpu = resolve_cpu_profile("local")
            est_sl = evaluate_cpu_cost(p_bad_s, cpu)
            self.assertTrue(est_sl.bottleneck_flags[0].startswith("OVERALIGNED_SLICE_VEC_CAST("), est_sl.bottleneck_flags)


class TestUnalignedAndPoisonCanaries(unittest.TestCase):
    @unittest.skipUnless(shutil.which("clang"), "clang required")
    def test_c_diff_tester_catches_unaligned_slice_unwritten_poison_and_input_mutation(self) -> None:
        base_c = """
#include <stdint.h>
#include <stddef.h>
size_t xor_copy(const uint8_t *inp, size_t n, uint8_t *out) {
    for (size_t i = 0; i < n; i++) out[i] = inp[i] ^ 0x5Au;
    return n;
}
"""
        # Bug 1: Silently masks `inp` pointer down to 16B boundary when `n >= 16` -> passes 16B-aligned, fails sub-16B offset!
        unaligned_bug_c = """
#include <stdint.h>
#include <stddef.h>
size_t xor_copy(const uint8_t *inp, size_t n, uint8_t *out) {
    const uint8_t *p = (n >= 16 && (((uintptr_t)inp & 15u) != 0))
        ? (const uint8_t *)((uintptr_t)inp & ~(uintptr_t)15u)
        : inp;
    for (size_t i = 0; i < n; i++) out[i] = p[i] ^ 0x5Au;
    return n;
}
"""
        # Bug 2: Leaves `out[n - 1]` unwritten when `out` is unaligned (depends on pre-filled `0xA5` vs `0x5A` poison)!
        poison_bug_c = """
#include <stdint.h>
#include <stddef.h>
size_t xor_copy(const uint8_t *inp, size_t n, uint8_t *out) {
    size_t lim = (n >= 16 && (((uintptr_t)out & 15u) != 0)) ? (n - 1) : n;
    for (size_t i = 0; i < lim; i++) out[i] = inp[i] ^ 0x5Au;
    return n;
}
"""
        # Bug 3: Mutates `const uint8_t *inp` in place!
        mutate_bug_c = """
#include <stdint.h>
#include <stddef.h>
size_t xor_copy(const uint8_t *inp, size_t n, uint8_t *out) {
    for (size_t i = 0; i < n; i++) out[i] = inp[i] ^ 0x5Au;
    if (n > 0) ((uint8_t *)inp)[0] ^= 0xFFu;
    return n;
}
"""
        with tempfile.TemporaryDirectory() as tmpd:
            td = Path(tmpd)
            f_base = td / "base.c"
            f_unaligned = td / "unaligned_bug.c"
            f_poison = td / "poison_bug.c"
            f_mutate = td / "mutate_bug.c"
            f_base.write_text(base_c, encoding="utf-8")
            f_unaligned.write_text(unaligned_bug_c, encoding="utf-8")
            f_poison.write_text(poison_bug_c, encoding="utf-8")
            f_mutate.write_text(mutate_bug_c, encoding="utf-8")

            # With `origin/main`'s seeded `stress` pass (`in_off = i % 4`), `in_off in 1..3` is caught as `VALUE_MISMATCH`
            # even when `check_unaligned=False`, whereas `check_unaligned=True` pinpoints `UNALIGNED_SLICE_OFFSET_BUG`
            # AND catches `out_off != 0` / `in_off in {4, 8}` (`asym_8b_bug_c`) that `stress` never reaches!
            v_default = run_differential_micro_fuzz(
                f_base, f_unaligned, function_name="xor_copy", abi="byte_transform",
                run_abba_on_pass=False, check_unaligned=False,
            )
            self.assertFalse(v_default.parity_passed)
            self.assertEqual(v_default.bug_category, "VALUE_MISMATCH")

            # With `check_unaligned=True`, catches `UNALIGNED_SLICE_OFFSET_BUG` directly!
            v_unaligned = run_differential_micro_fuzz(
                f_base, f_unaligned, function_name="xor_copy", abi="byte_transform",
                run_abba_on_pass=False, check_unaligned=True,
            )
            self.assertFalse(v_unaligned.parity_passed)
            self.assertEqual(v_unaligned.bug_category, "UNALIGNED_SLICE_OFFSET_BUG")

            # Catches 2-pass `0xA5`/`0x5A` unwritten output poison!
            v_poison = run_differential_micro_fuzz(
                f_base, f_poison, function_name="xor_copy", abi="byte_transform",
                run_abba_on_pass=False, check_unaligned=True,
            )
            self.assertFalse(v_poison.parity_passed)
            self.assertEqual(v_poison.bug_category, "UNWRITTEN_OUTPUT_POISON")

            # Catches read-only input mutation even on default verify!
            v_mut = run_differential_micro_fuzz(
                f_base, f_mutate, function_name="xor_copy", abi="byte_transform",
                run_abba_on_pass=False,
            )
            self.assertFalse(v_mut.parity_passed)
            self.assertEqual(v_mut.bug_category, "CANDIDATE_INPUT_MUTATED")

            # Safe candidate passes `check_unaligned=True`!
            v_ok = run_differential_micro_fuzz(
                f_base, f_base, function_name="xor_copy", abi="byte_transform",
                run_abba_on_pass=False, check_unaligned=True,
            )
            self.assertTrue(v_ok.ok)
            self.assertTrue(v_ok.parity_passed)

            # Asymmetric 8B-aligned-but-16B-misaligned `(in_off=8, out_off=0)` bug is caught by 7-spec matrix!
            asym_8b_bug_c = """
#include <stdint.h>
#include <stddef.h>
size_t xor_copy(const uint8_t *inp, size_t n, uint8_t *out) {
    for (size_t i = 0; i < n; i++) out[i] = inp[i] ^ 0x5Au;
    if (n >= 16 && (((uintptr_t)inp & 7u) == 0) && (((uintptr_t)inp & 15u) != 0) && (((uintptr_t)out & 15u) == 0)) {
        out[0] ^= 0xFFu;
    }
    return n;
}
"""
            f_asym = td / "asym_8b.c"
            f_asym.write_text(asym_8b_bug_c, encoding="utf-8")
            v_asym_default = run_differential_micro_fuzz(
                f_base, f_asym, function_name="xor_copy", abi="byte_transform",
                run_abba_on_pass=False, check_unaligned=False,
            )
            self.assertTrue(v_asym_default.parity_passed)
            self.assertEqual(len(v_asym_default.cases_passed), 7)

            v_asym = run_differential_micro_fuzz(
                f_base, f_asym, function_name="xor_copy", abi="byte_transform",
                run_abba_on_pass=False, check_unaligned=True,
            )
            self.assertFalse(v_asym.parity_passed)
            self.assertEqual(v_asym.bug_category, "UNALIGNED_SLICE_OFFSET_BUG")

            # Infrastructure failure (`exit(2)` -> `EXEC_FAILED`) during `verify_unaligned` sets `ok=False`, NOT `UNALIGNED_SLICE_OFFSET_BUG`!
            oom_unaligned_c = """
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
size_t xor_copy(const uint8_t *inp, size_t n, uint8_t *out) {
    if ((((uintptr_t)inp & 15u) != 0) || (((uintptr_t)out & 15u) != 0)) exit(2);
    for (size_t i = 0; i < n; i++) out[i] = inp[i] ^ 0x5Au;
    return n;
}
"""
            f_oom = td / "oom_unaligned.c"
            f_oom.write_text(oom_unaligned_c, encoding="utf-8")
            v_oom = run_differential_micro_fuzz(
                f_base, f_oom, function_name="xor_copy", abi="byte_transform",
                run_abba_on_pass=False, check_unaligned=True,
            )
            self.assertFalse(v_oom.ok)
            self.assertEqual(v_oom.bug_category, "CANDIDATE_EXEC_FAILED")

            # CLI `--check-unaligned --no-abba` exits 2 on unaligned bug and 0 on clean candidate
            cli_env = {**os.environ, "PYTHONPATH": str(REPO_ROOT / "src")}
            proc_bad = subprocess.run(
                [sys.executable, "-m", "cpu_xray.cli", "diff-test",
                 "--baseline", str(f_base), "--candidate", str(f_unaligned),
                 "--function", "xor_copy", "--abi", "byte_transform",
                 "--check-unaligned", "--no-abba"],
                capture_output=True, text=True, timeout=30, env=cli_env,
            )
            self.assertEqual(proc_bad.returncode, 2)
            payload_bad = json.loads(proc_bad.stdout)
            self.assertEqual(payload_bad["bug_category"], "UNALIGNED_SLICE_OFFSET_BUG")

            proc_ok = subprocess.run(
                [sys.executable, "-m", "cpu_xray.cli", "diff-test",
                 "--baseline", str(f_base), "--candidate", str(f_base),
                 "--function", "xor_copy", "--abi", "byte_transform",
                 "--check-unaligned", "--no-abba"],
                capture_output=True, text=True, timeout=30, env=cli_env,
            )
            self.assertEqual(proc_ok.returncode, 0)

    @unittest.skipUnless(shutil.which("rustc"), "rustc required")
    def test_rust_diff_tester_catches_unaligned_slice_offset_bug(self) -> None:
        base_rs = """
pub fn sum_bytes(inp: &[u8]) -> u64 {
    inp.iter().map(|&b| b as u64).sum()
}
"""
        # Assumes 8B word alignment implies 16B `u128` alignment: drops 8B `align_to::<u128>()` prefix when `in_off == 8`!
        bug_rs = """
pub fn sum_bytes(inp: &[u8]) -> u64 {
    if inp.len() >= 16 && ((inp.as_ptr() as usize) & 7) == 0 {
        let (_prefix, vecs, suffix) = unsafe { inp.align_to::<u128>() };
        let mut s = 0u64;
        for &v in vecs {
            for b in v.to_ne_bytes() { s += b as u64; }
        }
        for &b in suffix { s += b as u64; }
        return s;
    }
    inp.iter().map(|&b| b as u64).sum()
}
"""
        with tempfile.TemporaryDirectory() as tmpd:
            td = Path(tmpd)
            f_base = td / "base.rs"
            f_bug = td / "bug.rs"
            f_base.write_text(base_rs, encoding="utf-8")
            f_bug.write_text(bug_rs, encoding="utf-8")

            # Passes 16B-aligned default verify!
            v_aligned = run_differential_micro_fuzz(
                f_base, f_bug, function_name="sum_bytes", abi="byte_reduce",
                run_abba_on_pass=False, check_unaligned=False,
            )
            self.assertTrue(v_aligned.parity_passed)

            # Fails sub-16B `check_unaligned=True` with `UNALIGNED_SLICE_OFFSET_BUG`!
            v_unaligned = run_differential_micro_fuzz(
                f_base, f_bug, function_name="sum_bytes", abi="byte_reduce",
                run_abba_on_pass=False, check_unaligned=True,
            )
            self.assertFalse(v_unaligned.parity_passed)
            self.assertEqual(v_unaligned.bug_category, "UNALIGNED_SLICE_OFFSET_BUG")

    @unittest.skipUnless(shutil.which("clang"), "clang required")
    def test_c_api_harness_check_unaligned_catches_misaligned_offset_and_poison(self) -> None:
        hdr = "int my_api(const uint8_t *in, size_t len, uint8_t *out, size_t cap);\n"
        base_c = """
#include <stdint.h>
#include <stddef.h>
#include "api.h"
int my_api(const uint8_t *in, size_t len, uint8_t *out, size_t cap) {
    if (cap < len) return -1;
    for (size_t i = 0; i < len; i++) out[i] = in[i] + 1u;
    return (int)len;
}
"""
        bug_c = """
#include <stdint.h>
#include <stddef.h>
#include "api.h"
int my_api(const uint8_t *in, size_t len, uint8_t *out, size_t cap) {
    if (cap < len) return -1;
    for (size_t i = 0; i < len; i++) out[i] = in[i] + 1u;
    if (len >= 16 && (((uintptr_t)in & 15u) != 0)) out[0] ^= 0xFFu;
    return (int)len;
}
"""
        with tempfile.TemporaryDirectory() as tmpd:
            td = Path(tmpd)
            (td / "api.h").write_text(hdr, encoding="utf-8")
            f_base = td / "api_base.c"
            f_bug = td / "api_bug.c"
            f_base.write_text(base_c, encoding="utf-8")
            f_bug.write_text(bug_c, encoding="utf-8")

            res_bad = run_c_api_harness(
                sources=[f_base],
                candidate_sources=[f_bug],
                include_dirs=[td],
                headers=["api.h"],
                call_expr="my_api(IN, IN_LEN, OUT, OUT_CAP)",
                abba_rounds=1,
                check_unaligned=True,
            )
            self.assertTrue(res_bad.ok)
            self.assertFalse(res_bad.parity_passed)
            self.assertEqual(res_bad.bug_category, "UNALIGNED_SLICE_OFFSET_BUG")

            # Reject `--check-unaligned` when combined with `--sequence` or `--record`
            with self.assertRaises(ValueError):
                run_c_api_harness(
                    sources=[f_base], call_expr="", sequence_path=td / "seq", check_unaligned=True,
                )
            with self.assertRaises(ValueError):
                run_c_api_harness(
                    sources=[f_base], call_expr="my_api(IN, IN_LEN, OUT, OUT_CAP)",
                    record_output=td / "rec", check_unaligned=True,
                )


if __name__ == "__main__":
    unittest.main()
