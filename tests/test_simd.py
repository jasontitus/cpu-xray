"""Textual SIMD evidence must not turn register names into packed work."""
from copy import deepcopy
from dataclasses import replace
import unittest

from cpu_xray.cpu_profiles import CPU_PROFILES
from cpu_xray.simd import classify_instruction, recommend_simd, summarize_instructions


class TestSIMDClassification(unittest.TestCase):
    def test_x86_scalar_fp_is_not_packed(self):
        for text, width, family in (
            ("addss %xmm1, %xmm0", 32, "sse"),
            ("vaddsd xmm0, xmm1, xmm2", 64, "avx"),
            ("vfmadd231ss xmm0, xmm1, xmm2", 32, "avx"),
            ("vcvttsd2si rax, xmm0", 64, "avx"),
            ("ucomisd xmm0, xmm1", 64, "sse"),
            ("vaddss xmm0 {k1}{z}, xmm1, xmm2", 32, "avx512"),
        ):
            with self.subTest(text=text):
                result = classify_instruction(text, "x86_64")
                self.assertEqual((result["kind"], result["width_bits"], result["family"]),
                                 ("scalar_fp", width, family))
                self.assertEqual(summarize_instructions([text], "x86_64")["max_vector_bits"], 0)

    def test_neon_scalar_fp_is_not_packed(self):
        for text, width in (("fadd d0, d0, d1", 64), ("fmul s0, s1, s2", 32),
                            ("fcvtzs x0, d0", 64), ("fcmp h0, h1", 16)):
            with self.subTest(text=text):
                result = classify_instruction(text, "aarch64")
                self.assertEqual(result["kind"], "scalar_fp")
                self.assertEqual(result["width_bits"], width)
                self.assertIsNone(result["family"])
                self.assertEqual(summarize_instructions([text], "aarch64")["max_vector_bits"], 0)

    def test_arm_integer_negation_is_scalar_not_unknown_or_packed(self):
        for text in ("neg x6, x15", "negs w0, w1", "ngc x0, x1", "ngcs w0, w1"):
            with self.subTest(text=text):
                result = classify_instruction(text, "aarch64")
                self.assertEqual(result["kind"], "scalar")
                self.assertIsNone(result["width_bits"])
        for text in ("neg v0.16b, v1.16b", "neg.16b v0, v1"):
            result = classify_instruction(text, "aarch64")
            self.assertEqual((result["kind"], result["width_bits"]), ("vector", 128))

    def test_arm_conditional_compares_and_integer_not_are_scalar(self):
        for text in ("ccmp w6, w15, #0, hs", "ccmn x0, #3, #15, ne",
                     "mvn w9, w9", "mvn x0, x1"):
            with self.subTest(text=text):
                result = classify_instruction(text, "aarch64")
                self.assertEqual(result["kind"], "scalar")
                self.assertIsNone(result["width_bits"])
        for text in ("mvn v0.16b, v1.16b", "mvn.16b v0, v1"):
            result = classify_instruction(text, "aarch64")
            self.assertEqual((result["kind"], result["width_bits"]), ("vector", 128))

    def test_neon_gnu_and_apple_arrangements(self):
        for text, width, category in (
            ("add v0.16b, v1.16b, v2.16b", 128, "arithmetic"),
            ("add.16b v0, v1, v2", 128, "arithmetic"),
            ("fadd.2s v0, v1, v2", 64, "arithmetic"),
            ("tbl.16b v0, {v1, v2}, v3", 128, "shuffle"),
            ("zip1 v0.4s, v1.4s, v2.4s", 128, "shuffle"),
            ("cmeq v0.16b, v1.16b, #0", 128, "compare"),
            ("eor.16b v0, v1, v2", 128, "logic"),
            ("addv b0, v1.16b", 128, "reduction"),
            ("faddp d0, v1.2d", 128, "reduction"),
        ):
            with self.subTest(text=text):
                result = classify_instruction(text, "aarch64")
                self.assertEqual((result["kind"], result["family"], result["width_bits"]),
                                 ("vector", "neon", width))
                self.assertIn(category, result["categories"])

    def test_neon_narrowing_and_immediate_moves_agree_across_disassemblers(self):
        for apple, gnu, kind in (
                ("shrn.8b v2, v2, #4", "shrn v2.8b, v2.8h, #4", "vector"),
                ("shrn.4h v2, v2, #8", "shrn v2.4h, v2.4s, #8", "vector"),
                ("shrn.2s v2, v2, #16", "shrn v2.2s, v2.2d, #16", "vector"),
                ("movi.16b v0, #0x5c", "movi v0.16b, #0x5c", "transfer")):
            with self.subTest(apple=apple):
                a, b = (classify_instruction(text, "aarch64") for text in (apple, gnu))
                self.assertEqual(a, b)
                self.assertEqual((a["kind"], a["width_bits"]), (kind, 128))

    def test_neon_memory_is_transfer_not_arithmetic(self):
        for text, category in (("ldr q0, [x0]", "load"), ("stp q0, q1, [sp, #32]", "store"),
                               ("ld1 {v0.16b}, [x0]", "load")):
            with self.subTest(text=text):
                result = classify_instruction(text, "aarch64")
                self.assertEqual(result["kind"], "transfer")
                self.assertEqual(result["width_bits"], 128)
                self.assertIn(category, result["categories"])
                self.assertNotIn("arithmetic", result["categories"])
                self.assertEqual(summarize_instructions([text], "aarch64")["max_vector_bits"], 128)
        self.assertIn("stack", classify_instruction("stp q0, q1, [sp, #32]", "arm64")["categories"])

    def test_lane_transfers_never_establish_packed_width(self):
        cases = (("movq %xmm0, %rax", "x86_64"), ("movss xmm0, [rax]", "x86_64"),
                 ("vpmovmskb eax, ymm0", "x86_64"), ("umov w0, v1.b[3]", "aarch64"),
                 ("ins v0.d[1], x0", "aarch64"), ("fmov d0, x0", "aarch64"),
                 ("ldr d0, [sp]", "aarch64"), ("ld1 {v0.b}[0], [x0]", "aarch64"))
        for text, isa in cases:
            with self.subTest(text=text):
                self.assertEqual(classify_instruction(text, isa)["kind"], "transfer")
                self.assertEqual(summarize_instructions([text], isa)["max_vector_bits"], 0)

    def test_register_extraction_does_not_claim_vector_arithmetic(self):
        for text, isa in (("fmov w10, s26", "aarch64"),
                          ("umov x0, v1.d[0]", "aarch64"),
                          ("movq %xmm0, %rax", "x86_64"),
                          ("vmovd eax, xmm1", "x86_64")):
            with self.subTest(text=text):
                result = classify_instruction(text, isa)
                self.assertEqual(result["kind"], "transfer")
                self.assertIn("register_extract", result["categories"])
                self.assertNotIn("mask_extract", result["categories"])
                summary = summarize_instructions([text], isa)
                self.assertEqual(summary["max_vector_bits"], 0)
                cpu = CPU_PROFILES["m1" if isa == "aarch64" else "amd_zen4"]
                advice = recommend_simd(summary, cpu, "sampled")
                self.assertEqual(advice[0]["evidence"]["category_counts"],
                                 {"register_extract": 1})
        for text, isa in (("fmov s26, w10", "aarch64"),
                          ("fmov d0, d1", "aarch64"),
                          ("movq %rax, %xmm0", "x86_64"),
                          ("movq %xmm0, (%rax)", "x86_64")):
            self.assertNotIn("register_extract",
                             classify_instruction(text, isa)["categories"])

    def test_x86_packed_operations_and_widths(self):
        for text, family, width, category in (
            ("addps %xmm1, %xmm0", "sse", 128, "arithmetic"),
            ("vaddps ymm0, ymm1, ymm2", "avx", 256, "arithmetic"),
            ("vpaddd zmm0, zmm1, zmm2", "avx512", 512, "arithmetic"),
            ("vpshufb %ymm0, %ymm1, %ymm2", "avx", 256, "shuffle"),
            ("vperm2f128 ymm0, ymm1, ymm2, 1", "avx", 256, "shuffle"),
            ("vpermd ymm0, ymm1, ymm2", "avx", 256, "shuffle"),
            ("vpxor ymm0, ymm1, ymm2", "avx", 256, "logic"),
            ("vpcmpeqb ymm0, ymm1, ymm2", "avx", 256, "compare"),
            ("vphaddd ymm0, ymm1, ymm2", "avx", 256, "reduction"),
        ):
            with self.subTest(text=text):
                result = classify_instruction(text, "x86_64")
                self.assertEqual((result["kind"], result["family"], result["width_bits"]),
                                 ("vector", family, width))
                self.assertIn(category, result["categories"])
                self.assertNotEqual(result["family"], "avx2")

    def test_masked_short_vectors_evidence_avx512(self):
        for text, width in (("vpaddd xmm0 {k1}{z}, xmm1, xmm2", 128),
                            ("vaddps %ymm0, %ymm1, %ymm2 {%k3}", 256),
                            ("vpcmpeqd k1, xmm0, xmm1", 128),
                            ("vpternlogd ymm0, ymm1, ymm2, 0x96", 256),
                            ("vaddps xmm16, xmm1, xmm2", 128)):
            with self.subTest(text=text):
                result = classify_instruction(text, "x86_64")
                self.assertEqual((result["kind"], result["family"], result["width_bits"]),
                                 ("vector", "avx512", width))

    def test_unmasked_short_evex_instructions_preserve_family(self):
        for text, width in (
            ("vpermb xmm0, xmm1, xmm2", 128),
            ("vpermw ymm0, ymm1, ymm2", 256),
            ("vpopcntd ymm0, ymm1", 256),
            ("vplzcntd xmm0, xmm1", 128),
            ("vprorvd ymm0, ymm1, ymm2", 256),
            ("vrndscaless xmm0, xmm1, xmm2, 0", 32),
            ("vaddsh xmm0, xmm1, xmm2", 16),
        ):
            with self.subTest(text=text):
                result = classify_instruction(text, "x86_64")
                self.assertEqual(result["family"], "avx512")
                self.assertEqual(result["width_bits"], width)

    def test_att_memory_symbols_do_not_supply_register_evidence(self):
        for symbol in ("zmm0", "ymm31", "k1", "rsp"):
            text = f"vaddps {symbol}(%rip), %xmm0, %xmm1"
            with self.subTest(text=text):
                result = classify_instruction(text, "x86_64")
                self.assertEqual(result["family"], "avx")
                self.assertEqual(result["width_bits"], 128)
                self.assertNotIn("mask", result["categories"])
                self.assertNotIn("stack", result["categories"])
                summary = summarize_instructions([text], "x86_64")
                self.assertEqual(summary["max_vector_bits"], 128)

    def test_readonly_and_read_modify_write_memory_operands(self):
        for text in ("idivq (%rax)", "div dword ptr [rax]",
                     "imulq (%rax)", "mul dword ptr [rax]",
                     "bt dword ptr [rax], ecx", "btl %ecx, (%rax)"):
            with self.subTest(text=text):
                categories = classify_instruction(text, "x86_64")["categories"]
                self.assertIn("load", categories)
                self.assertNotIn("store", categories)
        for text in ("bts dword ptr [rax], ecx", "xchg %eax, (%rcx)",
                     "shl dword ptr [rax], 1"):
            with self.subTest(text=text):
                categories = classify_instruction(text, "x86_64")["categories"]
                self.assertIn("load", categories)
                self.assertIn("store", categories)

    def test_maskmov_implicit_destination_counts_store_traffic(self):
        for text in ("maskmovdqu xmm0, xmm1", "vmaskmovdqu %xmm1, %xmm0"):
            with self.subTest(text=text):
                result = classify_instruction(text, "x86_64")
                self.assertEqual(result["kind"], "transfer")
                self.assertIn("memory", result["categories"])
                self.assertIn("store", result["categories"])
                self.assertNotIn("load", result["categories"])
                advice = recommend_simd(summarize_instructions([text], "x86_64"),
                                        CPU_PROFILES["intel_kabylake"], "static")
                self.assertIn("simd_memory", {item["id"] for item in advice})

    def test_sve_predicate_memory_preserves_scalable_mask_evidence(self):
        for text, direction in (("ldr p0, [x0]", "load"),
                                ("str p0, [sp, #1, mul vl]", "store")):
            with self.subTest(text=text):
                result = classify_instruction(text, "aarch64")
                self.assertEqual((result["kind"], result["family"]),
                                 ("transfer", "sve"))
                self.assertTrue(result["scalable"])
                self.assertIsNone(result["width_bits"])
                self.assertIn("mask", result["categories"])
                self.assertIn(direction, result["categories"])
                summary = summarize_instructions([text], "aarch64")
                self.assertEqual(summary["scalable_instruction_count"], 1)
                self.assertEqual(summary["width_counts"], {})

    def test_mask_register_operations_are_not_vectors(self):
        for text in ("kmovw %eax, %k1", "kandw k1, k2, k3", "kortestq k1, k2"):
            with self.subTest(text=text):
                result = classify_instruction(text, "x86_64")
                self.assertEqual(result["kind"], "mask")
                self.assertEqual(result["family"], "avx512")
                self.assertIsNone(result["width_bits"])
        result = classify_instruction("vpmovmskb %ymm1, %eax", "x86_64")
        self.assertEqual(result["kind"], "transfer")
        self.assertIn("mask_extract", result["categories"])

    def test_intel_and_att_memory_directions(self):
        for text, direction, width in (
            ("vmovdqu ymm0, [rsp+32]", "load", 256),
            ("vmovdqu [rsp+32], ymm0", "store", 256),
            ("vmovdqu 32(%rsp), %ymm0", "load", 256),
            ("vmovdqu %ymm0, 32(%rsp)", "store", 256),
            ("vmovdqu32 %zmm0, (%rsp,%rax,4) {%k1}", "store", 512),
        ):
            with self.subTest(text=text):
                result = classify_instruction(text, "x86_64")
                self.assertEqual(result["kind"], "transfer")
                self.assertIn(direction, result["categories"])
                self.assertNotIn("store" if direction == "load" else "load", result["categories"])
                self.assertIn("stack", result["categories"])
                self.assertEqual(summarize_instructions([text], "x86_64")["max_vector_bits"], width)
        self.assertNotIn("memory", classify_instruction("lea rax, [rsp+32]", "x86_64")["categories"])
        self.assertIn("load", classify_instruction("call [rax]", "x86_64")["categories"])

    def test_gather_and_scatter_require_indexed_memory(self):
        cases = (("vgatherdps ymm0, [rax+ymm1*4], ymm2", "x86_64", "gather", "load"),
                 ("vpscatterdd [rax+zmm1*4] {k1}, zmm2", "x86_64", "scatter", "store"),
                 ("ld1w {z0.s}, p0/z, [x0, z1.s, uxtw #2]", "aarch64", "gather", "load"),
                 ("st1w {z0.s}, p0, [x0, z1.s, uxtw #2]", "aarch64", "scatter", "store"))
        for text, isa, category, direction in cases:
            with self.subTest(text=text):
                result = classify_instruction(text, isa)
                self.assertIn(category, result["categories"])
                self.assertIn(direction, result["categories"])
        result = classify_instruction("ld1w {z0.s}, p0/z, [x0]", "aarch64")
        self.assertNotIn("gather", result["categories"])

    def test_scalable_vectors_never_infer_width_from_elements(self):
        for text, kind in (("add z0.s, p0/m, z0.s, z1.s", "vector"),
                           ("fadd z0.d, p0/m, z0.d, z1.d", "vector"),
                           ("ptrue p0.b", "mask"), ("whilelo p0.s, x0, x1", "mask"),
                           ("ld1w {z0.s}, p0/z, [x0]", "transfer")):
            with self.subTest(text=text):
                result = classify_instruction(text, "aarch64")
                self.assertEqual((result["kind"], result["family"]), (kind, "sve"))
                self.assertTrue(result["scalable"])
                self.assertIsNone(result["width_bits"])
                summary = summarize_instructions([text], "aarch64")
                self.assertEqual(summary["scalable_instruction_count"], 1)
                self.assertEqual(summary["max_vector_bits"], 0)
                self.assertEqual(summary["width_counts"], {})

    def test_sme_requires_recognized_matrix_form(self):
        result = classify_instruction("fmopa za0.s, p0/m, p1/m, z0.s, z1.s", "aarch64")
        self.assertEqual((result["kind"], result["family"]), ("vector", "sme"))
        self.assertIn("matrix", result["categories"])
        self.assertTrue(result["scalable"])
        self.assertIsNone(result["width_bits"])
        self.assertEqual(classify_instruction("smstart za", "aarch64")["kind"], "scalar")
        self.assertEqual(classify_instruction("mystery za0.s, z0.s", "aarch64")["kind"], "unknown")

    def test_unknown_register_mentions_do_not_become_vector_work(self):
        for text, isa in (("vunknown ymm0, ymm1", "x86_64"), ("unknown q0, q1", "aarch64"),
                          ("unknown z0.s, p0/m", "aarch64"), ("add v0, v1, v2", "aarch64"),
                          ("addps ymm0, ymm1", "x86_64"), ("vfoobarss xmm0, xmm1", "x86_64"),
                          ("add v0.16b, v1.16b, v2.16b", "riscv64")):
            with self.subTest(text=text):
                result = classify_instruction(text, isa)
                self.assertEqual(result["kind"], "unknown")
                self.assertIsNone(result["width_bits"])
                self.assertEqual(summarize_instructions([text], isa)["max_vector_bits"], 0)

    def test_comments_and_symbols_cannot_supply_registers(self):
        for text, isa in (("add rax, rbx # zmm0", "x86_64"),
                          ("call foo_xmm0", "x86_64"), ("call 0x123 <zmm0>", "x86_64"),
                          ("mov eax, [table.xmm0]", "x86_64"),
                          ("add x0, x1, #1 // v0.16b", "aarch64"),
                          ("bl symbol_q0 ; z0.d", "aarch64")):
            with self.subTest(text=text):
                result = classify_instruction(text, isa)
                self.assertEqual(result["kind"], "scalar")
                self.assertIsNone(result["family"])

    def test_objdump_addresses_and_encoding_columns(self):
        for text, isa in (("  1000: c5 f4 58 c2 vaddps ymm0, ymm1, ymm2", "x86_64"),
                          ("  1000: 4e228420 add v0.16b, v1.16b, v2.16b", "aarch64"),
                          ("  1000: 20 84 22 4e add v0.16b, v1.16b, v2.16b", "aarch64")):
            with self.subTest(text=text):
                self.assertEqual(classify_instruction(text, isa)["kind"], "vector")


class TestSIMDSummaryAndRecommendations(unittest.TestCase):
    def test_summary_skips_non_instructions_but_keeps_unsupported_forms(self):
        lines = ["", "# xmm0", ".text", "foo:", ".LBB0_1:", ".p2align 4",
                 "vaddps ymm0, ymm1, ymm2", "vaddsd xmm0, xmm1, xmm2",
                 "vmovdqu ymm0, [rsp]", "vunknown zmm0, zmm1", "ret"]
        result = summarize_instructions(iter(lines), "x86_64")
        self.assertEqual(result["instruction_count"], 5)
        self.assertEqual(result["kind_counts"]["vector"], 1)
        self.assertEqual(result["kind_counts"]["scalar_fp"], 1)
        self.assertEqual(result["kind_counts"]["transfer"], 1)
        self.assertEqual(result["unknown_instruction_count"], 1)
        self.assertEqual(result["max_vector_bits"], 256)
        self.assertEqual(result["width_counts"], {"64": 1, "256": 2})
        self.assertEqual(result, summarize_instructions(lines, "x86_64"))
        self.assertTrue(result["limitations"])

    def test_empty_and_unknown_evidence_never_recommends_optimization(self):
        for lines in ([], ["vunknown zmm0, zmm1"], ["ret"]):
            summary = summarize_instructions(lines, "x86_64")
            self.assertEqual(recommend_simd(summary, CPU_PROFILES["m1"], "static"), [])

    def test_recommendations_are_evidence_bound_and_do_not_mutate_summary(self):
        summary = summarize_instructions([
            "vpshufb ymm0, ymm1, ymm2", "vpmovmskb eax, ymm0",
            "vgatherdps ymm0, [rax+ymm1*4], ymm2", "vphaddd ymm0, ymm1, ymm2",
            "vmovdqu [rsp], ymm0",
        ], "x86_64")
        before = deepcopy(summary)
        recommendations = recommend_simd(summary, CPU_PROFILES["m1"], "sampled_pc")
        self.assertEqual({item["id"] for item in recommendations},
                         {"simd_shuffle_mask", "simd_gather_scatter", "simd_reduction", "simd_memory"})
        for item in recommendations:
            self.assertTrue(item["hypothesis"].startswith("If "))
            self.assertTrue(item["evidence"]["category_counts"])
            self.assertEqual(item["evidence"]["kind"], "sampled_pc")
            self.assertTrue(item["validation"])
        self.assertEqual(summary, before)

    def test_width_opportunity_is_conditional_and_not_triggered_by_scalar_fp(self):
        cpu = replace(CPU_PROFILES["m1"], cpu_id="test-x86", isa="x86_64", simd_width_bits=512)
        summary = summarize_instructions(["vaddps ymm0, ymm1, ymm2"], "x86_64")
        recommendations = recommend_simd(summary, cpu, "static")
        width = next(item for item in recommendations if item["id"] == "simd_width_experiment")
        self.assertEqual(width["evidence"]["observed_max_vector_bits"], 256)
        self.assertEqual(width["evidence"]["modeled_target_bits"], 512)
        self.assertIn("CPUID/XGETBV/OS", width["validation"])
        self.assertIn("tails", width["validation"])
        self.assertIn("not automatically faster", width["hypothesis"])
        for text in ("vaddsd xmm0, xmm1, xmm2", "vmovdqu ymm0, [rax]", "vpaddd zmm0, zmm1, zmm2"):
            with self.subTest(text=text):
                items = recommend_simd(summarize_instructions([text], "x86_64"), cpu, "static")
                self.assertNotIn("simd_width_experiment", {item["id"] for item in items})
        self.assertEqual(recommend_simd(summary, CPU_PROFILES["m1"], "static"), [])


if __name__ == "__main__":
    unittest.main()
