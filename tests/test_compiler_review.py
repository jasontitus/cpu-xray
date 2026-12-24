"""Consumer regressions for loop scope, compiler targets, deps, and timeouts."""
from pathlib import Path
import platform
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from cpu_xray import c_context
from cpu_xray import ir_asm_analyzer as analyzer
from cpu_xray.cost_model import evaluate_cpu_cost, render_compact_turn2_digest
from cpu_xray.cpu_profiles import resolve_cpu_profile


def loop_ir(loop_width=0, prologue_width=128):
    prologue = f"%prologue = load <{prologue_width // 8} x i8>, ptr %input" if prologue_width else ""
    load = f"load <{loop_width // 8} x i8>, ptr %input" if loop_width else "load i8, ptr %input"
    return f'''target triple = "aarch64-apple-darwin"
define void @work(ptr %input, i64 %n) {{
entry:
  {prologue}
  br label %loop
loop:
  %i = phi i64 [ 0, %entry ], [ %next, %loop ]
  %value = {load}
  %next = add i64 %i, 1
  %more = icmp ult i64 %next, %n
  br i1 %more, label %loop, label %exit
exit:
  ret void
}}
'''


def simulation(stall=1.0):
    cpu = resolve_cpu_profile("m2_max")
    return analyzer.MCALoopSimulation(
        available=True, mcpu=cpu.llvm_mcpu, effective_mcpu=cpu.llvm_mcpu,
        mtriple=cpu.llvm_mtriple, mca_cycles_per_iter=4.0,
        mca_block_rthroughput=4.0, mca_ipc=2.0, loop_asm_insns=2,
        dependency_stall_ratio=stall,
    )


def analyze_fixture(ir, body, stall=1.0):
    asm = "work:\n.cfi_startproc\n" + body + "\n.cfi_endproc\n"
    with patch.object(analyzer, "compile_source_to_ir_and_asm", return_value=(ir, asm, [], "rustc_O3_aarch64")), patch.object(
        analyzer, "demangle_symbols", side_effect=lambda names: dict(zip(names, names))
    ), patch.object(analyzer, "run_llvm_mca_on_loop", return_value=simulation(stall)):
        return analyzer.analyze_source_function("work.rs", "work", cpu="m2_max")


CYCLE = """  eor v0.16b, v0.16b, v0.16b
.LBB0_1:
  add x0, x0, #1
  cmp x0, x1
  b.ne .LBB0_1
  ret"""


class LoopScopeTests(unittest.TestCase):
    def test_vector_prologue_and_function_asm_do_not_vectorize_scalar_loop(self):
        for prologue_width in (0, 128, 256):
            with self.subTest(prologue_width=prologue_width):
                result = analyze_fixture(loop_ir(prologue_width=prologue_width), CYCLE)
                self.assertTrue(result.available)
                self.assertGreaterEqual(result.max_simd_bits, 128)
                self.assertEqual(result.loop_max_simd_bits, 0)
                self.assertEqual(result.loop_vec_loads, 0)
                self.assertEqual(result.loop_scalar_loads, 1)
                estimate = evaluate_cpu_cost(result, "m2_max")
                self.assertEqual(estimate.primary_regime, "SCALAR_PORT_OR_MISSED_SIMD_BOUND")
                self.assertNotEqual(estimate.primary_regime, "SIMD_OR_MEMORY_BANDWIDTH_BOUND")
                self.assertIn("SCALAR_UNVECTORIZED_LOOP", estimate.bottleneck_flags)
                self.assertEqual(estimate.simd_utilization_ratio, 0.0)
                self.assertFalse(any("already uses" in text for text in estimate.prescriptions))
        with patch("cpu_xray.cost_model.analyze_source_function", return_value=result):
            digest = render_compact_turn2_digest("work.rs", "work", "m2_max")
        self.assertIn("loop_max_simd=0b", digest)
        self.assertIn("function_max_simd=256b", digest)
        for truncated in (False, True):
            result.compile_provenance = {"kind": "sampled_release", "searches": [{"search_truncated": truncated}]}
            with patch("cpu_xray.cost_model.analyze_source_function", return_value=result):
                digest = render_compact_turn2_digest("work.rs", "work", "m2_max")
            self.assertEqual("Cycle search stopped at its limits" in digest, truncated)

    def test_loop_vector_width_not_function_maximum_controls_regime(self):
        narrow = analyze_fixture(loop_ir(loop_width=64, prologue_width=256), CYCLE)
        self.assertEqual(evaluate_cpu_cost(narrow, "m2_max").primary_regime, "UNCLASSIFIED")
        wide = analyze_fixture(loop_ir(loop_width=128, prologue_width=256), CYCLE)
        self.assertEqual(wide.loop_max_simd_bits, 128)
        self.assertEqual(wide.max_simd_bits, 256)
        self.assertEqual(evaluate_cpu_cost(wide, "m2_max").primary_regime, "SIMD_OR_MEMORY_BANDWIDTH_BOUND")

    def test_actual_selection_tiers_gate_loop_costs(self):
        bodies = (
            (CYCLE, "cfg_cycle"),
            (".LBB0_0: ; =>This Inner Loop Header: Depth=1\n add x0, x0, #1\n cmp x0, x1\n ret", "loop_cluster_fallback"),
            (".LBB0_0:\n cmp x0, #0\n b.eq .LBB0_1\n mov x0, #1\n.LBB0_1:\n add x0, x0, #1\n ret", "straight_line_fallback"),
        )
        for body, tier in bodies:
            with self.subTest(tier=tier):
                result = analyze_fixture(loop_ir(), body, stall=4.0)
                self.assertEqual(result.mca.selection_method, tier)
                estimate = evaluate_cpu_cost(result, "m2_max")
                if tier == "cfg_cycle":
                    self.assertTrue(estimate.ranking_eligible)
                    self.assertEqual(estimate.primary_regime, "SERIAL_DEPENDENCY_LATENCY_BOUND")
                else:
                    self.assertFalse(estimate.ranking_eligible)
                    self.assertIsNone(estimate.est_cycles_per_iter)
                    self.assertIn(tier, estimate.unavailable_reason)
                    self.assertFalse(any(flag.startswith("MCA_DEPENDENCY_STALL") for flag in estimate.bottleneck_flags))


class CFGAdversarialTests(unittest.TestCase):
    def test_label_addresses_and_indirect_transfers_do_not_invent_cycles(self):
        bodies = (
            ".LBB0_0:\n adr x0, .LBB0_0\n add x1, x1, #1\n ret",
            ".LBB0_0:\n add x0, x0, #1\n cmp x0, x1\n br x2\n.LBB0_1:\n b .LBB0_0",
            ".LBB0_0:\n addq $1, %rax\n cmpq %rdi, %rax\n jmpq *%rdx\n.LBB0_1:\n jmp .LBB0_0",
        )
        for body in bodies:
            with self.subTest(body=body):
                result = analyze_fixture(loop_ir(), body)
                self.assertNotEqual(result.mca.selection_method, "cfg_cycle")
                self.assertFalse(evaluate_cpu_cost(result, "m2_max").ranking_eligible)

    def test_unlabeled_conditional_exit_work_is_not_in_the_cycle(self):
        body = CYCLE.replace("  ret", "  mul x2, x2, x3\n  ret")
        region, selection = analyzer._extract_innermost_asm_loop(body.splitlines())
        self.assertEqual(selection, "cfg_cycle")
        self.assertEqual([line.strip() for line in region], ["add x0, x0, #1", "cmp x0, x1"])

    def test_bmi_arithmetic_is_not_stripped_as_a_branch(self):
        body = ".LBB0_0:\n blsiq %rdi, %rax\n blsrq %rax, %rdi\n jne .LBB0_0\n retq"
        region, selection = analyzer._extract_innermost_asm_loop(body.splitlines())
        self.assertEqual(selection, "cfg_cycle")
        self.assertEqual([line.strip() for line in region], ["blsiq %rdi, %rax", "blsrq %rax, %rdi"])

    def test_comment_only_cluster_does_not_hide_a_real_cfg_cycle(self):
        body = (
            ".LBB0_0: ; =>This Inner Loop Header: Depth=1\n"
            + " mul x2, x2, x3\n" * 12
            + ".LBB0_1:\n add x0, x0, #1\n cmp x0, x1\n b.ne .LBB0_1\n ret"
        )
        region, selection = analyzer._extract_innermost_asm_loop(body.splitlines())
        self.assertEqual(selection, "cfg_cycle")
        self.assertEqual([line.strip() for line in region], ["add x0, x0, #1", "cmp x0, x1"])

    def test_removed_callee_work_cannot_rank_a_cycle(self):
        result = analyze_fixture(loop_ir(), CYCLE.replace("  cmp", "  bl expensive_helper\n  cmp"))
        self.assertEqual(result.mca.selection_method, "cfg_cycle_with_calls")
        estimate = evaluate_cpu_cost(result, "m2_max")
        self.assertFalse(estimate.ranking_eligible)
        self.assertIsNone(estimate.est_cycles_per_iter)

    def test_long_switch_and_quoted_labels_preserve_ir_loop_scope(self):
        switch = "switch i64 %next, label %exit [\n    i64 0, label %loop\n"
        switch += "".join(f"    i64 {i}, label %exit\n" for i in range(1, 10)) + "  ]"
        for ir in (
            loop_ir(loop_width=128).replace("br i1 %more, label %loop, label %exit", switch),
            loop_ir(loop_width=128).replace("%loop", '%"loop body"').replace("loop:", '"loop body":'),
        ):
            with self.subTest(ir=ir):
                result = analyze_fixture(ir, CYCLE)
                self.assertEqual(result.num_loops, 1)
                self.assertEqual(result.loop_max_simd_bits, 128)
                self.assertEqual(result.loop_vec_loads, 1)

    def test_only_complete_straight_line_functions_have_nonloop_costs(self):
        ir = 'target triple = "aarch64-apple-darwin"\ndefine i32 @work() {\n ret i32 1\n}\n'
        result = analyze_fixture(ir, " mov w0, #1\n ret")
        self.assertEqual(result.mca.selection_method, "straight_line_function")
        estimate = evaluate_cpu_cost(result, "m2_max")
        self.assertEqual(estimate.primary_regime, "STRAIGHT_LINE_NO_LOOP")
        self.assertTrue(estimate.ranking_eligible)
        for body in (
            " cmp x0, #0\n b.eq .LBB0_1\n mov w0, #1\n ret\n.LBB0_1:\n mov w0, #2\n ret",
            " bl expensive_helper\n mov w0, #1\n ret",
            " add x0, x0, #1\n" * 81 + " ret",
        ):
            with self.subTest(body=body):
                result = analyze_fixture(ir, body)
                self.assertEqual(result.mca.selection_method, "straight_line_fallback")
                estimate = evaluate_cpu_cost(result, "m2_max")
                self.assertFalse(estimate.ranking_eligible)
                self.assertIsNone(estimate.est_cycles_per_iter)

    def test_integer_strength_reduction_prescriptions_preserve_operation_semantics(self):
        ir = loop_ir().replace("load i8, ptr %input", "udiv i64 %i, 8")
        result = analyze_fixture(ir, CYCLE)
        self.assertEqual(result.loop_div_rem_ops, 1)
        advice = " ".join(evaluate_cpu_cost(result, "m2_max").prescriptions)
        self.assertIn("unsigned remainder can use a mask", advice)
        self.assertIn("unsigned division a shift", advice)
        floating = analyze_fixture(loop_ir().replace("load i8, ptr %input", "fdiv double 1.0, 2.0"), CYCLE)
        self.assertEqual(floating.loop_div_rem_ops, 0)


class RustCompilerTests(unittest.TestCase):
    def test_compiler_dependencies_exclude_unused_files_and_invalidate_external_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            entry_dir = root / "src"
            entry_dir.mkdir()
            source = entry_dir / "work.rs"
            source.write_text("pub fn work() -> u32 { 1 }")
            unrelated = entry_dir / "unused.rs"
            unrelated.write_text("unused")
            external = root / "external with spaces.rs"
            external.write_text("one")
            target_dir = entry_dir / "target"
            target_dir.mkdir()
            dependency = target_dir / "used.rs"
            dependency.write_text("two")
            dependencies = [source, external, dependency]
            compile_calls = []

            def run(command, **kwargs):
                if "--version" in command:
                    return subprocess.CompletedProcess(command, 0, "rustc test\nhost: aarch64-apple-darwin\n", "")
                dep_arg = next((arg for arg in command if arg.startswith("--emit=dep-info=")), None)
                if dep_arg:
                    escaped = [str(path).replace(" ", "\\ ") for path in dependencies]
                    Path(dep_arg.split("=", 2)[2]).write_text("output: " + " ".join(escaped) + "\n\n" + str(source) + ":\n")
                else:
                    compile_calls.append(command)
                    output = Path(command[command.index("--out-dir") + 1])
                    (output / "work.ll").write_text(external.read_text() + dependency.read_text())
                    (output / "work.s").write_text("work:\n ret\n")
                return subprocess.CompletedProcess(command, 0, "", "")

            with patch.object(analyzer.shutil, "which", return_value="/mock/rustc"), patch.object(
                analyzer, "_get_cache_root", return_value=root / "cache"
            ), patch.object(analyzer.subprocess, "run", side_effect=run):
                provenance = {}
                first = analyzer.compile_source_to_ir_and_asm(source, cpu="m2_max", provenance=provenance)
                self.assertEqual(set(provenance["dependency_paths"]), {str(p.resolve()) for p in dependencies})
                unrelated.write_text("changed but still unused")
                self.assertEqual(analyzer.compile_source_to_ir_and_asm(source, cpu="m2_max"), first)
                self.assertEqual(len(compile_calls), 1)
                external.write_text("changed external")
                changed = analyzer.compile_source_to_ir_and_asm(source, cpu="m2_max")
                self.assertNotEqual(first[0], changed[0])
                dependency.write_text("changed target dependency")
                changed_again = analyzer.compile_source_to_ir_and_asm(source, cpu="m2_max")
                self.assertNotEqual(changed[0], changed_again[0])
                self.assertEqual(len(compile_calls), 3)

    def test_external_crate_binary_changes_cannot_reuse_source_only_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "work.rs"
            source.write_text("extern crate dependency;\npub fn work() -> u32 { dependency::value() }\n")
            deps = root / "deps"
            deps.mkdir()
            binary = deps / "libdependency.rlib"
            binary.write_bytes(b"first crate implementation")

            def run(command, **kwargs):
                if "--version" in command:
                    return subprocess.CompletedProcess(command, 0, "rustc test\nhost: aarch64-apple-darwin\n", "")
                dep_arg = next((arg for arg in command if arg.startswith("--emit=dep-info=")), None)
                if dep_arg:
                    # Stable rustc does not include external crate binaries.
                    Path(dep_arg.split("=", 2)[2]).write_text(f"output: {source}\n")
                else:
                    output = Path(command[command.index("--out-dir") + 1])
                    (output / "work.ll").write_bytes(binary.read_bytes())
                    (output / "work.s").write_text("work:\n ret\n")
                return subprocess.CompletedProcess(command, 0, "", "")

            with patch.object(analyzer.shutil, "which", return_value="/mock/rustc"), patch.object(
                analyzer, "_find_cargo_deps_dirs", return_value=[deps]
            ), patch.object(analyzer, "_get_cache_root", return_value=root / "cache"), patch.object(
                analyzer.subprocess, "run", side_effect=run
            ):
                provenance = {}
                first = analyzer.compile_source_to_ir_and_asm(source, cpu="m2_max", provenance=provenance)
                binary.write_bytes(b"second crate implementation")
                second = analyzer.compile_source_to_ir_and_asm(source, cpu="m2_max")
                self.assertNotEqual(first[0], second[0])
                self.assertFalse(provenance["cache_reusable"])

    def test_foreign_target_uses_installed_target_or_reports_compiler_failure(self):
        for installed in (False, True):
            with self.subTest(installed=installed), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                source = root / "work.rs"
                source.write_text("pub fn work() -> u32 { 1 }")
                target = "x86_64-apple-darwin"
                calls = []

                def run(command, **kwargs):
                    if "--version" in command:
                        return subprocess.CompletedProcess(command, 0, "rustc test\nhost: aarch64-apple-darwin\n", "")
                    calls.append(command)
                    selected = command[command.index("--target") + 1]
                    self.assertTrue(selected.startswith("x86_64-"))
                    if not installed:
                        return subprocess.CompletedProcess(command, 1, "", "can't find crate for std; target may not be installed")
                    self.assertEqual(selected, target)
                    dep_arg = next((arg for arg in command if arg.startswith("--emit=dep-info=")), None)
                    if dep_arg:
                        Path(dep_arg.split("=", 2)[2]).write_text(f"output: {source}\n")
                    else:
                        output = Path(command[command.index("--out-dir") + 1])
                        (output / "work.ll").write_text('target triple = "x86_64-apple-darwin"\ndefine i32 @work() {\n ret i32 1\n}\n')
                        (output / "work.s").write_text("work:\n.cfi_startproc\n movl $1, %eax\n retq\n.cfi_endproc\n")
                    return subprocess.CompletedProcess(command, 0, "", "")

                with patch.object(analyzer.shutil, "which", return_value="/mock/rustc"), patch.object(
                    analyzer, "_get_cache_root", return_value=root / "cache"
                ), patch.object(analyzer.subprocess, "run", side_effect=run), patch.object(
                    analyzer, "demangle_symbols", side_effect=lambda names: dict(zip(names, names))
                ), patch.object(analyzer, "run_llvm_mca_on_loop", return_value=analyzer.MCALoopSimulation(available=False)):
                    result = analyzer.analyze_source_function(source, "work", cpu="intel_kabylake")
                self.assertEqual(result.available, installed)
                if installed:
                    self.assertEqual(result.compile_provenance["effective_triple"], target)
                    self.assertEqual(result.isa, "x86_64")
                else:
                    self.assertIn("target may not be installed", result.unavailable_reason)
                    self.assertFalse(evaluate_cpu_cost(result, "intel_kabylake").ranking_eligible)
                    self.assertEqual(len(calls), 1)

    @unittest.skipUnless(shutil.which("rustc"), "rustc unavailable")
    def test_real_compiler_tracks_external_modules_and_includes(self):
        cpu = "intel_kabylake" if platform.machine().lower() in ("x86_64", "amd64") else "m2_max"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            entry_dir = root / "src"
            entry_dir.mkdir()
            source = entry_dir / "work.rs"
            source.write_text('#[path = "../external.rs"] mod external;\nmod target;\n#[no_mangle] pub fn work() -> usize { external::VALUE + target::VALUE + include_bytes!("../data.bin").len() }\n')
            external = root / "external.rs"
            external.write_text("pub const VALUE: usize = 7;\n")
            target_module = entry_dir / "target" / "mod.rs"
            target_module.parent.mkdir()
            target_module.write_text("pub const VALUE: usize = 3;\n")
            data = root / "data.bin"
            data.write_bytes(b"abc")
            (entry_dir / "unused.rs").write_text("invalid unused Rust")
            provenance = {}
            with patch.object(analyzer, "_get_cache_root", return_value=root / "cache"):
                analyzer.compile_source_to_ir_and_asm(source, cpu=cpu, provenance=provenance)
            self.assertEqual(set(provenance["dependency_paths"]), {str(p.resolve()) for p in (source, external, target_module, data)})

    @unittest.skipUnless(shutil.which("rustc"), "rustc unavailable")
    def test_real_foreign_target_compile_or_honest_missing_libraries(self):
        cpu = "m1" if platform.machine().lower() in ("x86_64", "amd64") else "intel_kabylake"
        target_isa = resolve_cpu_profile(cpu).isa
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "work.rs"
            source.write_text("#[no_mangle] pub fn work() -> u32 { 7 }\n")
            with patch.object(analyzer, "_get_cache_root", return_value=root / "cache"), patch.object(
                analyzer, "run_llvm_mca_on_loop", return_value=analyzer.MCALoopSimulation(available=False)
            ):
                result = analyzer.analyze_source_function(source, "work", cpu=cpu)
            self.assertEqual(result.isa, target_isa)
            if result.available:
                self.assertTrue(result.compile_provenance["effective_triple"].startswith(target_isa + "-"))
                self.assertEqual(result.matched_symbol, "work")
            else:
                self.assertIn("can't find crate", result.unavailable_reason)
                self.assertIn("target", result.unavailable_reason)
                self.assertFalse(evaluate_cpu_cost(result, cpu).ranking_eligible)


class CompilerTimeoutTests(unittest.TestCase):
    def test_compiler_timeout_preserves_unavailable_evidence(self):
        with patch.object(analyzer.shutil, "which", return_value="/mock/rustc"), patch.object(
            analyzer.subprocess, "run", side_effect=subprocess.TimeoutExpired("rustc", 10)
        ):
            result = analyzer.analyze_source_function("work.rs", "work", cpu="m2_max")
        self.assertFalse(result.available)
        self.assertIn("timed out", result.unavailable_reason)
        self.assertFalse(evaluate_cpu_cost(result, "m2_max").ranking_eligible)

    def test_c_preprocessing_and_cpu_probe_timeouts_are_context_errors(self):
        cpu = resolve_cpu_profile("m2_max")
        context = c_context.CContext(Path("work.c"), Path.cwd(), "/mock/clang", [], "synthetic_standalone", cpu)
        with patch.object(c_context.subprocess, "run", side_effect=subprocess.TimeoutExpired("clang", 10)):
            with self.assertRaisesRegex(c_context.CPreprocessingError, "timed out"):
                c_context.preprocess(context)
            with self.assertRaisesRegex(c_context.CPreprocessingError, "timed out"):
                c_context.canonical_cpu("/mock/timeout-clang", "test", cpu.llvm_mtriple, cpu.llvm_mcpu, cpu.isa)


if __name__ == "__main__":
    unittest.main()
