"""Tests for sealed C/C++ compilation provenance (`compilation.py`) and harness/autotune integration."""
from __future__ import annotations

import io
import json
from pathlib import Path
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest.mock import patch

from cpu_xray import autotuner, c_harness, cli, compilation


LIB_HEADER = """\
#ifndef KERNEL_H
#define KERNEL_H
#include <stddef.h>
#include <stdint.h>
long long transform_buf(const uint8_t *inp, size_t n, uint8_t *out, size_t cap);
#endif
"""

LIB_BASE = """\
#include "kernel.h"
long long transform_buf(const uint8_t *inp, size_t n, uint8_t *out, size_t cap) {
    if (cap < n) return -1;
    for (size_t i = 0; i < n; i++) out[i] = (uint8_t)(inp[i] ^ 0x5Au);
    return (long long)n;
}
"""

LIB_CAND = """\
#include "kernel.h"
long long transform_buf(const uint8_t *inp, size_t n, uint8_t *out, size_t cap) {
    if (cap < n) return -1;
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        out[i] = (uint8_t)(inp[i] ^ 0x5Au);
        out[i + 1] = (uint8_t)(inp[i + 1] ^ 0x5Au);
        out[i + 2] = (uint8_t)(inp[i + 2] ^ 0x5Au);
        out[i + 3] = (uint8_t)(inp[i + 3] ^ 0x5Au);
    }
    for (; i < n; i++) out[i] = (uint8_t)(inp[i] ^ 0x5Au);
    return (long long)n;
}
"""

EXE_MAIN = """\
#include "kernel.h"
int main(void) {
    uint8_t inp[4] = {1, 2, 3, 4}, out[4];
    return transform_buf(inp, 4, out, 4) == 4 ? 0 : 1;
}
"""


class CompilationProvenanceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.src = self.root / "proj"
        (self.src / "inc").mkdir(parents=True)
        (self.src / "inc" / "kernel.h").write_text(LIB_HEADER, encoding="utf-8")
        (self.src / "kernel.c").write_text(LIB_BASE, encoding="utf-8")

    def write_recipe(self, **overrides) -> Path:
        recipe = {
            "version": 1,
            "compiler": "clang",
            "source_root": "proj",
            "sources": ["kernel.c"],
            "include_dirs": ["inc"],
            "compile_flags": ["-O3", "-g", "-std=c11"],
            "entrypoint": "transform_buf",
        }
        recipe.update(overrides)
        path = self.root / "recipe.json"
        path.write_text(json.dumps(recipe, indent=2), encoding="utf-8")
        return path

    def invoke_cli(self, argv: list[str]) -> tuple[int, str, str]:
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = cli.main(argv)
        return code, out.getvalue(), err.getvalue()

    def test_seal_verify_and_candidate_objects_mode(self):
        recipe = self.write_recipe()
        sealed_dir = self.root / "sealed"
        manifest = compilation.seal_compilation(recipe, sealed_dir)
        self.assertEqual(manifest["mode"], "objects")
        self.assertIsNone(manifest["baseline"])
        self.assertTrue(manifest["deterministic_rebuild"])
        self.assertEqual(manifest["entrypoint_symbol"], "present")
        prov_path = sealed_dir / "provenance.json"

        verified = compilation.verify_compilation(prov_path)
        self.assertEqual(verified["baseline_sha256"], manifest["baseline_sha256"])

        cand_src = self.root / "cand_work" / "kernel.c"
        cand_src.parent.mkdir()
        cand_src.write_text(LIB_CAND, encoding="utf-8")
        cand_dir = self.root / "cand_proof"
        proof = compilation.prepare_candidate(prov_path, [cand_src], cand_dir)
        self.assertEqual(proof["baseline_sha256"], manifest["baseline_sha256"])
        self.assertNotEqual(proof["candidate_sha256"], manifest["baseline_sha256"])
        self.assertEqual(len(proof["changed_sources"]), 1)

        checked = compilation.verify_candidate(cand_dir / "candidate.json")
        self.assertEqual(checked["candidate_sha256"], proof["candidate_sha256"])

    def test_candidate_may_replace_sealed_header(self):
        header = self.src / "inc" / "kernel.h"
        header.write_text(
            "#ifndef KERNEL_H\n#define KERNEL_H\n"
            "#include <stddef.h>\n#include <stdint.h>\n"
            "static inline uint8_t mix(uint8_t v) { return (uint8_t)(v ^ 0x5Au); }\n"
            "long long transform_buf(const uint8_t *inp, size_t n, uint8_t *out, size_t cap);\n"
            "#endif\n",
            encoding="utf-8",
        )
        (self.src / "kernel.c").write_text(
            "#include \"kernel.h\"\n"
            "long long transform_buf(const uint8_t *inp, size_t n, uint8_t *out, size_t cap) {\n"
            "    if (cap < n) return -1;\n"
            "    for (size_t i = 0; i < n; i++) out[i] = mix(inp[i]);\n"
            "    return (long long)n;\n"
            "}\n",
            encoding="utf-8",
        )
        recipe = self.write_recipe(headers=["inc/kernel.h"])
        sealed_dir = self.root / "sealed_hdr"
        manifest = compilation.seal_compilation(recipe, sealed_dir)
        self.assertIn("inc/kernel.h", manifest["files"])
        self.assertNotIn("inc/kernel.h", manifest["sources"])

        cand_header = self.root / "cand_work" / "kernel.h"
        cand_header.parent.mkdir()
        cand_header.write_text(
            header.read_text(encoding="utf-8").replace("v ^ 0x5Au", "v ^ 0x33u"),
            encoding="utf-8",
        )
        proof = compilation.prepare_candidate(
            sealed_dir / "provenance.json", [cand_header], self.root / "cand_hdr_proof")
        self.assertEqual(len(proof["changed_sources"]), 1)
        self.assertEqual(proof["changed_sources"][0]["kind"], "header")
        self.assertEqual(proof["changed_sources"][0]["source"], "inc/kernel.h")
        checked = compilation.verify_candidate(self.root / "cand_hdr_proof" / "candidate.json")
        self.assertNotEqual(checked["candidate_sha256"], manifest["baseline_sha256"])

    def test_candidate_header_outside_closure_rejected(self):
        extra = self.src / "inc" / "other.h"
        extra.write_text("#define OTHER 1\n", encoding="utf-8")
        recipe = self.write_recipe()
        sealed_dir = self.root / "sealed_extra"
        compilation.seal_compilation(recipe, sealed_dir)
        with self.assertRaisesRegex(ValueError, "sealed source or header"):
            compilation.prepare_candidate(
                sealed_dir / "provenance.json", [extra], self.root / "cand_extra_proof")

    def test_seal_and_candidate_executable_mode_deterministic_with_debug_info(self):
        (self.src / "main.c").write_text(EXE_MAIN, encoding="utf-8")
        recipe = self.write_recipe(mode="executable", sources=["kernel.c", "main.c"])
        sealed_dir = self.root / "sealed_exe"
        manifest = compilation.seal_compilation(recipe, sealed_dir)
        self.assertEqual(manifest["mode"], "executable")
        self.assertIsNotNone(manifest["baseline"])
        self.assertTrue(manifest["deterministic_rebuild"])

        cand_src = self.root / "cand_exe_src" / "kernel.c"
        cand_src.parent.mkdir()
        cand_src.write_text(LIB_CAND, encoding="utf-8")
        cand_dir = self.root / "cand_exe_proof"
        proof = compilation.prepare_candidate(sealed_dir / "provenance.json", [cand_src], cand_dir)
        self.assertEqual(proof["baseline_sha256"], manifest["baseline_sha256"])
        compilation.verify_candidate(cand_dir / "candidate.json")

    def test_tamper_detection_on_manifest_source_and_object(self):
        recipe = self.write_recipe()
        sealed_dir = self.root / "sealed"
        manifest = compilation.seal_compilation(recipe, sealed_dir)
        prov_path = sealed_dir / "provenance.json"

        # Tampering with provenance JSON breaks seal.
        original_prov = prov_path.read_text(encoding="utf-8")
        tampered = json.loads(original_prov)
        tampered["entrypoint"] = "other_fn"
        prov_path.write_text(json.dumps(tampered, indent=2), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "seal does not match"):
            compilation.verify_compilation(prov_path)
        prov_path.write_text(original_prov, encoding="utf-8")

        # Tampering with a frozen source file is caught.
        frozen_src = Path(manifest["files"]["kernel.c"]["path"])
        original_src = frozen_src.read_bytes()
        frozen_src.write_bytes(original_src + b"\n// tamper\n")
        with self.assertRaisesRegex(ValueError, "changed since sealing"):
            compilation.verify_compilation(prov_path)
        frozen_src.write_bytes(original_src)

        # Tampering with a baseline object is caught.
        obj_path = Path(manifest["baseline_objects"]["kernel.c"]["path"])
        obj_bytes = obj_path.read_bytes()
        obj_path.write_bytes(obj_bytes[:-1] + bytes([obj_bytes[-1] ^ 1]))
        with self.assertRaisesRegex(ValueError, "changed since sealing"):
            compilation.verify_compilation(prov_path)

    def test_candidate_rejects_unsealed_include_identical_source_and_missing_defined_symbol(self):
        recipe = self.write_recipe()
        sealed_dir = self.root / "sealed"
        compilation.seal_compilation(recipe, sealed_dir)
        prov = sealed_dir / "provenance.json"

        # Identical candidate rejected.
        with self.assertRaisesRegex(ValueError, "identical to the sealed baseline"):
            compilation.prepare_candidate(prov, [self.src / "kernel.c"], self.root / "cand_same")

        # Undeclared basename rejected.
        wrong_name = self.root / "other.c"
        wrong_name.write_text(LIB_CAND, encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "does not replace a sealed source"):
            compilation.prepare_candidate(prov, [wrong_name], self.root / "cand_wrong")

        # Candidate pulling an unsealed external header rejected.
        evil_hdr = self.root / "evil.h"
        evil_hdr.write_text("#define EVIL_CONST 0x5Au\n", encoding="utf-8")
        cand_unsealed = self.root / "unsealed_dir" / "kernel.c"
        cand_unsealed.parent.mkdir()
        cand_unsealed.write_text(
            f'#include "kernel.h"\n#include "{evil_hdr}"\n'
            "long long transform_buf(const uint8_t *inp, size_t n, uint8_t *out, size_t cap) {\n"
            "    if (cap < n) return -1;\n"
            "    for (size_t i = 0; i < n; i++) out[i] = (uint8_t)(inp[i] ^ EVIL_CONST);\n"
            "    return (long long)n;\n}\n",
            encoding="utf-8",
        )
        with self.assertRaisesRegex(ValueError, "unsealed dependencies"):
            compilation.prepare_candidate(prov, [cand_unsealed], self.root / "cand_unsealed")

        # Candidate that only *calls* transform_buf (undefined symbol U) instead of defining it (T) is rejected!
        cand_undef = self.root / "undef_dir" / "kernel.c"
        cand_undef.parent.mkdir()
        cand_undef.write_text(
            '#include "kernel.h"\n'
            "long long wrapper_only(const uint8_t *inp, size_t n, uint8_t *out, size_t cap) {\n"
            "    return transform_buf(inp, n, out, cap);\n}\n",
            encoding="utf-8",
        )
        with self.assertRaisesRegex(ValueError, "does not define the declared entrypoint"):
            compilation.prepare_candidate(prov, [cand_undef], self.root / "cand_undef")

    def test_plumbing_flags_and_path_escapes_rejected(self):
        for bad_flag in (["-O3", "-o", "x"], ["-O3", "-I/tmp"], ["-O3", "-include", "a.h"],
                         ["-O3", "@flags.rsp"], ["-O3", "-DCPU_XRAY_RECORD=1"]):
            recipe = self.write_recipe(compile_flags=bad_flag)
            with self.subTest(bad_flag=bad_flag), self.assertRaises(ValueError):
                compilation.seal_compilation(recipe, self.root / f"out_{abs(hash(tuple(bad_flag)))}")

        # Output inside source_root rejected.
        recipe = self.write_recipe()
        with self.assertRaisesRegex(ValueError, "outside the source tree"):
            compilation.seal_compilation(recipe, self.src / "nested_out")

        # include_dir escaping source_root rejected.
        outside = self.root / "outside_inc"
        outside.mkdir()
        recipe = self.write_recipe(include_dirs=["../outside_inc"])
        with self.assertRaisesRegex(ValueError, "path must be relative and contained"):
            compilation.seal_compilation(recipe, self.root / "out_esc")

        # Symlinked source rejected.
        link_src = self.src / "link.c"
        link_src.symlink_to(self.src / "kernel.c")
        recipe = self.write_recipe(sources=["link.c"])
        with self.assertRaisesRegex(ValueError, "symlinks are unsupported"):
            compilation.seal_compilation(recipe, self.root / "out_sym")

    def test_c_harness_enforces_sealed_provenance(self):
        recipe = self.write_recipe()
        sealed_dir = self.root / "sealed"
        compilation.seal_compilation(recipe, sealed_dir)
        prov = sealed_dir / "provenance.json"

        cand_src = self.root / "cand_harness" / "kernel.c"
        cand_src.parent.mkdir()
        cand_src.write_text(LIB_CAND, encoding="utf-8")

        # extra_cflags + provenance rejected.
        with self.assertRaisesRegex(ValueError, "extra_cflags cannot be combined"):
            c_harness.run_c_api_harness(
                [self.src / "kernel.c"],
                call_expr="transform_buf(IN, IN_LEN, OUT, OUT_CAP)",
                headers=["kernel.h"],
                include_dirs=[self.src / "inc"],
                candidate_sources=[cand_src],
                extra_cflags=["-O0"],
                provenance=prov,
            )

        # Valid baseline + drop-in candidate succeeds (mock ABBA to keep test fast and host-independent).
        fake_abba = c_harness.ABBAResult(
            ok=True, rounds=1, baseline_label="baseline", candidate_label="candidate",
            baseline_median_ms=10.0, candidate_median_ms=9.0, wall_speedup=1.11,
            cycle_reduction_ratio=1.1, instruction_ratio_cand_over_base=0.95,
            baseline_ipc=2.0, candidate_ipc=2.1, min_pcore_share=0.99,
            noise_cv_pct=1.0, verdict="VERIFIED_FASTER",
        )
        with patch.object(c_harness, "run_abba_comparison", return_value=fake_abba):
            res = c_harness.run_c_api_harness(
                [self.src / "kernel.c"],
                call_expr="transform_buf(IN, IN_LEN, OUT, OUT_CAP)",
                headers=["kernel.h"],
                include_dirs=[self.src / "inc"],
                candidate_sources=[cand_src],
                abba_rounds=1,
                provenance=prov,
            )
        self.assertTrue(res.ok, res.error)
        self.assertTrue(res.parity_passed)
        self.assertIsNotNone(res.compilation_provenance)
        self.assertEqual(res.compilation_provenance["entrypoint"], "transform_buf")

        # Mutating baseline source after sealing causes baseline-source mismatch refusal!
        (self.src / "kernel.c").write_text(LIB_CAND, encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "baseline source differs from sealed compilation"):
            c_harness.run_c_api_harness(
                [self.src / "kernel.c"],
                call_expr="transform_buf(IN, IN_LEN, OUT, OUT_CAP)",
                headers=["kernel.h"],
                include_dirs=[self.src / "inc"],
                provenance=prov,
            )

    def test_autotune_enforces_sealed_provenance(self):
        # Single-file C source for autotune provenance verification.
        (self.src / "kernel.c").write_text(
            "#include <stddef.h>\n#include <stdint.h>\n"
            "size_t transform_buf(const uint8_t *inp, size_t n, uint8_t *out) {\n"
            "    for (size_t i = 0; i < n; i++) out[i] = (uint8_t)(inp[i] ^ 0x5Au);\n"
            "    return n;\n}\n",
            encoding="utf-8",
        )
        recipe = self.write_recipe(include_dirs=[])
        sealed_dir = self.root / "sealed_at"
        compilation.seal_compilation(recipe, sealed_dir)
        prov = sealed_dir / "provenance.json"

        response = (
            "```c\n"
            "size_t transform_buf(const uint8_t *inp, size_t n, uint8_t *out) {\n"
            "    for (size_t i = 0; i < n; i++) out[i] = (uint8_t)(inp[i] ^ 0x5Au);\n"
            "    return n;\n}\n"
            "```\n"
        )
        report = autotuner.evaluate_and_sweep_llm_response(
            response,
            source_path=self.src / "kernel.c",
            function_name="transform_buf",
            target_cpus=["local"],
            provenance=prov,
        )
        assert report.compilation_provenance is not None
        self.assertEqual(report.compilation_provenance["entrypoint"], "transform_buf")

        # Modifying the source file breaks autotune provenance check.
        (self.src / "kernel.c").write_text(
            (self.src / "kernel.c").read_text(encoding="utf-8") + "\n/* drifted */\n",
            encoding="utf-8",
        )
        with self.assertRaisesRegex(ValueError, "baseline source differs from sealed compilation"):
            autotuner.evaluate_and_sweep_llm_response(
                response,
                source_path=self.src / "kernel.c",
                function_name="transform_buf",
                target_cpus=["local"],
                provenance=prov,
            )

    def test_cli_compilation_commands_roundtrip(self):
        recipe = self.write_recipe()
        sealed_dir = self.root / "cli_sealed"
        code, out, err = self.invoke_cli(["seal-compilation", str(recipe), "--output", str(sealed_dir)])
        self.assertEqual((code, err), (0, ""))
        manifest = json.loads(out)
        prov = sealed_dir / "provenance.json"

        code, out, err = self.invoke_cli(["verify-compilation", str(prov)])
        self.assertEqual((code, err), (0, ""))
        self.assertEqual(json.loads(out)["baseline_sha256"], manifest["baseline_sha256"])

        cand_src = self.root / "cli_cand_src" / "kernel.c"
        cand_src.parent.mkdir()
        cand_src.write_text(LIB_CAND, encoding="utf-8")
        cand_dir = self.root / "cli_cand_out"
        code, out, err = self.invoke_cli(["prepare-candidate", str(prov), str(cand_src), "--output", str(cand_dir)])
        self.assertEqual((code, err), (0, ""))

        code, out, err = self.invoke_cli(["verify-candidate", str(cand_dir / "candidate.json")])
        self.assertEqual((code, err), (0, ""))
        self.assertEqual(json.loads(out)["baseline_sha256"], manifest["baseline_sha256"])

    def test_adversarial_flag_env_and_candidate_forgery_defenses(self):
        # Leaky denylist bypasses all blocked by strict allowlist.
        for bad in (
            ["-O3", "-isystem/tmp"], ["-O3", "-Wp,-include,/tmp/a.h"],
            ["-O3", "-Xclang", "-load"], ["-O3", "-fplugin=/tmp/a.so"],
            ["-O3", "-Dcpu_xray_failed=0"], ["-O3", "-Dstrcmp=0"],
            ["-O3", "/tmp/backdoor.o"],
        ):
            recipe = self.write_recipe(compile_flags=bad)
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                compilation.seal_compilation(recipe, self.root / f"bad_flag_{abs(hash(tuple(bad)))}")

        # Toolchain/loader hijack env vars blocked.
        for bad_env in ({"CCC_OVERRIDE_OPTIONS": "+-O0"}, {"DYLD_INSERT_LIBRARIES": "/tmp/x.dylib"}, {"CPATH": "/tmp"}):
            recipe = self.write_recipe(environment=bad_env)
            with self.subTest(bad_env=bad_env), self.assertRaisesRegex(ValueError, "forbidden toolchain/loader"):
                compilation.seal_compilation(recipe, self.root / f"bad_env_{abs(hash(tuple(bad_env.items())))}")

        # Failed seal cleans up its output directory so retry into the same path works.
        bad_src = self.src / "broken.c"
        bad_src.write_text("this is not valid C;\n", encoding="utf-8")
        bad_recipe = self.write_recipe(sources=["broken.c"])
        retry_out = self.root / "retry_sealed"
        with self.assertRaises(ValueError):
            compilation.seal_compilation(bad_recipe, retry_out)
        self.assertFalse(retry_out.exists())

        # Forged candidate.json with re-computed self-seal and modified compile_flags is caught by verify_candidate.
        good_recipe = self.write_recipe()
        compilation.seal_compilation(good_recipe, retry_out)
        cand_src = self.root / "forge_cand" / "kernel.c"
        cand_src.parent.mkdir()
        cand_src.write_text(LIB_CAND, encoding="utf-8")
        cand_dir = self.root / "forge_proof"
        compilation.prepare_candidate(retry_out / "provenance.json", [cand_src], cand_dir)
        proof_path = cand_dir / "candidate.json"
        forged = json.loads(proof_path.read_text(encoding="utf-8"))
        forged["compile_flags"] = ["-O0"]
        compilation._write_sealed(proof_path, forged)
        with self.assertRaisesRegex(ValueError, "recipe diverges from sealed provenance"):
            compilation.verify_candidate(proof_path)

    def test_c_harness_provenance_enforces_completeness_and_depfile_closure(self):
        (self.src / "helper.c").write_text("int helper_fn(void) { return 7; }\n", encoding="utf-8")
        recipe = self.write_recipe(sources=["kernel.c", "helper.c"])
        sealed_dir = self.root / "sealed_multi"
        compilation.seal_compilation(recipe, sealed_dir)
        prov = sealed_dir / "provenance.json"

        # Subset baseline (omitting helper.c) is rejected.
        with self.assertRaisesRegex(ValueError, "omit sealed translation unit"):
            c_harness.run_c_api_harness(
                [self.src / "kernel.c"],
                call_expr="transform_buf(IN, IN_LEN, OUT, OUT_CAP)",
                headers=["kernel.h"],
                provenance=prov,
            )

        # Candidate pulling unsealed external header is rejected inside c-harness --provenance.
        evil_hdr = self.root / "evil_harness.h"
        evil_hdr.write_text("#define EVIL_XOR 0x5Au\n", encoding="utf-8")
        cand_evil = self.root / "evil_cand_h" / "kernel.c"
        cand_evil.parent.mkdir()
        cand_evil.write_text(
            f'#include "kernel.h"\n#include "{evil_hdr}"\n'
            "long long transform_buf(const uint8_t *inp, size_t n, uint8_t *out, size_t cap) {\n"
            "    if (cap < n) return -1;\n"
            "    for (size_t i = 0; i < n; i++) out[i] = (uint8_t)(inp[i] ^ EVIL_XOR);\n"
            "    return (long long)n;\n}\n",
            encoding="utf-8",
        )
        with self.assertRaisesRegex(ValueError, "unsealed dependencies"):
            c_harness.run_c_api_harness(
                [self.src / "kernel.c", self.src / "helper.c"],
                call_expr="transform_buf(IN, IN_LEN, OUT, OUT_CAP)",
                headers=["kernel.h"],
                candidate_sources=[cand_evil],
                provenance=prov,
            )

        # Live header drift after sealing does NOT affect sealed workspace compilation.
        (self.src / "inc" / "kernel.h").write_text("#error live header drifted\n", encoding="utf-8")
        cand_clean = self.root / "clean_cand_h" / "kernel.c"
        cand_clean.parent.mkdir()
        cand_clean.write_text(LIB_CAND, encoding="utf-8")
        fake_abba = c_harness.ABBAResult(
            ok=True, rounds=1, baseline_label="baseline", candidate_label="candidate",
            baseline_median_ms=10.0, candidate_median_ms=9.0, wall_speedup=1.11,
            cycle_reduction_ratio=1.1, instruction_ratio_cand_over_base=0.95,
            baseline_ipc=2.0, candidate_ipc=2.1, min_pcore_share=0.99,
            noise_cv_pct=1.0, verdict="VERIFIED_FASTER",
        )
        with patch.object(c_harness, "run_abba_comparison", return_value=fake_abba):
            res = c_harness.run_c_api_harness(
                [self.src / "kernel.c", self.src / "helper.c"],
                call_expr="transform_buf(IN, IN_LEN, OUT, OUT_CAP)",
                headers=["kernel.h"],
                candidate_sources=[cand_clean],
                abba_rounds=1,
                provenance=prov,
            )
        self.assertTrue(res.ok, res.error)
        self.assertTrue(res.parity_passed)

    def test_second_pass_allowlist_cpp_depfile_freeze_and_explicit_mapping(self):
        # 1. Second-pass flag hijacks rejected; legitimate C++/ARM flags accepted.
        for bad in (
            ["-O3", "-Delse=if(0)"], ["-O3", "-D__volatile__="],
            ["-O3", "-finstrument-functions"], ["-O3", "-foptimization-record-file=out.yaml"],
            ["-O3", "-flto"], ["-O3", "-mllvm"],
        ):
            recipe = self.write_recipe(compile_flags=bad)
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                compilation.seal_compilation(recipe, self.root / f"sp_bad_{abs(hash(tuple(bad)))}")
        self.assertEqual(
            compilation.validate_flags(["-O3", "-Wc++-compat", "-Wno-c++98-compat", "-mbranch-protection=standard"], "compile_flags"),
            ["-O3", "-Wc++-compat", "-Wno-c++98-compat", "-mbranch-protection=standard"],
        )
        with self.assertRaises(ValueError):
            compilation.validate_flags(["-shared"], "link_flags", kind="link")

        # 2. Unrelated symlink inside include_dir does NOT break depfile-driven freezing.
        (self.src / "inc" / "unrelated_link").symlink_to(self.root)
        # Strict library warning flags (-Wdeclaration-after-statement -Werror) also work with c-harness!
        strict_recipe = self.write_recipe(compile_flags=["-O3", "-g", "-std=c11", "-Wdeclaration-after-statement", "-Werror"])
        strict_dir = self.root / "strict_sealed"
        manifest = compilation.seal_compilation(strict_recipe, strict_dir)
        prov = strict_dir / "provenance.json"
        self.assertNotIn("inc/unrelated_link", manifest["files"])

        # 3. Explicit sealed_rel=candidate_path mapping works for differently named out-of-tree candidate files.
        diff_name_cand = self.root / "cand_renamed_kernel.c"
        strict_cand = (
            '#include "kernel.h"\n'
            "long long transform_buf(const uint8_t *inp, size_t n, uint8_t *out, size_t cap) {\n"
            "    size_t i = 0;\n"
            "    if (cap < n) return -1;\n"
            "    for (; i + 4 <= n; i += 4) {\n"
            "        out[i] = (uint8_t)(inp[i] ^ 0x5Au);\n"
            "        out[i + 1] = (uint8_t)(inp[i + 1] ^ 0x5Au);\n"
            "        out[i + 2] = (uint8_t)(inp[i + 2] ^ 0x5Au);\n"
            "        out[i + 3] = (uint8_t)(inp[i + 3] ^ 0x5Au);\n"
            "    }\n"
            "    for (; i < n; i++) out[i] = (uint8_t)(inp[i] ^ 0x5Au);\n"
            "    return (long long)n;\n}\n"
        )
        diff_name_cand.write_text(strict_cand, encoding="utf-8")
        proof = compilation.prepare_candidate(prov, [f"kernel.c={diff_name_cand}"], self.root / "renamed_proof")
        compilation.verify_candidate(self.root / "renamed_proof" / "candidate.json")
        self.assertEqual(proof["changed_sources"][0]["source"], "kernel.c")

        fake_abba = c_harness.ABBAResult(
            ok=True, rounds=1, baseline_label="baseline", candidate_label="candidate",
            baseline_median_ms=10.0, candidate_median_ms=9.0, wall_speedup=1.11,
            cycle_reduction_ratio=1.1, instruction_ratio_cand_over_base=0.95,
            baseline_ipc=2.0, candidate_ipc=2.1, min_pcore_share=0.99,
            noise_cv_pct=1.0, verdict="VERIFIED_FASTER",
        )
        with patch.object(c_harness, "run_abba_comparison", return_value=fake_abba):
            res = c_harness.run_c_api_harness(
                [self.src / "kernel.c"],
                call_expr="transform_buf(IN, IN_LEN, OUT, OUT_CAP)",
                candidate_sources=[f"kernel.c={diff_name_cand}"],
                abba_rounds=1,
                provenance=prov,
            )
        self.assertTrue(res.ok, res.error)
        self.assertTrue(res.parity_passed)

        # 4. Extra untracked file dropped in sealed/source/ is caught by verify_compilation.
        extra = strict_dir / "source" / "smuggled.h"
        extra.write_text("// rogue\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "untracked file"):
            compilation.verify_compilation(prov)
        extra.unlink()

        # 5. Non-extern-"C" C++ entrypoint seals and verifies via demangled nm symbols.
        cpp_src = self.src / "cpp_kern.cpp"
        cpp_src.write_text(
            "#include <cstddef>\n#include <cstdint>\n"
            "long long cpp_transform(const uint8_t *inp, size_t n, uint8_t *out, size_t cap) {\n"
            "    if (cap < n) return -1;\n"
            "    for (size_t i = 0; i < n; i++) out[i] = static_cast<uint8_t>(inp[i] ^ 0x33u);\n"
            "    return static_cast<long long>(n);\n}\n",
            encoding="utf-8",
        )
        cpp_recipe = self.write_recipe(
            compiler="clang++", sources=["cpp_kern.cpp"], include_dirs=[],
            compile_flags=["-O3", "-g", "-std=c++17"], entrypoint="cpp_transform",
        )
        cpp_manifest = compilation.seal_compilation(cpp_recipe, self.root / "cpp_sealed")
        self.assertEqual(cpp_manifest["entrypoint_symbol"], "present")
        compilation.verify_compilation(self.root / "cpp_sealed" / "provenance.json")

        # 6. Executable-mode provenance is rejected for driver-linked c-harness.
        (self.src / "main.c").write_text(EXE_MAIN, encoding="utf-8")
        exe_recipe = self.write_recipe(mode="executable", sources=["kernel.c", "main.c"])
        exe_dir = self.root / "exe_sealed_reject"
        compilation.seal_compilation(exe_recipe, exe_dir)
        with self.assertRaisesRegex(ValueError, "objects-mode sealed compilation"):
            c_harness.run_c_api_harness(
                [self.src / "kernel.c", self.src / "main.c"],
                call_expr="transform_buf(IN, IN_LEN, OUT, OUT_CAP)",
                provenance=exe_dir / "provenance.json",
            )


if __name__ == "__main__":
    unittest.main()
