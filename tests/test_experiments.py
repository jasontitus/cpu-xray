"""Deterministic acceptance/adversarial bundle tests; no Metal execution."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from metal_xray import experiments, measurement
from metal_xray.msl_source import mask_comments, mask_noncode


def request():
    return {"source": "#include <metal_stdlib>\nkernel void base() {}", "candidates": [{"label": "base"}, {"label": "fast"}],
            "buffers": [{"binding_index": 4, "size_bytes": 16, "writable": True}],
            "check_buffer_index": 4, "check_elements": 4, "check_dtype": "f32",
            "work": {"fixed": True, "operations": 4, "bytes": 16, "tokens": 2},
            "execution": {"idempotent": True, "reset": "before_sample"}}


def response(payload, speedup=1.2, *, drift=1.0):
    """Synthetic native observations, preserving temporal order and paired drift."""
    aa = payload["candidates"][0] == payload["candidates"][1]
    values = [[], []]
    rows = []
    for r in range(payload["abba_rounds"]):
        order = (0, 1, 1, 0) if r % 2 == 0 else (1, 0, 0, 1)
        for position, candidate in enumerate(order):
            us = 100 * drift * (1 + (r - 2) * 0.001)
            if candidate == 1 and not aa:
                us /= speedup
            rows.append({"round": r, "position": position, "candidate_index": candidate,
                         "gpu_us": us, "ok": True, "error": None, "phase": "measurement"})
            values[candidate].append(us)
    return {"ok": True, "device": {"name": "Test GPU", "registry_id": "123",
                                    "thermal_state_before": "nominal", "thermal_state_after": "nominal",
                                    "low_power_mode": False},
            "provenance": {"runner_sha256": "a" * 64, "runner_source_sha256": "b" * 64,
                           "compiler": "clang test", "sdk": "test-sdk", "fingerprint": "test-build"},
            "ordered_samples": rows,
            "results": [{"ok": True, "timing_ok": True, "parity_ok": True,
                         "total_checked_elems": payload["check_elements"], "samples_us": samples}
                        for samples in values]}


class MeasurementTests(unittest.TestCase):
    def compare(self, mutate=None, speedup=1.2):
        def execute(payload, host):
            raw = response(payload, speedup)
            if mutate:
                mutate(raw)
            return raw
        with patch.object(measurement, "_execute", side_effect=execute):
            return measurement.controlled_compare(request())

    def test_verified_gpu_gain_preserves_order_and_normalizes_work(self):
        result = self.compare()
        self.assertTrue(result["eligible"])
        self.assertEqual(result["verdict"], "GPU_TIMESTAMP_VERIFIED_FASTER")
        self.assertAlmostEqual(result["gpu_speedup"], 1.2)
        self.assertGreater(result["uncertainty"]["lower"], 1)
        self.assertAlmostEqual(result["normalized"][0]["gpu_us_per_operation"], 25)
        self.assertAlmostEqual(result["normalized"][0]["bytes_per_second"], 160000)
        rows = result["measurement"]["ordered_samples"]
        self.assertEqual([r["candidate_index"] for r in rows[:8]], [0, 1, 1, 0, 1, 0, 0, 1])
        self.assertEqual(set(result["controls"]), {"before", "after"})
        self.assertIn("not CPU PMU", result["limitations"][0])

    def test_bootstrap_uses_paired_round_variation(self):
        interval = measurement.paired_uncertainty([0.94, 0.97, 1, 1.03, 1.06])
        self.assertLess(interval["lower"], 1)
        self.assertGreater(interval["upper"], 1)
        self.assertEqual(interval, measurement.paired_uncertainty([0.94, 0.97, 1, 1.03, 1.06]))
        with self.assertRaises(ValueError):
            measurement.paired_uncertainty([1.2] * 4)

    def test_parity_and_regression_are_not_wins(self):
        self.assertEqual(self.compare(speedup=1)["verdict"], "INCONCLUSIVE")
        self.assertEqual(self.compare(speedup=0.9)["verdict"], "REGRESSION")

    def test_control_noise_floor_applies_to_both_speed_directions(self):
        for bias in (0.985, 1.015):
            for speedup, verdict in (
                (0.99, "INCONCLUSIVE"), (1.01, "INCONCLUSIVE"),
                (0.97, "REGRESSION"), (1.03, "GPU_TIMESTAMP_VERIFIED_FASTER"),
            ):
                with self.subTest(bias=bias, speedup=speedup):
                    def execute(payload, host):
                        raw = response(payload, speedup)
                        if payload["candidates"][0] == payload["candidates"][1]:
                            for row in raw["ordered_samples"]:
                                if row["candidate_index"] == 1:
                                    row["gpu_us"] *= bias
                            raw["results"][1]["samples_us"] = [
                                row["gpu_us"] for row in raw["ordered_samples"]
                                if row["candidate_index"] == 1
                            ]
                        return raw

                    with patch.object(measurement, "_execute", side_effect=execute):
                        result = measurement.controlled_compare(request())
                    self.assertTrue(result["eligible"], result)
                    self.assertEqual(result["verdict"], verdict)
                    self.assertGreater(result["control_noise_floor"], 1.01)

    def test_rejects_incomplete_reordered_and_failed_raw_evidence(self):
        mutations = [lambda r: r["ordered_samples"].pop(),
                     lambda r: r["ordered_samples"].reverse(),
                     lambda r: r["ordered_samples"][0].update(ok=False, error="GPU failed"),
                     lambda r: r["results"][1].update(timing_ok=False),
                     lambda r: r["results"][1].update(parity_ok=False),
                     lambda r: r["results"][1].update(total_checked_elems=3),
                     lambda r: r["results"][0].update(oob_write_count=1),
                     lambda r: r["results"][1].update(guard_corrupted_bytes=1),
                     lambda r: r["results"][1]["samples_us"].pop(),
                     lambda r: r["device"].update(thermal_state_after="serious"),
                     lambda r: r["device"].update(thermal_state_after=False),
                     lambda r: r["ordered_samples"][0].update(round=False),
                     lambda r: r["device"].pop("registry_id"),
                     lambda r: r.pop("provenance")]
        for mutate in mutations:
            with self.subTest(mutation=mutate):
                result = self.compare(mutate)
                self.assertFalse(result["eligible"])
                self.assertEqual(result["verdict"], "EVIDENCE_FAILED")

    def test_failed_warmup_is_not_hidden_by_valid_timing_samples(self):
        def mutate(raw):
            raw["ordered_samples"].insert(0, {"phase": "warmup", "ok": False, "gpu_us": None, "error": "timeout"})
        self.assertFalse(self.compare(mutate)["eligible"])

    def test_aa_noise_and_temporal_drift_gate_large_apparent_gain(self):
        for kind in ("bias", "drift", "device", "noise"):
            calls = []
            def execute(payload, host):
                calls.append(payload)
                raw = response(payload, 2, drift=1.15 if kind == "drift" and len(calls) == 3 else 1)
                if kind == "device" and len(calls) == 3:
                    raw["device"]["registry_id"] = "456"
                if kind in ("bias", "noise") and len(calls) == 1:
                    for row in raw["ordered_samples"]:
                        if row["candidate_index"] == 1:
                            row["gpu_us"] *= 1.05 if kind == "bias" else (1.2 if row["round"] % 2 else 0.8)
                    raw["results"][1]["samples_us"] = [r["gpu_us"] for r in raw["ordered_samples"] if r["candidate_index"] == 1]
                return raw
            with self.subTest(kind=kind), patch.object(measurement, "_execute", side_effect=execute):
                self.assertFalse(measurement.controlled_compare(request())["eligible"])

    def test_request_extents_work_and_repeat_semantics(self):
        bad = [lambda p: p.pop("check_elements"), lambda p: p["work"].update(fixed=False),
               lambda p: p.update(check_elements=5), lambda p: p.update(candidates=[{}]),
               lambda p: p.update(repeats_per_cb=2, execution={"idempotent": False, "reset": "before_sample"})]
        for mutate in bad:
            p = request()
            mutate(p)
            with patch.object(measurement, "_execute") as execute:
                result = measurement.controlled_compare(p)
            self.assertEqual(result["verdict"], "INVALID_REQUEST")
            execute.assert_not_called()
        p = request()
        p.update(repeats_per_cb=3, execution={"idempotent": False, "reset": "before_dispatch"}, diagnostic_counters=True)
        with patch.object(measurement, "_execute", side_effect=lambda p, h: response(p)) as execute:
            result = measurement.controlled_compare(p)
        self.assertTrue(result["eligible"])
        for call in execute.call_args_list:
            self.assertTrue(call.args[0]["reset_between_repetitions"])
            self.assertNotIn("diagnostic_counters", call.args[0])

    def test_mutable_headers_reject_public_comparisons_before_execution(self):
        dependencies = ['#include "mutable.h"', "#include <other_sdk_header>",
                        "#define HEADER \"mutable.h\"\n#include HEADER",
                        "#if 0\n#include \"inactive.h\"\n#endif",
                        "/* preceding\ncomment */ #include \"mutable.h\"",
                        "%:include \"mutable.h\"", "#inc\\\nlude \"mutable.h\"",
                        '#define OPEN "/*"\n#include "mutable.h"\n#define CLOSE "*/"',
                        '#define OPEN "\\\"/*"\n#include "mutable.h"\n#define CLOSE "*/"',
                        '#define OPEN R"tag(/*)tag"\n#include "mutable.h"\n#define CLOSE "*/"',
                        '#define OPEN "/*"\n#inc??/\nlude "mutable.h"\n#define CLOSE "*/"',
                        '#define OPEN "/*"\n#inc\\\r\nlude "mutable.h"\n#define CLOSE "*/"']
        for location in ("root", "candidate", "step"):
            for dependency in dependencies:
                with self.subTest(location=location, dependency=dependency):
                    payload = request()
                    source = dependency + "\nkernel void fast() {}"
                    if location == "root":
                        payload["source"] = source
                    elif location == "candidate":
                        payload["candidates"][1]["source"] = source
                    else:
                        payload["candidates"][1]["steps"] = [{"source": source}]
                    with patch.object(measurement, "_execute") as execute:
                        result = measurement.controlled_compare(payload)
                    execute.assert_not_called()
                    self.assertEqual(result["verdict"], "INVALID_REQUEST")
                    self.assertFalse(result["eligible"])
                    self.assertIn("source include dependency", result["error"])

    def test_lexical_masks_preserve_literal_boundaries_and_offsets(self):
        literals = ['"/* not a comment */"', '"escaped \\" // literal"',
                    "'\\''", 'u8R"tag(// "quoted"\n/* raw */)tag"', 'LR"(raw)"']
        for literal in literals:
            with self.subTest(literal=literal):
                source = literal + " /* real\r\ncomment */ kernel // tail\n"
                comments = mask_comments(source)
                code = mask_noncode(source)
                self.assertEqual(comments, literal + " " * 8 + "\r\n" + " " * 10 + " kernel " + " " * 7 + "\n")
                self.assertEqual(code[:len(literal)], "".join(char if char in "\r\n" else " " for char in literal))
                self.assertEqual(code[len(literal):], comments[len(literal):])
                self.assertEqual(len(code), len(source))
        source = "constant uint count = 1'024; // units\n"
        self.assertEqual(mask_comments(source), "constant uint count = 1'024; " + " " * 8 + "\n")
        self.assertEqual(mask_noncode(source), mask_comments(source))

    def test_source_validation_ignores_literal_and_comment_directives(self):
        source = ('#include /* SDK */ <metal_stdlib>\n'
                  'const char *raw = u8R"tag(\n#include "not-a-dependency.h"\n'
                  '__has_include("also-literal.h")\n)tag";\n'
                  'const char *quoted = "\\\"/*";\n'
                  '// continued comment \\\n#include "comment.h"\n'
                  '/* #include "block-comment.h" */\n')
        source += "#include <metal_simdgroup>\n#include <metal_math>\n"
        source += "#include <metal_logging>\n#include <metal_tensor>\n#include <metal_cooperative_tensor>\n"
        source += "constant uint count = 1'024;\n"
        measurement.validate_source(source)
        with self.assertRaisesRegex(ValueError, "source include dependency"):
            measurement.validate_source(source + '#include "real.h"\n')
        with self.assertRaisesRegex(ValueError, "source include dependency"):
            measurement.validate_source(source + '#include <other_sdk_header>\n')
        with self.assertRaisesRegex(ValueError, "conditional/external"):
            measurement.validate_source('#if __has_include("real.h")\n#endif')
    def test_request_rejects_nonobject_payload(self):
        for payload in ([], None, "request", 1):
            with self.subTest(payload=payload), self.assertRaisesRegex(ValueError, "request must be an object"):
                measurement.validate_request(payload, 5)

    def test_timeout_and_interrupt_retain_completed_control(self):
        for error, verdict in ((TimeoutError("deadline"), "EVIDENCE_FAILED"), (KeyboardInterrupt(), "INTERRUPTED")):
            calls = []
            def execute(payload, host):
                calls.append(payload)
                if len(calls) == 2:
                    raise error
                return response(payload)
            with patch.object(measurement, "_execute", side_effect=execute):
                result = measurement.controlled_compare(request())
            self.assertEqual(result["verdict"], verdict)
            self.assertFalse(result["eligible"])
            self.assertIn("raw", result["controls"]["before"])


class ExperimentTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        (self.root / "base.metal").write_text("#include <metal_stdlib>\nkernel void base() {}")
        (self.root / "fast.metal").write_text("#include <metal_stdlib>\nkernel void fast() {}")
        (self.root / "input.bin").write_bytes(bytes(range(16)))
        case = {k: v for k, v in request().items() if k not in ("source", "candidates")}
        case.update(id="small", shape=[4], dtype="f32", layout="contiguous", device="Test GPU", host="local")
        case["buffers"].append({"binding_index": 0, "size_bytes": 16, "writable": False, "data_file": "input.bin"})
        baseline = {"id": "base", "source": "base.metal", "function_name": "base", "grid": [4, 1, 1], "threads": [4, 1, 1]}
        fast = dict(baseline, id="fast", source="fast.metal", function_name="fast", hypothesis="Eliminate redundant pass")
        self.manifest = {"version": 1, "baseline": baseline, "candidates": [fast], "cases": [case],
                         "fingerprint": {"device": "Test GPU", "toolchain": "clang test", "api": "base", "workload": "four"}}
        self.manifest_path = self.root / "experiment.json"

    def run_bundle(self, executor=None):
        self.manifest_path.write_text(json.dumps(self.manifest))
        with patch.object(measurement, "_execute", side_effect=executor or (lambda p, h: response(p))):
            return experiments.run_experiment(self.manifest_path, self.root / "bundle")

    def test_parsed_manifest_and_frozen_bytes_share_one_snapshot(self):
        self.manifest_path.write_text(json.dumps(self.manifest))
        changed = copy.deepcopy(self.manifest)
        changed["candidates"][0]["hypothesis"] = "Changed after the first manifest read"
        read_bytes = Path.read_bytes
        manifest_key = str(self.manifest_path.resolve())
        manifest_reads = []
        def changing_read(path):
            data = read_bytes(path)
            if str(path) == manifest_key:
                manifest_reads.append(data)
                if len(manifest_reads) == 1:
                    path.write_text(json.dumps(changed))
            return data
        def changing_text_read(path, encoding=None, errors=None):
            return changing_read(path).decode(encoding or "utf-8", errors or "strict")
        with patch.object(Path, "read_bytes", new=changing_read), patch.object(Path, "read_text", new=changing_text_read):
            loaded = experiments.load_manifest(self.manifest_path)
        frozen = json.loads(loaded["_files"][manifest_key])
        self.assertEqual(loaded["candidates"][0]["hypothesis"], self.manifest["candidates"][0]["hypothesis"])
        self.assertEqual(frozen["candidates"], loaded["candidates"])
        self.assertNotEqual(json.loads(self.manifest_path.read_bytes())["candidates"], loaded["candidates"])


    def use_zig_sources(self):
        self.zig = self.root / "app.zig"
        self.zig.write_text(
            'pub const baseline = @embedFile("base.metal");\n'
            'pub const candidate = @embedFile("fast.metal");\n'
        )
        self.manifest["baseline"].update(source="app.zig", zig_symbol="baseline")
        self.manifest["candidates"][0].update(source="app.zig", zig_symbol="candidate")

    def test_zig_bundle_retains_host_dependencies_and_extracted_requests(self):
        self.use_zig_sources()
        result = self.run_bundle()
        self.assertEqual(result["accepted_candidate"], "fast")
        self.assertTrue(experiments.validate_artifacts(self.root / "bundle")["ok"])
        originals = {Path(ref["original_path"]).name for ref in result["artifacts"] if "original_path" in ref}
        self.assertTrue({"app.zig", "base.metal", "fast.metal"} <= originals)
        for phase, serial in (("screening", 0), ("confirmation", 1)):
            retained = json.loads((self.root / ("bundle/%s/%04d-request.json" % (phase, serial))).read_text())
            self.assertEqual(retained["candidates"][0]["source"], (self.root / "base.metal").read_text())
            self.assertEqual(retained["candidates"][1]["source"], (self.root / "fast.metal").read_text())

    def test_zig_requests_use_frozen_extraction_after_originals_disappear(self):
        self.use_zig_sources()
        self.manifest_path.write_text(json.dumps(self.manifest))
        loaded = experiments.load_manifest(self.manifest_path)
        self.zig.unlink()
        (self.root / "base.metal").unlink()
        (self.root / "fast.metal").unlink()
        payload = experiments.build_request(loaded, loaded["baseline"], loaded["candidates"][0], loaded["cases"][0])
        self.assertEqual(payload["candidates"][0]["source"], "#include <metal_stdlib>\nkernel void base() {}")
        self.assertEqual(payload["candidates"][1]["source"], "#include <metal_stdlib>\nkernel void fast() {}")

    def use_source_data_alias(self, kind):
        if kind in ("zig_host", "embed"):
            self.use_zig_sources()
        target = (self.root / {"metal": "base.metal", "zig_host": "app.zig",
                               "embed": "base.metal", "input": "input.bin"}[kind]).resolve()
        original = target.read_bytes()
        alias = self.root / (kind + "-input")
        alias.symlink_to(target.name)
        buffers = self.manifest["cases"][0]["buffers"]
        buffers[1].update(data_file=target.name, size_bytes=len(original))
        buffers[2:] = [dict(buffers[1], binding_index=1, data_file=alias.name)]
        return target, original

    def test_source_and_duplicate_data_aliases_share_first_snapshot(self):
        for kind in ("metal", "zig_host", "embed", "input"):
            with self.subTest(kind=kind):
                target, original = self.use_source_data_alias(kind)
                expected_sources = [(self.root / name).read_text() for name in ("base.metal", "fast.metal")]
                self.manifest_path.write_text(json.dumps(self.manifest))
                read_bytes = Path.read_bytes
                changed = []
                def changing_read(path):
                    data = read_bytes(path)
                    if path == target and not changed:
                        changed.append(True)
                        path.write_bytes(b"x" * len(original))
                    return data
                try:
                    with patch.object(Path, "read_bytes", new=changing_read):
                        loaded = experiments.load_manifest(self.manifest_path)
                    payload = experiments.build_request(
                        loaded, loaded["baseline"], loaded["candidates"][0], loaded["cases"][0])
                    self.assertEqual([c["source"] for c in payload["candidates"]], expected_sources)
                    self.assertEqual([bytes.fromhex(b["hex"]) for b in payload["buffers"][1:]],
                                     [original, original])
                    self.assertEqual(loaded["_files"][str(target.resolve())], original)
                    self.assertNotEqual(target.read_bytes(), original)
                finally:
                    target.write_bytes(original)

    def test_source_data_aliases_retain_executed_snapshot_and_reject_mutation(self):
        for kind in ("metal", "zig_host", "embed", "input"):
            with self.subTest(kind=kind):
                target, original = self.use_source_data_alias(kind)
                expected_sources = {name: (self.root / (name + ".metal")).read_text() for name in ("base", "fast")}
                self.manifest_path.write_text(json.dumps(self.manifest))
                output = self.root / ("bundle-" + kind)
                executed = []
                def execute(payload, host):
                    executed.append(payload)
                    target.write_bytes(b"x" * len(original))
                    return response(payload)
                try:
                    with patch.object(measurement, "_execute", side_effect=execute):
                        result = experiments.run_experiment(self.manifest_path, output)
                    self.assertTrue(executed)
                    for payload in executed:
                        for candidate in payload["candidates"]:
                            self.assertEqual(candidate["source"], expected_sources[candidate["label"]])
                        self.assertEqual([bytes.fromhex(b["hex"]) for b in payload["buffers"][1:]],
                                         [original, original])
                    retained = json.loads((output / "screening/0000-request.json").read_text())
                    self.assertEqual([c["source"] for c in retained["candidates"]],
                                     [expected_sources["base"], expected_sources["fast"]])
                    self.assertEqual([bytes.fromhex(b["hex"]) for b in retained["buffers"][1:]],
                                     [original, original])
                    frozen = next(ref for ref in result["artifacts"]
                                  if ref.get("original_path") == str(target.resolve()))
                    self.assertEqual((output / frozen["path"]).read_bytes(), original)
                    self.assertEqual(result["status"], "error")
                    self.assertIsNone(result["accepted_candidate"])
                    self.assertIn("original artifact changed", " ".join(result["errors"]))
                    self.assertTrue(experiments.validate_artifacts(output)["ok"])
                finally:
                    target.write_bytes(original)

    def test_source_data_alias_mutation_during_freeze_cannot_replace_evidence(self):
        for kind in ("metal", "zig_host", "embed", "input"):
            with self.subTest(kind=kind):
                target, original = self.use_source_data_alias(kind)
                self.manifest_path.write_text(json.dumps(self.manifest))
                output = self.root / ("bundle-" + kind)
                read_bytes = Path.read_bytes
                changed = []
                def changing_read(path):
                    data = read_bytes(path)
                    if path == target and not changed:
                        changed.append(True)
                        path.write_bytes(b"x" * len(original))
                    return data
                try:
                    with patch.object(Path, "read_bytes", new=changing_read), patch.object(measurement, "_execute") as execute:
                        result = experiments.run_experiment(self.manifest_path, output)
                    self.assertEqual(result["status"], "error")
                    self.assertIsNone(result["accepted_candidate"])
                    self.assertIn("original artifact changed", " ".join(result["errors"]))
                    execute.assert_not_called()
                    frozen = next(ref for ref in result["artifacts"]
                                  if ref.get("original_path") == str(target.resolve()))
                    self.assertEqual((output / frozen["path"]).read_bytes(), original)
                    self.assertTrue(experiments.validate_artifacts(output)["ok"])
                finally:
                    target.write_bytes(original)

    def test_manifest_source_format_uses_symlink_filename_before_resolution(self):
        expected = (self.root / "base.metal").read_text()
        for kind in ("zig-selected", "zig-inferred", "metal"):
            with self.subTest(kind=kind):
                is_zig = kind.startswith("zig")
                target = self.root / ("extensionless-" + kind if is_zig else "raw-source.zig")
                target.write_text('pub const shader = @embedFile("base.metal");\n' if is_zig else expected)
                alias = self.root / ("source-" + kind + (".zig" if is_zig else ".metal"))
                alias.symlink_to(target.name)
                self.manifest["baseline"]["source"] = alias.name
                if kind == "zig-selected":
                    self.manifest["baseline"]["zig_symbol"] = "shader"
                else:
                    self.manifest["baseline"].pop("zig_symbol", None)
                self.manifest_path.write_text(json.dumps(self.manifest))
                loaded = experiments.load_manifest(self.manifest_path)
                payload = experiments.build_request(
                    loaded, loaded["baseline"], loaded["candidates"][0], loaded["cases"][0])
                self.assertEqual(payload["candidates"][0]["source"], expected)
                self.assertEqual(loaded["_files"][str(target.resolve())], target.read_bytes())

    def use_candidate_symlink(self, kind):
        directory = self.root / kind
        directory.mkdir()
        source = (self.root / "fast.metal").read_bytes()
        original = directory / "fast-v1.metal"
        replacement = directory / "fast-v2.metal"
        original.write_bytes(source)
        replacement.write_bytes(source + b"\n// replacement\n")
        alias = directory / "candidate.metal"
        candidate = self.manifest["candidates"][0]
        candidate.pop("zig_symbol", None)
        if kind == "zig":
            original = directory / "host-v1"
            replacement = directory / "host-v2"
            original.write_text('pub const shader = @embedFile("fast-v1.metal");\n')
            replacement.write_text('pub const shader = @embedFile("fast-v2.metal");\n')
            alias = directory / "candidate.zig"
        alias.symlink_to(original.name)
        selected = alias
        if kind == "embed":
            selected = directory / "candidate.zig"
            selected.write_text('pub const shader = @embedFile("candidate.metal");\n')
        candidate["source"] = str(selected.relative_to(self.root))
        return alias, original, replacement, source

    def test_unchanged_source_and_embed_symlinks_confirm_frozen_source(self):
        for kind in ("metal", "zig", "embed"):
            with self.subTest(kind=kind):
                _, _, _, source = self.use_candidate_symlink(kind)
                self.manifest_path.write_text(json.dumps(self.manifest))
                output = self.root / ("bundle-" + kind)
                with patch.object(measurement, "_execute", side_effect=lambda p, h: response(p)):
                    result = experiments.run_experiment(self.manifest_path, output)
                self.assertEqual(result["status"], "accepted")
                self.assertEqual(result["accepted_candidate"], "fast")
                for phase, serial in (("screening", 0), ("confirmation", 1)):
                    retained = json.loads((output / ("%s/%04d-request.json" % (phase, serial))).read_text())
                    self.assertEqual(retained["candidates"][1]["source"], source.decode())
                self.assertTrue(experiments.validate_artifacts(output)["ok"])

    def test_retargeted_source_and_embed_symlinks_block_confirmation(self):
        summarize = experiments.summarize_matrix
        for kind in ("metal", "zig", "embed"):
            with self.subTest(kind=kind):
                alias, original, replacement, source = self.use_candidate_symlink(kind)
                original_bytes = original.read_bytes()
                self.manifest_path.write_text(json.dumps(self.manifest))
                output = self.root / ("bundle-" + kind)
                measured = []
                def execute(payload, host):
                    if payload["candidates"][0] != payload["candidates"][1]:
                        measured.append(payload["candidates"][1]["source"])
                    return response(payload)
                def retarget_after_screening(candidate_id, rows):
                    summary = summarize(candidate_id, rows)
                    alias.unlink()
                    alias.symlink_to(replacement.name)
                    return summary
                with patch.object(measurement, "_execute", side_effect=execute), \
                        patch.object(experiments, "summarize_matrix", side_effect=retarget_after_screening):
                    result = experiments.run_experiment(self.manifest_path, output)
                self.assertTrue(result["screening"][0]["eligible"])
                self.assertEqual(result["selected_candidate"], "fast")
                self.assertEqual(result["status"], "error")
                self.assertIsNone(result["accepted_candidate"])
                self.assertEqual(measured, [source.decode()])
                self.assertFalse(result["confirmation"]["cases"])
                self.assertIn("original source dependency changed", " ".join(result["errors"]))
                self.assertEqual(original.read_bytes(), original_bytes)
                self.assertEqual(alias.resolve(), replacement.resolve())
                retained = json.loads((output / "screening/0000-request.json").read_text())
                self.assertEqual(retained["candidates"][1]["source"], source.decode())
                self.assertTrue(experiments.validate_artifacts(output)["ok"])

    def test_mutating_zig_embed_invalidates_experiment_evidence(self):
        self.use_zig_sources()
        def execute(payload, host):
            (self.root / "fast.metal").write_text("kernel void changed() {}")
            return response(payload)
        result = self.run_bundle(execute)
        self.assertEqual(result["status"], "error")
        self.assertIsNone(result["accepted_candidate"])
        self.assertIn("original artifact changed", " ".join(result["errors"]))

    def test_zig_embedded_mutable_metal_includes_are_rejected(self):
        self.use_zig_sources()
        (self.root / "fast.metal").write_text('#include "mutable.h"\nkernel void fast() {}')
        result = self.run_bundle()
        self.assertEqual(result["status"], "error")
        self.assertIsNone(result["accepted_candidate"])
        self.assertIn("source include dependency", " ".join(result["errors"]))

    def test_freezes_sources_inputs_requests_and_independent_confirmation(self):
        result = self.run_bundle()
        self.assertEqual(result["accepted_candidate"], "fast")
        self.assertEqual(result["status"], "accepted")
        self.assertTrue(experiments.validate_artifacts(self.root / "bundle")["ok"])
        retained = json.loads((self.root / "bundle/screening/0000-request.json").read_text())
        self.assertEqual(retained["buffers"][1]["hex"], bytes(range(16)).hex())
        self.assertEqual(result["confirmation"]["cases"][0]["case_id"], "small")
        self.assertEqual(result["confirmation"]["cases"][0]["result"]["measurement"]["provenance"]["compiler"], "clang test")
        with self.assertRaises(FileExistsError):
            experiments.run_experiment(self.manifest_path, self.root / "bundle")

    def test_matrix_regression_blocks_geomean_winner(self):
        large = copy.deepcopy(self.manifest["cases"][0])
        large.update(id="large", shape=[8], check_elements=8, dispatch={"grid": [8, 1, 1], "threads": [8, 1, 1]})
        large["buffers"][0]["size_bytes"] = 32
        large["work"]["operations"] = 8
        self.manifest["cases"].append(large)
        result = self.run_bundle(lambda p, h: response(p, 1.5 if p["check_elements"] == 4 else 0.97))
        self.assertIsNone(result["accepted_candidate"])
        self.assertIsNone(result["selected_candidate"])
        self.assertEqual(len(result["screening"][0]["cases"]), 2)

    def test_fresh_confirmation_failure_does_not_try_runner_up(self):
        second = dict(self.manifest["candidates"][0], id="second")
        self.manifest["candidates"].append(second)
        measured = []
        def execute(p, host):
            candidate = p["candidates"][1]["label"]
            if candidate != "base":
                measured.append(candidate)
            speed = 1.3 if candidate == "fast" and measured.count("fast") == 1 else 1.1
            if candidate == "fast" and measured.count("fast") == 2:
                speed = 0.9
            return response(p, speed)
        result = self.run_bundle(execute)
        self.assertEqual(result["selected_candidate"], "fast")
        self.assertIsNone(result["accepted_candidate"])
        self.assertEqual(measured, ["fast", "second", "fast"])

    def test_artifact_tampering_and_source_mutation_fail_closed(self):
        mutated = []
        def execute(p, host):
            if not mutated:
                (self.root / "fast.metal").write_text("changed")
                mutated.append(True)
            return response(p)
        result = self.run_bundle(execute)
        self.assertEqual(result["status"], "error")
        self.assertIsNone(result["accepted_candidate"])
        self.assertIn("original artifact changed", result["errors"][0])
        artifact = self.root / "bundle" / result["artifacts"][0]["path"]
        artifact.write_text("tampered")
        self.assertFalse(experiments.validate_artifacts(self.root / "bundle")["ok"])

    def test_mutated_retained_result_cannot_pass_acceptance(self):
        calls = []
        def execute(p, host):
            calls.append(p)
            if len(calls) == 4:
                (self.root / "bundle/screening/0000-result.json").write_text("tampered")
            return response(p)
        result = self.run_bundle(execute)
        self.assertEqual(result["status"], "error")
        self.assertIsNone(result["accepted_candidate"])
        self.assertIn("checksum mismatch", result["errors"][0])

    def test_interruption_retains_raw_case_result(self):
        calls = []
        def execute(p, host):
            calls.append(p)
            if len(calls) == 2:
                raise KeyboardInterrupt
            return response(p)
        result = self.run_bundle(execute)
        self.assertEqual(result["status"], "interrupted")
        self.assertIsNone(result["accepted_candidate"])
        raw = result["screening"][0]["cases"][0]["result"]
        self.assertIn("before", raw["controls"])
        self.assertTrue(experiments.validate_artifacts(self.root / "bundle")["ok"])

    def test_structured_interrupt_stops_entire_matrix_and_retains_response(self):
        self.manifest["candidates"].append(dict(self.manifest["candidates"][0], id="second"))
        second_case = copy.deepcopy(self.manifest["cases"][0])
        second_case["id"] = "second-case"
        self.manifest["cases"].append(second_case)
        calls = []
        def execute(p, host):
            calls.append(p)
            if len(calls) == 2:
                return {"ok": False, "error_kind": "interrupt", "error": "native probe interrupted"}
            return response(p)
        result = self.run_bundle(execute)
        self.assertEqual(result["status"], "interrupted")
        self.assertIsNone(result["accepted_candidate"])
        self.assertEqual(len(calls), 2)
        self.assertEqual(len(result["screening"]), 1)
        self.assertEqual(len(result["screening"][0]["cases"]), 1)
        measured = result["screening"][0]["cases"][0]["result"]
        self.assertEqual(measured["verdict"], "INTERRUPTED")
        self.assertEqual(measured["measurement"]["error_kind"], "interrupt")
        self.assertIn("before", measured["controls"])
        self.assertTrue(experiments.validate_artifacts(self.root / "bundle")["ok"])

    def test_case_dispatch_cannot_silently_override_explicit_steps(self):
        self.manifest["candidates"][0]["steps"] = [
            {"function_name": "fast", "grid": [4, 1, 1], "threads": [4, 1, 1]}]
        self.manifest["cases"][0]["dispatch"] = {"grid": [8, 1, 1]}
        self.manifest_path.write_text(json.dumps(self.manifest))
        with patch.object(measurement, "_execute") as execute:
            result = experiments.run_experiment(self.manifest_path, self.root / "bundle")
        execute.assert_not_called()
        self.assertEqual(result["status"], "error")
        self.assertIsNone(result["accepted_candidate"])
        self.assertIn("dispatch overrides cannot be combined", result["errors"][0])

    def test_external_include_and_missing_matrix_metadata_reject_before_gpu(self):
        for invalid in ("include", "layout"):
            with self.subTest(invalid=invalid):
                if invalid == "include":
                    (self.root / "fast.metal").write_text('#include "mutable.h"\nkernel void fast() {}')
                else:
                    (self.root / "fast.metal").write_text("kernel void fast() {}")
                    self.manifest["cases"][0].pop("layout")
                self.manifest_path.write_text(json.dumps(self.manifest))
                with patch.object(measurement, "_execute") as execute:
                    result = experiments.run_experiment(self.manifest_path, self.root / invalid)
                execute.assert_not_called()
                self.assertEqual(result["status"], "error")
                self.assertIsNone(result["accepted_candidate"])

    def test_every_declared_host_is_screened_and_confirmed(self):
        case = self.manifest["cases"][0]
        case.pop("host")
        case["hosts"] = ["local", "remote"]
        seen = []
        def execute(p, host):
            if p["candidates"][0] != p["candidates"][1]:
                seen.append(host)
            raw = response(p)
            raw["device"]["registry_id"] = "123" if host == "local" else "456"
            return raw
        result = self.run_bundle(execute)
        self.assertEqual(result["accepted_candidate"], "fast")
        self.assertEqual(seen, ["local", "remote", "local", "remote"])
        self.assertEqual([row["host"] for row in result["confirmation"]["cases"]], ["local", "remote"])

    def test_confirmation_rejects_same_name_different_physical_device(self):
        calls = []
        def execute(p, host):
            calls.append(p)
            raw = response(p)
            if len(calls) > 3:
                raw["device"]["registry_id"] = "456"
            return raw
        result = self.run_bundle(execute)
        self.assertEqual(result["selected_candidate"], "fast")
        self.assertIsNone(result["accepted_candidate"])
        self.assertIn("device or toolchain changed", result["confirmation"]["error"])

    def test_device_case_mismatch_never_selects(self):
        self.manifest["cases"][0]["device"] = "Different GPU"
        result = self.run_bundle()
        self.assertIsNone(result["accepted_candidate"])
        self.assertIn("declared matrix device", result["screening"][0]["cases"][0]["result"]["error"])


if __name__ == "__main__":
    unittest.main()
