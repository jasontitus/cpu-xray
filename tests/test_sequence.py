"""Tests for call-sequence record/replay (`sequence.py`), `-DCPU_XRAY_RECORD`, reset policies & coverage."""
from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest.mock import patch

from cpu_xray import c_harness, cli, compilation, sequence


STREAM_HEADER = """\
#ifndef STREAM_CODEC_H
#define STREAM_CODEC_H
#include <stddef.h>
#include <stdint.h>
typedef struct { uint32_t state; } stream_ctx;
stream_ctx *stream_init(void);
void stream_reset(stream_ctx *ctx);
void stream_free(stream_ctx *ctx);
long long stream_step(stream_ctx *ctx, const uint8_t *inp, size_t n, uint8_t *out, size_t cap);
long long pure_xor(const uint8_t *inp, size_t n, uint8_t *out, size_t cap);
long long multi_out(const uint8_t *inp, size_t n, uint8_t *out, size_t cap, uint8_t *meta, size_t meta_cap);
#endif
"""

STREAM_BASE = """\
#include "stream_codec.h"
#include <stdlib.h>
stream_ctx *stream_init(void) {
    stream_ctx *c = (stream_ctx *)malloc(sizeof(stream_ctx));
    if (c) c->state = 0x13579BDFu;
    return c;
}
void stream_reset(stream_ctx *ctx) {
    if (ctx) ctx->state = 0x13579BDFu;
}
void stream_free(stream_ctx *ctx) {
    free(ctx);
}
long long stream_step(stream_ctx *ctx, const uint8_t *inp, size_t n, uint8_t *out, size_t cap) {
    if (!ctx || cap < n) return -1;
    uint32_t s = ctx->state;
    for (size_t i = 0; i < n; i++) {
        s = s * 1664525u + 1013904223u;
        uint8_t k = (uint8_t)(s >> 24);
        out[i] = (uint8_t)(inp[i] ^ k);
        s ^= inp[i];
    }
    ctx->state = s;
    return (long long)n;
}
long long pure_xor(const uint8_t *inp, size_t n, uint8_t *out, size_t cap) {
    if (cap < n) return -1;
    for (size_t i = 0; i < n; i++) out[i] = (uint8_t)(inp[i] ^ 0xA5u);
    return (long long)n;
}
long long multi_out(const uint8_t *inp, size_t n, uint8_t *out, size_t cap, uint8_t *meta, size_t meta_cap) {
    if (cap < n || meta_cap < 4) return -1;
    uint32_t acc = 0;
    for (size_t i = 0; i < n; i++) {
        out[i] = (uint8_t)(inp[i] ^ 0x3Cu);
        acc += inp[i];
    }
    meta[0] = (uint8_t)(acc & 0xFFu);
    meta[1] = (uint8_t)((acc >> 8) & 0xFFu);
    meta[2] = (uint8_t)((acc >> 16) & 0xFFu);
    meta[3] = (uint8_t)((acc >> 24) & 0xFFu);
    return (long long)n;
}
"""

STREAM_CAND_EQUIV = STREAM_BASE.replace(
    "uint8_t k = (uint8_t)(s >> 24);\n        out[i] = (uint8_t)(inp[i] ^ k);",
    "out[i] = (uint8_t)(inp[i] ^ (uint8_t)(s >> 24));",
)

STREAM_CAND_STEP0_BUG = STREAM_BASE.replace(
    "ctx->state = s;",
    "if (n == 16) out[0] ^= 1u; ctx->state = s;",
)

STREAM_CAND_OOB = STREAM_BASE.replace(
    "return (long long)n;",
    "out[cap] = 0x42; return (long long)n;",
    1,
)

STREAM_CAND_MUTATE_IN = STREAM_BASE.replace(
    "out[i] = (uint8_t)(inp[i] ^ k);",
    "((uint8_t *)inp)[0] ^= 1u; out[i] = (uint8_t)(inp[i] ^ k);",
)

STREAM_BROKEN_RESET = STREAM_BASE.replace(
    "if (ctx) ctx->state = 0x13579BDFu;",
    "if (ctx) ctx->state += 1u;",
)


def _fake_abba(ok: bool = True, verdict: str = "VERIFIED_FASTER", *,
               pmu_ok: bool = True, residency_known: bool = True,
               quiet_for_timing: bool = True, noise_cv_pct: float = 1.2) -> c_harness.ABBAResult:
    return c_harness.ABBAResult(
        ok=ok, rounds=3, baseline_label="baseline", candidate_label="candidate",
        baseline_median_ms=12.0, candidate_median_ms=10.5, wall_speedup=1.14,
        cycle_reduction_ratio=1.12, instruction_ratio_cand_over_base=0.95,
        baseline_ipc=2.5, candidate_ipc=2.6, min_pcore_share=0.99,
        noise_cv_pct=noise_cv_pct, verdict=verdict,
        pmu_ok=pmu_ok, residency_known=residency_known, quiet_for_timing=quiet_for_timing,
    )


class SequenceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.src = self.root / "lib"
        self.src.mkdir()
        (self.src / "stream_codec.h").write_text(STREAM_HEADER, encoding="utf-8")
        (self.src / "stream_codec.c").write_text(STREAM_BASE, encoding="utf-8")

    def invoke_cli(self, argv: list[str]) -> tuple[int, str, str]:
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = cli.main(argv)
        return code, out.getvalue(), err.getvalue()

    def write_stateful_spec(self, *, reset: str = "before_sample", idempotent: bool = False,
                            handle_reset: str | None = "stream_reset(ctx)") -> Path:
        spec_dir = self.root / "spec"
        (spec_dir / "raw").mkdir(parents=True, exist_ok=True)
        payloads = [bytes((i * 13 + 7) & 255 for i in range(16)),
                    bytes((i * 29 + 1) & 255 for i in range(37)),
                    bytes((i * 5 + 3) & 255 for i in range(64))]
        steps = []
        for idx, data in enumerate(payloads):
            p = spec_dir / "raw" / f"in{idx}.bin"
            p.write_bytes(data)
            steps.append({
                "index": idx,
                "label": f"chunk_{idx}",
                "call": "stream_step(ctx, IN, IN_LEN, OUT, OUT_CAP)",
                "inputs": [{"name": "IN", "path": f"raw/in{idx}.bin",
                            "sha256": hashlib.sha256(data).hexdigest(), "size": len(data)}],
                "outputs": [{"name": "OUT", "capacity": len(data)}],
                "work": {"bytes_per_operation": len(data), "operations": 1},
            })
        spec = {
            "version": 1,
            "kind": "cpu_call_sequence",
            "complete": False,
            "scope": {
                "boundary": "c_api",
                "scheduling": "single_threaded_serialized",
                "oracle": "per-step",
                "reset": reset,
                "idempotent": idempotent,
                "coverage": {"handles": True, "globals": [], "threads": False, "syscalls": False, "io": False},
            },
            "entrypoint": "stream_step",
            "includes": ["stream_codec.h"],
            "handles": [{
                "id": "ctx",
                "declaration": "stream_ctx *ctx = NULL;",
                "init": "ctx = stream_init()",
                "reset": handle_reset,
                "destroy": "stream_free(ctx)",
            }],
            "steps": steps,
            "limitations": ["Synthetic streaming test sequence."],
        }
        spec_path = spec_dir / "spec.json"
        spec_path.write_text(json.dumps(spec, indent=2), encoding="utf-8")
        return spec_path

    def test_record_call_sequence_edge_preroll_and_trace_replay(self):
        corpus = self.root / "corpus.bin"
        corpus.write_bytes(b"hello world " * 64)
        bundle_dir = self.root / "pure_bundle"

        rec = c_harness.run_c_api_harness(
            [self.src / "stream_codec.c"],
            call_expr="pure_xor(IN, IN_LEN, OUT, OUT_CAP)",
            corpus_path=corpus,
            record_output=bundle_dir,
        )
        self.assertTrue(rec.ok, rec.error)
        self.assertEqual(rec.mode, "record")
        self.assertEqual(len(rec.steps), 8)  # 7 diff_tester edge regimes + corpus
        self.assertTrue((bundle_dir / "sequence.json").is_file())
        self.assertTrue((bundle_dir / "trace.jsonl").is_file())

        trace_rows = [json.loads(line) for line in (bundle_dir / "trace.jsonl").read_text().splitlines() if line.strip()]
        self.assertEqual(len(trace_rows), 8)
        self.assertEqual(trace_rows[0]["fn"], "pure_xor")
        self.assertIn("in_sha", trace_rows[0])
        self.assertIn("out_sha", trace_rows[0])
        self.assertIn("work", trace_rows[0])

        # Replay via directory, sequence.json, AND sibling trace.jsonl all verify cleanly.
        for target in (bundle_dir, bundle_dir / "sequence.json", bundle_dir / "trace.jsonl"):
            with self.subTest(target=target.name):
                rep = c_harness.run_c_api_harness(
                    [self.src / "stream_codec.c"],
                    sequence_path=target,
                )
                self.assertTrue(rep.ok, rep.error)
                self.assertEqual(rep.mode, "verify")
                self.assertTrue(rep.correctness_eligible)
                self.assertEqual(rep.oracle_coverage["steps_per_pass"], 8)

        # Standalone unsealed trace.jsonl without sibling sequence.json is rejected.
        orphan = self.root / "orphan.jsonl"
        orphan.write_text((bundle_dir / "trace.jsonl").read_text(), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "unsealed trace.jsonl"):
            sequence.validate_sequence(orphan)

    def test_stateful_sequence_record_verify_candidate_and_error_catching(self):
        spec = self.write_stateful_spec(reset="before_sample", idempotent=False)
        bundle = self.root / "stateful_bundle"

        rec = sequence.record_sequence(spec, [self.src / "stream_codec.c"], output=bundle)
        self.assertTrue(rec.ok, rec.error)
        self.assertEqual(rec.reset_policy, {"reset": "before_sample", "idempotent": False})
        self.assertTrue(rec.coverage_declaration["handles"])

        # Equivalent candidate passes 2-pass reset verify + byte coverage + ABBA.
        cand_ok = self.root / "cand_ok" / "stream_codec.c"
        cand_ok.parent.mkdir()
        cand_ok.write_text(STREAM_CAND_EQUIV, encoding="utf-8")
        with patch.object(sequence, "run_abba_comparison", return_value=_fake_abba()):
            res = sequence.replay_sequence(
                bundle, [self.src / "stream_codec.c"],
                candidate_sources=[cand_ok],
                include_dirs=[self.src],
                rounds=3,
            )
        self.assertTrue(res.ok, res.error)
        self.assertTrue(res.parity_passed)
        self.assertEqual(res.oracle_coverage["passes_verified"], 2)
        self.assertEqual(res.oracle_coverage["steps_per_pass"], 3)
        self.assertEqual(res.oracle_coverage["total_bytes_checked"], 2 * 2 * (16 + 37 + 64))

        # Step 0 value bug is caught even though ctx->state is intact for steps 1 and 2.
        cand_bug = self.root / "cand_bug" / "stream_codec.c"
        cand_bug.parent.mkdir()
        cand_bug.write_text(STREAM_CAND_STEP0_BUG, encoding="utf-8")
        res_bug = sequence.replay_sequence(
            bundle, [self.src / "stream_codec.c"],
            candidate_sources=[cand_bug], include_dirs=[self.src],
        )
        self.assertFalse(res_bug.ok)
        self.assertFalse(res_bug.parity_passed)
        self.assertIn("OUTPUT_MISMATCH", res_bug.bug_category)

        # Guard-band canary catches OOB write past OUT_CAP.
        cand_oob = self.root / "cand_oob" / "stream_codec.c"
        cand_oob.parent.mkdir()
        cand_oob.write_text(STREAM_CAND_OOB, encoding="utf-8")
        res_oob = sequence.replay_sequence(
            bundle, [self.src / "stream_codec.c"],
            candidate_sources=[cand_oob], include_dirs=[self.src],
        )
        self.assertFalse(res_oob.ok)
        self.assertEqual(res_oob.bug_category, "CANDIDATE_SEQUENCE_CANARY_OOB")

        # Input mutation caught by post-pass input digest check!
        cand_mut = self.root / "cand_mut" / "stream_codec.c"
        cand_mut.parent.mkdir()
        cand_mut.write_text(STREAM_CAND_MUTATE_IN, encoding="utf-8")
        res_mut = sequence.replay_sequence(
            bundle, [self.src / "stream_codec.c"],
            candidate_sources=[cand_mut], include_dirs=[self.src],
        )
        self.assertFalse(res_mut.ok)
        self.assertFalse(res_mut.parity_passed)

        # Broken reset expression caught on pass 1 of 2-pass verify!
        cand_bad_reset = self.root / "cand_reset" / "stream_codec.c"
        cand_bad_reset.parent.mkdir()
        cand_bad_reset.write_text(STREAM_BROKEN_RESET, encoding="utf-8")
        res_reset = sequence.replay_sequence(
            bundle, [self.src / "stream_codec.c"],
            candidate_sources=[cand_bad_reset], include_dirs=[self.src],
        )
        self.assertFalse(res_reset.ok)
        self.assertIn("OUTPUT_MISMATCH", res_reset.bug_category)

    def test_before_step_reset_policy_and_multi_output_capacity_mode(self):
        spec_dir = self.root / "multi_spec"
        (spec_dir / "raw").mkdir(parents=True)
        d0 = b"abcdefgh"
        (spec_dir / "raw" / "in0.bin").write_bytes(d0)
        spec = {
            "version": 1, "kind": "cpu_call_sequence", "complete": False,
            "scope": {
                "boundary": "c_api", "scheduling": "single_threaded_serialized",
                "oracle": "per-step", "reset": "before_step", "idempotent": False,
                "coverage": {"handles": False, "globals": [], "threads": False, "syscalls": False, "io": False},
            },
            "entrypoint": "multi_out",
            "includes": ["stream_codec.h"],
            "handles": [],
            "steps": [{
                "index": 0,
                "call": "multi_out(IN, IN_LEN, OUT, OUT_CAP, META, META_CAP)",
                "inputs": [{"name": "IN", "path": "raw/in0.bin",
                            "sha256": hashlib.sha256(d0).hexdigest(), "size": len(d0)}],
                "outputs": [{"name": "OUT", "capacity": 8, "size_mode": "ret"},
                            {"name": "META", "capacity": 4, "size_mode": "capacity"}],
                "work": {"bytes_per_operation": 8, "operations": 1},
            }],
            "limitations": [],
        }
        sp = spec_dir / "spec.json"
        sp.write_text(json.dumps(spec, indent=2), encoding="utf-8")
        bundle = self.root / "multi_bundle"
        rec = sequence.record_sequence(sp, [self.src / "stream_codec.c"], output=bundle)
        self.assertTrue(rec.ok, rec.error)
        rep = sequence.replay_sequence(bundle, [self.src / "stream_codec.c"])
        self.assertTrue(rep.ok, rep.error)
        self.assertEqual(rep.oracle_coverage["passes_verified"], 2)
        self.assertEqual(rep.oracle_coverage["bytes_checked_per_pass"], 8 + 4 + 8)

    def test_sequence_bound_to_sealed_compilation_provenance(self):
        recipe = {
            "version": 1, "compiler": "clang", "source_root": "lib",
            "sources": ["stream_codec.c"], "headers": ["stream_codec.h"],
            "compile_flags": ["-O3", "-g", "-std=c11"], "entrypoint": "stream_step",
        }
        recipe_path = self.root / "seq_recipe.json"
        recipe_path.write_text(json.dumps(recipe, indent=2), encoding="utf-8")
        sealed_comp = self.root / "seq_sealed_comp"
        compilation.seal_compilation(recipe_path, sealed_comp)
        prov = sealed_comp / "provenance.json"

        spec = self.write_stateful_spec()
        bundle = self.root / "prov_bundle"
        rec = sequence.record_sequence(spec, [self.src / "stream_codec.c"], output=bundle, provenance=prov)
        self.assertTrue(rec.ok, rec.error)
        self.assertIsNotNone(rec.compilation)

        # Replay automatically validates the bound compilation provenance.
        rep = sequence.replay_sequence(bundle, [self.src / "stream_codec.c"])
        self.assertTrue(rep.ok, rep.error)
        assert rep.compilation is not None
        self.assertEqual(rep.compilation["entrypoint"], "stream_step")

        # Trying to sneak extra_cflags onto a provenance-bound sequence is rejected.
        with self.assertRaisesRegex(ValueError, "extra_cflags cannot be combined"):
            sequence.replay_sequence(bundle, [self.src / "stream_codec.c"], extra_cflags=["-O0"])

    def test_validation_guards_injection_tamper_and_contract_rules(self):
        spec = self.write_stateful_spec()
        bundle = self.root / "val_bundle"
        rec = sequence.record_sequence(spec, [self.src / "stream_codec.c"], output=bundle)
        self.assertTrue(rec.ok, rec.error)

        # Tampering with deduplicated input file caught.
        inp_file = bundle / rec.sequence["steps"][0]["inputs"][0]["path"]
        orig = inp_file.read_bytes()
        inp_file.write_bytes(bytes([orig[0] ^ 1]) + orig[1:])
        with self.assertRaisesRegex(ValueError, "input digest does not match"):
            sequence.validate_sequence(bundle)
        inp_file.write_bytes(orig)

        # Tampering with trace.jsonl caught.
        trace_file = bundle / "trace.jsonl"
        orig_trace = trace_file.read_text(encoding="utf-8")
        trace_file.write_text(orig_trace + "\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "trace.jsonl changed"):
            sequence.validate_sequence(bundle)
        trace_file.write_text(orig_trace, encoding="utf-8")

        # Spec validation rejects C injection, reserved names, reset=never+non-idempotent, handles coverage lie.
        base_spec = json.loads(spec.read_text(encoding="utf-8"))
        cases = [
            ("injection", lambda s: s["steps"][0].__setitem__("call", "stream_step(ctx, IN, IN_LEN, OUT, OUT_CAP); system(\"id\")")),
            ("reserved", lambda s: s["steps"][0]["outputs"][0].__setitem__("name", "RET")),
            ("reset_never", lambda s: s["scope"].__setitem__("reset", "never")),
            ("coverage_lie", lambda s: s["scope"]["coverage"].__setitem__("handles", False)),
            ("bad_handle_decl", lambda s: s["handles"][0].__setitem__("declaration", "int ctx = 0; int y = 1;")),
        ]
        for label, mutate in cases:
            with self.subTest(case=label):
                bad = json.loads(json.dumps(base_spec))
                mutate(bad)
                p = spec.parent / f"bad_{label}.json"
                p.write_text(json.dumps(bad), encoding="utf-8")
                with self.assertRaises(ValueError):
                    sequence.validate_sequence(p, require_expected=False)

    def test_cli_sequence_validate_record_and_control_only(self):
        spec = self.write_stateful_spec()
        code, out, err = self.invoke_cli(["sequence-validate", "--spec", str(spec)])
        self.assertEqual((code, err), (0, ""))
        self.assertEqual(json.loads(out)["steps"], 3)

        bundle = self.root / "cli_bundle"
        code, out, err = self.invoke_cli([
            "c-harness", str(self.src / "stream_codec.c"),
            "--sequence", str(spec), "--record", str(bundle),
        ])
        self.assertEqual((code, err), (0, ""))
        self.assertTrue(json.loads(out)["ok"])

        code, out, err = self.invoke_cli(["sequence-validate", str(bundle / "trace.jsonl")])
        self.assertEqual((code, err), (0, ""))
        self.assertTrue(json.loads(out)["complete"])

        # Control-only mode requires main A/A ratio inside [0.98, 1.02].
        in_band = _fake_abba(verdict="NO_CHANGE")
        in_band.wall_speedup = 1.002
        in_band.cycle_reduction_ratio = 0.999
        with patch.object(sequence, "run_abba_comparison", return_value=in_band):
            code, out, err = self.invoke_cli([
                "c-harness", str(self.src / "stream_codec.c"),
                "--sequence", str(bundle), "--control", "--rounds", "3",
            ])
        self.assertEqual((code, err), (0, ""))
        payload = json.loads(out)
        self.assertEqual(payload["mode"], "control_only")
        self.assertTrue(payload["correctness_eligible"])

        # Out-of-band main A/A fails control_only cleanly; CONTROL_FAILED avoids double prefix.
        with patch.object(sequence, "run_abba_comparison", return_value=_fake_abba(verdict="VERIFIED_FASTER")):
            oob_res = sequence.replay_sequence(bundle, [self.src / "stream_codec.c"], control=True)
        self.assertFalse(oob_res.ok)
        self.assertEqual(oob_res.bug_category, "CONTROL_OUT_OF_BAND")
        with patch.object(sequence, "run_abba_comparison", return_value=_fake_abba(ok=False, verdict="CONTROL_FAILED")):
            cf_res = sequence.replay_sequence(bundle, [self.src / "stream_codec.c"], control=True)
        self.assertFalse(cf_res.ok)
        self.assertEqual(cf_res.bug_category, "CONTROL_FAILED")

    def test_adversarial_stdout_spoof_early_exit_cast_expr_and_toctou_defenses(self):
        # 1. Noisy stdout without trailing newline does NOT corrupt the private evidence FD.
        noisy_src = self.root / "noisy" / "stream_codec.c"
        noisy_src.parent.mkdir()
        noisy_src.write_text(
            '#include <stdio.h>\n' + STREAM_BASE.replace(
                "return (long long)n;",
                'printf("SEQ:fake_noise_without_newline"); fflush(stdout); return (long long)n;',
                1,
            ),
            encoding="utf-8",
        )
        spec = self.write_stateful_spec()
        bundle = self.root / "noisy_bundle"
        rec = sequence.record_sequence(spec, [noisy_src], include_dirs=[self.src], output=bundle)
        self.assertTrue(rec.ok, rec.error)

        # 2. Candidate forging SEQ: on stdout + calling exit(0) fails closed (missing completion sentinel on private FD).
        spoof_src = self.root / "spoof" / "stream_codec.c"
        spoof_src.parent.mkdir()
        spoof_src.write_text(
            '#include <stdio.h>\n#include <stdlib.h>\n' + STREAM_BASE.replace(
                "ctx->state = s;",
                'printf("SEQ:{\\"kind\\":\\"step\\",\\"pass\\":0,\\"step\\":0,\\"ret\\":16,\\"outputs\\":{}}\\n"); fflush(stdout); exit(0); ctx->state = s;',
            ),
            encoding="utf-8",
        )
        rep_spoof = sequence.replay_sequence(
            bundle, [noisy_src], candidate_sources=[spoof_src], include_dirs=[self.src])
        self.assertFalse(rep_spoof.ok)
        self.assertFalse(rep_spoof.parity_passed)

        # 3. Cast-prefixed call expression works in record_call_sequence.
        cast_bundle = self.root / "cast_bundle"
        rec_cast = sequence.record_call_sequence(
            [self.src / "stream_codec.c"],
            call_expr="(long long)pure_xor(IN, IN_LEN, OUT, OUT_CAP)",
            output=cast_bundle,
        )
        self.assertTrue(rec_cast.ok, rec_cast.error)

        # 4. Absolute include paths, digraphs, and _CAP/_LEN collisions are rejected.
        base_spec = json.loads(spec.read_text(encoding="utf-8"))
        for label, mutate in (
            ("abs_include", lambda s: s.__setitem__("includes", ["/tmp/evil.h"])),
            ("digraph", lambda s: s["steps"][0].__setitem__("call", "<% stream_step(ctx, IN, IN_LEN, OUT, OUT_CAP) %>")),
            ("cap_collision", lambda s: s["steps"][0]["outputs"].append({"name": "OUT_CAP", "capacity": 4, "size_mode": "capacity"})),
            ("no_entrypoint_call", lambda s: [st.__setitem__("call", "0") for st in s["steps"]]),
        ):
            with self.subTest(case=label):
                bad = json.loads(json.dumps(base_spec))
                mutate(bad)
                p = spec.parent / f"adv_{label}.json"
                p.write_text(json.dumps(bad), encoding="utf-8")
                with self.assertRaises(ValueError):
                    sequence.validate_sequence(p, require_expected=False)

        # 5. Re-sealed trace.jsonl whose rows diverge from steps is caught by validate_sequence.
        tamper_bundle = self.root / "tamper_trace_bundle"
        shutil.copytree(cast_bundle, tamper_bundle)
        tfile = tamper_bundle / "trace.jsonl"
        rows = [json.loads(l) for l in tfile.read_text().splitlines() if l.strip()]
        rows[0]["ret"] = 999999
        tfile.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
        doc = json.loads((tamper_bundle / "sequence.json").read_text(encoding="utf-8"))
        fp = compilation._fingerprint(tfile)
        doc["trace"] = {"path": "trace.jsonl", "sha256": fp["sha256"], "size": fp["size"]}
        compilation._write_sealed(tamper_bundle / "sequence.json", doc)
        with self.assertRaisesRegex(ValueError, "trace.jsonl diverges"):
            sequence.validate_sequence(tamper_bundle)

        # 6. Bound sequence provenance rejects candidate pulling unsealed external header.
        recipe = {
            "version": 1, "compiler": "clang", "source_root": "lib",
            "sources": ["stream_codec.c"], "headers": ["stream_codec.h"],
            "compile_flags": ["-O3", "-g", "-std=c11"], "entrypoint": "stream_step",
        }
        rpath = self.root / "adv_seq_recipe.json"
        rpath.write_text(json.dumps(recipe, indent=2), encoding="utf-8")
        sealed_comp = self.root / "adv_seq_comp"
        compilation.seal_compilation(rpath, sealed_comp)
        prov = sealed_comp / "provenance.json"
        bound_bundle = self.root / "adv_bound_bundle"
        rec_bound = sequence.record_sequence(spec, [self.src / "stream_codec.c"], output=bound_bundle, provenance=prov)
        self.assertTrue(rec_bound.ok, rec_bound.error)
        evil_h = self.root / "evil_seq.h"
        evil_h.write_text("#define EVIL_S 1\n", encoding="utf-8")
        cand_evil = self.root / "adv_evil_seq" / "stream_codec.c"
        cand_evil.parent.mkdir()
        cand_evil.write_text(f'#include "{evil_h}"\n' + STREAM_BASE, encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "unsealed dependencies"):
            sequence.replay_sequence(bound_bundle, [self.src / "stream_codec.c"], candidate_sources=[cand_evil])

        # 7. Max 8-input + 8-output step compiles cleanly (per-buffer inline asm barriers avoid register exhaustion).
        wide_c = self.root / "wide.c"
        wide_c.write_text(
            "#include <stddef.h>\n#include <stdint.h>\n"
            "long long wide_fn(const uint8_t *i0,const uint8_t *i1,const uint8_t *i2,const uint8_t *i3,"
            "const uint8_t *i4,const uint8_t *i5,const uint8_t *i6,const uint8_t *i7,"
            "uint8_t *o0,uint8_t *o1,uint8_t *o2,uint8_t *o3,uint8_t *o4,uint8_t *o5,uint8_t *o6,uint8_t *o7) {\n"
            "  o0[0]=i0[0]^i1[0]^i2[0]^i3[0]^i4[0]^i5[0]^i6[0]^i7[0];\n"
            "  o1[0]=o2[0]=o3[0]=o4[0]=o5[0]=o6[0]=o7[0]=o0[0]; return 1;\n}\n",
            encoding="utf-8",
        )
        wide_dir = self.root / "wide_spec"
        (wide_dir / "raw").mkdir(parents=True)
        w_inputs = []
        for k in range(8):
            p = wide_dir / "raw" / f"i{k}.bin"
            b = bytes([k + 1])
            p.write_bytes(b)
            w_inputs.append({"name": f"I{k}", "path": f"raw/i{k}.bin", "sha256": hashlib.sha256(b).hexdigest(), "size": 1})
        w_outputs = [{"name": "O0", "capacity": 1, "size_mode": "ret"}] + [
            {"name": f"O{k}", "capacity": 1, "size_mode": "capacity"} for k in range(1, 8)
        ]
        wide_spec = {
            "version": 1, "kind": "cpu_call_sequence", "complete": False,
            "scope": {"boundary": "c_api", "scheduling": "single_threaded_serialized",
                      "oracle": "per-step", "reset": "never", "idempotent": True,
                      "coverage": {"handles": False, "globals": [], "threads": False, "syscalls": False, "io": False}},
            "entrypoint": "wide_fn", "includes": [], "handles": [],
            "steps": [{"index": 0, "call": "wide_fn(I0,I1,I2,I3,I4,I5,I6,I7,O0,O1,O2,O3,O4,O5,O6,O7)",
                       "inputs": w_inputs, "outputs": w_outputs, "work": {"bytes_per_operation": 8, "operations": 1}}],
            "limitations": [],
        }
        (wide_dir / "wide.h").write_text(
            "#include <stdint.h>\nlong long wide_fn(const uint8_t*,const uint8_t*,const uint8_t*,const uint8_t*,"
            "const uint8_t*,const uint8_t*,const uint8_t*,const uint8_t*,"
            "uint8_t*,uint8_t*,uint8_t*,uint8_t*,uint8_t*,uint8_t*,uint8_t*,uint8_t*);\n",
            encoding="utf-8",
        )
        wide_spec["includes"] = ["wide.h"]
        wsp = wide_dir / "spec.json"
        wsp.write_text(json.dumps(wide_spec), encoding="utf-8")
        w_bundle = self.root / "wide_bundle"
        rec_w = sequence.record_sequence(wsp, [wide_c], include_dirs=[wide_dir], output=w_bundle)
        self.assertTrue(rec_w.ok, rec_w.error)
        rep_w = sequence.replay_sequence(w_bundle, [wide_c], include_dirs=[wide_dir])
        self.assertTrue(rep_w.ok, rep_w.error)

    def test_second_pass_size_expr_env_propagation_control_gates_and_scaling(self):
        # 1. Return-0-means-OK API (zlib-style): rejected under size_mode='ret', passes with size_mode='expr'
        #    and catches a broken NO-OP candidate while reporting split input/output bytes.
        z_h = self.src / "zlike.h"
        z_h.write_text(
            "#include <stddef.h>\n#include <stdint.h>\n"
            "typedef struct { size_t written; } z_state;\n"
            "int zlike_encode(z_state *st, const uint8_t *inp, size_t n, uint8_t *out, size_t cap);\n",
            encoding="utf-8",
        )
        z_base = self.src / "zlike.c"
        z_base.write_text(
            '#include "zlike.h"\n'
            "int zlike_encode(z_state *st, const uint8_t *inp, size_t n, uint8_t *out, size_t cap) {\n"
            "    if (cap < n) return -1;\n"
            "    for (size_t i = 0; i < n; i++) out[i] = (uint8_t)(inp[i] ^ 0x77u);\n"
            "    st->written = n; return 0;\n}\n",
            encoding="utf-8",
        )
        z_noop = self.root / "zlike_noop" / "zlike.c"
        z_noop.parent.mkdir()
        z_noop.write_text(
            '#include "zlike.h"\n'
            "int zlike_encode(z_state *st, const uint8_t *inp, size_t n, uint8_t *out, size_t cap) {\n"
            "    (void)inp; (void)out; (void)cap; st->written = 0; return 0;\n}\n",
            encoding="utf-8",
        )
        z_dir = self.root / "zspec"
        (z_dir / "raw").mkdir(parents=True)
        payload = b"zlib-style-payload-" * 32
        (z_dir / "raw" / "in0.bin").write_bytes(payload)

        def make_zspec(out_entry: dict) -> Path:
            sp = {
                "version": 1, "kind": "cpu_call_sequence", "complete": False,
                "scope": {"boundary": "c_api", "scheduling": "single_threaded_serialized",
                          "oracle": "per-step", "reset": "before_sample", "idempotent": False,
                          "coverage": {"handles": True, "globals": [], "threads": False, "syscalls": False, "io": False}},
                "entrypoint": "zlike_encode", "includes": ["zlike.h"],
                "handles": [{"id": "zs", "declaration": "z_state zs;", "init": "zs.written = 0",
                             "reset": "zs.written = 0", "destroy": None}],
                "steps": [{"index": 0, "call": "zlike_encode(&zs, IN, IN_LEN, OUT, OUT_CAP)",
                           "inputs": [{"name": "IN", "path": "raw/in0.bin",
                                       "sha256": hashlib.sha256(payload).hexdigest(), "size": len(payload)}],
                           "outputs": [out_entry],
                           "work": {"bytes_per_operation": len(payload), "operations": 1}}],
                "limitations": [],
            }
            p = z_dir / f"spec_{out_entry.get('size_mode', 'ret')}.json"
            p.write_text(json.dumps(sp), encoding="utf-8")
            return p

        # Default size_mode='ret' refuses silent 0-byte output recording!
        bad_z = sequence.record_sequence(make_zspec({"name": "OUT", "capacity": len(payload)}),
                                         [z_base], include_dirs=[self.src], output=self.root / "z_bad")
        self.assertFalse(bad_z.ok)
        self.assertIn("recorded 0 bytes", bad_z.error or "")

        # size_mode='expr' records full output bytes and catches the NO-OP candidate!
        z_bundle = self.root / "z_good"
        good_z = sequence.record_sequence(
            make_zspec({"name": "OUT", "capacity": len(payload), "size_mode": "expr", "size_expr": "zs.written"}),
            [z_base], include_dirs=[self.src], output=z_bundle,
        )
        self.assertTrue(good_z.ok, good_z.error)
        self.assertEqual(good_z.oracle_coverage["output_bytes_checked_per_pass"], len(payload))
        self.assertEqual(good_z.oracle_coverage["input_bytes_checked_per_pass"], len(payload))
        noop_rep = sequence.replay_sequence(z_bundle, [z_base], candidate_sources=[z_noop], include_dirs=[self.src])
        self.assertFalse(noop_rep.ok)
        self.assertFalse(noop_rep.parity_passed)

        # 2. Broken handle reset is caught immediately at record_sequence time (2-pass record check).
        bad_reset_src = self.root / "bad_reset_rec" / "stream_codec.c"
        bad_reset_src.parent.mkdir()
        bad_reset_src.write_text(STREAM_BROKEN_RESET, encoding="utf-8")
        spec = self.write_stateful_spec(reset="before_sample", idempotent=False)
        rec_fail = sequence.record_sequence(spec, [bad_reset_src], include_dirs=[self.src], output=self.root / "br_out")
        self.assertFalse(rec_fail.ok)
        self.assertIn("not reproducible", rec_fail.error or "")
        self.assertFalse((self.root / "br_out").exists())

        # 3. Sealed manifest["environment"] propagates into timed iters runs (live execution, no ABBA mock).
        env_h = self.src / "env_kern.h"
        env_h.write_text("#include <stddef.h>\n#include <stdint.h>\nlong long env_kern(const uint8_t*,size_t,uint8_t*,size_t);\n")
        env_c = self.src / "env_kern.c"
        env_c.write_text(
            '#include "env_kern.h"\n#include <stdlib.h>\n#include <string.h>\n'
            'long long env_kern(const uint8_t *inp, size_t n, uint8_t *out, size_t cap) {\n'
            '    const char *v = getenv("MY_SEALED_MODE");\n'
            '    if (!v || strcmp(v, "active") != 0) exit(77);\n'
            '    if (cap < n) return -1;\n'
            '    for (size_t i = 0; i < n; i++) out[i] = (uint8_t)(inp[i] ^ 0x11u);\n'
            '    return (long long)n;\n}\n',
            encoding="utf-8",
        )
        env_recipe = self.root / "env_recipe.json"
        env_recipe.write_text(json.dumps({
            "version": 1, "compiler": "clang", "source_root": "lib",
            "sources": ["env_kern.c"], "headers": ["env_kern.h"],
            "compile_flags": ["-O3", "-g", "-std=c11"],
            "environment": {"MY_SEALED_MODE": "active"},
            "entrypoint": "env_kern",
        }), encoding="utf-8")
        env_seal = self.root / "env_sealed"
        compilation.seal_compilation(env_recipe, env_seal)
        env_bundle = self.root / "env_bundle"
        env_rec = sequence.record_call_sequence(
            [env_c], call_expr="env_kern(IN, IN_LEN, OUT, OUT_CAP)",
            output=env_bundle, provenance=env_seal / "provenance.json",
        )
        self.assertTrue(env_rec.ok, env_rec.error)
        env_cand = self.root / "env_cand.c"
        env_cand.write_text(env_c.read_text(encoding="utf-8") + "\n/* cand */\n", encoding="utf-8")
        # Actually run ABBA (rounds=1, reps=2) — fails with exit 77 if env wasn't forwarded to iters!
        env_rep = sequence.replay_sequence(
            env_bundle, [env_c], candidate_sources=[f"env_kern.c={env_cand}"],
            rounds=1, reps=2, provenance=env_seal / "provenance.json",
        )
        self.assertTrue(env_rep.parity_passed, env_rep.error)
        self.assertNotIn("exited with code 77", env_rep.error or "")

        # 4. control_only fails closed on missing PMU or noisy CV even when ratio is 1.0.
        no_pmu = _fake_abba(verdict="HARDWARE_EVIDENCE_UNAVAILABLE", pmu_ok=False, residency_known=False)
        no_pmu.wall_speedup = 1.001
        no_pmu.cycle_reduction_ratio = 0.0
        with patch.object(sequence, "run_abba_comparison", return_value=no_pmu):
            r_nopmu = sequence.replay_sequence(env_bundle, [env_c], control=True)
        self.assertFalse(r_nopmu.ok)
        self.assertEqual(r_nopmu.bug_category, "CONTROL_HARDWARE_EVIDENCE_UNAVAILABLE")

        noisy = _fake_abba(verdict="NOISY_OR_ECORE_DRIFT", noise_cv_pct=9.5)
        noisy.wall_speedup = 1.001
        noisy.cycle_reduction_ratio = 1.001
        with patch.object(sequence, "run_abba_comparison", return_value=noisy):
            r_noisy = sequence.replay_sequence(env_bundle, [env_c], control=True)
        self.assertFalse(r_noisy.ok)
        self.assertEqual(r_noisy.bug_category, "CONTROL_NOISY")

        # 5. record_call_sequence with --corpus marks the 7 edge regimes timed=False and corpus timed=True,
        #    and --sequence rejects incompatible --corpus flag.
        corp = self.root / "small_corp.bin"
        corp.write_bytes(b"ABCD" * 512)
        corp_bundle = self.root / "corp_timed_bundle"
        rec_c = sequence.record_call_sequence(
            [self.src / "stream_codec.c"], call_expr="pure_xor(IN, IN_LEN, OUT, OUT_CAP)",
            corpus_path=corp, output=corp_bundle,
        )
        self.assertTrue(rec_c.ok, rec_c.error)
        assert rec_c.sequence is not None
        self.assertEqual(rec_c.oracle_coverage["timed_steps_per_pass"], 1)
        self.assertTrue(all(s["timed"] is False for s in rec_c.sequence["steps"][:7]))
        self.assertTrue(rec_c.sequence["steps"][7]["timed"])
        with self.assertRaisesRegex(ValueError, "--sequence cannot be combined"):
            c_harness.run_c_api_harness(
                [self.src / "stream_codec.c"], sequence_path=corp_bundle, corpus_path=corp,
            )

        # 6. Table-driven 1000-step sequence records, deduplicates inputs, and compiles rapidly.
        many_dir = self.root / "many_spec"
        (many_dir / "raw").mkdir(parents=True)
        d = b"0123456789abcdef"
        (many_dir / "raw" / "in.bin").write_bytes(d)
        d_sha = hashlib.sha256(d).hexdigest()
        many_steps = [{
            "index": i, "call": "pure_xor(IN, IN_LEN, OUT, OUT_CAP)",
            "inputs": [{"name": "IN", "path": "raw/in.bin", "sha256": d_sha, "size": len(d)}],
            "outputs": [{"name": "OUT", "capacity": len(d)}],
            "work": {"bytes_per_operation": len(d), "operations": 1},
        } for i in range(1000)]
        many_spec = {
            "version": 1, "kind": "cpu_call_sequence", "complete": False,
            "scope": {"boundary": "c_api", "scheduling": "single_threaded_serialized",
                      "oracle": "per-step", "reset": "never", "idempotent": True,
                      "coverage": {"handles": False, "globals": [], "threads": False, "syscalls": False, "io": False}},
            "entrypoint": "pure_xor", "includes": ["stream_codec.h"], "handles": [],
            "steps": many_steps, "limitations": [],
        }
        msp = many_dir / "spec.json"
        msp.write_text(json.dumps(many_spec), encoding="utf-8")
        many_bundle = self.root / "many_bundle"
        rec_m = sequence.record_sequence(msp, [self.src / "stream_codec.c"], output=many_bundle)
        self.assertTrue(rec_m.ok, rec_m.error)
        self.assertEqual(len(list((many_bundle / "inputs").glob("*.bin"))), 1)  # deduplicated to 1 file!
        rep_m = sequence.replay_sequence(many_bundle, [self.src / "stream_codec.c"])
        self.assertTrue(rep_m.ok, rep_m.error)
        self.assertEqual(rep_m.oracle_coverage["steps_per_pass"], 1000)

if __name__ == "__main__":
    unittest.main()
