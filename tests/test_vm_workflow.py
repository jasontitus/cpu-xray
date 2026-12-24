"""Behaviour that matters when profiling and accepting changes on a host without hardware counters."""
from dataclasses import replace
import itertools
import json
from pathlib import Path
import random
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from cpu_xray import autopilot, cost_model, linux_perf, pr_dossier, profiler, sampled_mca, trace_instructions
from cpu_xray.hotspot import HotspotEntry, HotspotReport

SRC = str(Path(__file__).resolve().parents[1] / "src")


def _sample(ms):
    return profiler.ExecSample("sample", 0, ms, 0, 0, 0.0, None, None, 1.0, pmu_ok=False, task_clock_ms=ms)


class GrowingControlTests(unittest.TestCase):
    """`noise(phase, index)` gives each run's time; phases are before, main and after."""

    def compare(self, noise, *, gain=1.2, steal=None, **options):
        self.runs = []
        counts = {}

        def execute(argv, *, label, **_):
            phase = label.split("_")[0] if "_baseline_" in label else "main"
            index = counts[phase] = counts.get(phase, -1) + 1
            self.runs.append(phase)
            ms = noise(phase, index)
            return replace(_sample(ms / gain if argv == ["cand"] else ms), label=label)

        ticks = itertools.count()
        with patch.object(profiler, "query_host_status", return_value={"ok": True, "quiet_for_timing": True}), \
                patch.object(profiler, "read_proc_stat_steal",
                             side_effect=steal or (lambda: (0, next(ticks) * 100))), \
                patch.object(profiler, "exec_with_counters", side_effect=execute):
            return profiler.run_abba_comparison(["base"], ["cand"], warmup=False, fixed_work=True, control=True,
                                                **{"rounds": 6, **options})

    @staticmethod
    def jitter(spread, *, seed=1, only=None):
        rng = random.Random(seed)
        return lambda phase, _index: 100.0 * (1 + rng.uniform(-spread, spread) * (only is None or phase == only))

    def test_before_control_grows_with_the_run(self):
        # The first 6 control rounds are noisy, so a control left at 6 rounds would hold the bar above the gain.
        rng = random.Random(4)

        def noise(phase, index):
            spread = 0.40 if phase == "before" and index < 24 else 0.02
            return 100.0 * (1 + rng.uniform(-spread, spread))

        result = self.compare(noise, max_rounds=24)
        self.assertGreater(len(result.sequential["looks"]), 1)
        self.assertEqual([c.rounds for c in result.controls], [result.rounds, result.rounds])
        self.assertEqual(len(result.controls[0].samples), 4 * result.rounds)
        self.assertEqual(result.cpu_time_evidence["aa_controls"]["before"]["t_interval"]["rounds"], result.rounds)
        bars = [look["primary_bar"] for look in result.sequential["looks"]]
        self.assertLess(bars[-1], bars[0])
        self.assertTrue(profiler.cpu_time_tier_gate(result, hunt_saw_pmu=False)["passed"])

    def test_control_rounds_are_interleaved_and_a_quiet_run_costs_no_more(self):
        result = self.compare(self.jitter(0.01), max_rounds=24)
        self.assertEqual((result.rounds, [c.rounds for c in result.controls]), (6, [6, 6]))
        self.assertEqual(self.runs, ["before"] * 24 + ["main"] * 24 + ["after"] * 24)
        result = self.compare(self.jitter(0.25), gain=1.05, max_rounds=10)
        self.assertEqual(self.runs[:80], ["before"] * 24 + ["main"] * 24 + ["before"] * 16 + ["main"] * 16)

    def test_a_grown_control_with_drift_still_blocks_a_gain(self):
        # Identical runs drift 20% apart in every control round: no number of rounds may hide that.
        def noise(phase, index):
            return 100.0 * (1.2 if phase == "before" and index % 8 in (0, 3, 5, 6) else 1.0)

        result = self.compare(noise, gain=1.15, max_rounds=24)
        self.assertFalse(profiler.cpu_time_tier_gate(result, hunt_saw_pmu=False)["passed"])

    def test_resumed_result_equals_one_uninterrupted_run(self):
        def run(rounds, times, resume=None):
            times = iter(times)
            with patch.object(profiler, "query_host_status", return_value={"ok": True, "quiet_for_timing": True}), \
                    patch.object(profiler, "read_proc_stat_steal", return_value=None), \
                    patch.object(profiler, "exec_with_counters",
                                 side_effect=lambda argv, *, label, **_: replace(_sample(next(times)), label=label)):
                return profiler.run_abba_comparison(["a"], ["b"], rounds=rounds, warmup=False, fixed_work=True,
                                                    resume=resume)

        rng = random.Random(2)
        times = [100 + rng.random() for _ in range(40)]
        # An odd split also has to continue the ABBA/BAAB alternation.
        for split in (3, 6):
            joined = run(10, times[4 * split:], resume=run(split, times[:4 * split]))
            self.assertEqual(joined.to_dict(), run(10, times).to_dict())
        short = run(3, times)
        for bad in (dict(rounds=3), dict(rounds=5, control=True), dict(rounds=5, batch=2),
                    dict(rounds=5, baseline_label="x")):
            with self.assertRaisesRegex(ValueError, "resume needs"):
                profiler.run_abba_comparison(["a"], ["b"], fixed_work=True, resume=short, **bad)

    def test_steal_and_quietness_of_a_resumed_result_are_pooled(self):
        base = self.compare(self.jitter(0.01)).controls[0]
        first = replace(base, host_steal_fraction=0.3, host_steal_ticks=(30, 100), quiet_for_timing=False)

        def resume(first, ticks):
            with patch.object(profiler, "query_host_status", return_value={"ok": True, "quiet_for_timing": True}), \
                    patch.object(profiler, "read_proc_stat_steal", side_effect=ticks), \
                    patch.object(profiler, "exec_with_counters",
                                 side_effect=lambda argv, *, label, **_: replace(_sample(100), label=label)):
                return profiler.run_abba_comparison(
                    ["a"], ["a"], rounds=8, warmup=False, fixed_work=True, resume=first,
                    baseline_label=first.baseline_label, candidate_label=first.candidate_label)

        joined = resume(first, [(0, 0), (10, 300)])
        self.assertEqual((joined.host_steal_fraction, joined.host_steal_ticks), (0.1, (40, 400)))
        self.assertFalse(joined.quiet_for_timing)
        # A part without a reading leaves the whole unknown, which the gate rejects.
        self.assertIsNone(resume(replace(first, host_steal_ticks=None), [(0, 0), (10, 300)]).host_steal_fraction)
        self.assertIsNone(resume(first, [None, (10, 300)]).host_steal_fraction)

    def test_control_rounds_do_not_dilute_the_comparisons_steal(self):
        def ticks():  # 15% stolen, but only while the comparison itself runs
            main = self.runs.count("main")
            return main * 15, main * 100 + (len(self.runs) - main) * 100

        rng = random.Random(4)
        result = self.compare(
            lambda phase, index: 100.0 * (1 + rng.uniform(-1, 1) * (0.4 if phase == "before" and index < 24 else 0.02)),
            gain=1.5, max_rounds=24, steal=ticks)
        self.assertGreater(result.controls[0].rounds, 6)
        self.assertAlmostEqual(result.host_steal_fraction, 0.15)
        gate = profiler.cpu_time_tier_gate(result, hunt_saw_pmu=False)
        self.assertFalse(gate["passed"])
        self.assertTrue(any("hypervisor steal 15.00%" in reason for reason in gate["reasons"]), gate["reasons"])

    def test_hopeless_control_stops_before_the_candidate_runs(self):
        wild = self.jitter(0.95, only="before")
        result = self.compare(wild, cpu_time_tier=True)
        self.assertEqual((result.ok, result.verdict, result.samples), (False, "CONTROL_FAILED", []))
        self.assertEqual(self.runs, ["before"] * 24)
        self.assertIn("exceeds ±25%", result.warnings[-1])
        gate = profiler.cpu_time_tier_gate(result, hunt_saw_pmu=False)
        self.assertFalse(gate["passed"])
        self.assertIn("exceeds ±25%", gate["reasons"][0])
        # Without that tier the measurement is still worth reporting, so it goes on.
        self.assertTrue(self.compare(self.jitter(0.95, only="before")).samples)

    def test_growing_control_is_given_up_only_when_complete(self):
        result = self.compare(self.jitter(0.99, only="before", seed=3), max_rounds=16, cpu_time_tier=True)
        self.assertEqual(result.verdict, "CONTROL_FAILED")
        self.assertIn("after 16 rounds", result.warnings[-1])
        self.assertEqual(self.runs, ["before"] * 24 + ["main"] * 24 + ["before"] * 16 + ["main"] * 16
                         + ["before"] * 24)
        # What the finished rounds showed is kept, marked as unsupported by the control.
        self.assertEqual(result.cpu_time_evidence["verdict"], "CPU_TIME_STOPPED_EARLY")
        self.assertIn("given up", profiler.describe_cpu_time_evidence(result.cpu_time_evidence))
        self.assertIsNotNone(result.cpu_time_evidence["speedup_95pct_t_interval"])
        self.assertEqual(len(result.sequential["looks"]), 2)
        self.assertFalse(profiler.cpu_time_tier_gate(result, hunt_saw_pmu=False)["passed"])

    def test_heavy_steal_in_a_complete_control_stops_the_run(self):
        result = self.compare(self.jitter(0.01), cpu_time_tier=True,
                              steal=lambda: (len(self.runs) * 20, len(self.runs) * 100))
        self.assertIn("steal 20.0%", result.warnings[-1])
        self.assertEqual(self.runs, ["before"] * 24)

    def test_early_control_steal_is_outlived_and_a_failed_extension_claims_nothing(self):
        def ticks():  # 20% stolen, but only during the first 6 control rounds
            return min(len(self.runs), 24) * 20, len(self.runs) * 100

        result = self.compare(self.jitter(0.01), gain=1.3, max_rounds=24, steal=ticks, cpu_time_tier=True)
        self.assertGreater(result.rounds, 6)
        self.assertTrue(profiler.cpu_time_tier_gate(result, hunt_saw_pmu=False)["passed"])
        for pmu in (False, True):
            def execute(argv, *, label, **_):
                self.runs.append(label)
                failed = len(self.runs) > 48
                ms = 100 / (1.3 if argv == ["cand"] else 1) * (1 + 0.2 * (len(self.runs) % 3))
                return replace(_sample(ms), label=label, exit_code=124 if failed else 0, timed_out=failed, pmu_ok=pmu,
                               cycles=int(ms * 1e6) * pmu, instructions=int(1e6) * pmu, residency_known=pmu,
                               pcore_cycle_share=1.0 if pmu else None)
            self.runs = []
            with patch.object(profiler, "query_host_status", return_value={"ok": True, "quiet_for_timing": True}), \
                    patch.object(profiler, "exec_with_counters", side_effect=execute):
                result = profiler.run_abba_comparison(["base"], ["cand"], warmup=False, fixed_work=True, control=True,
                                                      rounds=6, max_rounds=24)
            self.assertEqual((result.verdict, len(result.samples)), ("CONTROL_FAILED", 24))
            self.assertEqual(result.cpu_time_evidence["verdict"], "CPU_TIME_STOPPED_EARLY")

    def test_look_waits_while_the_control_can_still_improve(self):
        def look(ratio, resolution, grow, **steal):
            samples = [_sample(100 * (ratio if i % 2 == 0 else 1)) for i in range(24)]
            return profiler._sequential_decision(samples[0::2], samples[1::2], samples, confidence=0.99,
                                                 threshold=1.02, aa_resolution=resolution,
                                                 control_can_grow=grow, **steal)["decision"]

        self.assertEqual(look(1.10, 0.20, False), "no_gain")
        self.assertEqual(look(1.10, 0.20, True), "continue")
        self.assertEqual(look(1.01, 0.20, True), "no_gain")  # below the lowest possible bar
        self.assertEqual(look(1.50, 0.20, True), "gain")
        self.assertEqual(look(1.50, 0.30, True), "continue")  # the gate rejects a 30% control outright
        for part in ("steal", "control_steal"):
            self.assertEqual(look(1.50, 0.01, True, **{part: 0.12}), "continue")
            self.assertEqual(look(1.50, 0.01, False, **{part: 0.12}), "gain")  # left to the gate


def _hot(location, path=None, **changes):
    return HotspotEntry(**{**dict(
        rank=1, symbol="md5::transform", demangled="md5::transform", bare_name="transform", binary="tool",
        exclusive_pct=31.0, inclusive_pct=31.0, exclusive_weight=31.0, inclusive_weight=31.0, top_caller="main",
        source_location=location, source_path=path), **changes})


class SourceLookupTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(self.enterContext_(tempfile.TemporaryDirectory())).resolve()
        self.repo = self.tmp / "repo"
        self.write("repo/src/lib.rs", "pub fn unrelated(x: u32) -> u32 {\n    x + 1\n}\n")

    def enterContext_(self, manager):  # unittest's own needs Python 3.11
        self.addCleanup(manager.__exit__, None, None, None)
        return manager.__enter__()

    def write(self, name, text):
        path = self.tmp / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        return path

    def resolve(self, hot):
        return autopilot._resolve_hotspot_file(hot, self.repo, exe_path=self.tmp / "tool")[0]

    def brief(self, hot, **options):
        return autopilot._extract_target_brief([hot], self.repo, self.tmp / "tool", None, 1, **options)

    def test_dependency_source_is_not_mistaken_for_the_projects(self):
        crate = "home/.cargo/registry/src/index.crates.io-1949cf8c6b5b557f/md5-0.8.1/src/lib.rs"
        missing = self.tmp / crate
        self.write("repo/src/hash.rs", "fn transform(unrelated: u32) -> u32 {\n    unrelated\n}\n")
        self.assertIsNone(self.resolve(_hot("lib.rs:2", str(missing))))
        target = self.brief(_hot("lib.rs:2", str(missing)))
        self.assertTrue(target["outside_repo"])
        self.assertEqual(target["source_file"], str(missing))
        self.assertNotIn("unrelated", json.dumps(target))
        present = self.write(crate, "fn transform(x: u32) -> u32 {\n    x.rotate_left(3)\n}\n")
        self.assertEqual(self.resolve(_hot("lib.rs:2", str(present))), present)

    @unittest.skipUnless(shutil.which("clang"), "chunk extraction of the C file needs clang")
    def test_dependency_target_shows_its_source_and_says_it_is_outside(self):
        self.write("repo/src/shim.c", "int shim(void) { return 0; }\n")  # a mixed tree, as in the reported failure
        present = self.write("home/.cargo/registry/src/index.crates.io-1949cf8c6b5b557f/md5-0.8.1/src/lib.rs",
                             "fn transform(x: u32) -> u32 {\n    x.rotate_left(3)\n}\n")
        target = self.brief(_hot("lib.rs:2", str(present)))
        self.assertTrue(target["chunk_extracted"], target["notes"])
        self.assertIn("rotate_left", target["snippet"])
        notes = " ".join(target["notes"])
        self.assertIn("outside the repo", notes)
        self.assertIn("patch.crates-io", notes)
        self.assertNotIn("Mixed source tree", notes)

    def test_project_source_is_not_called_a_dependency(self):
        target = self.brief(_hot("lib.rs:2", str(self.repo / "src/lib.rs"), symbol="unrelated",
                                 demangled="unrelated", bare_name="unrelated"))
        self.assertFalse(target["outside_repo"])
        self.assertTrue(target["chunk_extracted"], target["notes"])

    def test_binary_built_from_another_checkout_maps_to_the_repo(self):
        text = (self.repo / "src/lib.rs").read_text()
        other = self.write("other/src/lib.rs", text)
        self.assertEqual(self.resolve(_hot("lib.rs:2", str(other))), self.repo / "src/lib.rs")
        other.write_text(text + "// edited\n")
        self.assertEqual(self.resolve(_hot("lib.rs:2", str(other))), other)
        self.assertIn("another checkout", " ".join(self.brief(_hot("lib.rs:2", str(other)))["notes"]))
        other.write_text(text)
        locs = {"md5::transform": (str(other), 2)}  # `hunt --instructions` finds paths this way
        self.assertEqual(autopilot._resolve_hotspot_file(_hot("lib.rs:2"), self.repo, extra_locs=locs)[0],
                         self.repo / "src/lib.rs")
        # Built on another machine: the unique project file is still the best answer.
        self.assertEqual(self.resolve(_hot("lib.rs:2", "/build/ci/src/lib.rs")), self.repo / "src/lib.rs")
        # `-ffile-prefix-map` leaves paths relative to the project.
        self.write("repo/tools/src/lib.rs", "// second\n")
        self.assertEqual(self.resolve(_hot("lib.rs:2", "src/lib.rs")), self.repo / "src/lib.rs")

    @unittest.skipUnless(shutil.which("clang"), "needs clang")
    def test_both_independent_leads_reach_the_brief(self):
        corpus = Path(__file__).resolve().parents[1] / "benchmarks/known_speedups/column_major/slow.c"
        source = self.write("repo/prog.c", corpus.read_text())
        hot = _hot("prog.c:12", str(source), symbol="sum_matrix", demangled="sum_matrix", bare_name="sum_matrix")
        first, second = self.brief(hot)["forensics"].split("\n")[:2]
        self.assertIn("top advice: Load address scales by 16384 bytes", first)
        self.assertIn("Also consider: Caller main passes loop-invariant arguments", second)
        # A sampled release profile adds to the advice instead of replacing it.
        with patch.object(autopilot, "render_compact_turn2_digest", return_value="RELEASE DIGEST") as digest:
            target = self.brief(hot, saved_profile="profile.json")
        self.assertEqual(digest.call_args.kwargs["sampled_profile"], "profile.json")
        self.assertEqual(target["regime"], "STRIDED_ACCESS_LAYOUT")
        self.assertEqual(target["forensics"].split("\n"), [first, second, "", "RELEASE DIGEST"])
        with patch.object(autopilot, "render_compact_turn2_digest", side_effect=ValueError("no profile")):
            target = self.brief(hot, saved_profile="profile.json")
        self.assertEqual(target["forensics"].split("\n"), [first, second])
        self.assertIn("Sampled release forensics unavailable: no profile", target["notes"])

    def test_dependency_paths(self):
        cargo = "registry/src/index.crates.io-1949cf8c6b5b557f/memchr-2.7.4/src/lib.rs"
        for path in ("/root/.cargo/" + cargo, "/usr/local/cargo/" + cargo, "/usr/include/c++/13/bits/stl_algo.h",
                     "/rustc/" + "a1" * 20 + "/library/core/src/ptr/mod.rs", "/rustc/1.75.0/library/core/src/lib.rs",
                     "/usr/src/rustc-1.75.0/library/core/src/lib.rs", "/go/pkg/mod/x@v1/a.go",
                     "/root/.cargo/git/checkouts/foo-1949cf8c6b5b557f/1a2b3c4/src/lib.rs"):
            self.assertTrue(autopilot._is_dependency_path(Path(path)), path)
        # The Rust image's documented project directory, a compiler checkout, a crate called "registry".
        for path in ("/usr/src/myapp/src/main.rs", "/home/me/rustc/src/lib.rs", "/work/registry/src/lib.rs"):
            self.assertFalse(autopilot._is_dependency_path(Path(path)), path)

    def test_docker_build_finds_the_project_and_says_how_it_matched(self):
        target = self.brief(_hot("lib.rs:2", "/usr/src/myapp/src/lib.rs"))
        self.assertEqual(target["source_file"], str(self.repo / "src/lib.rs"))
        self.assertFalse(target["outside_repo"])
        self.assertIn("matched by its name only (the binary was built from `/usr/src/myapp", " ".join(target["notes"]))

    def test_second_copies_and_workspaces_go_by_the_path(self):
        text = (self.repo / "src/lib.rs").read_text()
        other = self.write("other/src/lib.rs", text)
        self.write("repo/target/package/demo-0.1.0/src/lib.rs", text)
        (self.repo / "link.rs").symlink_to(self.repo / "src/lib.rs")
        (self.repo / "alias").mkdir()
        (self.repo / "alias/lib.rs").symlink_to(self.repo / "src/lib.rs")
        for path in (str(other), "/usr/src/app/src/lib.rs"):
            self.assertEqual(self.resolve(_hot("lib.rs:2", path)), self.repo / "src/lib.rs")
        near = self.write("repo/crates/zip/src/lib.rs", "// zip\n")
        self.write("repo/crates/tar/src/lib.rs", "// tar\n")
        self.assertEqual(self.resolve(_hot("lib.rs:1", "/build/ws/crates/zip/src/lib.rs")), near)
        self.write("repo/a/util.rs", "// a\n")
        self.write("repo/b/util.rs", "// b\n")
        self.assertIsNone(self.resolve(_hot("util.rs:1", "/build/ws/util.rs")))  # equally good: no guess

    def test_an_unreadable_namesake_does_not_cancel_the_match(self):
        other = self.write("other/src/lib.rs", (self.repo / "src/lib.rs").read_text())
        blocked, read = self.write("repo/a/lib.rs", "x"), Path.read_bytes

        def read_bytes(path):
            if path == blocked:
                raise PermissionError(path)
            return read(path)

        with patch.object(Path, "read_bytes", read_bytes):
            self.assertEqual(self.resolve(_hot("lib.rs:2", str(other))), self.repo / "src/lib.rs")

    @unittest.skipUnless(all(map(shutil.which, ("cc", "nm", "llvm-symbolizer"))) and sys.platform == "linux",
                         "needs cc, nm and llvm-symbolizer")
    def test_debug_info_overrules_a_single_name_match(self):
        real = self.write("elsewhere/kernel.c", "int kernel(int x) { return x * 3; }\nint main(void) { return 0; }\n")
        self.write("repo/src/kernel.c", "int other(void) { return 0; }\n")
        subprocess.run(["cc", "-g", "-o", str(self.tmp / "tool"), str(real)], check=True)
        hot = _hot("kernel.c:1", symbol="kernel", demangled="kernel", bare_name="kernel")
        self.assertEqual(self.resolve(hot), real)


class HotspotAttributionTests(unittest.TestCase):
    def rank(self, samples):
        """samples: (tid, [(function, file, line), ...] innermost first), one physical frame each."""
        chains, perf_samples = {}, []
        for index, (tid, chain) in enumerate(samples):
            chains[index] = [linux_perf_frame(*frame) for frame in chain]
            perf_samples.append(linux_perf.PerfSample(1, tid, index, 1, "cpu-clock",
                                                      [linux_perf.PerfFrame(index, "", "/x/tool")]))
        with tempfile.TemporaryDirectory() as td, patch.object(linux_perf, "_symbolize", return_value=chains), \
                patch.object(linux_perf, "_object_address", side_effect=lambda m, meta, ip: ip), \
                patch.object(linux_perf, "_read_image", return_value=type("M", (), {"image_uuid": "ab"})()):
            image = Path(td) / "tool"
            image.write_bytes(b"\x7fELF")
            mapping = linux_perf.PerfMapping(1, 0, 1 << 20, 0, str(image), True, 0)
            return linux_perf.hotspots_from_samples(perf_samples, [mapping])

    def test_rows_carry_the_full_path_and_the_compiled_function(self):
        block = ("decode_block", "/r/src/mod.rs", 9)
        entries, _, _ = self.rank([(1, [("md5", "/dep/src/lib.rs", 5), ("check", "/r/src/a.rs", 1)])] * 3
                                  + [(1, [("copy", "/r/src/exec.rs", 7), block])] * 2
                                  + [(1, [("peek", "/r/src/bits.rs", 2), block])] * 2 + [(1, [block])] * 3)
        by_name = {e.symbol: e for e in entries}
        self.assertEqual(by_name["md5"].source_path, "/dep/src/lib.rs")
        self.assertEqual(by_name["md5"].source_location, "lib.rs:5")
        self.assertEqual((by_name["md5"].compiled_function, by_name["md5"].compiled_function_pct), ("check", 30.0))
        for name in ("copy", "peek", "decode_block"):
            self.assertEqual((by_name[name].compiled_function, by_name[name].compiled_function_pct),
                             ("decode_block", 70.0))
        text = "\n".join(autopilot._compiled_function_lines([e.to_dict() for e in entries]))
        self.assertIn("`decode_block` 70.0% (ranks", text)
        self.assertNotIn("check", text)
        self.assertEqual(autopilot._compiled_function_lines([{"function": "old session"}]), [])

    def test_speedups_need_one_dominant_thread(self):
        work, idle = [("work", "/r/a.rs", 1)], [("wait", "/r/a.rs", 2)]
        for helper, expected in ((0, None), (4, "AMDAHL_ESTIMATE"), (6, "AMDAHL_UNAVAILABLE")):
            entries, _, warnings = self.rank([(1, work)] * (100 - helper) + [(2, idle)] * helper)
            found = [w.split(":")[0] for w in warnings if w.startswith("AMDAHL")]
            self.assertEqual(found, [expected] if expected else [])
            self.assertEqual(entries[0].amdahl_speedup_if_2_0x is None, expected == "AMDAHL_UNAVAILABLE")


def linux_perf_frame(function, file, line):
    return type("Frame", (), {"function": function, "file": file, "line": line, "column": 1})()


@unittest.skipUnless(sys.platform == "linux" and shutil.which("cc") and shutil.which("llvm-symbolizer")
                     and linux_perf.find_perf(), "needs Linux perf, cc and llvm-symbolizer")
class HuntBriefTests(unittest.TestCase):
    def test_hunt_reports_inlined_rows_of_one_compiled_function(self):
        with tempfile.TemporaryDirectory() as td:
            source = Path(td) / "tool.c"
            source.write_text(
                "#include <stdio.h>\n"
                "static inline __attribute__((always_inline)) unsigned mix(unsigned x) {\n"
                "  for (int i = 0; i < 40; i++) x = x * 1664525u + 1013904223u;\n  return x;\n}\n"
                "static inline __attribute__((always_inline)) unsigned fold(unsigned x) {\n"
                "  for (int i = 0; i < 40; i++) x = (x >> 3) ^ (x * 69069u);\n  return x;\n}\n"
                "__attribute__((noinline)) unsigned outer(unsigned x) {\n"
                "  for (int i = 0; i < 4000000; i++) x = fold(mix(x));\n  return x;\n}\n"
                'int main(void) { printf("%u\\n", outer(1)); return 0; }\n')
            tool = Path(td) / "tool"
            subprocess.run(["cc", "-O2", "-g", "-o", str(tool), str(source)], check=True)
            autopilot.hunt_command([str(tool)], output=Path(td) / "session", repo=td, build_cmd="true")
            session = json.loads((Path(td) / "session" / "session.json").read_text())
            brief = (Path(td) / "session" / "turn1_brief.md").read_text()
        rows = {h["function"]: h for h in session["hotspots"]}
        if not {"mix", "fold"} <= set(rows):
            self.skipTest(f"perf could not attribute this run: {list(rows)}")
        self.assertEqual({rows[n]["compiled_function"] for n in ("mix", "fold")}, {"outer"})
        self.assertEqual(rows["mix"]["source_path"], str(source))
        self.assertIn("**Compiled together:**", brief)
        self.assertIn("`outer`", brief)


class HuntWithoutHotspotsTests(unittest.TestCase):
    def hunt(self, fallback, counted=()):
        empty = HotspotReport(mode="live_sample", total_weight=0, weight_unit="samples", warnings=["NO_SAMPLES"])
        with tempfile.TemporaryDirectory() as td, \
             patch.object(autopilot, "discover_hotspots_live", return_value=empty), \
             patch.object(trace_instructions, "discover_hot_instructions_live", **fallback), \
             patch.object(autopilot, "_cachegrind_hotspots", return_value=(list(counted), [])):
            # On macOS this is a protected system file, which `hunt` must be able to copy.
            autopilot.hunt_command([shutil.which("true")], output=Path(td) / "session", repo=td, build_cmd="true")
            return json.loads((Path(td) / "session" / "session.json").read_text())["warnings"]

    def test_a_failed_fallback_says_why_there_are_no_hotspots(self):
        failed = HotspotReport(mode="xctrace:instructions", total_weight=0, weight_unit="samples",
                               warnings=["NO_SAMPLES", "TRACE_CAPTURE_FAILED: timed out"])
        warnings = self.hunt({"return_value": failed})
        self.assertEqual([warnings.count(w) for w in failed.warnings], [1, 1])
        self.assertIn("INSTRUCTIONS_UNAVAILABLE: no recorder", self.hunt({"side_effect": OSError("no recorder")}))
        # Only system code was sampled: nothing to work on either.
        failed.hotspots = [replace(_hot(None), symbol="start", demangled="start", bare_name="start",
                                   binary="/usr/lib/dyld")]
        self.assertFalse(autopilot._is_actionable_hotspot(failed.hotspots[0]))
        self.assertIn(failed.warnings[1], self.hunt({"return_value": failed}))
        # Hotspots from another tool make it unimportant.
        found = _hot("work.c:3")
        self.assertNotIn(failed.warnings[1], self.hunt({"return_value": failed}, [found]))


class ReportTests(unittest.TestCase):
    ABBA = {"ok": True, "pmu_ok": False, "cycle_reduction_ratio": 0.0, "wall_speedup": 1.2, "baseline_median_ms": 12.0,
            "candidate_median_ms": 10.0, "instruction_ratio_cand_over_base": 0.0, "baseline_ipc": 0.0,
            "candidate_ipc": 0.0, "noise_cv_pct": 1.0, "min_pcore_share": None,
            "verdict": "HARDWARE_EVIDENCE_UNAVAILABLE"}

    def confirm(self, gate_passed, parity=True, args="-I x.zim"):
        gate = {"passed": gate_passed, "reasons": []}
        return autopilot._render_confirm_brief({
            "verdict": "V", "ship_ready": False, "session_dir": "s", "baseline_binary": "b", "baseline_sha256": "0" * 64,
            "candidate_binary": "c", "candidate_sha256": "1" * 64, "candidate_source": "x", "tests_passed": 0, "tests": [],
            "primary": {"passed": False, "parity_ok": parity, "abba": self.ABBA, "cpu_time_gate": gate},
            "held_out": [{"args_str": args, "parity_ok": True, "passed": False, "verdict": "V", "wall_speedup": 1.2}]})

    def test_confirm_brief_without_counters(self):
        text = self.confirm(True)
        self.assertNotIn("0.0000x", text)
        self.assertIn("**Cycles:** n/a", text)
        self.assertIn("primary=`passed on CPU time`", text)
        self.assertIn("primary=`failed`", self.confirm(False))
        self.assertIn("primary=`failed`", self.confirm(True, parity=False))
        self.assertIn("n/a (no hardware counters)", "\n".join(pr_dossier._abba_table(self.ABBA)))
        self.assertIn("1.1000x", "\n".join(pr_dossier._abba_table({**self.ABBA, "cycle_reduction_ratio": 1.1})
                                           ).replace("1.100x", "1.1000x"))

    def test_long_arguments_keep_their_file_name(self):
        args = "-I -J --threads=1 /" + "deep/" * 30 + "wikipedia_ko.zim"
        self.assertIn("wikipedia_ko.zim`", self.confirm(True, args=args))
        self.assertEqual(pr_dossier.shorten_middle("x" * 96), "x" * 96)
        self.assertEqual(len(pr_dossier.shorten_middle("x" * 97)), 96)

    def test_simd_advice_is_conditional(self):
        text = cost_model.render_turn1_guardrails("intel_emeraldrapids")
        self.assertIn("If the hot loop is data-parallel", text)
        self.assertNotIn("target `AVX512F`", text)

    def test_module_runs(self):
        done = subprocess.run([sys.executable, "-m", "cpu_xray", "--version"], capture_output=True, text=True,
                              env={"PYTHONPATH": SRC, "PATH": "/usr/bin:/bin"})
        self.assertEqual(done.returncode, 0, done.stderr)


@unittest.skipUnless(sys.platform == "linux" and shutil.which("cc") and shutil.which("git"), "needs cc and git")
class IterateTierTests(unittest.TestCase):
    def test_only_the_cpu_time_tier_ends_on_a_hopeless_control(self):
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td) / "repo"
            repo.mkdir()
            source = repo / "tool.c"
            source.write_text('#include <stdio.h>\nint main(void) { puts("x"); return 0; }\n')
            build = "cc -O1 -g -o tool tool.c"
            subprocess.run(build.split(), cwd=repo, check=True)
            (repo / ".gitignore").write_text("tool\n")
            for command in (["init", "-q"], ["add", "-A"],
                            ["-c", "user.name=t", "-c", "user.email=t@example.com", "commit", "-qm", "x"]):
                subprocess.run(["git", *command], cwd=repo, check=True)
            session = Path(td) / "session"
            autopilot.hunt_command([str(repo / "tool")], output=session, repo=repo, build_cmd=build, cwd=repo)
            state = json.loads((session / "session.json").read_text())
            source.write_text(source.read_text() + "int spare;\n")
            stopped = profiler.ABBAResult(
                ok=False, rounds=0, baseline_label="b", candidate_label="c", baseline_median_ms=0.0,
                candidate_median_ms=0.0, wall_speedup=0.0, cycle_reduction_ratio=0.0,
                instruction_ratio_cand_over_base=0.0, baseline_ipc=0.0, candidate_ipc=0.0, min_pcore_share=None,
                noise_cv_pct=0.0, verdict="CONTROL_FAILED", warnings=["Candidate was not measured: drift"])
            for evidence, pmu, expected in (("cpu-time", False, True), ("hardware", False, False),
                                            ("cpu-time", True, False)):
                (session / "session.json").write_text(json.dumps({**state, "hunt_saw_pmu": pmu}))
                with patch.object(autopilot, "run_abba_comparison", return_value=stopped) as compare:
                    result = autopilot.iterate_session(session, hypothesis="h", evidence=evidence, simulate="never",
                                                       allow_unchanged_binary=True)
                self.assertEqual(result["verdict"], "CONTROL_FAILED", result)
                self.assertEqual(compare.call_args.kwargs["cpu_time_tier"], expected)
                with patch.object(autopilot, "run_abba_comparison", return_value=stopped) as compare:
                    report = autopilot.confirm_session(session, evidence=evidence, use_current_binary=True,
                                                       held_out=["y"])
                self.assertEqual([c.kwargs["cpu_time_tier"] for c in compare.call_args_list], [expected] * 2)
                if expected:
                    self.assertIn("Candidate was not measured: drift", report["primary"]["error"])


class LoopSearchTests(unittest.TestCase):
    def test_long_unrolled_loop_is_found(self):
        def instruction(address):
            return type("I", (), {"address": address})()

        def search(length):
            body = [instruction(i) for i in range(length)]
            return sampled_mca._best_cycle({0: body}, {0: [0]}, {5: 1.0})

        self.assertEqual(search(1300)[0], (0,))  # MD5's 64 unrolled steps
        cycle, _, info = search(sampled_mca._LIMITS["max_cycle_instructions"] + 1)
        self.assertEqual((cycle, info["search_truncated"]), ((), True))


if __name__ == "__main__":
    unittest.main()
