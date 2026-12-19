"""End-to-end and adversarial regression tests for `cpu-xray hunt` / `iterate` / `status`."""
from __future__ import annotations

import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import tempfile
import unittest
from unittest import mock
from cpu_xray.autopilot import confirm_session, hunt_command, iterate_session, session_status
from cpu_xray.cli import main as cli_main
from cpu_xray.profiler import ABBAResult

_C_SOURCE_SLOW = r"""#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

__attribute__((noinline))
static uint64_t slow_kernel(const uint8_t *in, size_t n, uint8_t *out) {
    uint64_t acc = 0;
    for (size_t i = 0; i < n; ++i) {
        uint8_t crc = in[i];
        for (int pass = 0; pass < 4; ++pass) {
            for (int b = 0; b < 8; ++b) {
                crc = (uint8_t)((crc & 0x80u) ? ((crc << 1) ^ 0x07u) : (crc << 1));
            }
        }
        out[i] = crc;
        acc += crc;
    }
    return acc;
}

int main(int argc, char **argv) {
    if (argc != 4 || strcmp(argv[2], "-o") != 0) {
        fprintf(stderr, "usage: ztool <in> -o <out>\n");
        return 2;
    }
    struct stat st;
    if (stat(argv[3], &st) == 0) {
        /* Emulate zstd refusing overwrite unless output was cleaned! */
        fprintf(stderr, "%s already exists; overwrite (y/n)? ", argv[3]);
        int ch = getchar();
        if (ch != 'y' && ch != 'Y') {
            return 1;
        }
    }
    FILE *fi = fopen(argv[1], "rb");
    if (!fi) return 3;
    fseek(fi, 0, SEEK_END);
    long sz = ftell(fi);
    fseek(fi, 0, SEEK_SET);
    uint8_t *in = (uint8_t *)malloc((size_t)sz + 1);
    uint8_t *out = (uint8_t *)malloc((size_t)sz + 1);
    if (!in || !out) return 4;
    if (fread(in, 1, (size_t)sz, fi) != (size_t)sz) return 5;
    fclose(fi);

    uint64_t acc = slow_kernel(in, (size_t)sz, out);

    FILE *fo = fopen(argv[3], "wb");
    if (!fo) return 6;
    if (fwrite(out, 1, (size_t)sz, fo) != (size_t)sz) return 7;
    fclose(fo);
    printf("sum=%llu\n", (unsigned long long)acc);
    free(in);
    free(out);
    return 0;
}
"""

_C_SOURCE_FAST = _C_SOURCE_SLOW.replace(
    """    uint64_t acc = 0;
    for (size_t i = 0; i < n; ++i) {
        uint8_t crc = in[i];
        for (int pass = 0; pass < 4; ++pass) {
            for (int b = 0; b < 8; ++b) {
                crc = (uint8_t)((crc & 0x80u) ? ((crc << 1) ^ 0x07u) : (crc << 1));
            }
        }
        out[i] = crc;
        acc += crc;
    }""",
    """    uint8_t lut[256];
    for (int j = 0; j < 256; ++j) {
        uint8_t c = (uint8_t)j;
        for (int pass = 0; pass < 4; ++pass) {
            for (int b = 0; b < 8; ++b) {
                c = (uint8_t)((c & 0x80u) ? ((c << 1) ^ 0x07u) : (c << 1));
            }
        }
        lut[j] = c;
    }
    uint64_t acc = 0;
    for (size_t i = 0; i < n; ++i) {
        uint8_t crc = lut[in[i]];
        out[i] = crc;
        acc += crc;
    }""",
)

_C_SOURCE_WRONG_OUTPUT = _C_SOURCE_FAST.replace("out[i] = crc;", "out[i] = (uint8_t)(crc ^ 1u);")
_C_SOURCE_SYNTAX_ERROR = _C_SOURCE_FAST + "\nint broken( { return ;\n"

_MAKEFILE = """CC ?= clang
CFLAGS ?= -O3 -g

ztool: ztool.c
\t$(CC) $(CFLAGS) -o ztool ztool.c
"""


def _git(repo: Path, *args: str) -> None:
    subprocess.run(
        ["git", *args], cwd=str(repo), check=True,
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        env={**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t",
             "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@t"},
    )


def _good_uncertainty(rounds: int = 5, ratio: float = 4.0, lower: float = 3.5, upper: float = 4.5) -> dict:
    return {
        "available": True,
        "method": "paired_round_percentile_bootstrap",
        "confidence_level": 0.95,
        "rounds": rounds,
        "wall": {"ratio": ratio, "lower": lower, "upper": upper},
        "cycles": {"ratio": ratio, "lower": lower, "upper": upper},
    }


_CHECKED = {"available": True, "findings": [], "reason": ""}


def _fake_good_abba(*, rounds: int = 5, lower: float = 3.5) -> ABBAResult:
    return ABBAResult(
        ok=True, rounds=rounds, baseline_label="incumbent", candidate_label="iter",
        baseline_median_ms=100.0, candidate_median_ms=25.0,
        wall_speedup=4.0, cycle_reduction_ratio=4.0,
        instruction_ratio_cand_over_base=0.10,
        baseline_ipc=2.0, candidate_ipc=2.5,
        min_pcore_share=0.99, noise_cv_pct=1.0, verdict="VERIFIED_FASTER",
        fixed_work=True, pmu_ok=True, residency_known=True, quiet_for_timing=True,
        uncertainty=_good_uncertainty(rounds=rounds, ratio=4.0, lower=lower, upper=4.5),
    )


def _fake_slow_abba() -> ABBAResult:
    return ABBAResult(
        ok=True, rounds=5, baseline_label="incumbent", candidate_label="iter",
        baseline_median_ms=25.0, candidate_median_ms=32.0,
        wall_speedup=0.78, cycle_reduction_ratio=0.78,
        instruction_ratio_cand_over_base=1.15,
        baseline_ipc=2.5, candidate_ipc=2.2,
        min_pcore_share=0.99, noise_cv_pct=1.0, verdict="REGRESSION",
        fixed_work=True, pmu_ok=True, residency_known=True, quiet_for_timing=True,
    )


@unittest.skipUnless(
    shutil.which("clang") and shutil.which("make") and shutil.which("git"),
    "requires clang, make, git",
)
class AutopilotTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="cpu-xray-autopilot-")
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name).resolve()
        self.repo = self.root / "ztool-repo"
        self.repo.mkdir()
        (self.repo / "ztool.c").write_text(_C_SOURCE_SLOW, encoding="utf-8")
        (self.repo / "Makefile").write_text(_MAKEFILE, encoding="utf-8")
        _git(self.repo, "init")
        _git(self.repo, "add", "ztool.c", "Makefile")
        _git(self.repo, "commit", "-m", "initial")
        subprocess.run(["make", "ztool"], cwd=str(self.repo), check=True, capture_output=True)

        self.work = self.root / "work"
        self.work.mkdir()
        self.inp = self.work / "x.txt"
        self.inp.write_bytes(bytes((i * 31 + 7) & 0xFF for i in range(65536)) * 48)
        self.out_file = self.work / "x.txt.out"

    def test_hunt_lifecycle_incumbent_promotion_shell_verify_and_live_abba(self) -> None:
        sess_dir = self.root / "session"
        exe = self.repo / "ztool"

        # 1. Hunt inside repo with untracked build artifacts STILL marks git_clean_at_start=True,
        #    auto-detects repo + Makefile target, cleans created outputs after profiling, and
        #    extracts slow_kernel cleanly (skipping unsymbolized 0x... frames!).
        res = hunt_command(
            [str(exe), str(self.inp), "-o", str(self.out_file)],
            output=sess_dir,
            cwd=self.work,
            sample_seconds=1,
        )
        self.assertTrue(res["ok"])
        sess = res["session"]
        self.assertEqual(Path(sess["repo"]), self.repo)
        self.assertEqual(sess["build_cmd"], "make -j ztool")
        self.assertTrue(sess["git_clean_at_start"])
        self.assertEqual(sess["clean_outputs"], [str(self.out_file)])
        self.assertNotIn(str(self.inp), sess["clean_outputs"])
        self.assertTrue(self.inp.is_file())
        self.assertFalse(self.out_file.exists())  # M2: scratch output cleaned after hunt!
        self.assertFalse((sess_dir / "baseline" / "baseline_stdout.bin").exists())  # Design #12!
        if sess["target"]["available"]:
            self.assertNotRegex(sess["target"]["function"], r"^0x[0-9a-fA-F]+$")
            self.assertEqual(sess["target"]["function"], "slow_kernel")
            self.assertTrue(sess["target"]["snippet"])

        # 2. NOOP_BUILD rejected when nothing changed
        noop = iterate_session(sess_dir, hypothesis="no change", rounds=5)
        self.assertFalse(noop["accepted"])
        self.assertEqual(noop["verdict"], "NOOP_BUILD")

        # 3. BUILD_FAILED caught and --revert-on-reject restores tracked files (even staged!)
        (self.repo / "ztool.c").write_text(_C_SOURCE_SYNTAX_ERROR, encoding="utf-8")
        _git(self.repo, "add", "ztool.c")  # H4: staged change must ALSO be reverted!
        bf = iterate_session(sess_dir, hypothesis="syntax break", rounds=5, revert_on_reject=True)
        self.assertFalse(bf["accepted"])
        self.assertEqual(bf["verdict"], "BUILD_FAILED")
        self.assertTrue(bf["reverted"])
        self.assertEqual((self.repo / "ztool.c").read_text(encoding="utf-8"), _C_SOURCE_SLOW)

        # 4. PARITY_FAILED caught; --allow-different-output requires --verify
        (self.repo / "ztool.c").write_text(_C_SOURCE_WRONG_OUTPUT, encoding="utf-8")
        with self.assertRaises(ValueError):
            iterate_session(sess_dir, hypothesis="no verify", allow_different_output=True)
        pf = iterate_session(sess_dir, hypothesis="wrong xor", rounds=5, revert_on_reject=True)
        self.assertFalse(pf["accepted"])
        self.assertEqual(pf["verdict"], "PARITY_FAILED")
        self.assertTrue(pf["reverted"])

        # 5. Design #6: --no-control screening cannot accept/promote; uncertainty crossing 1.0 rejected!
        (self.repo / "ztool.c").write_text(_C_SOURCE_FAST, encoding="utf-8")
        with mock.patch("cpu_xray.autopilot.run_abba_comparison", return_value=_fake_good_abba()):
            scr = iterate_session(sess_dir, hypothesis="uncontrolled screen", rounds=5, control=False, promote=True)
        self.assertFalse(scr["accepted"])
        self.assertFalse(scr["promoted"])
        self.assertEqual(scr["verdict"], "SCREENED_FASTER_UNCONFIRMED")

        with mock.patch("cpu_xray.autopilot.run_abba_comparison", return_value=_fake_good_abba(lower=0.97)):
            unc = iterate_session(
                sess_dir, hypothesis="noisy CI crossing 1", rounds=5,
                allow_unchanged_binary=True, promote=True,
            )
        self.assertFalse(unc["accepted"])
        self.assertFalse(unc["promoted"])
        self.assertEqual(unc["verdict"], "REJECTED_UNCERTAINTY")

        # 6. Confirmed win + shell build/verify pipelines + promotion updates incumbent!
        #    A recipe change cannot be promoted silently.
        with self.assertRaisesRegex(ValueError, "allow-build-change"):
            iterate_session(
                sess_dir,
                hypothesis="recipe drift without acknowledgement",
                build_cmd='CFLAGS="-O2" make -j ztool',
                rounds=5,
                promote=True,
            )
        with mock.patch("cpu_xray.autopilot.run_abba_comparison", return_value=_fake_good_abba()) as m_abba:
            good = iterate_session(
                sess_dir,
                hypothesis="drop redundant LCG mix",
                build_cmd='CFLAGS="-O3 -g" make -j ztool',
                verify_cmd=f'test -s "{self.out_file}" && grep -q "sum=" "$CPU_XRAY_CANDIDATE_STDOUT"',
                rounds=5,
                allow_unchanged_binary=True,
                promote=True,
                allow_build_change=True,
            )
        self.assertTrue(good["accepted"])
        self.assertEqual(good["verdict"], "ACCEPTED")
        self.assertTrue(good["promoted"])
        self.assertTrue(good["build_recipe_changed"])
        self.assertEqual(good["correctness_mode"], "byte_exact")
        self.assertEqual(good["compared_against"], "baseline")
        self.assertEqual(m_abba.call_args.kwargs["clean_outputs"], [self.out_file])
        self.assertTrue((sess_dir / "best" / "promoted.patch").is_file())
        self.assertTrue((sess_dir / "best" / "ztool").is_file())

        # 7. C5: Next iteration benchmarks against PROMOTED INCUMBENT (`best/ztool`), NOT Iter 0!
        #    A regression vs Iter 1 is REJECTED and reverts back to Iter 1's promoted code!
        (self.repo / "ztool.c").write_text(
            _C_SOURCE_FAST.replace("lut[in[i]]", "lut[in[i]] /* regressed */") + "\nvolatile int pad = 1;\n",
            encoding="utf-8",
        )
        with mock.patch("cpu_xray.autopilot.run_abba_comparison", return_value=_fake_slow_abba()) as m_inc:
            bad = iterate_session(sess_dir, hypothesis="regression over best", rounds=5, revert_on_reject=True)
        self.assertFalse(bad["accepted"])
        self.assertEqual(bad["compared_against"], "incumbent")
        self.assertIsNotNone(m_inc.call_args, bad)
        self.assertEqual(Path(m_inc.call_args.args[0][0]), sess_dir / "best" / "ztool")
        self.assertTrue(bad["reverted"])
        self.assertEqual((self.repo / "ztool.c").read_text(encoding="utf-8"), _C_SOURCE_FAST)

        # 8. H3: Orphaned iter_NNNN dir does NOT brick subsequent iterations!
        orphan = sess_dir / "iterations" / "iter_0099"
        orphan.mkdir()

        # 9. Real unmocked hardware ABBA vs original baseline (`--against baseline`)!
        live = iterate_session(
            sess_dir,
            hypothesis="real hardware ABBA vs original baseline",
            against="baseline",
            rounds=2,
            control=False,
            allow_unchanged_binary=True,
        )
        self.assertEqual(live["iter"], 100)
        self.assertTrue(live["build_ok"])
        self.assertTrue(live["parity_ok"])
        self.assertTrue(live["abba"]["ok"])
        # Timing is host-dependent. A short uncontrolled run must remain a screen.
        self.assertEqual(len(live["abba"]["samples"]), 8)
        self.assertGreater(live["wall_speedup"], 0)
        self.assertFalse(live["accepted"])
        self.assertFalse(self.out_file.exists())  # cleaned after ABBA!

        # 10. Status summarizes cleanly
        st = session_status(sess_dir)
        self.assertEqual(st["incumbent_iteration"], 6)
        self.assertEqual(st["best_promoted_iteration"], 6)

        # 11. Post-discovery vetting (`confirm_session`):
        held_in = self.work / "held_out.txt"
        held_in.write_bytes(bytes((i * 17 + 3) & 0xFF for i in range(65536)) * 16)
        held_out_file = self.work / "held_out.txt.out"
        ho_args = f'"{held_in}" -o "{held_out_file}"'

        # 11a. Failing --test-cmd blocks SHIP_READY (exposes $CPU_XRAY_BASELINE_BIN / $CPU_XRAY_CANDIDATE_BIN!)
        with mock.patch("cpu_xray.autopilot.run_abba_comparison", return_value=_fake_good_abba()):
            c_fail_test = confirm_session(
                sess_dir,
                held_out=[ho_args],
                test_cmds=['test -x "$CPU_XRAY_BASELINE_BIN" && test -x "$CPU_XRAY_CANDIDATE_BIN" && exit 1'],
                rounds=5,
            )
        self.assertFalse(c_fail_test["ship_ready"])
        self.assertEqual(c_fail_test["tests_passed"], 0)
        self.assertEqual(c_fail_test["held_out_passed"], 1)

        # 11b. Held-out regression below 0.98x blocks SHIP_READY!
        with mock.patch(
            "cpu_xray.autopilot.run_abba_comparison",
            side_effect=[_fake_good_abba(), _fake_slow_abba()],
        ):
            c_fail_ho = confirm_session(
                sess_dir,
                held_out=[ho_args],
                test_cmds=['test -x "$CPU_XRAY_BASELINE_BIN" && test -x "$CPU_XRAY_CANDIDATE_BIN"'],
                rounds=5,
            )
        self.assertFalse(c_fail_ho["ship_ready"])
        self.assertEqual(c_fail_ho["held_out"][0]["verdict"], "HELD_OUT_REGRESSION")

        # 11c. A promoted recipe change blocks SHIP_READY until re-acknowledged.
        with mock.patch("cpu_xray.autopilot.run_abba_comparison", return_value=_fake_good_abba()):
            c_confounded = confirm_session(
                sess_dir,
                held_out=[ho_args],
                test_cmds=['test -x "$CPU_XRAY_BASELINE_BIN" && test -x "$CPU_XRAY_CANDIDATE_BIN"'],
                rounds=5,
            )
        self.assertFalse(c_confounded["ship_ready"])
        self.assertTrue(c_confounded["build_recipe"]["changed"])
        self.assertFalse(c_confounded["build_recipe"]["change_allowed"])

        # 11d. All gates passing (recipe change re-acknowledged) -> SHIP_READY + CLI exit 0!
        with mock.patch("cpu_xray.autopilot.run_abba_comparison", return_value=_fake_good_abba()), \
                mock.patch("cpu_xray.autopilot.check_file_access", return_value=_CHECKED):
            c_ok = confirm_session(
                sess_dir,
                held_out=[ho_args],
                test_cmds=['test -x "$CPU_XRAY_BASELINE_BIN" && test -x "$CPU_XRAY_CANDIDATE_BIN"'],
                rounds=5,
                allow_build_change=True,
            )
            self.assertTrue(c_ok["ship_ready"])
            self.assertTrue((sess_dir / "confirm" / "confirm_brief.md").is_file())
            self.assertFalse(held_out_file.exists())
            rc_conf = cli_main([
                "confirm", str(sess_dir),
                "--held-out", ho_args,
                "--test-cmd", 'test -x "$CPU_XRAY_BASELINE_BIN" && test -x "$CPU_XRAY_CANDIDATE_BIN"',
                "--rounds", "5",
                "--allow-build-change",
            ])
            self.assertEqual(rc_conf, 0)
        # Without a working file-access check, SHIP_READY needs an explicit waiver.
        unavailable = {"available": False, "findings": [], "reason": "strace is not installed (Linux only)"}
        with mock.patch("cpu_xray.autopilot.run_abba_comparison", return_value=_fake_good_abba()), \
                mock.patch("cpu_xray.autopilot.check_file_access", return_value=unavailable):
            blocked = confirm_session(sess_dir, held_out=[ho_args], rounds=5, allow_build_change=True,
                                      test_cmds=["true"])
            waived = confirm_session(sess_dir, held_out=[ho_args], rounds=5, allow_build_change=True,
                                     test_cmds=["true"], file_access_check=False)
        self.assertFalse(blocked["ship_ready"])
        self.assertTrue(any("--no-file-access-check" in a for a in blocked["advisories"]))
        self.assertTrue(waived["ship_ready"])

    def test_adversarial_safety_guards(self) -> None:
        exe = self.repo / "ztool"

        # C3: Pre-existing -o output file rejected before dry-run (no silent parity bypass!)
        self.out_file.write_bytes(b"stale")
        with self.assertRaisesRegex(ValueError, "already exists before"):
            hunt_command([str(exe), str(self.inp), "-o", str(self.out_file)], output=self.root / "s_pre", cwd=self.work)
        self.assertEqual(self.out_file.read_bytes(), b"stale")
        self.out_file.unlink()

        # C2: Symlink --output-file rejected WITHOUT unlinking symlink target!
        victim = self.work / "important.dat"
        victim.write_bytes(b"keep-me")
        link = self.work / "out_link"
        link.symlink_to(victim)
        with self.assertRaisesRegex(ValueError, "must not be a symlink"):
            hunt_command(
                [str(exe), str(self.inp), "-o", str(link)],
                output=self.root / "s_sym", cwd=self.work, output_files=[str(link)],
            )
        self.assertTrue(victim.is_file())
        self.assertEqual(victim.read_bytes(), b"keep-me")

        # C1: Input-consuming workload (deletes input!) aborts WITHOUT deleting created output!
        killer = self.root / "killer.sh"
        killer.write_text("#!/bin/sh\ncp \"$1\" \"$1.zst\" && rm \"$1\"\n", encoding="utf-8")
        killer.chmod(0o755)
        victim_in = self.work / "consume.txt"
        victim_in.write_bytes(b"precious-data")
        with self.assertRaisesRegex(ValueError, "deleted pre-existing input"):
            hunt_command([str(killer), str(victim_in)], output=self.root / "s_kill", cwd=self.work)
        # Crucially, consume.txt.zst was NOT deleted!
        self.assertTrue((self.work / "consume.txt.zst").is_file())

        # C4: Dynamically linked in-repo shared library rejected fail-closed!
        lib_c = self.repo / "mylib.c"
        lib_c.write_text("int helper(int x) { return x + 1; }\n", encoding="utf-8")
        ext = "dylib" if platform.system() == "Darwin" else "so"
        lib_path = self.repo / f"libmyhelper.{ext}"
        dyn_exe = self.repo / "dyn_tool"
        if platform.system() == "Darwin":
            subprocess.run(
                ["clang", "-shared", "-o", str(lib_path), "-install_name", str(lib_path), str(lib_c)],
                check=True, capture_output=True,
            )
        else:
            subprocess.run(
                ["clang", "-shared", "-fPIC", "-o", str(lib_path), str(lib_c)],
                check=True, capture_output=True,
            )
        main_c = self.repo / "dyn_main.c"
        main_c.write_text("int helper(int); int main(void) { return helper(0) - 1; }\n", encoding="utf-8")
        subprocess.run(
            ["clang", str(main_c), str(lib_path), f"-Wl,-rpath,{self.repo}", "-o", str(dyn_exe)],
            check=True, capture_output=True,
        )
        with self.assertRaisesRegex(ValueError, "shared libraries"):
            hunt_command([str(dyn_exe)], output=self.root / "s_dyn", cwd=self.work)

    def test_dirty_repo_head_drift_tampered_session_and_cli_defaults(self) -> None:
        # Sub-directory Makefile (like zstd/programs/Makefile) resolves enclosing git root!
        sub_repo = self.root / "zstd-like"
        (sub_repo / "programs").mkdir(parents=True)
        (sub_repo / "programs" / "ztool.c").write_text(_C_SOURCE_SLOW, encoding="utf-8")
        (sub_repo / "programs" / "Makefile").write_text(_MAKEFILE, encoding="utf-8")
        _git(sub_repo, "init")
        _git(sub_repo, "add", "programs/ztool.c", "programs/Makefile")
        _git(sub_repo, "commit", "-m", "init")
        subprocess.run(["make", "-C", "programs", "ztool"], cwd=str(sub_repo), check=True, capture_output=True)

        sess_dir = self.root / "sub_sess"
        res = hunt_command(
            [str(sub_repo / "programs" / "ztool"), str(self.inp), "-o", str(self.out_file)],
            output=sess_dir, cwd=self.work, sample_seconds=1,
        )
        self.assertEqual(Path(res["session"]["repo"]), sub_repo)
        self.assertEqual(res["session"]["build_cmd"], "make -C programs -j ztool")
        self.assertTrue(res["session"]["git_clean_at_start"])

        # H4: HEAD drift refuses revert safely!
        (sub_repo / "README").write_text("new commit\n", encoding="utf-8")
        _git(sub_repo, "add", "README")
        _git(sub_repo, "commit", "-m", "move head")
        bad_src = _C_SOURCE_WRONG_OUTPUT
        (sub_repo / "programs" / "ztool.c").write_text(bad_src, encoding="utf-8")
        drift = iterate_session(sess_dir, hypothesis="after head drift", rounds=5, revert_on_reject=True)
        self.assertFalse(drift["reverted"])
        self.assertTrue(any("HEAD changed" in c for c in drift["coaching"]))
        self.assertEqual((sub_repo / "programs" / "ztool.c").read_text(encoding="utf-8"), bad_src)

        # M3: CONTROL_FAILED never reports "Cycle regression (0.0000x)"!
        ctrl_fail = ABBAResult(
            ok=False, rounds=0, baseline_label="baseline", candidate_label="iter",
            baseline_median_ms=0.0, candidate_median_ms=0.0,
            wall_speedup=0.0, cycle_reduction_ratio=0.0,
            instruction_ratio_cand_over_base=0.0, baseline_ipc=0.0, candidate_ipc=0.0,
            min_pcore_share=None, noise_cv_pct=0.0, verdict="CONTROL_FAILED",
            warnings=["Candidate was not measured: baseline A/A control failed"],
        )
        with mock.patch("cpu_xray.autopilot.run_abba_comparison", return_value=ctrl_fail):
            cf = iterate_session(
                sess_dir, hypothesis="control fail check",
                verify_cmd=f'test -s "{self.out_file}"', allow_different_output=True,
                allow_unchanged_binary=True, rounds=5,
            )
        self.assertEqual(cf["verdict"], "CONTROL_FAILED")
        self.assertFalse(any("Cycle regression" in c for c in cf["coaching"]))

        # M6: Tampered baseline_argv[0] in session.json rejected cleanly!
        sj = sess_dir / "session.json"
        data = json.loads(sj.read_text(encoding="utf-8"))
        data["baseline_argv"][0] = "/bin/echo"
        sj.write_text(json.dumps(data), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "baseline_argv"):
            iterate_session(sess_dir, hypothesis="tampered")

        # Default CLI --output creates session in /tmp/cpu-xray-hunts/ (outside repo!)
        rc = cli_main([
            "hunt", "--cwd", str(self.work), "--seconds", "1", "--output", str(self.root / "cli_sess"),
            "--", str(self.repo / "ztool"), str(self.inp), "-o", str(self.out_file),
        ])
        self.assertEqual(rc, 0)
        rc_it = cli_main([
            "iterate", str(self.root / "cli_sess"),
            "--hypothesis", "cli noop check", "--no-control", "--rounds", "1",
        ])
        self.assertEqual(rc_it, 1)
        rc_st = cli_main(["status", str(self.root / "cli_sess")])
        self.assertEqual(rc_st, 0)


if __name__ == "__main__":
    unittest.main()
