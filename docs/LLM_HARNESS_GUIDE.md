# How LLMs Use `cpu-xray`: Agent Skill vs. Headless Autotune Loop

`cpu-xray` supports **two outer-layer modes** depending on whether your LLM is an interactive coding agent (Antigravity, Claude Code, Codex) or a headless Chat Completions model (`DeepSeek`, `GLM`, `Gemini`, `mlx-serve`, `vLLM`).

---

## Mode A: Interactive Coding Agent (`skills/cpu-xray/SKILL.md`)

Install the skill once into `~/.agents/skills/`:

```bash
mkdir -p ~/.agents/skills
ln -sfn /path/to/cpu-xray/skills/cpu-xray ~/.agents/skills/cpu-xray
# For Claude Code
mkdir -p ~/.claude/skills
ln -sfn /path/to/cpu-xray/skills/cpu-xray ~/.claude/skills/cpu-xray
```

Once installed, open any Rust, C, or C++ workspace (for example `../lz4r`) and ask the agent:
> *"Use cpu-xray to profile `lz4r` decoding on Silesia dickens and optimize the top hotspot without regressing x86."*

[`skills/cpu-xray/SKILL.md`](../skills/cpu-xray/SKILL.md) gives the agent the `doctor` → `hunt` → `iterate` → `confirm` fast path ([details](../skills/cpu-xray/references/AUTOPILOT.md)). For library APIs and instruction-level work, [`MANUAL_WORKFLOW.md`](../skills/cpu-xray/references/MANUAL_WORKFLOW.md) and [`REGIME_PLAYBOOK.md`](../skills/cpu-xray/references/REGIME_PLAYBOOK.md) enforce a strict 6-step loop:
1. **`host-status --mem-probe`** — Confirms low host load and calibrates L1D/L2/SLC/DRAM pointer-chase latencies.
2. **`discover --warmup-seconds <delay> --cwd <repo> -- <bench_cmd>`** — Samples a persistent workload after known setup. Counters cover a separate whole-process execution; exclusive-work Amdahl estimates retain hidden system time in their denominator.
3. **Freeze baseline + `dossier --phase full`** — Copies the unmodified binary to `/tmp/xray_frozen_baseline`, extracts relevant source/table sizes, and generates static bottleneck hypotheses. Each supported target gets independent codegen; missing targets/symbols have no cycle estimate.
4. **Edit + `dossier --phase turn2`** — Examines synthetic compiler output and provenance. It does not reproduce Cargo release/LTO automatically; verify intended instruction changes in the matching release artifact before making production codegen claims.
5. **Correctness + `diff-test` / `autotune`** — Runs native tests plus 7-regime canary micro-fuzzing (`0B`, `1B`, `15B`, `64B`, `79B`, `257B` RLE overlap, `521B`).
6. **Palindromic `abba --fixed-work --rounds 5`** — Requires equal input/operation counts, successful correctness checks, known hardware counters/residency, a quiet host, noise ≤8%, and `VERIFIED_FASTER` with `min_pcore_share >= 0.90`. A timed `spin` loop is unsuitable: faster code does more work. Invoke the benchmark directly, not through a parent shell whose own counters would be measured.

---

## Mode B: Headless API Sweeper (`cpu-xray prompt` + `autotune` + `run_llm_optimize.py`)

For automated LLM benchmarking or multi-turn synthesis (matching `metal-xray`'s `arm2_xray_autotune`), `autotuner.py` defines an explicit bidirectional data contract:

### 1. What `cpu-xray prompt` Sends Into the LLM (Turn 1)
```bash
cpu-xray prompt ../lz4r/crates/lz4r-core/src --function compress_hc --cpus m2_max,intel_kabylake --family lz4
```
Emits:
- **Turn-1 Guardrails** (`#![forbid(unsafe_code)]`, MSRV, `HcTables = 1,152 KiB` vs. `128 KiB` L1D / `256 KiB` L2),
- **Cross-CPU IR / ASM / `llvm-mca` Dossier** + **Extracted ~150-line Chunk**,
- **Required Output Contract** asking for one fenced code block and an optional ```` ```tuning [...] ``` ```` JSON array.

### 2. What the LLM Spits Back Out
````markdown
```rust
const XRAY_TILE: usize = 64;
const XRAY_PRECHECK: bool = true;

pub fn target_fn(...) {
    // drop-in replacement implementation using XRAY_TILE / XRAY_PRECHECK
}
```

```tuning
[
  {"label": "compact_x86_l1", "defines": {"XRAY_TILE": 32, "XRAY_PRECHECK": true}},
  {"label": "wide_m2_neon",   "defines": {"XRAY_TILE": 64, "XRAY_PRECHECK": true}},
  {"label": "unroll_128",     "defines": {"XRAY_TILE": 128, "XRAY_PRECHECK": false}}
]
```
````

### 3. How `cpu-xray autotune` Processes the LLM's Output
```bash
cpu-xray autotune ../lz4r/crates/lz4r-core/src --function compress_hc --response llm_reply.md \
  --project-root ../lz4r \
  --test-cmd "cargo test -p lz4r-core --quiet" \
  --build-cmd "cargo build --release -p lz4r-bench" \
  --base-bench "/tmp/lz4r_bench_base work testdata/silesia/dickens 9 20 0" \
  --cand-bench "target/release/lz4r-bench work testdata/silesia/dickens 9 20 0" \
  --fixed-work --rounds 6 --apply-winner
```
1. **Strips `<think>...</think>`** and parses `default` + all `tuning` constant tuples.
2. **Gate A (Compile & Diagnostic Ranker):** Splices each specialization into an isolated workspace. Explicit project build/test commands are the compile authority for project code; standalone compilation applies to standalone inputs. Matching-target synthetic evidence may rank experiments but cannot veto a valid project build solely because dependencies are unavailable to synthetic compilation.
3. **Gate B (Parity + Palindromic ABBA Sweep):** Runs either 7-regime canary micro-fuzzing (`--baseline-file`, optional `--output-capacity`) or isolated project testing/building and equal-work ABBA. Candidate evaluation never splices the original source. Only verified acceptance populates winner fields; other variants remain diagnostics. `--apply-winner` checks the original source snapshot and atomically applies the accepted code, preserving mode and refusing observed concurrent changes. This is not a sandbox for build commands or a filesystem compare-and-swap against arbitrary writers.
4. **Emits `turn2_prompt`:** Ready-to-send surgical feedback if Turn 1 failed parity or did not beat baseline.

Or run the entire 2-turn API conversation automatically with [`benchmarks/run_llm_optimize.py`](../benchmarks/run_llm_optimize.py):
```bash
# Build the unmodified release benchmark first and freeze it outside the project.
(cd ../lz4r && cargo build --release -p lz4r-bench)
baseline_dir="$(mktemp -d)"
cp ../lz4r/target/release/lz4r-bench "$baseline_dir/base"
python3 benchmarks/run_llm_optimize.py ../lz4r/crates/lz4r-core/src \
  --function interleave8 --api-key-env DEEPINFRA_API_KEY \
  --model deepseek-ai/DeepSeek-V4.1-Flash-1017 --project-root ../lz4r \
  --test-cmd "cargo test -p lz4r-core --quiet" \
  --build-cmd "cargo build --release -p lz4r-bench" \
  --base-bench "$baseline_dir/base work testdata/silesia/dickens 9 20 0" \
  --cand-bench "target/release/lz4r-bench work testdata/silesia/dickens 9 20 0" \
  --fixed-work --rounds 6 --turns 2
```

The reference API harness accepts `--working-set-kb` and `--output-capacity`.
Choose the recipient with --api-key-env or --api-base before sharing source.
Both autotuners default to six rounds. Applying a winner requires both A/A controls and paired Student-t evidence. Empty/unknown CPU lists fail before requesting
a model response. Transient HTTP 429/5xx and transport failures receive bounded
retries; malformed/null response content is an explicit error. Failure receipts
retain completed reports rather than inventing an accepted winner.

Live hardware acceptance currently requires macOS PMU/residency support. Linux
wall-time results can inform experiments but cannot pass `--apply-winner`.
