"""Split-quarantined, schema-validated IR & Execution-Trace Vault (`xray.ir_vault.v1`).

Adversarial invariants:
1. Default split is `"unspecified_quarantine"` (`training_eligible=False`). Callers must
   explicitly pass `split="train"` to mark a record training-eligible.
2. Known benchmark / holdout identifiers (`dev40`, `val_m3`, `val_m4`, `holdout`,
   `kbench_eval`, `panel11`, `eval_quarantine`) hard-override `training_eligible=False`
   even if `split="train"` was requested, preventing benchmark contamination.
3. Unverified, contended, or non-improving (`speedup < min_speedup` or `<= 1.0`)
   runs are refused (`emitted=False`) and never written to the vault.
4. Writes are `flock`-serialized, home paths are scrubbed (`$HOME/...`), and duplicate
   `(domain, task_id, baseline_sha256, winner_sha256, hardware_id)` records are skipped.
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import time
from typing import Any

IR_VAULT_SCHEMA = "xray.ir_vault.v1"
VALID_SPLITS = frozenset({"train", "eval_quarantine", "unspecified_quarantine"})
_HOLDOUT_MARKER_RE = re.compile(
    r"(?:^|[/._:-])(?:dev40|val_m3(?:_36)?|val_m4(?:_20)?|holdout|cpu_xray_holdout|kbench_eval|panel11|eval_quarantine|test_holdout)(?:$|[/._:-])",
    re.IGNORECASE,
)
_HOME_PATH_RE = re.compile(r"/(?:Users|home)/[A-Za-z0-9_.-]+")


def sanitize_path_pii(text: str | None) -> str | None:
    """Replace local `/Users/<name>` or `/home/<name>` prefixes with `$HOME`."""
    if text is None:
        return None
    return _HOME_PATH_RE.sub("$HOME", str(text))


def is_quarantined_identifier(*values: str | None) -> bool:
    """Return True if any task ID or path matches a known benchmark/holdout marker."""
    for val in values:
        if val and _HOLDOUT_MARKER_RE.search(str(val)):
            return True
    return False


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def append_ir_vault_record(
    vault_path: str | Path,
    *,
    domain: str,
    task_id: str,
    baseline_code: str,
    winner_code: str,
    speedup_x: float,
    parity_passed: bool,
    bit_exact: bool = False,
    contended: bool = False,
    split: str = "unspecified_quarantine",
    min_speedup: float = 1.05,
    hardware_id: str = "unknown",
    source_path: str | None = None,
    function_name: str | None = None,
    forensics: dict[str, Any] | None = None,
    repair_trajectory: list[dict[str, Any]] | None = None,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Validate and atomically append a verified optimization trace to `vault_path`."""
    if domain not in ("metal", "cpu"):
        raise ValueError(f"Unsupported IR vault domain: {domain!r}")
    if split not in VALID_SPLITS:
        raise ValueError(f"Invalid trace split {split!r}; choose from {sorted(VALID_SPLITS)}")
    if isinstance(min_speedup, bool) or not isinstance(min_speedup, (int, float)) or not math.isfinite(min_speedup) or min_speedup <= 1.0:
        raise ValueError("min_speedup must be a finite number > 1.0")
    if not isinstance(baseline_code, str) or not baseline_code.strip():
        return {"emitted": False, "reason": "empty_baseline_code"}
    if not isinstance(winner_code, str) or not winner_code.strip():
        return {"emitted": False, "reason": "empty_winner_code"}
    if not parity_passed:
        return {"emitted": False, "reason": "parity_not_passed"}
    if domain == "metal" and not bit_exact:
        return {"emitted": False, "reason": "metal_requires_bit_exact"}
    if contended:
        return {"emitted": False, "reason": "contended_measurement_refused"}
    if (
        isinstance(speedup_x, bool)
        or not isinstance(speedup_x, (int, float))
        or not math.isfinite(speedup_x)
        or float(speedup_x) < float(min_speedup)
    ):
        return {"emitted": False, "reason": f"speedup_below_floor({speedup_x!r}<{min_speedup})"}
    if baseline_code.strip() == winner_code.strip():
        return {"emitted": False, "reason": "identical_source"}

    clean_source_path = sanitize_path_pii(source_path)
    clean_task_id = sanitize_path_pii(task_id) or "unnamed_task"
    holdout_hit = is_quarantined_identifier(task_id, source_path, function_name)
    effective_split = "eval_quarantine" if holdout_hit else split
    training_eligible = (effective_split == "train") and not holdout_hit
    quarantine_reason: str | None = None
    if holdout_hit:
        quarantine_reason = "detected_eval_or_holdout_identifier"
    elif effective_split != "train":
        quarantine_reason = f"split={effective_split}"

    base_sha = _sha256_text(baseline_code.strip())
    win_sha = _sha256_text(winner_code.strip())
    dedup_key = _sha256_text(
        json.dumps(
            {
                "domain": domain,
                "task_id": clean_task_id,
                "baseline_sha256": base_sha,
                "winner_sha256": win_sha,
                "hardware_id": str(hardware_id),
            },
            sort_keys=True,
            separators=(",", ":"),
        )
    )

    record: dict[str, Any] = {
        "schema": IR_VAULT_SCHEMA,
        "record_id": dedup_key,
        "recorded_at": int(time.time()),
        "domain": domain,
        "task_id": clean_task_id,
        "function_name": function_name,
        "source_path": clean_source_path,
        "split": effective_split,
        "requested_split": split,
        "training_eligible": training_eligible,
        "quarantine_reason": quarantine_reason,
        "hardware_id": str(hardware_id),
        "speedup_x": round(float(speedup_x), 6),
        "parity_passed": True,
        "bit_exact": bool(bit_exact),
        "baseline_sha256": base_sha,
        "winner_sha256": win_sha,
        "baseline_code": baseline_code,
        "winner_code": winner_code,
        "forensics": forensics or {},
        "repair_trajectory": repair_trajectory or [],
        "metadata": metadata or {},
    }
    encoded_line = json.dumps(record, sort_keys=True, allow_nan=False) + "\n"

    target = Path(vault_path).expanduser().resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    lock_path = target.parent / f".{target.name}.lock"
    with lock_path.open("a+", encoding="utf-8") as lock_fh:
        fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
        try:
            if target.is_file():
                with target.open("r", encoding="utf-8") as existing_fh:
                    for raw_line in existing_fh:
                        s = raw_line.strip()
                        if not s:
                            continue
                        try:
                            row = json.loads(s)
                        except ValueError:
                            continue
                        if isinstance(row, dict) and row.get("record_id") == dedup_key:
                            return {
                                "emitted": False,
                                "duplicate": True,
                                "reason": "duplicate_record_id",
                                "record_id": dedup_key,
                                "vault_path": str(target),
                                "training_eligible": training_eligible,
                                "split": effective_split,
                            }
            with target.open("a", encoding="utf-8") as out_fh:
                out_fh.write(encoded_line)
                out_fh.flush()
                os.fsync(out_fh.fileno())
        finally:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)

    return {
        "emitted": True,
        "duplicate": False,
        "record_id": dedup_key,
        "vault_path": str(target),
        "split": effective_split,
        "training_eligible": training_eligible,
        "quarantine_reason": quarantine_reason,
    }
