#!/usr/bin/env python3
"""Session-level agreement between the benchmark reference HR and the CMS50E pulse rate.

For each released session the device pulse rate in HR_synchronized.csv is averaged
over exactly the retained frames of the benchmark reference (rows eval_start_frame
to eval_end_frame_exclusive of reference_hr.csv) and compared with reference_hr,
which build_reference_hr.py derives from the contact BVP waveform of the same frames.
The release tree is first matched to the reference through the recorded SHA-256 of
every BVP_synchronized.csv.

Reported per task and overall: bias (reference minus device), SD of the difference,
95% limits of agreement (bias +/- 1.96 SD), MAE, median absolute difference, Pearson
r and the share of sessions with |difference| > 5 bpm; also the same after excluding
sessions whose window contains device values outside 40-200 bpm. The device reports
integer bpm about once per second, held across frames, so this is a session-level
consistency check, not a beat-level validation.

Per-session output belongs in WORK; only the aggregate JSON may enter the code release.

Example:
  python analysis/release_statistics/reference_device_agreement.py \
      --release-root /path/to/KR-rPPG --reference WORK/protocol/reference_hr.csv \
      --output-dir WORK/reference_device
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import numpy as np

PLAUSIBLE_BPM = (40.0, 200.0)
LARGE_DIFF_BPM = 5.0
TASKS = ("T00", "T01", "T02", "T03")
REQUIRED = ("session", "participant_key", "task", "reference_hr", "common_eval_frames",
            "eval_start_frame", "eval_end_frame_exclusive", "bvp_file_sha256")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def window_mean(path: Path, start: int, end: int) -> tuple[float, int, int]:
    """Mean device pulse rate over rows [start, end), the row count and implausible values."""
    with path.open(newline="") as handle:
        values = np.array([float(row["hr"]) for row in csv.DictReader(handle)], dtype=np.float64)
    if start < 0 or end <= start or end > len(values):
        raise ValueError(f"{path}: window [{start}, {end}) is outside {len(values)} rows")
    window = values[start:end]
    if not np.isfinite(window).all():
        raise ValueError(f"{path}: non-finite device value in the evaluation window")
    low, high = PLAUSIBLE_BPM
    return float(window.mean()), int(window.size), int(np.sum((window < low) | (window > high)))


def _pearson(x: np.ndarray, y: np.ndarray) -> Optional[float]:
    if x.size < 2 or float(x.std()) == 0.0 or float(y.std()) == 0.0:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def agreement(reference, device) -> dict:
    """Bland-Altman style summary of reference minus device."""
    reference = np.asarray(reference, dtype=np.float64)
    device = np.asarray(device, dtype=np.float64)
    if reference.shape != device.shape or reference.size < 2:
        raise ValueError("need at least two paired sessions")
    diff = reference - device
    bias, sd = float(diff.mean()), float(diff.std(ddof=1))
    large = np.abs(diff) > LARGE_DIFF_BPM
    return {"n_sessions": int(diff.size), "bias": bias, "sd": sd, "loa_low": bias - 1.96 * sd,
            "loa_high": bias + 1.96 * sd, "mae": float(np.abs(diff).mean()),
            "median_abs_diff": float(np.median(np.abs(diff))), "pearson_r": _pearson(reference, device),
            "n_abs_gt5": int(large.sum()), "pct_abs_gt5": float(large.mean() * 100)}


def _summaries(rows: list[dict]) -> dict:
    def block(selected: list[dict]) -> dict:
        return agreement([r["reference_hr"] for r in selected], [r["device_hr"] for r in selected])
    plausible = [r for r in rows if r["implausible_device_values"] == 0]
    return {"all": block(rows),
            "by_task": {task: block([r for r in rows if r["task"] == task]) for task in TASKS},
            "excluding_implausible_device_windows": {
                "n_sessions_excluded": len(rows) - len(plausible), "all": block(plausible),
                "by_task": {task: block([r for r in plausible if r["task"] == task]) for task in TASKS}}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--release-root", type=Path, required=True, help="Released KR-rPPG folder (pXXX/T0N/...)")
    parser.add_argument("--reference", type=Path, required=True, help="WORK/protocol/reference_hr.csv")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    root, reference_path, output = args.release_root.resolve(), args.reference.resolve(), args.output_dir.resolve()
    session_csv, summary_json = output / "reference_device_sessions.csv", output / "reference_device_agreement.json"
    if session_csv.exists() or summary_json.exists():
        raise FileExistsError(f"Outputs already exist in {output}; choose a new output directory")
    with reference_path.open(newline="") as handle:
        references = list(csv.DictReader(handle))
    missing = [c for c in REQUIRED if references and c not in references[0]]
    if not references or missing:
        raise ValueError(f"{reference_path}: empty or missing columns {missing}")
    rows = []
    for ref in references:
        start, end = int(ref["eval_start_frame"]), int(ref["eval_end_frame_exclusive"])
        if end - start != int(ref["common_eval_frames"]):
            raise ValueError(f"{ref['session']}: window length differs from common_eval_frames")
        folder = root / ref["participant_key"] / ref["task"]
        if sha256(folder / "BVP_synchronized.csv") != ref["bvp_file_sha256"]:
            raise ValueError(f"{ref['session']}: release BVP differs from the reference input")
        device, n, implausible = window_mean(folder / "HR_synchronized.csv", start, end)
        reference_hr = float(ref["reference_hr"])
        rows.append({"session": ref["session"], "participant_key": ref["participant_key"], "task": ref["task"],
                     "reference_hr": reference_hr, "device_hr": device, "difference": reference_hr - device,
                     "window_frames": n, "implausible_device_values": implausible})
    output.mkdir(parents=True, exist_ok=True)
    with session_csv.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {"schema_version": "reference-device-agreement-v1",
               "generated_utc": datetime.now(timezone.utc).isoformat(),
               "script_sha256": sha256(Path(__file__)), "reference_sha256": sha256(reference_path),
               "release_bvp_files_matched": len(rows),
               "method": {"difference": "reference_hr minus mean device pulse rate over the same retained frames",
                          "reference_hr": "build_reference_hr.py: released BVP over common_eval_frames after 180 frames",
                          "device": "HR_synchronized.csv rows eval_start_frame..eval_end_frame_exclusive-1",
                          "limits_of_agreement": "bias +/- 1.96 x SD (sample SD)",
                          "implausible_device_value": f"outside {PLAUSIBLE_BPM[0]:.0f}-{PLAUSIBLE_BPM[1]:.0f} bpm",
                          "python": platform.python_version(), "numpy": np.__version__},
               **_summaries(rows)}
    summary_json.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"sessions": len(rows), "output": str(summary_json)}), flush=True)


if __name__ == "__main__":
    main()
