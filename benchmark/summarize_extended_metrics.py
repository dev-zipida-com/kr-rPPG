#!/usr/bin/env python3
"""RMSE, MAPE, Pearson r and the FFT frequency grid for the Table 8 cells.

Reads the final per-session prediction CSVs and fixed references used by
summarize_release_benchmark.py and reuses its validation (prepare_family). For
every Table 8 cell the extra metrics use the sessions and aggregation unit of its
MAE (see metric_utils.py):

  internal  participant-weighted: MAE and MAPE are means of per-participant means;
            RMSE is the square root of the mean per-participant squared error;
            Pearson r is computed across all out-of-fold sessions.
  outgoing  within each of the five fold models' fixed test set, then the mean
            over the five folds (r averaged directly, without Fisher z).
  incoming  across all released KR-rPPG sessions (one checkpoint per model).

MAE is recomputed with these units; --expected checks it against an existing
benchmark_metrics.json (|difference| <= 1e-9 bpm) and stops otherwise.

Frequency grid (internal row): the predicted and the reference heart rate are both
the maximum of a periodogram over the same frames with nfft = next power of two
>= common_eval_frames, so both lie on a grid of 60*fs/nfft bpm. An absolute error
of exactly 0 means both maxima fell in the same frequency bin.

Example:
  python benchmark/summarize_extended_metrics.py --results WORK/results \
      --reference WORK/protocol/reference_hr.csv --output-dir WORK/extended \
      --expected analysis/release_results/benchmark_metrics.json
"""

from __future__ import annotations

import argparse
import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from common import DISPLAY, MODELS
from metric_utils import fold_averaged, grid_bpm, nfft_for, participant_weighted, pooled
from summarize_release_benchmark import FAMILIES, load_reference, metadata, prepare_family, resolve_csv

MAE_TOLERANCE_BPM = 1e-9
GRID_TOLERANCE = 1e-6
UNIT = {
    "internal": "participant-weighted MAE, RMSE and MAPE; Pearson r, median and tail across out-of-fold sessions",
    "outgoing": "within each fold model's fixed test set, then the mean over the five folds; median and tail pool all rows",
    "incoming": "across all released KR-rPPG sessions (one checkpoint per architecture)",
}


def cell_metrics(subset: pd.DataFrame, kind: str) -> dict:
    """Metrics of one Table 8 cell with the aggregation unit of its family kind."""
    if kind == "internal":
        return participant_weighted(subset)
    if kind == "outgoing":
        return fold_averaged(subset)
    if kind == "incoming":
        return pooled(subset["pred_hr"], subset["reference_hr"])
    raise ValueError(f"unknown family kind {kind}")


def family_metrics(frame: pd.DataFrame, family: str) -> dict:
    kind = FAMILIES[family]["kind"]
    models = {}
    for model in MODELS:
        subset = frame[frame["model"].eq(model)]
        if subset.empty:
            raise ValueError(f"{family}/{model}: no prediction rows")
        models[model] = {"display_name": DISPLAY[model], **cell_metrics(subset, kind)}
    return {"training_set": FAMILIES[family]["training"], "test_set": FAMILIES[family]["test"],
            "kind": kind, "unit": UNIT[kind], "models": models}


def frequency_grid(frame: pd.DataFrame, models=MODELS) -> dict:
    """FFT grid per task and the share of exact-zero and on-grid errors per model and task."""
    work = frame.copy()
    work["common_eval_frames"] = work["common_eval_frames"].astype(int)
    work["fs"] = work["fs"].astype(float)
    work["abs_error"] = work["abs_error"].astype(float)
    work["step"] = [grid_bpm(n, fs) for n, fs in zip(work["common_eval_frames"], work["fs"])]
    by_task = {}
    for task, part in work.groupby("task", sort=True):
        sessions = part.drop_duplicates("session")
        lengths = sessions["common_eval_frames"]
        fs_values = sorted(set(sessions["fs"]))
        if len(fs_values) != 1:
            raise ValueError(f"{task}: mixed sampling rates {fs_values}")
        nffts = sorted({nfft_for(n) for n in lengths})
        by_task[task] = {"n_sessions": int(len(sessions)), "common_eval_frames_min": int(lengths.min()),
                         "common_eval_frames_median": float(lengths.median()),
                         "common_eval_frames_max": int(lengths.max()), "nfft_values": nffts,
                         "grid_bpm_values": [60.0 * fs_values[0] / n for n in nffts]}
    by_model_task = {}
    for model in models:
        by_model_task[model] = {}
        for task, part in work[work["model"].eq(model)].groupby("task", sort=True):
            ratio = part["abs_error"] / part["step"]
            on_grid = (ratio - ratio.round()).abs() <= GRID_TOLERANCE
            by_model_task[model][task] = {
                "n_sessions": int(len(part)), "median_ae": float(part["abs_error"].median()),
                "pct_exact_zero": float((part["abs_error"] <= MAE_TOLERANCE_BPM).mean() * 100),
                "pct_on_grid": float(on_grid.mean() * 100),
                "pct_within_one_bin": float((part["abs_error"] <= part["step"] + MAE_TOLERANCE_BPM).mean() * 100)}
    return {"by_task": by_task, "by_model_task": by_model_task}


def check_mae(computed: dict, expected_path: Path) -> dict:
    """Stop unless every recomputed MAE equals the existing benchmark summary."""
    expected = json.loads(expected_path.read_text())
    worst = 0.0
    for family, block in computed.items():
        for model, cell in block["models"].items():
            worst = max(worst, abs(cell["mae"] - expected["families"][family]["models"][model]["mae"]))
    if worst > MAE_TOLERANCE_BPM:
        raise ValueError(f"Recomputed MAE differs from {expected_path} by {worst} bpm")
    return {"expected": metadata(expected_path), "max_abs_mae_difference_bpm": worst,
            "tolerance_bpm": MAE_TOLERANCE_BPM}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, required=True, help="WORK/results with the final prediction CSVs")
    parser.add_argument("--reference", type=Path, required=True, help="WORK/protocol/reference_hr.csv")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--expected", type=Path, help="benchmark_metrics.json whose MAE values must be reproduced")
    parser.add_argument("--families", nargs="+", choices=FAMILIES, default=list(FAMILIES))
    args = parser.parse_args()
    results = args.results.resolve()
    reference_path = args.reference.resolve()
    output = args.output_dir.resolve() / "extended_metrics.json"
    if output.exists():
        raise FileExistsError(f"{output} exists; choose a new output directory")
    kr_ref = load_reference(reference_path)
    families, sources, grid = {}, {}, None
    for family in args.families:
        path = resolve_csv(results, family)
        frame, _scope, source = prepare_family(path, family, kr_ref, reference_path, results.parent)
        families[family] = family_metrics(frame, family)
        sources[family] = source
        if family == "kr_kfold":
            grid = frequency_grid(frame)
        print(f"{family}: {len(frame)} prediction rows", flush=True)
    summary = {
        "schema_version": "release-basis-extended-v1", "generated_utc": datetime.now(timezone.utc).isoformat(),
        "script": metadata(Path(__file__)), "kr_reference": metadata(reference_path),
        "code": {name: metadata(Path(__file__).with_name(name))
                 for name in ("metric_utils.py", "summarize_release_benchmark.py", "common.py")},
        "method": {"session_error": "pred_hr - reference_hr in bpm; reference from released raw BVP over common_eval_frames",
                   "mape_pct": "|error| / reference_hr x 100, averaged within the aggregation unit",
                   "units": UNIT, "grid": "60*fs/nfft bpm with nfft = next power of two >= common_eval_frames",
                   "python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__},
        "families": families, "frequency_grid_internal": grid, "sources": sources}
    if args.expected:
        summary["mae_reproduction_check"] = check_mae(families, args.expected.resolve())
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(f"Saved {output}", flush=True)


if __name__ == "__main__":
    main()
