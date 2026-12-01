#!/usr/bin/env python3
"""Training-free POS and CHROM baselines, scored exactly like the supervised benchmark.

For each test session the post-skip 72x72 RGB face crops of the compact cache used by
the supervised models are taken over the fixed common evaluation interval and passed
to the unmodified rPPG-Toolbox functions POS_WANG and CHROME_DEHAAN. Heart rate is
estimated from each output with predict_hr of collect_release_predictions.py
(Tarvainen detrend, lambda=100; first-order Butterworth 0.6-3.3 Hz; periodogram with
nfft = next power of two; maximum in 0.6-3.3 Hz) and compared with the same fixed
reference heart rate as the supervised models.

Aggregation (metric_utils.py):
  KR-rPPG   all tasks: the Table 8 internal unit (participant-weighted MAE, RMSE,
            MAPE; Pearson r over sessions); per task: mean over sessions (one
            session per participant and task, as in Figure 3).
  external  mean over the fixed test sessions. A training-free method makes one
            prediction per session, to which the five-fold outgoing rule reduces.

NumPy 2 removed the alias np.mat used by POS_WANG; it is restored as np.asmatrix,
the function it always named, before the toolbox import. The dense Tarvainen
detrend inside POS_WANG needs about 2 GB per worker for 6,000-frame windows, so
keep --workers modest. Per-session output belongs in WORK; only aggregates may
enter the code release.

Example:
  python benchmark/unsupervised_baselines.py \
      --kr-cache WORK/cache/kr_compact --kr-reference WORK/protocol/reference_hr.csv \
      --external pure=WORK/cache/external/pure:WORK/protocol/external/pure_reference_hr.csv \
      --output-dir WORK/unsupervised
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import os
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

BENCHMARK = Path(__file__).resolve().parent
if str(BENCHMARK) not in sys.path:
    sys.path.insert(0, str(BENCHMARK))

from common import TOOLBOX, import_toolbox  # noqa: E402
from metric_utils import participant_weighted, pooled  # noqa: E402

KR_NAME = "kr_rppg"
KR_SKIP_FRAMES = 180
CROP_SIZE = 72
METHOD_FILES = {"pos": "POS_WANG.py", "chrom": "CHROME_DEHAAN.py"}
_TOOLS = None
_PACKED = None


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_toolbox():
    """Import the toolbox methods and the release scorer (np.mat alias restored for POS_WANG)."""
    if not hasattr(np, "mat"):
        np.mat = np.asmatrix
    import_toolbox()
    from unsupervised_methods.methods.CHROME_DEHAAN import CHROME_DEHAAN
    from unsupervised_methods.methods.POS_WANG import POS_WANG
    from collect_release_predictions import predict_hr
    return {"pos": POS_WANG, "chrom": CHROME_DEHAAN}, predict_hr


def _packed_frames_class():
    """PackedFrames loaded from its file, without importing the toolbox data-loader package."""
    global _PACKED
    if _PACKED is None:
        path = TOOLBOX / "dataset" / "data_loader" / "PackedCache.py"
        spec = importlib.util.spec_from_file_location("kr_packed_cache", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _PACKED = module.PackedFrames
    return _PACKED


def score_frames(frames: np.ndarray, fs: float, methods: dict, predict_hr) -> dict:
    """Run every training-free method on RGB frames; return {method: (hr_bpm, output_samples)}."""
    out = {}
    for name, function in methods.items():
        signal = np.asarray(function(frames, fs), dtype=np.float64).reshape(-1)
        out[name] = (predict_hr(signal, fs, False), int(signal.size))
    return out


def run_session(job: dict) -> list[dict]:
    """Load one session's crops over the common interval and score both methods."""
    global _TOOLS
    if _TOOLS is None:
        _TOOLS = load_toolbox()
    methods, predict_hr = _TOOLS
    cache = Path(job["cache_dir"])
    stats = json.loads((cache / "stats.json").read_text())
    n = int(job["common_eval_frames"])
    if int(stats.get("skip_frames", 0)) != job["expected_skip"]:
        raise ValueError(f"{job['session']}: cache skip_frames differs from the protocol")
    if int(stats.get("common_eval_frames", n)) != n or int(stats["frames"]) < n:
        raise ValueError(f"{job['session']}: cache does not cover the common evaluation interval")
    packed = _packed_frames_class()(cache / f"crop_{CROP_SIZE}.npy")
    try:
        frames = packed[0:n].astype(np.float32)
    finally:
        packed.close()
    results = score_frames(frames, job["fs"], methods, predict_hr)
    return [{"dataset": job["dataset"], "method": name, "session": job["session"],
             "participant_key": job["participant_key"], "task": job["task"], "fold": job["fold"],
             "pred_hr": hr, "reference_hr": job["reference_hr"], "abs_error": abs(hr - job["reference_hr"]),
             "common_eval_frames": n, "output_samples": samples, "fs": job["fs"]}
            for name, (hr, samples) in results.items()]


def _read(path: Path) -> list[dict]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def kr_jobs(cache: Path, reference: Path) -> list[dict]:
    jobs = []
    for row in _read(reference):
        if int(row["eval_start_frame"]) != KR_SKIP_FRAMES:
            raise ValueError(f"{row['session']}: evaluation does not start after the {KR_SKIP_FRAMES}-frame skip")
        jobs.append({"dataset": KR_NAME, "session": row["session"], "participant_key": row["participant_key"],
                     "task": row["task"], "fold": row["fold"], "reference_hr": float(row["reference_hr"]),
                     "common_eval_frames": int(row["common_eval_frames"]), "fs": float(row["sampling_rate_hz"]),
                     "cache_dir": str(cache / row["session"]), "expected_skip": KR_SKIP_FRAMES})
    return jobs


def external_jobs(name: str, cache: Path, reference: Path) -> list[dict]:
    return [{"dataset": name, "session": row["session"], "participant_key": row["participant_key"],
             "task": row["task"], "fold": "", "reference_hr": float(row["reference_hr"]),
             "common_eval_frames": int(row["common_eval_frames"]), "fs": float(row["fs"]),
             "cache_dir": str(cache / row["session"]), "expected_skip": 0} for row in _read(reference)]


def summarize(frame: pd.DataFrame) -> dict:
    """KR-rPPG with the internal unit (and per task); external sets pooled over sessions."""
    out = {}
    for dataset, part in frame.groupby("dataset", sort=True):
        out[dataset] = {}
        for method, rows in part.groupby("method", sort=True):
            if dataset == KR_NAME:
                out[dataset][method] = {
                    "all": participant_weighted(rows),
                    "tasks": {task: pooled(t["pred_hr"], t["reference_hr"]) for task, t in rows.groupby("task", sort=True)}}
            else:
                out[dataset][method] = pooled(rows["pred_hr"], rows["reference_hr"])
    return out


def _parse_external(spec: str) -> tuple[str, Path, Path]:
    try:
        name, paths = spec.split("=", 1)
        cache, reference = paths.split(":", 1)
    except ValueError as error:
        raise argparse.ArgumentTypeError("use NAME=CACHE_DIR:REFERENCE_CSV") from error
    return name, Path(cache).resolve(), Path(reference).resolve()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--kr-cache", type=Path, required=True, help="KR-rPPG compact cache (one folder per session)")
    parser.add_argument("--kr-reference", type=Path, required=True, help="WORK/protocol/reference_hr.csv")
    parser.add_argument("--external", type=_parse_external, action="append", default=[],
                        metavar="NAME=CACHE:REFERENCE", help="External test set (repeatable)")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--threads-per-worker", type=int, default=2)
    parser.add_argument("--limit", type=int, help="Smoke test only: first N sessions per dataset")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    session_csv, summary_json = output / "unsupervised_sessions.csv", output / "unsupervised_summary.json"
    if session_csv.exists() or summary_json.exists():
        raise FileExistsError(f"Outputs already exist in {output}; choose a new output directory")
    sources = {KR_NAME: (args.kr_cache.resolve(), args.kr_reference.resolve())}
    jobs = kr_jobs(*sources[KR_NAME])
    for name, cache, reference in args.external:
        if name in sources:
            raise ValueError(f"Repeated dataset {name}")
        sources[name] = (cache, reference)
        jobs += external_jobs(name, cache, reference)
    if args.limit:
        jobs = [j for name in sources for j in [x for x in jobs if x["dataset"] == name][:args.limit]]
    jobs.sort(key=lambda j: -j["common_eval_frames"])
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[var] = str(args.threads_per_worker)
    rows, started = [], time.time()
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn")) as pool:
        futures = {pool.submit(run_session, job): job["session"] for job in jobs}
        for done, future in enumerate(as_completed(futures), 1):
            rows.extend(future.result())
            if done % 100 == 0 or done == len(jobs):
                print(f"{done}/{len(jobs)} sessions, {time.time() - started:.0f} s", flush=True)
    frame = pd.DataFrame(rows).sort_values(["dataset", "method", "session"]).reset_index(drop=True)
    output.mkdir(parents=True, exist_ok=True)
    frame.to_csv(session_csv, index=False)
    method_dir = TOOLBOX / "unsupervised_methods" / "methods"
    summary = {
        "schema_version": "unsupervised-baselines-v1", "generated_utc": datetime.now(timezone.utc).isoformat(),
        "script_sha256": sha256(Path(__file__)), "smoke_test_limit": args.limit,
        "method": {"input": f"compact-cache {CROP_SIZE}x{CROP_SIZE} RGB face crops, frames [0, common_eval_frames) of the post-skip sequence",
                   "methods": {m: f"rPPG-Toolbox unsupervised_methods/methods/{f} (unmodified)" for m, f in METHOD_FILES.items()},
                   "np_mat": "np.mat restored as np.asmatrix for NumPy 2",
                   "heart_rate": "collect_release_predictions.predict_hr(signal, fs, diff=False)",
                   "kr_aggregation": "participant-weighted over all tasks; mean over sessions per task",
                   "external_aggregation": "mean over the fixed test sessions",
                   "python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__},
        "method_file_sha256": {m: sha256(method_dir / f) for m, f in METHOD_FILES.items()},
        "code_sha256": {name: sha256(path) for name, path in (
            ("metric_utils.py", BENCHMARK / "metric_utils.py"),
            ("collect_release_predictions.py", BENCHMARK / "collect_release_predictions.py"),
            ("common.py", BENCHMARK / "common.py"),
            ("PackedCache.py", TOOLBOX / "dataset" / "data_loader" / "PackedCache.py"))},
        "inputs": {name: {"reference": str(ref), "reference_sha256": sha256(ref), "cache": str(cache),
                          "n_sessions": int(frame.loc[frame["dataset"].eq(name), "session"].nunique())}
                   for name, (cache, ref) in sources.items()},
        "results": summarize(frame)}
    summary_json.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(f"Saved {summary_json} ({len(frame)} rows, {time.time() - started:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
