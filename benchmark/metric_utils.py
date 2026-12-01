"""Session-level accuracy metrics shared by the release benchmark summaries.

Inputs are per-session predicted and reference heart rates in bpm. Percentages are
0-100. A Pearson correlation is returned as None when it is undefined (fewer than
two sessions or a constant input).

The three aggregation units mirror the Table 8 MAE rules of
summarize_release_benchmark.py:
  participant_weighted  internal row: per-participant means first, then the mean
                        over participants (RMSE = sqrt of the mean per-participant
                        mean squared error); Pearson r, median and tail over sessions.
  fold_averaged         outgoing rows: metrics within each fold model's test set,
                        then the arithmetic mean over folds.
  pooled                incoming rows, per-task KR-rPPG cells and external test sets
                        of the training-free baselines: every session weighted equally.
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np
import pandas as pd

LARGE_ERROR_BPM = 5.0


def nfft_for(length: int) -> int:
    """FFT length used by the release scorer: the next power of two >= length."""
    length = int(length)
    if length <= 0:
        raise ValueError("window length must be positive")
    return 1 << (length - 1).bit_length()


def grid_bpm(length: int, fs: float) -> float:
    """Spacing in bpm of the periodogram frequency grid for a window of `length` frames."""
    return 60.0 * float(fs) / nfft_for(length)


def pearson(x, y) -> Optional[float]:
    """Pearson correlation, or None when undefined."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.shape != y.shape:
        raise ValueError("pearson inputs must have the same shape")
    if x.size < 2 or float(x.std()) == 0.0 or float(y.std()) == 0.0:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def _arrays(pred, ref) -> tuple[np.ndarray, np.ndarray]:
    pred = np.asarray(pred, dtype=np.float64).reshape(-1)
    ref = np.asarray(ref, dtype=np.float64).reshape(-1)
    if pred.shape != ref.shape or pred.size == 0:
        raise ValueError("predicted and reference HR must be non-empty and of equal length")
    if not (np.isfinite(pred).all() and np.isfinite(ref).all()):
        raise ValueError("non-finite heart rate")
    if (ref <= 0).any():
        raise ValueError("reference HR must be positive for MAPE")
    return pred, ref


def pooled(pred, ref) -> dict:
    """Metrics over sessions, each session weighted equally."""
    pred, ref = _arrays(pred, ref)
    err = pred - ref
    ae = np.abs(err)
    return {"n_sessions": int(pred.size), "mae": float(ae.mean()), "rmse": float(math.sqrt(np.mean(err ** 2))),
            "mape_pct": float(np.mean(ae / ref) * 100), "pearson_r": pearson(pred, ref),
            "median_ae": float(np.median(ae)), "pct_gt5": float(np.mean(ae > LARGE_ERROR_BPM) * 100)}


def participant_weighted(frame: pd.DataFrame) -> dict:
    """Internal-row unit: per-participant means first, then the mean over participants."""
    pred, ref = _arrays(frame["pred_hr"], frame["reference_hr"])
    keys = frame["participant_key"].astype(str).to_numpy()
    if (keys == "").any():
        raise ValueError("participant_key is required for participant weighting")
    err = pred - ref
    work = pd.DataFrame({"participant_key": keys, "ae": np.abs(err), "se": err ** 2, "ape": np.abs(err) / ref})
    per = work.groupby("participant_key", sort=True)[["ae", "se", "ape"]].mean()
    sessions = pooled(pred, ref)
    return {"n_sessions": sessions["n_sessions"], "n_participants": int(len(per)),
            "mae": float(per["ae"].mean()), "rmse": float(math.sqrt(per["se"].mean())),
            "mape_pct": float(per["ape"].mean() * 100), "pearson_r": sessions["pearson_r"],
            "median_ae": sessions["median_ae"], "pct_gt5": sessions["pct_gt5"],
            "session_pooled": {k: sessions[k] for k in ("mae", "rmse", "mape_pct")}}


def fold_averaged(frame: pd.DataFrame) -> dict:
    """Outgoing-row unit: metrics within each fold model's test set, then the mean over folds."""
    if frame.empty:
        raise ValueError("no prediction rows")
    keys = ("mae", "rmse", "mape_pct", "pearson_r")
    per_fold = {str(fold): pooled(part["pred_hr"], part["reference_hr"])
                for fold, part in frame.groupby(frame["fold"].astype(str), sort=True)}
    out: dict = {"n_folds": len(per_fold),
                 "n_sessions_per_fold": {fold: m["n_sessions"] for fold, m in per_fold.items()}}
    for key in keys:
        values = [m[key] for m in per_fold.values()]
        out[key] = None if any(v is None for v in values) else float(np.mean(values))
    everything = pooled(frame["pred_hr"], frame["reference_hr"])
    out["median_ae"] = everything["median_ae"]
    out["pct_gt5"] = everything["pct_gt5"]
    out["tail_denominator_note"] = "median_ae and pct_gt5 pool all fold/session prediction rows"
    out["per_fold"] = {fold: {k: m[k] for k in keys} for fold, m in per_fold.items()}
    return out
