"""Synthetic checks for the extended release analyses (no real data).

Covers the shared accuracy metrics, the FFT frequency grid, the reference-versus-device
agreement statistics and the training-free POS/CHROM pipeline.
"""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "benchmark"))


def _module(name, rel):
    spec = importlib.util.spec_from_file_location(name, REPO / rel)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


metric_utils = _module("metric_utils", "benchmark/metric_utils.py")
agreement_mod = _module("reference_device_agreement", "analysis/release_statistics/reference_device_agreement.py")
unsupervised = _module("unsupervised_baselines", "benchmark/unsupervised_baselines.py")
extended = _module("summarize_extended_metrics", "benchmark/summarize_extended_metrics.py")


def test_fft_grid_matches_release_scorer():
    assert metric_utils.nfft_for(640) == 1024
    assert metric_utils.nfft_for(1024) == 1024
    assert metric_utils.nfft_for(3328) == 4096
    assert metric_utils.grid_bpm(640, 30) == pytest.approx(1.7578125)
    assert metric_utils.grid_bpm(3328, 30) == pytest.approx(0.439453125)
    with pytest.raises(ValueError):
        metric_utils.nfft_for(0)


def test_pooled_metrics():
    m = metric_utils.pooled([60.0, 62.0, 70.0], [60.0, 60.0, 65.0])
    assert m["mae"] == pytest.approx(7 / 3)
    assert m["rmse"] == pytest.approx(np.sqrt(29 / 3))
    assert m["mape_pct"] == pytest.approx(np.mean([0, 2 / 60, 5 / 65]) * 100)
    assert m["pct_gt5"] == 0.0
    assert m["median_ae"] == 2.0
    with pytest.raises(ValueError):
        metric_utils.pooled([60.0], [0.0])


def test_pearson_undefined_for_constant_input():
    assert metric_utils.pearson([1, 1, 1], [1, 2, 3]) is None
    assert metric_utils.pearson([1, 2, 3], [2, 4, 6]) == pytest.approx(1.0)


def test_participant_weighted_differs_from_pooled():
    frame = pd.DataFrame({"participant_key": ["a", "a", "b"],
                          "pred_hr": [60.0, 66.0, 72.0], "reference_hr": [60.0, 60.0, 70.0]})
    m = metric_utils.participant_weighted(frame)
    assert m["mae"] == pytest.approx(2.5)            # mean(3, 2)
    assert m["rmse"] == pytest.approx(np.sqrt(11))   # sqrt(mean(18, 4))
    assert m["session_pooled"]["mae"] == pytest.approx(8 / 3)
    assert m["n_participants"] == 2


def test_fold_averaged_means_fold_metrics():
    frame = pd.DataFrame({"fold": ["0", "0", "1", "1"], "pred_hr": [60.0, 64.0, 80.0, 80.0],
                          "reference_hr": [60.0, 60.0, 70.0, 90.0]})
    m = metric_utils.fold_averaged(frame)
    assert m["mae"] == pytest.approx(np.mean([2.0, 10.0]))
    assert m["rmse"] == pytest.approx(np.mean([np.sqrt(8), 10.0]))
    assert m["n_folds"] == 2


def test_frequency_grid_counts_exact_zero_and_on_grid():
    step = metric_utils.grid_bpm(640, 30)
    frame = pd.DataFrame({"model": ["m"] * 4, "task": ["T02"] * 4, "session": list("abcd"),
                          "common_eval_frames": [640] * 4, "fs": [30.0] * 4,
                          "abs_error": [0.0, 0.0, step, 3 * step]})
    grid = extended.frequency_grid(frame, models=("m",))
    cell = grid["by_model_task"]["m"]["T02"]
    assert cell["pct_exact_zero"] == 50.0
    assert cell["pct_on_grid"] == 100.0
    assert grid["by_task"]["T02"]["grid_bpm_values"] == [pytest.approx(step)]


def test_agreement_statistics():
    ref = np.array([70.0, 80.0, 90.0, 100.0])
    dev = np.array([69.0, 81.0, 88.0, 100.0])
    m = agreement_mod.agreement(ref, dev)
    diff = ref - dev
    assert m["bias"] == pytest.approx(diff.mean())
    assert m["sd"] == pytest.approx(diff.std(ddof=1))
    assert m["loa_low"] == pytest.approx(diff.mean() - 1.96 * diff.std(ddof=1))
    assert m["loa_high"] == pytest.approx(diff.mean() + 1.96 * diff.std(ddof=1))
    assert m["mae"] == pytest.approx(np.abs(diff).mean())
    assert m["pct_abs_gt5"] == 0.0


def test_device_window_mean_uses_exact_rows(tmp_path):
    path = tmp_path / "HR_synchronized.csv"
    rows = ["frame,timestamp,hr"] + [f"{i},{i / 30:.6f},{60 + (i >= 3) * 10 + (i == 5) * -40}" for i in range(8)]
    path.write_text("\n".join(rows) + "\n")
    mean, n, out_of_range = agreement_mod.window_mean(path, 2, 6)   # rows 2..5 -> 60, 70, 70, 30
    assert n == 4
    assert mean == pytest.approx((60 + 70 + 70 + 30) / 4)
    assert out_of_range == 1
    with pytest.raises(ValueError):
        agreement_mod.window_mean(path, 4, 20)


def _synthetic_pulse_frames(hr_bpm=72.0, fs=30.0, n=900, seed=0):
    """Skin-like colour with a small blood-volume pulse along a typical pulse vector."""
    rng = np.random.default_rng(seed)
    t = np.arange(n) / fs
    pulse = np.sin(2 * np.pi * hr_bpm / 60 * t)
    base = np.array([150.0, 110.0, 90.0])
    pulse_vector = np.array([0.27, 0.80, 0.54])
    colors = base * (1 + 0.01 * pulse_vector * pulse[:, None]) + rng.normal(0, 0.05, (n, 3))
    return np.broadcast_to(colors[:, None, None, :], (n, 8, 8, 3)).astype(np.float32)


def test_pos_and_chrom_recover_synthetic_pulse():
    methods, predict_hr = unsupervised.load_toolbox()
    results = unsupervised.score_frames(_synthetic_pulse_frames(), 30.0, methods, predict_hr)
    step = metric_utils.grid_bpm(900, 30)
    assert set(results) == {"pos", "chrom"}
    for hr, samples in results.values():
        assert abs(hr - 72.0) <= step
        assert samples > 0
    assert hasattr(np, "mat")


def test_unsupervised_summary_uses_table8_units():
    rows = []
    for key, errs in {"a": [0.0, 6.0], "b": [2.0]}.items():
        for i, err in enumerate(errs):
            rows.append({"dataset": "kr_rppg", "method": "pos", "session": f"{key}{i}", "participant_key": key,
                         "task": f"T0{i}", "pred_hr": 60.0 + err, "reference_hr": 60.0})
    rows.append({"dataset": "pure", "method": "pos", "session": "s1", "participant_key": "x", "task": "01",
                 "pred_hr": 64.0, "reference_hr": 60.0})
    summary = unsupervised.summarize(pd.DataFrame(rows))
    assert summary["kr_rppg"]["pos"]["all"]["mae"] == pytest.approx(2.5)   # participant-weighted
    assert summary["kr_rppg"]["pos"]["tasks"]["T00"]["mae"] == pytest.approx(1.0)
    assert summary["pure"]["pos"]["mae"] == pytest.approx(4.0)              # session mean
