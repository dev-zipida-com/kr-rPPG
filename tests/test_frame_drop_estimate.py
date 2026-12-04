"""Timestamp-gap frame-drop estimate of summarize_release.py on synthetic timestamps (no real data)."""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "release_statistics_frame_drops", REPO / "analysis/release_statistics/summarize_release.py")
summary = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(summary)

T = 1 / 30


def timestamps_with_gaps(n_intervals: int, gaps: dict[int, float]) -> np.ndarray:
    """Nominal 30 fps timestamps; gaps maps interval index -> interval length in frame periods."""
    dt = np.full(n_intervals, T)
    for index, periods in gaps.items():
        dt[index] = periods * T
    return np.concatenate([[0.0], np.cumsum(dt)])


def test_uniform_30fps_has_no_drops():
    result = summary.estimate_frame_drops(timestamps_with_gaps(299, {}))
    assert result == {"frame_gap_intervals": 0, "estimated_dropped_frames": 0, "estimated_drop_rate": 0.0}


def test_one_doubled_interval_is_one_dropped_frame():
    ts = timestamps_with_gaps(299, {100: 2.0})
    result = summary.estimate_frame_drops(ts)
    assert result["frame_gap_intervals"] == 1
    assert result["estimated_dropped_frames"] == 1
    assert result["estimated_drop_rate"] == pytest.approx(1 / (len(ts) + 1))


def test_long_gap_counts_every_missing_period():
    ts = timestamps_with_gaps(299, {10: 4.0, 200: 3.0})
    result = summary.estimate_frame_drops(ts)
    assert result["frame_gap_intervals"] == 2
    assert result["estimated_dropped_frames"] == 3 + 2
    assert result["estimated_drop_rate"] == pytest.approx(5 / (len(ts) + 5))


@pytest.mark.parametrize("periods, dropped", [(1.4, 0), (1.49, 0), (1.51, 1), (2.4, 1), (2.6, 2)])
def test_gap_threshold_is_more_than_one_and_a_half_periods(periods, dropped):
    result = summary.estimate_frame_drops(timestamps_with_gaps(50, {25: periods}))
    assert result["estimated_dropped_frames"] == dropped
    assert result["frame_gap_intervals"] == int(dropped > 0)


def test_nonpositive_intervals_are_not_counted_as_drops():
    duplicated = np.insert(timestamps_with_gaps(50, {}), 20, 19 * T)  # intervals ..., T, 0, T, ...
    backward = np.array([0.0, T, 2 * T, 1.5 * T, 2.5 * T, 3.5 * T])   # intervals T, T, -T/2, T, T
    for ts in (duplicated, backward):
        assert summary.estimate_frame_drops(ts) == {
            "frame_gap_intervals": 0, "estimated_dropped_frames": 0, "estimated_drop_rate": 0.0}


def test_single_frame_session_has_no_intervals():
    assert summary.estimate_frame_drops(np.array([0.0]))["estimated_drop_rate"] == 0.0


def test_nonfinite_timestamps_fail_fast():
    ts = timestamps_with_gaps(50, {})
    ts[10] = np.nan
    with pytest.raises(ValueError, match="nonfinite"):
        summary.estimate_frame_drops(ts)


def test_empty_timestamps_fail_fast():
    with pytest.raises(ValueError, match="no timestamps"):
        summary.estimate_frame_drops(np.array([]))


def test_session_summary_is_mean_of_session_rates_and_reports_pooled_rate():
    sessions = []
    for gaps in [{}, {}, {5: 2.0}, {5: 3.0, 9: 2.0}]:
        ts = timestamps_with_gaps(99, gaps)
        sessions.append({"n_frames": len(ts), **summary.estimate_frame_drops(ts)})
    m = pd.DataFrame(sessions)
    result = summary.summarize_frame_drops(m)
    rates = [0.0, 0.0, 1 / 101, 3 / 103]
    assert result["mean_of_session_drop_rates_percent"] == pytest.approx(100 * np.mean(rates))
    assert result["pooled_drop_rate_percent"] == pytest.approx(100 * 4 / (400 + 4))
    assert result["sessions_without_drops"] == {"n": 2, "denominator": 4, "percent": 50.0}
    assert result["estimated_dropped_frames_total"] == 4
    assert result["frame_gap_intervals_total"] == 3
    assert result["max_session_drop_rate_percent"] == pytest.approx(100 * 3 / 103)


def test_summary_methods_describe_the_estimate():
    text = summary.FRAME_DROP_METHOD
    assert "1.5" in text and "30" in text and "n_frames + estimated_dropped_frames" in text
