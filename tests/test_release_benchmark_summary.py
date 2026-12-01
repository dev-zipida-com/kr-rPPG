"""Table 8 aggregation rules and Figure 3 cells of summarize_release_benchmark.py on synthetic errors (no real data)."""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "benchmark"))
_spec = importlib.util.spec_from_file_location("summarize_release_benchmark",
                                               REPO / "benchmark" / "summarize_release_benchmark.py")
summary = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(summary)
MODELS = ("physnet", "physformer", "deepphys", "tscan", "efficientphys")


def _frame(rows):
    frame = pd.DataFrame(rows)
    frame["participant_key"] = frame["participant_key"].astype(str)
    frame["fold"] = frame["fold"].astype(str)
    return frame


def test_internal_row_is_the_mean_of_participant_means():
    rows = [{"model": m, "fold": "0", "session": f"{p}_{t}", "participant_key": p, "ae": ae}
            for m in MODELS for p, t, ae in (("a", "T00", 0.0), ("a", "T01", 6.0), ("b", "T00", 2.0))]
    cell = summary.aggregate(_frame(rows), "kr_kfold")["models"]["physnet"]
    assert cell["mae"] == pytest.approx(2.5)                   # mean(3, 2), not the session mean 8/3
    assert cell["session_pooled_mean"] == pytest.approx(8 / 3)


def test_outgoing_row_is_the_mean_of_fold_means():
    rows = [{"model": m, "fold": f, "session": s, "participant_key": "", "ae": ae}
            for m in MODELS for f, s, ae in (("0", "x", 1.0), ("0", "y", 3.0), ("1", "x", 5.0), ("1", "y", 5.0))]
    cell = summary.aggregate(_frame(rows), "kr_to_pure")["models"]["physnet"]
    assert cell["mae"] == pytest.approx(3.5)
    assert cell["fold_maes"] == {"0": pytest.approx(2.0), "1": pytest.approx(5.0)}


def test_incoming_row_is_the_mean_over_sessions():
    rows = [{"model": m, "fold": "", "session": s, "participant_key": p, "ae": ae}
            for m in MODELS for s, p, ae in (("a_T00", "a", 0.0), ("a_T01", "a", 6.0), ("b_T00", "b", 2.0))]
    assert summary.aggregate(_frame(rows), "pure_to_kr")["models"]["physnet"]["mae"] == pytest.approx(8 / 3)


def test_figure3_cell_bootstrap_is_reproducible_and_brackets_the_mean():
    rng = np.random.default_rng(0)
    frame = pd.DataFrame({"participant_key": [f"q{i:03d}" for i in range(60)], "ae": rng.exponential(2.0, 60)})
    first = summary.figure_cell(frame)
    second = summary.figure_cell(frame.sample(frac=1, random_state=1))
    for key in ("mae", "ci95_lo", "ci95_hi", "n_gt5"):      # participant-sorted: independent of row order
        assert first[key] == second[key], key
    assert json.loads(json.dumps(second)) == pytest.approx(first)  # session sums may differ in the last bit
    assert first["ci95_lo"] <= first["mae"] <= first["ci95_hi"]
    assert first["n_participants"] == 60 and first["n_gt5"] == int((frame["ae"] > 5).sum())
