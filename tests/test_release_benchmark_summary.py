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


def test_table8_prints_the_session_pooled_mean_within_kr_rppg():
    """R1.02 Table 8 row 1 is the session-level MAE over all out-of-fold sessions (1.46 for PhysNet); the text,
    Table 10 and Figure 3 use the participant-weighted MAE (1.52). Both are reported."""
    rows = [{"model": m, "fold": "0", "session": f"{p}_{t}", "participant_key": p, "ae": ae}
            for m in MODELS for p, t, ae in (("a", "T00", 0.0), ("a", "T01", 6.0), ("b", "T00", 2.0))]
    family = summary.aggregate(_frame(rows), "kr_kfold")
    assert family["models"]["physnet"]["table8_mae"] == pytest.approx(8 / 3)
    assert family["models"]["physnet"]["mae"] == pytest.approx(2.5)
    assert "session" in family["table8_aggregation"]


@pytest.mark.parametrize("family, rows", [
    ("kr_to_pure", [("0", "x", "", 1.0), ("0", "y", "", 3.0), ("1", "x", "", 5.0), ("1", "y", "", 5.0)]),
    ("ubfc_phys_to_kr", [("", "a_T00", "a", 0.0), ("", "a_T01", "a", 6.0), ("", "b_T00", "b", 2.0)]),
])
def test_table8_value_of_external_rows_is_their_mae(family, rows):
    frame = _frame([{"model": m, "fold": f, "session": s, "participant_key": p, "ae": ae}
                    for m in MODELS for f, s, p, ae in rows])
    cell = summary.aggregate(frame, family)["models"]["physnet"]
    assert cell["table8_mae"] == cell["mae"]


def test_ubfc_phys_to_kr_is_an_incoming_family():
    definition = summary.FAMILIES["ubfc_phys_to_kr"]
    assert (definition["training"], definition["test"], definition["kind"]) == ("UBFC-Phys", "KR-rPPG", "incoming")
    assert list(summary.FAMILIES) == ["kr_kfold", "kr_to_pure", "kr_to_ubfc_rppg", "kr_to_mmpd", "kr_to_ubfc_phys",
                                      "pure_to_kr", "ubfc_rppg_to_kr", "mmpd_to_kr", "ubfc_phys_to_kr"]


def test_table8_rows_follow_the_printed_table():
    metrics = {"families": {
        "kr_kfold": {"training_set": "KR-rPPG", "test_set": "KR-rPPG",
                     "models": {m: {"table8_mae": 1.4612 + i, "mae": 1.52} for i, m in enumerate(MODELS)}},
        "ubfc_phys_to_kr": {"training_set": "UBFC-Phys", "test_set": "KR-rPPG",
                            "models": {m: {"table8_mae": 13.3428, "mae": 13.3428} for m in MODELS}}}}
    table = summary.table8_rows(metrics)
    assert list(table.columns) == ["training_set", "test_set", "PhysNet", "PhysFormer", "DeepPhys", "TS-CAN",
                                   "EfficientPhys"]
    assert table.iloc[0].tolist() == ["KR-rPPG", "KR-rPPG", "1.46", "2.46", "3.46", "4.46", "5.46"]
    assert table.iloc[1].tolist()[2] == "13.34"
