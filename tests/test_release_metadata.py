"""Participant-table summaries of summarize_release.py on the released 13-column schema (synthetic rows only).

The released participants.csv codes age and the body/vital measurements as inclusive intervals "L-U" or single
values, so the summaries are counts: age groups from the interval bounds, sex, site and per-variable availability.
"""

import importlib.util
import math
from pathlib import Path

import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "release_statistics_metadata", REPO / "analysis/release_statistics/summarize_release.py")
summary = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(summary)

COLUMNS = ["participant_key", "site", "age", "sex", "height", "weight", "bmi", "hr_rest", "sbp", "dbp",
           "makeup", "glasses", "accessories"]
ROWS = [
    ["p001", "A", "20-29", "M", "170-175", "60-70", "20.0-24.9", "70-80", "120-130", "80", 0, 1, 0],
    ["p002", "A", "50-59", "F", "155", "50-60", "21.0-25.0", "60-70", "110-120", "70-80", 1, None, 0],
    ["p003", "B", "60-69", "M", None, "70-80", None, None, None, None, 0, 0, None],
    ["p004", "B", "70-89", "F", "150-155", "40-50", "18.0-22.0", "80-90", "130", "75-85", None, 0, 1],
    ["p005", "C", "60-69", "M", "165-170", "62-68", "22.0-25.0", "66-72", "140-150", "90-100", 0, 1, 0],
    ["p006", "C", "40-59", "F", "160-165", None, None, "72-80", "120-125", "70-75", 0, 0, 0],
]


def participants() -> pd.DataFrame:
    return pd.DataFrame(ROWS, columns=COLUMNS)


def dictionary(frame: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({"variable": frame.columns,
                         "availability_n_of_296": [int(frame[c].notna().sum()) for c in frame.columns]})


def availability(n: int) -> pd.DataFrame:
    return pd.DataFrame({"participant_key": [f"p{i:03d}" for i in range(1, n + 1)],
                         "t00_released": [1] * n, "t01_released": [1] * (n - 1) + [0],
                         "t02_released": [1] * n, "t03_released": [1] * n})


@pytest.mark.parametrize("value, bounds", [
    ("20-29", (20.0, 29.0)), ("155", (155.0, 155.0)), (170.0, (170.0, 170.0)), ("20.0-24.9", (20.0, 24.9)),
    (" 60-69 ", (60.0, 69.0)),
])
def test_interval_bounds_read_released_values(value, bounds):
    assert summary.interval_bounds(value) == bounds


def test_interval_bounds_of_blank_are_missing():
    low, high = summary.interval_bounds(float("nan"))
    assert math.isnan(low) and math.isnan(high)


@pytest.mark.parametrize("value", ["29-20", "abc", "20-", "-5", "20--29"])
def test_interval_bounds_reject_malformed_values(value):
    with pytest.raises(ValueError, match="interval"):
        summary.interval_bounds(value)


@pytest.mark.parametrize("value, group", [("20-29", "lt60"), ("40-59", "lt60"), ("50-59", "lt60"),
                                          ("60-69", "ge60"), ("70-89", "ge60"), ("59", "lt60"), ("60", "ge60")])
def test_age_group_comes_from_the_interval_bounds(value, group):
    assert summary.age_group(value) == group


@pytest.mark.parametrize("value", ["55-64", "59-60"])
def test_age_group_rejects_an_interval_that_spans_60(value):
    with pytest.raises(ValueError, match="spans 60"):
        summary.age_group(value)


def test_metadata_counts_on_the_released_schema():
    p = participants()
    result = summary.make_metadata(p, availability(len(p)), dictionary(p))
    assert result["participants"] == 6 and result["column_order"] == COLUMNS
    assert result["age_range_years"] == {"lowest_lower_bound": 20.0, "highest_upper_bound": 89.0}
    groups = result["age_groups"]
    assert groups["upper_bound_lt60"] == {"n": 3, "denominator": 6, "percent": 50.0}
    assert groups["lower_bound_ge60"] == {"n": 3, "denominator": 6, "percent": 50.0}
    assert {k: v["n"] for k, v in result["sex"].items()} == {"M": 3, "F": 3}
    assert {k: v["n"] for k, v in result["site"].items()} == {"A": 2, "B": 2, "C": 2}
    assert result["availability"]["height"] == 5 and result["availability"]["bmi"] == 4
    assert result["interval_variables"]["height"] == {"available": 5, "intervals": 4, "single_values": 1}
    assert result["interval_variables"]["dbp"] == {"available": 5, "intervals": 4, "single_values": 1}
    assert result["appearance_indicators"]["glasses"] == {"n": 2, "denominator": 5, "percent": 40.0}
    assert result["sessions_by_task"] == {"T00": 6, "T01": 5, "T02": 6, "T03": 6}
    assert result["complete_four_task_participants"] == 5


def test_metadata_has_no_participant_level_records():
    p = participants()
    text = repr(summary.make_metadata(p, availability(len(p)), dictionary(p)))
    assert not any(key in text for key in p.participant_key)


def test_metadata_refuses_a_table_that_is_not_the_released_schema():
    p = participants().assign(dm=1)
    with pytest.raises(ValueError, match="released participants.csv"):
        summary.make_metadata(p, availability(len(p)), dictionary(p))


def test_metadata_refuses_a_dictionary_with_other_availability():
    p = participants()
    wrong = dictionary(p)
    wrong.loc[wrong.variable.eq("height"), "availability_n_of_296"] = 6
    with pytest.raises(ValueError, match="availability"):
        summary.make_metadata(p, availability(len(p)), wrong)


def test_age_group_comparison_uses_groups_not_ages():
    t01 = pd.DataFrame({"age_group": ["lt60"] * 4 + ["ge60"] * 5,
                        "device_hr_mean": [90.0, 88.0, 86.0, 84.0, 70.0, 72.0, 74.0, 76.0, 78.0],
                        "spo2_mean": [97.0, 97.0, 96.0, 96.0, 95.0, 95.0, 96.0, 94.0, 95.0]})
    result = summary.compare_age_groups(t01)
    hr = result["device_hr_mean"]
    assert hr["n"] == 9 and hr["age_lt60"]["n"] == 4 and hr["age_ge60"]["n"] == 5
    assert hr["age_lt60"]["mean"] == pytest.approx(87.0) and hr["age_ge60"]["mean"] == pytest.approx(74.0)
    assert 0 < hr["mann_whitney_p"] < 0.05
    assert "spearman_r" not in hr


@pytest.mark.parametrize("value, fmt, shown", [
    (0.18891, ".2f", "0.19"), (2174321, ",", "2,174,321"), (3.94, "+.1f", "+3.9"), (4.31e-39, ".1e", "4.3e-39"),
    (5e-5, "p<0.0001", "<0.0001"), (0.0021, "p<0.0001", "0.0021"), (99.5049, ".2f", "99.50"), (20.0, "g", "20"),
])
def test_display_uses_the_manuscript_precision(value, fmt, shown):
    assert summary.display(value, fmt) == shown


def test_manuscript_check_flags_values_that_differ_at_the_printed_precision():
    rows = summary.check_rows([("P0263", "T01 device HR within 40-200 bpm (%)", "99.51", 99.5049, ".2f"),
                               ("Table 2", "Male (n)", "173", 173, "d")])
    assert list(rows.matches) == [False, True]
    assert list(rows.reproduced) == ["99.50", "173"]
    assert list(rows.manuscript_r102) == ["99.51", "173"]
