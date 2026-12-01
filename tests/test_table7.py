"""Table 7 reference heart-rate estimator and KR-rPPG comparison tests on synthetic data (no real data)."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest
from scipy import stats
from scipy.signal import butter, filtfilt

REPO = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("table7_hr_distributions",
                                               REPO / "analysis" / "table7" / "table7_hr_distributions.py")
table7 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(table7)


def _sine(freq_hz, fs, n, amplitude=1.0, phase=0.3):
    return amplitude * np.sin(2 * np.pi * freq_hz * np.arange(n) / fs + phase)


# ----------------------------------------------------------------------------- reference heart rate
@pytest.mark.parametrize("n, expected", [(1, 1), (2, 2), (3, 4), (1800, 2048), (2048, 2048), (2049, 4096)])
def test_next_pow2(n, expected):
    assert table7.next_pow2(n) == expected


def test_next_pow2_rejects_empty_signal():
    with pytest.raises(ValueError):
        table7.next_pow2(0)


def test_reference_hr_of_a_sinusoid_on_the_frequency_grid():
    # fs = 32 Hz, 2048 samples -> nfft 2048, bins of 1/64 Hz; 1.25 Hz = bin 80
    assert table7.reference_hr(_sine(1.25, 32.0, 2048), 32.0) == pytest.approx(75.0)


def test_reference_hr_zero_pads_to_the_next_power_of_two():
    # 1500 samples at 30 Hz: unpadded bins of 0.02 Hz would give exactly 66 bpm for 1.1 Hz; the recipe pads to
    # 2048 samples, whose nearest bin is 75 * 30 / 2048 Hz
    hr = table7.reference_hr(_sine(1.1, 30.0, 1500), 30.0)
    assert hr == pytest.approx(75 * 30.0 / 2048 * 60)
    assert hr != pytest.approx(66.0)


@pytest.mark.parametrize("freq_hz, bpm", [(0.75, 45.0), (2.5, 150.0)])
def test_reference_hr_band_edges_are_inclusive(freq_hz, bpm):
    assert table7.reference_hr(_sine(freq_hz, 32.0, 2048), 32.0) == pytest.approx(bpm)


def test_reference_hr_ignores_strong_components_outside_the_band():
    fs, n = 32.0, 2048
    x = _sine(0.3, fs, n, 2.0) + _sine(3.5, fs, n, 2.0) + _sine(1.25, fs, n, 0.5)
    assert table7.reference_hr(x, fs) == pytest.approx(75.0)


def test_reference_hr_never_leaves_the_search_band():
    rng = np.random.default_rng(3)
    fs, n = 30.0, 1800
    for freq_hz in (0.2, 0.5, 3.0, 6.0):
        hr = table7.reference_hr(_sine(freq_hz, fs, n) + 0.01 * rng.standard_normal(n), fs)
        assert 45.0 <= hr <= 150.0


def _independent_hr(x, fs):
    """The documented recipe with numpy.fft: order-1 Butterworth 0.75-2.5 Hz, filtfilt, no detrending, padding."""
    b, a = butter(1, [0.75 / fs * 2, 2.5 / fs * 2], btype="bandpass")
    nfft = 1 << (len(x) - 1).bit_length()
    freqs = np.fft.rfftfreq(nfft, d=1 / fs)
    power = np.abs(np.fft.rfft(filtfilt(b, a, x), n=nfft)) ** 2
    mask = (freqs >= 0.75) & (freqs <= 2.5)
    return 60 * freqs[mask][np.argmax(power[mask])]


@pytest.mark.parametrize("fs, n", [(30.0, 1800), (64.0, 3000), (59.3, 3900)])
def test_reference_hr_matches_an_independent_fft_implementation(fs, n):
    rng = np.random.default_rng(int(fs * n))
    for _ in range(40):  # noise-dominated signals with offset and drift: the peak depends on every recipe step
        x = 0.3 * _sine(rng.uniform(0.8, 2.4), fs, n) + rng.standard_normal(n) + 50 + np.linspace(0, 20, n)
        assert table7.reference_hr(x, fs) == pytest.approx(_independent_hr(x, fs))


@pytest.mark.parametrize("signal, fs", [([0.0] * 50 + [np.nan] + [0.0] * 50, 30.0),  # non-finite sample
                                        (np.ones(9), 30.0),                          # too short for filtfilt
                                        (np.ones(100), 4.0)])                        # 2.5 Hz above Nyquist
def test_reference_hr_rejects_unusable_input(signal, fs):
    with pytest.raises(ValueError):
        table7.reference_hr(signal, fs)




def test_holm_adjustment_is_monotone_and_capped():
    assert table7.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert table7.holm([0.5, 0.6, 0.01]) == pytest.approx([1.0, 1.0, 0.03])


def test_compare_with_kr_welch_mann_whitney_and_holm():
    kr = np.array([1.0, 2.0, 3.0])
    others = {"MMPD": np.array([4.0, 5.0, 6.0]), "PURE": np.array([1.5, 2.5, 9.0, 12.0]),
              "UBFC-Phys": np.array([0.5, 2.2, 3.1])}
    results = table7.compare_with_kr(kr, others)
    assert list(results) == ["MMPD", "PURE", "UBFC-Phys"]
    # completely separated samples of 3 and 3: exact two-sided p = 2 / C(6, 3)
    assert results["MMPD"]["mw_p"] == pytest.approx(0.1)
    # Welch t-test from its definition
    a, b = kr, others["PURE"]
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    t = (a.mean() - b.mean()) / np.sqrt(va + vb)
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    assert results["PURE"]["welch_p"] == pytest.approx(2 * stats.t.sf(abs(t), df))
    for test in ("welch", "mw"):
        raw = [results[n][f"{test}_p"] for n in results]
        assert [results[n][f"{test}_holm"] for n in results] == pytest.approx(table7.holm(raw))


def test_summarize_release_uses_only_functions_that_exist_here():
    import re
    source = (REPO / "analysis" / "release_statistics" / "summarize_release.py").read_text()
    used = set(re.findall(r"recipe\.([A-Za-z_]+)", source))
    assert used and all(hasattr(table7, name) for name in used), sorted(used)
