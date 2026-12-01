#!/usr/bin/env python3
"""Reference heart-rate estimator for Table 7 (stationary-rest heart-rate distributions).

Used by analysis/release_statistics/summarize_release.py, which selects the recordings
(KR-rPPG T01 via reference_hr.csv:table7_reference_hr, PURE steady task, MMPD
'Stationary' recordings averaged per subject, UBFC-Phys resting task T1) and computes
the statistics. One heart rate per whole reference waveform:
  order-1 Butterworth band-pass 0.75-2.5 Hz, zero-phase filtering (filtfilt), no detrending;
  periodogram (nfft = next power of two >= length, detrend=False);
  HR = 60 x the frequency of the largest power within 0.75-2.5 Hz (45-150 bpm).
Also the KR-rPPG versus public-dataset tests: Welch t-test and Mann-Whitney U (two-sided),
Holm-adjusted across the three comparisons within each test.
"""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np
from scipy import stats
from scipy.signal import butter, filtfilt, periodogram

BAND_HZ = (0.75, 2.5)  # 45-150 bpm
FILTER_ORDER = 1


def next_pow2(n: int) -> int:
    """Smallest power of two >= n (n >= 1)."""
    if n < 1:
        raise ValueError(f"length must be >= 1, got {n}")
    return 1 << (int(n) - 1).bit_length()


def reference_hr(signal: Sequence[float], fs: float, band: Tuple[float, float] = BAND_HZ) -> float:
    """HR (bpm) of a whole reference waveform: band-pass, zero-padded periodogram, peak frequency in `band` x 60."""
    x = np.asarray(signal, dtype=float).ravel()
    if not np.all(np.isfinite(x)):
        raise ValueError("the reference waveform contains non-finite samples")
    if not fs > 2 * band[1]:
        raise ValueError(f"sampling rate {fs} Hz is too low for the {band[0]}-{band[1]} Hz band")
    b, a = butter(FILTER_ORDER, [band[0] / fs * 2, band[1] / fs * 2], btype="bandpass")
    pad = 3 * max(len(a), len(b))  # filtfilt default padding
    if len(x) <= pad:
        raise ValueError(f"the reference waveform has {len(x)} samples; at least {pad + 1} are needed")
    x = filtfilt(b, a, x)
    freqs, power = periodogram(x, fs=fs, nfft=next_pow2(len(x)), detrend=False)
    in_band = (freqs >= band[0]) & (freqs <= band[1])
    return float(freqs[in_band][np.argmax(power[in_band])] * 60.0)


def holm(p: Sequence[float]) -> List[float]:
    """Holm step-down adjusted p values (same order as `p`)."""
    order = np.argsort(p)
    adjusted = np.empty(len(p))
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        adjusted[i] = running
    return adjusted.tolist()


def compare_with_kr(kr: np.ndarray, others: Dict[str, np.ndarray]) -> Dict[str, Dict[str, float]]:
    """Welch t-test and Mann-Whitney U (two-sided) of KR-rPPG versus each dataset, Holm within each test."""
    names = list(others)
    welch = [float(stats.ttest_ind(kr, others[n], equal_var=False).pvalue) for n in names]
    mwu = [float(stats.mannwhitneyu(kr, others[n], alternative="two-sided").pvalue) for n in names]
    return {n: {"welch_p": w, "welch_holm": wh, "mw_p": m, "mw_holm": mh}
            for n, w, wh, m, mh in zip(names, welch, holm(welch), mwu, holm(mwu))}

