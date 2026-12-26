"""Same-text prosody metrics. All pitches are in semitones unless noted."""

from dataclasses import dataclass
from math import gcd
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly
from scipy.spatial.distance import cdist
from scipy.stats import wasserstein_distance

# Stable machine-readable keys. The direction describes greater similarity.
METRICS = {
    "f0_centered_rmse": ("min", "semitones"),
    "pitch_range_diff": ("min", "semitones"),
    "delta_f0_w1": ("min", "semitones per voiced step"),
    "f0_dtw": ("min", "semitones"),
    "f0_pearson": ("max", "correlation"),
    "f0_ccc": ("max", "concordance"),
    "joint_dtw": ("min", "scaled distance"),
    "f0_rmse": ("min", "semitones"),
}


@dataclass(frozen=True)
class Features:
    f0_hz: np.ndarray
    cepstra: np.ndarray
    energy_db: np.ndarray

    @property
    def voiced_pitch(self):
        return 12 * np.log2(self.f0_hz[self.f0_hz > 0] / 100)

    def contour(self):
        # Linear interpolation with endpoint extension, only for direct DTW.
        frames = np.arange(len(self.f0_hz)) / 100
        pitch = self.voiced_pitch
        return np.interp(frames, frames[self.f0_hz > 0], pitch) - np.median(pitch)


def aligned_f0(reference_hz, candidate_hz) -> dict[str, float]:
    """Compare 1-D F0 arrays after alignment. Zero denotes unvoiced."""
    a, b = (np.asarray(x, dtype=float) for x in (reference_hz, candidate_hz))
    if a.ndim != 1 or a.shape != b.shape:
        raise ValueError("Aligned F0 arrays must be 1-D and have equal length")
    if any(not np.isfinite(x).all() or (x < 0).any() for x in (a, b)):
        raise ValueError("F0 must be finite nonnegative Hz")
    mask = (a > 0) & (b > 0)
    if mask.sum() < 2:
        raise ValueError("Need at least two jointly voiced frames")
    x, y = (12 * np.log2(hz[mask] / 100) for hz in (a, b))
    dx, dy = x - x.mean(), y - y.mean()
    # Match the listening experiment's epsilon convention for flat contours.
    return {
        "f0_centered_rmse": float(np.sqrt(np.mean((dx - dy) ** 2))),
        "f0_rmse": float(np.sqrt(np.mean((x - y) ** 2))),
        "f0_pearson": float(np.mean((dx / (x.std() + 1e-8)) * (dy / (y.std() + 1e-8)))),
        "f0_ccc": float(2 * np.mean(dx * dy) /
                        (x.var() + y.var() + (x.mean() - y.mean()) ** 2 + 1e-10)),
    }


def extract(path: str | Path) -> Features:
    """Load a short clip, downmix and resample to 16 kHz for WORLD."""
    import librosa
    import pysptk
    import pyworld
    import soundfile as sf

    audio, rate = sf.read(path, dtype="float64", always_2d=True)
    if not 0.1 <= len(audio) / rate <= 30:
        raise ValueError(f"{path}: duration must be 0.1 to 30 seconds")
    x = audio.mean(axis=1)
    if not np.isfinite(x).all() or not x.any():
        raise ValueError(f"{path}: invalid or silent audio")
    if rate != 16000:
        divisor = gcd(rate, 16000)
        x = resample_poly(x, 16000 // divisor, rate // divisor)
    x = np.ascontiguousarray(x)
    f, t = pyworld.dio(x, 16000, f0_floor=65, f0_ceil=560, frame_period=10)
    f = pyworld.stonemask(x, f, t, 16000)
    if (f > 0).sum() < 2:
        raise ValueError(f"{path}: insufficient voiced frames")
    spectrum = pyworld.cheaptrick(x, f, t, 16000)
    mc = pysptk.sp2mc(spectrum, order=24, alpha=0.42)[:, 1:]
    rms = librosa.feature.rms(y=x, frame_length=480, hop_length=160)[0][:len(f)]
    db = 20 * np.log10(np.maximum(1e-5, rms))
    return Features(f, mc, np.maximum(db - db.max(), -48))


def _dtw(cost):
    import librosa

    cumulative, path = librosa.sequence.dtw(C=cost)
    return float(cumulative[-1, -1] / len(path)), path.T


def compare_features(a: Features, b: Features) -> dict[str, float]:
    """Compare two extracted clips. Use this API to reuse a reference."""
    # Align by spectra to avoid directly optimizing the primary F0 error.
    _, (i, j) = _dtw(cdist(a.cepstra, b.cepstra) * 10 * np.sqrt(2) / np.log(10))
    scores = aligned_f0(a.f0_hz[i], b.f0_hz[j])
    p, q = a.voiced_pitch, b.voiced_pitch
    span = lambda x: np.ptp(np.percentile(x, [5, 95]))
    scores["pitch_range_diff"] = float(abs(span(p) - span(q)))
    # Preserve the original definition: difference after filtering unvoiced frames.
    scores["delta_f0_w1"] = float(wasserstein_distance(np.diff(p), np.diff(q)))
    pitch = cdist(a.contour()[:, None], b.contour()[:, None])
    scores["f0_dtw"] = _dtw(pitch)[0]
    energy = cdist(a.energy_db[:, None], b.energy_db[:, None])
    scores["joint_dtw"] = _dtw(np.hypot(pitch / 3, energy / 10))[0]
    return {key: scores[key] for key in METRICS}


def compare(reference: str | Path, candidate: str | Path) -> dict[str, float]:
    """Compare two files containing the same spoken text."""
    return compare_features(extract(reference), extract(candidate))
