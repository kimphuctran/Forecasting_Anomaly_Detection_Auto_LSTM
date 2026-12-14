"""Additive anomaly scores for lagged relationships between seasonal residuals."""

from dataclasses import dataclass
from itertools import combinations

import numpy as np

from .anomaly import QUANTILE, WINDOW
from .periodic import SeasonalProfile
from .signals import CHANNELS

HISTORY = 40
MAX_LAG = 3
PAIRS = tuple(combinations(range(len(CHANNELS)), 2))
# Break exact ties by smaller absolute lag, then by positive lag.
LAGS = (0, 1, -1, 2, -2, 3, -3)


def _matrix(values):
    x = np.asarray(values, dtype=float)
    if (x.ndim != 2 or x.shape[1] != len(CHANNELS) or len(x) < WINDOW
            or not np.isfinite(x).all()):
        raise ValueError(f"Expected at least {WINDOW} finite rows in CHANNELS order")
    return x


def _residuals(profile, x, offset):
    if not isinstance(offset, (int, np.integer)) or offset < 0:
        raise ValueError("Offset must be a nonnegative integer sample index")
    phase = (np.arange(len(x)) + int(offset) % len(profile.phase_mean)) % len(profile.phase_mean)
    return (x - profile.phase_mean[phase]) / profile.scale


def _aligned(z, i, j, lag):
    """For positive lag, i precedes j. Use overlapping rows only, without wrapping."""
    past, current = (i, j) if lag >= 0 else (j, i)
    k = abs(lag)
    return z[:len(z) - k, past], z[k:, current]


def _correlation(a, b):
    a, b = a - a.mean(), b - b.mean()
    norm = np.linalg.norm(a) * np.linalg.norm(b)
    if norm <= 1e-12 * len(a):
        return 0.0
    return float(np.clip((a @ b) / norm, -1.0, 1.0))


@dataclass
class RelationScores:
    """Cells and terms are alternative decompositions of the same score."""

    score: np.ndarray
    cells: np.ndarray
    terms: np.ndarray


@dataclass
class RelationDetector:
    """Fit on normal training rows, then set the cutoff on separate normal rows.

    Pair arrays follow PAIRS in lexicographic channel order. A positive signed
    lag means channel i precedes j. The coefficient is the sign of the selected
    correlation, with +1 for zero. Contrasts are scaled by their training SD.
    """

    profile: SeasonalProfile
    lags: np.ndarray
    correlations: np.ndarray
    coefficients: np.ndarray
    centres: np.ndarray
    scales: np.ndarray
    names: tuple[str, ...]
    threshold: float

    @classmethod
    def fit(cls, train, calibration, calibration_offset):
        train, calibration = _matrix(train), _matrix(calibration)
        if np.shares_memory(train, calibration) or calibration_offset < len(train):
            raise ValueError("Calibration must follow and be disjoint from training")
        profile = SeasonalProfile.fit(train)
        z = _residuals(profile, train, 0)
        lags, correlations, coefficients, centres, scales = [], [], [], [], []
        names = list(CHANNELS)
        for i, j in PAIRS:
            candidates = [(lag, _correlation(*_aligned(z, i, j, lag))) for lag in LAGS]
            lag, rho = max(candidates, key=lambda pair: abs(pair[1]))
            coefficient = 1 if rho >= 0 else -1
            previous, now = _aligned(z, i, j, lag)
            contrast = now - coefficient * previous
            lags.append(lag)
            correlations.append(rho)
            coefficients.append(coefficient)
            centres.append(contrast.mean())
            scales.append(max(contrast.std(), 1e-6))
            names.append(f"{CHANNELS[i]} / {CHANNELS[j]} (lag {lag:+d}, sign {coefficient:+d})")
        model = cls(profile, np.array(lags), np.array(correlations),
                    np.array(coefficients), np.array(centres), np.array(scales),
                    tuple(names), np.nan)
        scores = model.predict(calibration, calibration_offset).score
        model.threshold = float(np.quantile(scores, QUANTILE, method="higher"))
        return model

    def predict(self, block, offset):
        """Return scores from endpoint WINDOW-1 and exact nonnegative contributions.

        Each term averages up to 40 valid current times. A pair needs both
        observations in this block. Its energy is split equally between those
        two cells. The 43 slots run from endpoint minus 42 to the endpoint.
        Invalid leading cells contribute zero. Offset fixes only the clock.
        """
        z = _residuals(self.profile, _matrix(block), offset)
        endpoints = np.arange(WINDOW - 1, len(z))
        times = endpoints[:, None] - np.arange(HISTORY - 1, -1, -1)
        n, channels = len(endpoints), z.shape[1]
        cells = np.zeros((n, HISTORY + MAX_LAG, channels))
        terms = np.zeros((n, channels + len(PAIRS)))

        valid = times >= 0
        marginal = np.square(z[times.clip(min=0)]) * valid[:, :, None]
        marginal /= (2 * channels * valid.sum(axis=1))[:, None, None]
        cells[:, MAX_LAG:, :] = marginal
        terms[:, :channels] = marginal.sum(axis=1)

        for r, (i, j) in enumerate(PAIRS):
            lag = int(self.lags[r])
            past, current = (i, j) if lag >= 0 else (j, i)
            k = abs(lag)
            previous, now = _aligned(z, i, j, lag)
            contrast = now - self.coefficients[r] * previous
            energy = np.square((contrast - self.centres[r]) / self.scales[r])
            valid = times >= k
            part = energy[(times - k).clip(min=0)] * valid
            part /= (2 * len(PAIRS) * valid.sum(axis=1))[:, None]
            terms[:, channels + r] = part.sum(axis=1)
            cells[:, MAX_LAG:, current] += .5 * part
            cells[:, MAX_LAG - k:HISTORY + MAX_LAG - k, past] += .5 * part

        score = terms.sum(axis=1)
        if not np.isfinite(score).all():
            raise ValueError("Non-finite relationship score")
        return RelationScores(score, cells, terms)
