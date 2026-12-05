"""Yield curve representation, interpolation, and par-to-zero bootstrapping."""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Sequence

import numpy as np


class CurveInterpolation(str, Enum):
    LOG_LINEAR_DF = "LOG_LINEAR_DF"
    LINEAR_ZERO = "LINEAR_ZERO"
    CUBIC_ZERO = "CUBIC_ZERO"


@dataclass(frozen=True)
class ParInstrument:
    tenor_years: float
    par_rate: float
    frequency: int = 2
    day_count: str = "ACT/365F"


def _natural_cubic_spline_coeffs(
    x: np.ndarray, y: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute natural cubic spline coefficients (a, b, c, d) in O(N) time."""
    n = len(x) - 1
    h = np.diff(x)
    alpha = np.zeros(n + 1, dtype=np.float64)
    for i in range(1, n):
        alpha[i] = (3.0 / h[i]) * (y[i + 1] - y[i]) - (3.0 / h[i - 1]) * (
            y[i] - y[i - 1]
        )

    diag = np.ones(n + 1, dtype=np.float64)
    mu = np.zeros(n + 1, dtype=np.float64)
    z = np.zeros(n + 1, dtype=np.float64)
    for i in range(1, n):
        diag[i] = 2.0 * (x[i + 1] - x[i - 1]) - h[i - 1] * mu[i - 1]
        mu[i] = h[i] / diag[i]
        z[i] = (alpha[i] - h[i - 1] * z[i - 1]) / diag[i]

    c = np.zeros(n + 1, dtype=np.float64)
    b = np.zeros(n, dtype=np.float64)
    d = np.zeros(n, dtype=np.float64)
    for j in range(n - 1, -1, -1):
        c[j] = z[j] - mu[j] * c[j + 1]
        b[j] = (y[j + 1] - y[j]) / h[j] - h[j] * (c[j + 1] + 2.0 * c[j]) / 3.0
        d[j] = (c[j + 1] - c[j]) / (3.0 * h[j])
    return y[:-1].copy(), b, c[:-1].copy(), d


class ZeroCurve:
    """Arbitrage-aware continuously compounded zero-rate curve."""

    def __init__(
        self,
        tenors: Sequence[float],
        zero_rates: Sequence[float],
        interpolation: CurveInterpolation = CurveInterpolation.LOG_LINEAR_DF,
    ) -> None:
        if len(tenors) != len(zero_rates) or len(tenors) == 0:
            raise ValueError("tenors and zero_rates must be non-empty and equal length")
        order = np.argsort(np.asarray(tenors, dtype=np.float64))
        self.tenors = np.asarray(tenors, dtype=np.float64)[order]
        self.zero_rates = np.asarray(zero_rates, dtype=np.float64)[order]
        if np.any(self.tenors <= 0.0):
            raise ValueError("All curve tenors must be strictly positive")
        if np.any(np.diff(self.tenors) <= 0.0):
            raise ValueError("Curve tenors must be strictly increasing")
        self.interpolation = interpolation

        # Precompute discount factors and log(DF) for O(log N) lookup
        self.discount_factors = np.exp(-self.zero_rates * self.tenors)
        self.log_dfs = -self.zero_rates * self.tenors
        self._spline = (
            _natural_cubic_spline_coeffs(self.tenors, self.zero_rates)
            if interpolation == CurveInterpolation.CUBIC_ZERO and len(self.tenors) >= 3
            else None
        )

    def zero_rate(self, t: float) -> float:
        if t <= 0.0:
            return float(self.zero_rates[0])
        if t <= self.tenors[0]:
            return float(self.zero_rates[0])
        if t >= self.tenors[-1]:
            if self.interpolation == CurveInterpolation.LOG_LINEAR_DF and len(self.tenors) >= 2:
                # Extrapolate with flat last instantaneous forward rate
                f_last = (self.log_dfs[-2] - self.log_dfs[-1]) / (
                    self.tenors[-1] - self.tenors[-2]
                )
                log_df = self.log_dfs[-1] - f_last * (t - self.tenors[-1])
                return float(-log_df / t)
            return float(self.zero_rates[-1])

        if self.interpolation == CurveInterpolation.LOG_LINEAR_DF:
            log_df = float(np.interp(t, self.tenors, self.log_dfs))
            return -log_df / t

        if self.interpolation == CurveInterpolation.CUBIC_ZERO and self._spline is not None:
            a, b, c, d = self._spline
            idx = int(np.searchsorted(self.tenors, t, side="right")) - 1
            idx = max(0, min(idx, len(a) - 1))
            dt = t - self.tenors[idx]
            return float(a[idx] + b[idx] * dt + c[idx] * dt * dt + d[idx] * dt * dt * dt)

        return float(np.interp(t, self.tenors, self.zero_rates))

    def discount_factor(self, t: float, spread: float = 0.0) -> float:
        if t <= 0.0:
            return 1.0
        r = self.zero_rate(t) + spread
        return math.exp(-r * t)

    def forward_rate(self, t1: float, t2: float) -> float:
        if t2 <= t1:
            raise ValueError("t2 must be greater than t1")
        df1 = self.discount_factor(t1)
        df2 = self.discount_factor(t2)
        return math.log(df1 / df2) / (t2 - t1)

    def parallel_shift(self, shift_bps: float) -> ZeroCurve:
        delta = shift_bps / 10000.0
        return ZeroCurve(
            tenors=self.tenors,
            zero_rates=self.zero_rates + delta,
            interpolation=self.interpolation,
        )

    @classmethod
    def bootstrap_from_par_instruments(
        cls,
        instruments: Sequence[ParInstrument],
        interpolation: CurveInterpolation = CurveInterpolation.LOG_LINEAR_DF,
    ) -> ZeroCurve:
        """Bootstrap continuous zero rates sequentially so each par instrument prices to 1.0."""
        ordered = sorted(instruments, key=lambda x: x.tenor_years)
        tenors: list[float] = []
        zeros: list[float] = []

        for inst in ordered:
            T = float(inst.tenor_years)
            if inst.frequency == 0:
                # Zero-coupon money market / T-bill simple yield: DF = 1 / (1 + r * T)
                df = 1.0 / (1.0 + inst.par_rate * T)
                z = -math.log(df) / T
                tenors.append(T)
                zeros.append(z)
                continue

            freq = inst.frequency
            step = 1.0 / freq
            n_periods = max(1, round(T * freq))
            coupon_times = [round((k + 1) * step, 10) for k in range(n_periods)]
            coupon_cf = inst.par_rate / freq

            def pv_minus_par(z_candidate: float) -> float:
                curve = cls(
                    tenors=tenors + [T],
                    zero_rates=zeros + [z_candidate],
                    interpolation=interpolation,
                )
                pv = 0.0
                for idx, ct in enumerate(coupon_times):
                    cf = coupon_cf + (1.0 if idx == len(coupon_times) - 1 else 0.0)
                    pv += cf * curve.discount_factor(ct)
                return pv - 1.0

            # Bracketed bisection for deterministic global convergence
            lo, hi = -0.10, 1.00
            f_lo = pv_minus_par(lo)
            for _ in range(80):
                mid = 0.5 * (lo + hi)
                f_mid = pv_minus_par(mid)
                if abs(f_mid) < 1e-14 or (hi - lo) < 1e-14:
                    lo = hi = mid
                    break
                if (f_lo > 0 and f_mid > 0) or (f_lo < 0 and f_mid < 0):
                    lo = mid
                    f_lo = f_mid
                else:
                    hi = mid
            tenors.append(T)
            zeros.append(0.5 * (lo + hi))

        return cls(tenors=tenors, zero_rates=zeros, interpolation=interpolation)
