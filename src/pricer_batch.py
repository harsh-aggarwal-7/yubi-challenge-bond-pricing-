"""High-throughput Structure-of-Arrays (SoA) batch pricing engine with Numba JIT."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Sequence

import numpy as np
from numba import njit

from src.daycount import HolidayCalendar, year_fraction
from src.schedule import (
    BondTermSheet,
    compute_accrued_interest,
    generate_cash_flow_schedule,
    remaining_cash_flows,
)


@njit(cache=False, fastmath=False)
def _batch_price_from_ytm_kernel(
    cf_offsets: np.ndarray,
    cf_times: np.ndarray,
    cf_amounts: np.ndarray,
    freqs: np.ndarray,
    ytms: np.ndarray,
    accrueds: np.ndarray,
    out_dirty: np.ndarray,
    out_clean: np.ndarray,
    out_mac_dur: np.ndarray,
    out_mod_dur: np.ndarray,
    out_convexity: np.ndarray,
    out_dv01: np.ndarray,
) -> None:
    """Deterministic IEEE-754 compiled kernel over contiguous CSR cash-flow arrays."""
    n_bonds = len(ytms)
    for i in range(n_bonds):
        start = cf_offsets[i]
        end = cf_offsets[i + 1]
        if end <= start:
            out_dirty[i] = 0.0
            out_clean[i] = -accrueds[i]
            out_mac_dur[i] = 0.0
            out_mod_dur[i] = 0.0
            out_convexity[i] = 0.0
            out_dv01[i] = 0.0
            continue

        m = float(freqs[i])
        y = ytms[i]
        one_plus = 1.0 + y / m
        if one_plus <= 0.0:
            out_dirty[i] = np.nan
            out_clean[i] = np.nan
            out_mac_dur[i] = np.nan
            out_mod_dur[i] = np.nan
            out_convexity[i] = np.nan
            out_dv01[i] = np.nan
            continue

        ln_base = np.log(one_plus)
        dirty = 0.0
        w_t = 0.0
        w_conv = 0.0

        for k in range(start, end):
            t = cf_times[k]
            amt = cf_amounts[k]
            df = np.exp(-m * t * ln_base)
            pv = amt * df
            dirty += pv
            w_t += t * pv
            w_conv += t * (t + 1.0 / m) * pv

        out_dirty[i] = dirty
        out_clean[i] = dirty - accrueds[i]
        if dirty > 0.0:
            mac = w_t / dirty
            mod = mac / one_plus
            out_mac_dur[i] = mac
            out_mod_dur[i] = mod
            out_convexity[i] = w_conv / (dirty * one_plus * one_plus)
            out_dv01[i] = mod * dirty * 1e-4
        else:
            out_mac_dur[i] = 0.0
            out_mod_dur[i] = 0.0
            out_convexity[i] = 0.0
            out_dv01[i] = 0.0


@njit(cache=False, fastmath=False)
def _batch_solve_ytm_kernel(
    cf_offsets: np.ndarray,
    cf_times: np.ndarray,
    cf_amounts: np.ndarray,
    freqs: np.ndarray,
    target_dirty: np.ndarray,
    initial_guess: np.ndarray,
    out_ytm: np.ndarray,
) -> None:
    """Safeguarded Newton-Raphson + bisection YTM solver per bond."""
    n_bonds = len(target_dirty)
    tol = 1e-12
    for i in range(n_bonds):
        start = cf_offsets[i]
        end = cf_offsets[i + 1]
        tgt = target_dirty[i]
        if end <= start or tgt <= 0.0:
            out_ytm[i] = np.nan
            continue

        m = float(freqs[i])
        lo = max(-0.95 * m + 0.01, -0.25)
        hi = 2.50
        y = initial_guess[i]
        if y <= lo or y >= hi:
            y = 0.07

        for _ in range(80):
            base = 1.0 + y / m
            ln_base = np.log(base)
            pv_sum = 0.0
            dpv_dy = 0.0
            for k in range(start, end):
                t = cf_times[k]
                pv = cf_amounts[k] * np.exp(-m * t * ln_base)
                pv_sum += pv
                dpv_dy -= (t / base) * pv

            f_val = pv_sum - tgt
            if abs(f_val) <= tol or (hi - lo) <= tol:
                break

            if f_val > 0.0:
                lo = y
            else:
                hi = y

            if dpv_dy != 0.0:
                ny = y - f_val / dpv_dy
                y = ny if (lo < ny < hi) else 0.5 * (lo + hi)
            else:
                y = 0.5 * (lo + hi)

        out_ytm[i] = y


@dataclass(frozen=True)
class PackedBondBatch:
    """Contiguous Structure-of-Arrays representation for batch valuation."""

    bond_ids: tuple[str, ...]
    cf_offsets: np.ndarray
    cf_times: np.ndarray
    cf_amounts: np.ndarray
    freqs: np.ndarray
    ytms: np.ndarray
    accrueds: np.ndarray

    @property
    def n_bonds(self) -> int:
        return len(self.bond_ids)

    @property
    def n_cash_flows(self) -> int:
        return len(self.cf_times)


@dataclass(frozen=True)
class BatchValuationOutput:
    bond_ids: tuple[str, ...]
    dirty_prices: np.ndarray
    clean_prices: np.ndarray
    accrued_interests: np.ndarray
    macaulay_durations: np.ndarray
    modified_durations: np.ndarray
    convexities: np.ndarray
    dv01s: np.ndarray


def pack_bonds_to_soa(
    terms: Sequence[BondTermSheet],
    settlement_date: date,
    calendar: HolidayCalendar | None = None,
) -> PackedBondBatch:
    """Pack heterogeneous BondTermSheets into contiguous CSR float64 arrays."""
    cal = calendar or HolidayCalendar()
    offsets = np.zeros(len(terms) + 1, dtype=np.int64)
    times_list: list[float] = []
    amounts_list: list[float] = []
    freqs = np.zeros(len(terms), dtype=np.int64)
    ytms = np.zeros(len(terms), dtype=np.float64)
    accrueds = np.zeros(len(terms), dtype=np.float64)
    bond_ids: list[str] = []

    for idx, term in enumerate(terms):
        bond_ids.append(term.bond_id)
        sched = generate_cash_flow_schedule(term, cal)
        fut = remaining_cash_flows(sched, settlement_date)
        acc = compute_accrued_interest(term, settlement_date, sched, cal)
        freq = max(term.frequency, 1)

        freqs[idx] = freq
        ytms[idx] = float(term.market_ytm if term.market_ytm is not None else term.coupon_rate)
        accrueds[idx] = float(acc)

        for cf in fut:
            t = year_fraction(
                settlement_date,
                cf.payment_date,
                term.day_count,
                ref_start=cf.accrual_start,
                ref_end=cf.accrual_end,
                frequency=term.frequency,
            )
            times_list.append(t)
            amounts_list.append(float(cf.total_amount))
        offsets[idx + 1] = len(times_list)

    return PackedBondBatch(
        bond_ids=tuple(bond_ids),
        cf_offsets=offsets,
        cf_times=np.asarray(times_list, dtype=np.float64),
        cf_amounts=np.asarray(amounts_list, dtype=np.float64),
        freqs=freqs,
        ytms=ytms,
        accrueds=accrueds,
    )


def price_batch_soa(
    batch: PackedBondBatch,
    ytms_override: np.ndarray | None = None,
) -> BatchValuationOutput:
    """Price all bonds in the SoA batch using the compiled Numba kernel."""
    n = batch.n_bonds
    ytms = batch.ytms if ytms_override is None else np.asarray(ytms_override, dtype=np.float64)

    dirty = np.empty(n, dtype=np.float64)
    clean = np.empty(n, dtype=np.float64)
    mac_dur = np.empty(n, dtype=np.float64)
    mod_dur = np.empty(n, dtype=np.float64)
    convex = np.empty(n, dtype=np.float64)
    dv01 = np.empty(n, dtype=np.float64)

    _batch_price_from_ytm_kernel(
        batch.cf_offsets,
        batch.cf_times,
        batch.cf_amounts,
        batch.freqs,
        ytms,
        batch.accrueds,
        dirty,
        clean,
        mac_dur,
        mod_dur,
        convex,
        dv01,
    )

    return BatchValuationOutput(
        bond_ids=batch.bond_ids,
        dirty_prices=dirty,
        clean_prices=clean,
        accrued_interests=batch.accrueds.copy(),
        macaulay_durations=mac_dur,
        modified_durations=mod_dur,
        convexities=convex,
        dv01s=dv01,
    )


def solve_batch_ytm_soa(
    batch: PackedBondBatch,
    target_dirty_prices: np.ndarray,
    initial_guess: np.ndarray | None = None,
) -> np.ndarray:
    """Solve YTM across all bonds in the SoA batch."""
    n = batch.n_bonds
    targets = np.asarray(target_dirty_prices, dtype=np.float64)
    guess = (
        batch.ytms
        if initial_guess is None
        else np.asarray(initial_guess, dtype=np.float64)
    )
    out = np.empty(n, dtype=np.float64)
    _batch_solve_ytm_kernel(
        batch.cf_offsets,
        batch.cf_times,
        batch.cf_amounts,
        batch.freqs,
        targets,
        guess,
        out,
    )
    return out


def warmup_kernels() -> None:
    """Trigger one-time Numba JIT compilation on a 1-bond synthetic array."""
    offsets = np.array([0, 2], dtype=np.int64)
    times = np.array([0.5, 1.0], dtype=np.float64)
    amounts = np.array([4.0, 104.0], dtype=np.float64)
    freqs = np.array([2], dtype=np.int64)
    ytms = np.array([0.08], dtype=np.float64)
    accrueds = np.array([0.0], dtype=np.float64)
    dummy = PackedBondBatch(("WARMUP",), offsets, times, amounts, freqs, ytms, accrueds)
    res = price_batch_soa(dummy)
    solve_batch_ytm_soa(dummy, res.dirty_prices, ytms)
