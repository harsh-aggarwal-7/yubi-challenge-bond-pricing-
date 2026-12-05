"""Reproducible throughput, latency percentile, and numerical parity benchmarks."""

from __future__ import annotations

import platform
import time
from dataclasses import dataclass
from datetime import date, timedelta
from decimal import Decimal
from typing import Sequence

import numpy as np

from src.daycount import BusinessDayConvention, DayCountConvention, HolidayCalendar
from src.pricer_batch import (
    PackedBondBatch,
    pack_bonds_to_soa,
    price_batch_soa,
    solve_batch_ytm_soa,
    warmup_kernels,
)
from src.pricer_exact import price_from_ytm_decimal, solve_ytm_decimal
from src.schedule import BondTermSheet, CouponType


@dataclass(frozen=True)
class BenchmarkReport:
    n_bonds: int
    n_cash_flows: int
    iterations: int
    total_batch_ms_p50: float
    total_batch_ms_p95: float
    total_batch_ms_p99: float
    throughput_bonds_per_sec: float
    per_bond_us_p50: float
    ytm_solve_ms_p50: float
    ytm_solve_bonds_per_sec: float
    max_price_rel_error_vs_decimal: float
    max_ytm_abs_error_vs_decimal: float
    environment: dict[str, str]


def generate_synthetic_portfolio(n_bonds: int, seed: int = 42) -> tuple[list[BondTermSheet], date]:
    """Generate a deterministic diverse portfolio for out-of-sample benchmarking."""
    rng = np.random.default_rng(seed)
    val_date = date(2026, 12, 7)
    dcs = [
        DayCountConvention.ACT_365F,
        DayCountConvention.ACT_360,
        DayCountConvention.ACT_ACT_ISDA,
        DayCountConvention.THIRTY_360_US,
        DayCountConvention.THIRTY_E_360,
    ]
    freqs = [1, 2, 4]
    bonds: list[BondTermSheet] = []
    for i in range(n_bonds):
        issue_offset = int(rng.integers(30, 900))
        tenor_days = int(rng.integers(365, 3650))
        issue = val_date - timedelta(days=issue_offset)
        maturity = val_date + timedelta(days=tenor_days)
        dc = dcs[i % len(dcs)]
        freq = freqs[i % len(freqs)]
        cpn = Decimal(f"{rng.uniform(0.045, 0.115):.4f}")
        ytm = Decimal(f"{rng.uniform(0.040, 0.120):.4f}")
        bonds.append(
            BondTermSheet(
                bond_id=f"SYN-{i:06d}",
                name=f"Synthetic Bond {i}",
                face_value=Decimal("100.00"),
                coupon_rate=cpn,
                issue_date=issue,
                maturity_date=maturity,
                frequency=freq,
                day_count=dc,
                business_day_convention=BusinessDayConvention.MODIFIED_FOLLOWING,
                coupon_type=CouponType.FIXED,
                market_ytm=ytm,
            )
        )
    return bonds, val_date


def _replicate_packed_batch(base: PackedBondBatch, target_count: int) -> PackedBondBatch:
    """Tile a diverse PackedBondBatch to target_count for low-overhead scale benchmarking."""
    if base.n_bonds >= target_count:
        return base
    reps = (target_count // base.n_bonds) + 1
    offsets = [0]
    times_parts: list[np.ndarray] = []
    amounts_parts: list[np.ndarray] = []
    ids: list[str] = []

    running_cf = 0
    for r in range(reps):
        for i in range(base.n_bonds):
            if len(ids) >= target_count:
                break
            s, e = int(base.cf_offsets[i]), int(base.cf_offsets[i + 1])
            times_parts.append(base.cf_times[s:e])
            amounts_parts.append(base.cf_amounts[s:e])
            running_cf += e - s
            offsets.append(running_cf)
            ids.append(f"{base.bond_ids[i]}#{r}")
        if len(ids) >= target_count:
            break

    n = len(ids)
    freqs_full = np.tile(base.freqs, reps)[:n]
    ytms_full = np.tile(base.ytms, reps)[:n]
    acc_full = np.tile(base.accrueds, reps)[:n]
    return PackedBondBatch(
        bond_ids=tuple(ids),
        cf_offsets=np.asarray(offsets, dtype=np.int64),
        cf_times=np.concatenate(times_parts),
        cf_amounts=np.concatenate(amounts_parts),
        freqs=freqs_full,
        ytms=ytms_full,
        accrueds=acc_full,
    )


def run_benchmark_suite(
    n_bonds: int = 10_000,
    iterations: int = 15,
    base_terms: Sequence[BondTermSheet] | None = None,
    settlement_date: date | None = None,
    calendar: HolidayCalendar | None = None,
) -> BenchmarkReport:
    """Measure pricing & YTM-solve latency percentiles and dual-engine parity."""
    warmup_kernels()

    if base_terms is None or settlement_date is None:
        seed_terms, val_date = generate_synthetic_portfolio(min(n_bonds, 250))
    else:
        seed_terms = list(base_terms)
        val_date = settlement_date

    cal = calendar or HolidayCalendar()
    seed_batch = pack_bonds_to_soa(seed_terms, val_date, cal)
    batch = _replicate_packed_batch(seed_batch, n_bonds)

    # Measure batch pricing latency across iterations
    price_latencies_ms: list[float] = []
    last_out = None
    for _ in range(iterations):
        t0 = time.perf_counter()
        last_out = price_batch_soa(batch)
        t1 = time.perf_counter()
        price_latencies_ms.append((t1 - t0) * 1000.0)

    # Measure batch YTM solver latency across iterations
    ytm_latencies_ms: list[float] = []
    target_dirty = last_out.dirty_prices.copy()
    perturbed_guess = batch.ytms * 0.85 + 0.01
    for _ in range(iterations):
        t0 = time.perf_counter()
        _ = solve_batch_ytm_soa(batch, target_dirty, perturbed_guess)
        t1 = time.perf_counter()
        ytm_latencies_ms.append((t1 - t0) * 1000.0)

    # Dual-engine parity audit against 28-digit Decimal oracle on seed_terms
    seed_out = price_batch_soa(seed_batch)
    seed_solved = solve_batch_ytm_soa(seed_batch, seed_out.dirty_prices, seed_batch.ytms * 0.9)
    max_price_rel_err = 0.0
    max_ytm_abs_err = 0.0
    for idx, term in enumerate(seed_terms[:50]):
        ytm_dec = term.market_ytm if term.market_ytm is not None else term.coupon_rate
        d_exact, _, _, _, _, _, _ = price_from_ytm_decimal(term, val_date, ytm_dec, calendar=cal)
        d_num = float(d_exact)
        rel_err = abs(seed_out.dirty_prices[idx] - d_num) / max(abs(d_num), 1e-12)
        max_price_rel_err = max(max_price_rel_err, rel_err)

        y_exact = solve_ytm_decimal(term, val_date, d_exact, calendar=cal)
        ytm_err = abs(float(seed_solved[idx]) - float(y_exact))
        max_ytm_abs_err = max(max_ytm_abs_err, ytm_err)

    p50 = float(np.percentile(price_latencies_ms, 50))
    p95 = float(np.percentile(price_latencies_ms, 95))
    p99 = float(np.percentile(price_latencies_ms, 99))
    ytm_p50 = float(np.percentile(ytm_latencies_ms, 50))

    return BenchmarkReport(
        n_bonds=batch.n_bonds,
        n_cash_flows=batch.n_cash_flows,
        iterations=iterations,
        total_batch_ms_p50=p50,
        total_batch_ms_p95=p95,
        total_batch_ms_p99=p99,
        throughput_bonds_per_sec=(batch.n_bonds / (p50 / 1000.0)) if p50 > 0 else 0.0,
        per_bond_us_p50=(p50 * 1000.0) / batch.n_bonds,
        ytm_solve_ms_p50=ytm_p50,
        ytm_solve_bonds_per_sec=(batch.n_bonds / (ytm_p50 / 1000.0)) if ytm_p50 > 0 else 0.0,
        max_price_rel_error_vs_decimal=max_price_rel_err,
        max_ytm_abs_error_vs_decimal=max_ytm_abs_err,
        environment={
            "python": platform.python_version(),
            "platform": platform.platform(),
            "processor": platform.processor() or "unknown",
            "numpy": np.__version__,
        },
    )
