"""28-digit Decimal exact reference pricing, analytical Greeks, and root solvers."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from typing import Sequence

from src.curve import ZeroCurve
from src.daycount import DONE, DZERO, HolidayCalendar, year_fraction_decimal
from src.schedule import (
    BondTermSheet,
    CashFlow,
    compute_accrued_interest,
    generate_cash_flow_schedule,
    remaining_cash_flows,
)

D_TEN_THOUSAND = Decimal("10000")
D_TWO = Decimal("2")


@dataclass(frozen=True)
class BondValuationResult:
    bond_id: str
    settlement_date: date
    dirty_price: Decimal
    clean_price: Decimal
    accrued_interest: Decimal
    ytm: Decimal
    macaulay_duration: Decimal
    modified_duration: Decimal
    convexity: Decimal
    dv01: Decimal
    curve_dirty_price: Decimal | None = None
    curve_clean_price: Decimal | None = None
    implied_z_spread_bps: Decimal | None = None
    remaining_cash_flows: int = 0


def _time_to_cashflows(
    term: BondTermSheet,
    settlement_date: date,
    flows: Sequence[CashFlow],
) -> list[tuple[Decimal, Decimal]]:
    """Compute exact year fractions from settlement_date to each future payment date."""
    freq = term.frequency
    pairs: list[tuple[Decimal, Decimal]] = []
    for cf in flows:
        t = year_fraction_decimal(
            settlement_date,
            cf.payment_date,
            term.day_count,
            ref_start=cf.accrual_start,
            ref_end=cf.accrual_end,
            frequency=freq,
        )
        pairs.append((t, cf.total_amount))
    return pairs


def price_from_ytm_decimal(
    term: BondTermSheet,
    settlement_date: date,
    ytm: Decimal,
    schedule: Sequence[CashFlow] | None = None,
    calendar: HolidayCalendar | None = None,
) -> tuple[Decimal, Decimal, Decimal, Decimal, Decimal, Decimal, Decimal]:
    """Exact Decimal price & analytical risk sensitivities given yield-to-maturity.

    Compounding convention: periodic compounding at `m = max(frequency, 1)`
    (continuous compounding if frequency == 0? No, standard semi-annual/annual bond-equivalent yield
    when frequency == 0 uses annual compounding m=1 so Zero-Coupon YTM matches standard bond math).
    Returns:
        (dirty_price, clean_price, accrued, macaulay_dur, modified_dur, convexity, dv01)
    """
    sched = schedule if schedule is not None else generate_cash_flow_schedule(term, calendar)
    fut = remaining_cash_flows(sched, settlement_date)
    accrued = compute_accrued_interest(term, settlement_date, sched, calendar)
    if not fut:
        return DZERO, DZERO, accrued, DZERO, DZERO, DZERO, DZERO

    m = Decimal(max(term.frequency, 1))
    one_plus_y_m = DONE + (ytm / m)
    if one_plus_y_m <= DZERO:
        raise ValueError(f"Invalid YTM {ytm} causes non-positive compounding factor")

    ln_base = one_plus_y_m.ln()
    tf_pairs = _time_to_cashflows(term, settlement_date, fut)

    dirty = DZERO
    weighted_t = DZERO
    weighted_t_convex = DZERO

    for t, cf_amt in tf_pairs:
        exponent = -m * t
        df = (exponent * ln_base).exp()
        pv = cf_amt * df
        dirty += pv
        weighted_t += t * pv
        weighted_t_convex += t * (t + DONE / m) * pv

    clean = dirty - accrued
    if dirty <= DZERO:
        return dirty, clean, accrued, DZERO, DZERO, DZERO, DZERO

    mac_dur = weighted_t / dirty
    mod_dur = mac_dur / one_plus_y_m
    convexity = weighted_t_convex / (dirty * one_plus_y_m * one_plus_y_m)
    # DV01: dollar value of 1 bp (0.0001) increase in YTM (positive magnitude)
    dv01 = mod_dur * dirty / D_TEN_THOUSAND
    return dirty, clean, accrued, mac_dur, mod_dur, convexity, dv01


def solve_ytm_decimal(
    term: BondTermSheet,
    settlement_date: date,
    target_dirty_price: Decimal,
    schedule: Sequence[CashFlow] | None = None,
    calendar: HolidayCalendar | None = None,
    tol: Decimal = Decimal("1e-13"),
) -> Decimal:
    """Safeguarded Newton-Raphson + bisection YTM solver to 1e-13 price precision."""
    if target_dirty_price <= DZERO:
        raise ValueError("target_dirty_price must be positive")

    sched = schedule if schedule is not None else generate_cash_flow_schedule(term, calendar)
    fut = remaining_cash_flows(sched, settlement_date)
    if not fut:
        raise ValueError("No future cash flows after settlement_date")

    m = Decimal(max(term.frequency, 1))
    tf_pairs = _time_to_cashflows(term, settlement_date, fut)

    def eval_f_and_df(y: Decimal) -> tuple[Decimal, Decimal]:
        base = DONE + y / m
        ln_base = base.ln()
        pv_sum = DZERO
        dpv_dy = DZERO
        for t, cf_amt in tf_pairs:
            df = (-m * t * ln_base).exp()
            pv = cf_amt * df
            pv_sum += pv
            dpv_dy -= (t / base) * pv
        return pv_sum - target_dirty_price, dpv_dy

    lo = max(Decimal("-0.95") * m + Decimal("0.01"), Decimal("-0.25"))
    hi = Decimal("2.50")

    f_lo, _ = eval_f_and_df(lo)
    f_hi, _ = eval_f_and_df(hi)
    while f_lo < DZERO and lo > Decimal("-0.99") * m:
        lo = (lo - m) / D_TWO
        f_lo, _ = eval_f_and_df(lo)
    while f_hi > DZERO and hi < Decimal("20.0"):
        hi *= D_TWO
        f_hi, _ = eval_f_and_df(hi)

    y = max(min(term.coupon_rate, hi - Decimal("0.001")), lo + Decimal("0.001"))

    for _ in range(100):
        f_val, df_val = eval_f_and_df(y)
        if abs(f_val) <= tol or (hi - lo) <= tol:
            return y

        if f_val > DZERO:
            lo = y
        else:
            hi = y

        newton_y = y - (f_val / df_val) if df_val != DZERO else (lo + hi) / D_TWO
        if lo < newton_y < hi:
            y = newton_y
        else:
            y = (lo + hi) / D_TWO

    return y


def price_on_zero_curve(
    term: BondTermSheet,
    settlement_date: date,
    curve: ZeroCurve,
    z_spread_bps: Decimal | None = None,
    schedule: Sequence[CashFlow] | None = None,
    calendar: HolidayCalendar | None = None,
) -> tuple[Decimal, Decimal]:
    """Discount contractual cash flows against continuous ZeroCurve + Z-spread."""
    sched = schedule if schedule is not None else generate_cash_flow_schedule(term, calendar)
    fut = remaining_cash_flows(sched, settlement_date)
    accrued = compute_accrued_interest(term, settlement_date, sched, calendar)
    spread = float((z_spread_bps if z_spread_bps is not None else term.z_spread_bps) / D_TEN_THOUSAND)
    tf_pairs = _time_to_cashflows(term, settlement_date, fut)

    dirty = DZERO
    for t, cf_amt in tf_pairs:
        df = Decimal(str(curve.discount_factor(float(t), spread=spread)))
        dirty += cf_amt * df
    return dirty, dirty - accrued


def solve_z_spread_bps(
    term: BondTermSheet,
    settlement_date: date,
    curve: ZeroCurve,
    target_dirty_price: Decimal,
    schedule: Sequence[CashFlow] | None = None,
    calendar: HolidayCalendar | None = None,
) -> Decimal:
    """Solve constant Z-spread (bps) over ZeroCurve matching target_dirty_price."""
    sched = schedule if schedule is not None else generate_cash_flow_schedule(term, calendar)
    lo, hi = Decimal("-2000"), Decimal("5000")
    for _ in range(80):
        mid = (lo + hi) / D_TWO
        p_mid, _ = price_on_zero_curve(term, settlement_date, curve, mid, sched, calendar)
        diff = p_mid - target_dirty_price
        if abs(diff) < Decimal("1e-11") or (hi - lo) < Decimal("1e-8"):
            return mid
        if diff > DZERO:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / D_TWO


def value_bond_exact(
    term: BondTermSheet,
    settlement_date: date,
    curve: ZeroCurve | None = None,
    calendar: HolidayCalendar | None = None,
) -> BondValuationResult:
    """Full exact valuation combining YTM pricing/risk and optional ZeroCurve Z-spread."""
    sched = generate_cash_flow_schedule(term, calendar)
    fut = remaining_cash_flows(sched, settlement_date)

    curve_dirty = None
    curve_clean = None
    implied_z = None

    if curve is not None:
        curve_dirty, curve_clean = price_on_zero_curve(
            term, settlement_date, curve, term.z_spread_bps, sched, calendar
        )

    if term.market_ytm is not None:
        ytm = term.market_ytm
        dirty, clean, accrued, mac_d, mod_d, conv, dv01 = price_from_ytm_decimal(
            term, settlement_date, ytm, sched, calendar
        )
        if curve is not None:
            implied_z = solve_z_spread_bps(
                term, settlement_date, curve, dirty, sched, calendar
            )
    elif curve is not None and curve_dirty is not None and curve_dirty > DZERO:
        ytm = solve_ytm_decimal(term, settlement_date, curve_dirty, sched, calendar)
        dirty, clean, accrued, mac_d, mod_d, conv, dv01 = price_from_ytm_decimal(
            term, settlement_date, ytm, sched, calendar
        )
        implied_z = term.z_spread_bps
    else:
        ytm = term.coupon_rate
        dirty, clean, accrued, mac_d, mod_d, conv, dv01 = price_from_ytm_decimal(
            term, settlement_date, ytm, sched, calendar
        )

    return BondValuationResult(
        bond_id=term.bond_id,
        settlement_date=settlement_date,
        dirty_price=dirty,
        clean_price=clean,
        accrued_interest=accrued,
        ytm=ytm,
        macaulay_duration=mac_d,
        modified_duration=mod_d,
        convexity=conv,
        dv01=dv01,
        curve_dirty_price=curve_dirty,
        curve_clean_price=curve_clean,
        implied_z_spread_bps=implied_z,
        remaining_cash_flows=len(fut),
    )
