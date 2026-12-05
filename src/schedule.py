"""Deterministic fixed-income cash-flow schedule generator and term-sheet models."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal
from enum import Enum
from typing import Sequence

from src.daycount import (
    DZERO,
    BusinessDayConvention,
    DayCountConvention,
    HolidayCalendar,
    add_months,
    is_end_of_month,
    year_fraction_decimal,
)


class CouponType(str, Enum):
    FIXED = "FIXED"
    ZERO = "ZERO"
    STEP_UP = "STEP_UP"
    AMORTIZING = "AMORTIZING"
    FLOATING = "FLOATING"


class StubConvention(str, Enum):
    SHORT_FRONT = "SHORT_FRONT"
    LONG_FRONT = "LONG_FRONT"
    SHORT_BACK = "SHORT_BACK"
    LONG_BACK = "LONG_BACK"


@dataclass(frozen=True)
class StepRate:
    effective_date: date
    coupon_rate: Decimal


@dataclass(frozen=True)
class AmortizationEntry:
    payment_date: date
    principal_pct: Decimal


@dataclass(frozen=True)
class BondTermSheet:
    """Validated bond term-sheet specification."""

    bond_id: str
    name: str
    face_value: Decimal
    coupon_rate: Decimal
    issue_date: date
    maturity_date: date
    frequency: int = 2
    day_count: DayCountConvention = DayCountConvention.ACT_365F
    business_day_convention: BusinessDayConvention = (
        BusinessDayConvention.MODIFIED_FOLLOWING
    )
    stub_convention: StubConvention = StubConvention.SHORT_FRONT
    coupon_type: CouponType = CouponType.FIXED
    floating_spread: Decimal = DZERO
    z_spread_bps: Decimal = DZERO
    market_ytm: Decimal | None = None
    step_schedule: tuple[StepRate, ...] = field(default_factory=tuple)
    amortization_schedule: tuple[AmortizationEntry, ...] = field(default_factory=tuple)
    preserve_eom: bool = True

    def __post_init__(self) -> None:
        if self.face_value <= DZERO:
            raise ValueError(f"face_value must be positive, got {self.face_value}")
        if self.maturity_date <= self.issue_date:
            raise ValueError("maturity_date must be strictly after issue_date")
        if self.coupon_type == CouponType.ZERO and self.frequency != 0:
            object.__setattr__(self, "frequency", 0)
        if self.coupon_type != CouponType.ZERO and self.frequency not in (1, 2, 4, 12):
            if self.frequency != 0:
                raise ValueError(
                    f"frequency must be in {{0, 1, 2, 4, 12}}, got {self.frequency}"
                )
        total_amort = sum((a.principal_pct for a in self.amortization_schedule), DZERO)
        if total_amort > Decimal("1.0000000001"):
            raise ValueError(
                f"Amortization principal percentages exceed 1.0: {total_amort}"
            )

    @classmethod
    def from_dict(cls, raw: dict) -> BondTermSheet:
        steps = tuple(
            sorted(
                (
                    StepRate(
                        effective_date=date.fromisoformat(s["effective_date"]),
                        coupon_rate=Decimal(str(s["coupon_rate"])),
                    )
                    for s in raw.get("step_schedule", [])
                ),
                key=lambda x: x.effective_date,
            )
        )
        amorts = tuple(
            sorted(
                (
                    AmortizationEntry(
                        payment_date=date.fromisoformat(a["date"]),
                        principal_pct=Decimal(str(a["principal_pct"])),
                    )
                    for a in raw.get("amortization_schedule", [])
                ),
                key=lambda x: x.payment_date,
            )
        )
        mkt_ytm = raw.get("market_ytm")
        return cls(
            bond_id=str(raw["bond_id"]),
            name=str(raw.get("name", raw["bond_id"])),
            face_value=Decimal(str(raw["face_value"])),
            coupon_rate=Decimal(str(raw["coupon_rate"])),
            issue_date=date.fromisoformat(raw["issue_date"]),
            maturity_date=date.fromisoformat(raw["maturity_date"]),
            frequency=int(raw.get("frequency", 2)),
            day_count=DayCountConvention(raw.get("day_count", "ACT/365F")),
            business_day_convention=BusinessDayConvention(
                raw.get("business_day_convention", "MODIFIED_FOLLOWING")
            ),
            stub_convention=StubConvention(raw.get("stub_convention", "SHORT_FRONT")),
            coupon_type=CouponType(raw.get("coupon_type", "FIXED")),
            floating_spread=Decimal(str(raw.get("floating_spread", "0"))),
            z_spread_bps=Decimal(str(raw.get("z_spread_bps", "0"))),
            market_ytm=Decimal(str(mkt_ytm)) if mkt_ytm is not None else None,
            step_schedule=steps,
            amortization_schedule=amorts,
            preserve_eom=bool(raw.get("preserve_eom", True)),
        )


@dataclass(frozen=True)
class CashFlow:
    """Single contractual coupon + principal cash-flow event."""

    period_index: int
    accrual_start: date
    accrual_end: date
    payment_date: date
    notional_before: Decimal
    coupon_rate: Decimal
    accrual_factor: Decimal
    coupon_amount: Decimal
    principal_amount: Decimal
    total_amount: Decimal


def _build_unadjusted_dates(term: BondTermSheet) -> list[date]:
    """Generate unadjusted accrual boundary dates including issue & maturity."""
    if term.frequency == 0 or term.coupon_type == CouponType.ZERO:
        return [term.issue_date, term.maturity_date]

    step_months = 12 // term.frequency
    eom = term.preserve_eom and is_end_of_month(
        term.maturity_date
        if term.stub_convention in (StubConvention.SHORT_FRONT, StubConvention.LONG_FRONT)
        else term.issue_date
    )

    if term.stub_convention in (StubConvention.SHORT_FRONT, StubConvention.LONG_FRONT):
        dates = [term.maturity_date]
        k = 1
        while True:
            prev_d = add_months(term.maturity_date, -k * step_months, preserve_eom=eom)
            if prev_d <= term.issue_date:
                break
            dates.append(prev_d)
            k += 1
        dates.reverse()
        if dates[0] != term.issue_date:
            if (
                term.stub_convention == StubConvention.LONG_FRONT
                and len(dates) >= 2
            ):
                # Merge the short front stub into the next period
                dates = [term.issue_date] + dates[1:]
            else:
                dates = [term.issue_date] + dates
        return dates

    # Forward generation for SHORT_BACK / LONG_BACK
    dates = [term.issue_date]
    k = 1
    while True:
        next_d = add_months(term.issue_date, k * step_months, preserve_eom=eom)
        if next_d >= term.maturity_date:
            break
        dates.append(next_d)
        k += 1
    if dates[-1] != term.maturity_date:
        if term.stub_convention == StubConvention.LONG_BACK and len(dates) >= 2:
            dates[-1] = term.maturity_date
        else:
            dates.append(term.maturity_date)
    return dates


def _coupon_rate_for_period(term: BondTermSheet, accrual_start: date) -> Decimal:
    if term.coupon_type == CouponType.ZERO:
        return DZERO
    if term.coupon_type == CouponType.FLOATING:
        return term.coupon_rate + term.floating_spread
    if term.coupon_type == CouponType.STEP_UP and term.step_schedule:
        active = term.coupon_rate
        for step in term.step_schedule:
            if step.effective_date <= accrual_start:
                active = step.coupon_rate
        return active
    return term.coupon_rate


def _principal_redemption_for_period(
    term: BondTermSheet,
    accrual_start: date,
    accrual_end: date,
    is_last: bool,
    remaining_notional: Decimal,
) -> Decimal:
    if is_last:
        return remaining_notional
    if term.coupon_type != CouponType.AMORTIZING or not term.amortization_schedule:
        return DZERO

    redeemed = DZERO
    for entry in term.amortization_schedule:
        if accrual_start < entry.payment_date <= accrual_end:
            redeemed += term.face_value * entry.principal_pct
    return min(redeemed, remaining_notional)


def generate_cash_flow_schedule(
    term: BondTermSheet,
    calendar: HolidayCalendar | None = None,
) -> tuple[CashFlow, ...]:
    """Build the full contractual cash-flow schedule from issue to maturity."""
    cal = calendar or HolidayCalendar()
    boundaries = _build_unadjusted_dates(term)
    flows: list[CashFlow] = []
    remaining_notional = term.face_value
    n_periods = len(boundaries) - 1

    for idx in range(n_periods):
        a_start = boundaries[idx]
        a_end = boundaries[idx + 1]
        pay_date = cal.adjust(a_end, term.business_day_convention)
        rate = _coupon_rate_for_period(term, a_start)
        alpha = year_fraction_decimal(
            a_start,
            a_end,
            term.day_count,
            ref_start=a_start,
            ref_end=a_end,
            frequency=max(term.frequency, 1),
        )
        coupon_amt = remaining_notional * rate * alpha
        principal_amt = _principal_redemption_for_period(
            term, a_start, a_end, idx == (n_periods - 1), remaining_notional
        )
        flows.append(
            CashFlow(
                period_index=idx + 1,
                accrual_start=a_start,
                accrual_end=a_end,
                payment_date=pay_date,
                notional_before=remaining_notional,
                coupon_rate=rate,
                accrual_factor=alpha,
                coupon_amount=coupon_amt,
                principal_amount=principal_amt,
                total_amount=coupon_amt + principal_amt,
            )
        )
        remaining_notional -= principal_amt

    return tuple(flows)


def compute_accrued_interest(
    term: BondTermSheet,
    settlement_date: date,
    schedule: Sequence[CashFlow] | None = None,
    calendar: HolidayCalendar | None = None,
) -> Decimal:
    """Compute exact accrued interest as of settlement_date."""
    if term.coupon_type == CouponType.ZERO or settlement_date <= term.issue_date:
        return DZERO
    if settlement_date >= term.maturity_date:
        return DZERO

    flows = schedule if schedule is not None else generate_cash_flow_schedule(term, calendar)
    for cf in flows:
        if cf.accrual_start <= settlement_date < cf.accrual_end:
            accrued_alpha = year_fraction_decimal(
                cf.accrual_start,
                settlement_date,
                term.day_count,
                ref_start=cf.accrual_start,
                ref_end=cf.accrual_end,
                frequency=max(term.frequency, 1),
            )
            return cf.notional_before * cf.coupon_rate * accrued_alpha
    return DZERO


def remaining_cash_flows(
    schedule: Sequence[CashFlow],
    settlement_date: date,
) -> tuple[CashFlow, ...]:
    """Filter schedule to cash flows strictly after settlement_date."""
    return tuple(cf for cf in schedule if cf.payment_date > settlement_date)
