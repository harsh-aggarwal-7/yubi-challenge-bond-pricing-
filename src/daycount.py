"""Exact day-count conventions and business-day calendar adjustments."""

from __future__ import annotations

import calendar
from dataclasses import dataclass, field
from datetime import date, timedelta
from decimal import Decimal, getcontext
from enum import Enum
from typing import Iterable

# 28-digit precision for deterministic financial reference calculations
getcontext().prec = 28

D360 = Decimal("360")
D365 = Decimal("365")
D366 = Decimal("366")
DZERO = Decimal("0")
DONE = Decimal("1")


class DayCountConvention(str, Enum):
    ACT_360 = "ACT/360"
    ACT_365F = "ACT/365F"
    ACT_ACT_ISDA = "ACT/ACT_ISDA"
    ACT_ACT_ICMA = "ACT/ACT_ICMA"
    THIRTY_360_US = "30/360_US"
    THIRTY_E_360 = "30E/360"


class BusinessDayConvention(str, Enum):
    UNADJUSTED = "UNADJUSTED"
    FOLLOWING = "FOLLOWING"
    MODIFIED_FOLLOWING = "MODIFIED_FOLLOWING"
    PRECEDING = "PRECEDING"


def is_leap_year(year: int) -> bool:
    return calendar.isleap(year)


def is_end_of_month(d: date) -> bool:
    return d.day == calendar.monthrange(d.year, d.month)[1]


def add_months(d: date, months: int, preserve_eom: bool = True) -> date:
    """Add calendar months deterministically while optionally preserving EOM."""
    total_months = (d.year * 12 + (d.month - 1)) + months
    target_year = total_months // 12
    target_month = (total_months % 12) + 1
    last_day = calendar.monthrange(target_year, target_month)[1]
    if preserve_eom and is_end_of_month(d):
        target_day = last_day
    else:
        target_day = min(d.day, last_day)
    return date(target_year, target_month, target_day)


@dataclass(frozen=True)
class HolidayCalendar:
    """Immutable business-day calendar with weekend + custom holiday exclusion."""

    holidays: frozenset[date] = field(default_factory=frozenset)

    @classmethod
    def from_iterable(cls, dates: Iterable[date | str] | None) -> HolidayCalendar:
        if not dates:
            return cls()
        parsed = frozenset(
            d if isinstance(d, date) else date.fromisoformat(d) for d in dates
        )
        return cls(holidays=parsed)

    def is_business_day(self, d: date) -> bool:
        return d.weekday() < 5 and d not in self.holidays

    def adjust(self, d: date, convention: BusinessDayConvention) -> date:
        if convention == BusinessDayConvention.UNADJUSTED or self.is_business_day(d):
            return d

        if convention == BusinessDayConvention.FOLLOWING:
            cur = d
            while not self.is_business_day(cur):
                cur += timedelta(days=1)
            return cur

        if convention == BusinessDayConvention.PRECEDING:
            cur = d
            while not self.is_business_day(cur):
                cur -= timedelta(days=1)
            return cur

        if convention == BusinessDayConvention.MODIFIED_FOLLOWING:
            cur = d
            while not self.is_business_day(cur):
                cur += timedelta(days=1)
            if cur.month != d.month:
                cur = d
                while not self.is_business_day(cur):
                    cur -= timedelta(days=1)
            return cur

        raise ValueError(f"Unsupported business-day convention: {convention}")


def _act_act_isda_decimal(d1: date, d2: date) -> Decimal:
    """Exact ISDA Actual/Actual split across calendar years (additive invariant)."""
    if d1 == d2:
        return DZERO
    total = DZERO
    cur = d1
    while cur.year < d2.year:
        year_end = date(cur.year + 1, 1, 1)
        denom = D366 if is_leap_year(cur.year) else D365
        total += Decimal((year_end - cur).days) / denom
        cur = year_end
    denom = D366 if is_leap_year(cur.year) else D365
    total += Decimal((d2 - cur).days) / denom
    return total


def _act_act_icma_decimal(
    d1: date,
    d2: date,
    ref_start: date | None,
    ref_end: date | None,
    frequency: int,
) -> Decimal:
    """ICMA Actual/Actual using single-period reference dates; multi-period walks notional periods."""
    if d1 == d2:
        return DZERO
    if frequency <= 0:
        return _act_act_isda_decimal(d1, d2)

    expected_period_days = 366 / frequency + 15
    if (
        ref_start is not None
        and ref_end is not None
        and ref_end > ref_start
        and (ref_end - ref_start).days <= expected_period_days
        and d1 >= ref_start
        and d2 <= ref_end
    ):
        ref_days = Decimal((ref_end - ref_start).days)
        return Decimal((d2 - d1).days) / (Decimal(frequency) * ref_days)

    # Multi-period ICMA: walk notional periods of length (12 // frequency) months
    months_step = 12 // frequency if 12 % frequency == 0 else 12
    eff_freq = frequency if 12 % frequency == 0 else 1
    total = DZERO
    cur_start = d1
    while cur_start < d2:
        cur_end = add_months(cur_start, months_step, preserve_eom=True)
        seg_end = min(cur_end, d2)
        ref_days = Decimal((cur_end - cur_start).days)
        total += Decimal((seg_end - cur_start).days) / (Decimal(eff_freq) * ref_days)
        cur_start = cur_end
    return total


def year_fraction_decimal(
    start_date: date,
    end_date: date,
    convention: DayCountConvention,
    ref_start: date | None = None,
    ref_end: date | None = None,
    frequency: int = 2,
) -> Decimal:
    """Compute exact year fraction in 28-digit Decimal precision.

    Satisfies anti-symmetry: yf(d2, d1) == -yf(d1, d2) and yf(d, d) == 0.
    """
    if start_date == end_date:
        return DZERO
    if end_date < start_date:
        return -year_fraction_decimal(
            end_date, start_date, convention, ref_start, ref_end, frequency
        )

    actual_days = Decimal((end_date - start_date).days)

    if convention == DayCountConvention.ACT_360:
        return actual_days / D360

    if convention == DayCountConvention.ACT_365F:
        return actual_days / D365

    if convention == DayCountConvention.ACT_ACT_ISDA:
        return _act_act_isda_decimal(start_date, end_date)

    if convention == DayCountConvention.ACT_ACT_ICMA:
        return _act_act_icma_decimal(start_date, end_date, ref_start, ref_end, frequency)

    if convention == DayCountConvention.THIRTY_360_US:
        d1 = 30 if start_date.day == 31 else start_date.day
        d2 = 30 if (end_date.day == 31 and d1 == 30) else end_date.day
        days_360 = (
            (end_date.year - start_date.year) * 360
            + (end_date.month - start_date.month) * 30
            + (d2 - d1)
        )
        return Decimal(days_360) / D360

    if convention == DayCountConvention.THIRTY_E_360:
        d1 = min(start_date.day, 30)
        d2 = min(end_date.day, 30)
        days_360 = (
            (end_date.year - start_date.year) * 360
            + (end_date.month - start_date.month) * 30
            + (d2 - d1)
        )
        return Decimal(days_360) / D360

    raise ValueError(f"Unsupported day-count convention: {convention}")


def year_fraction(
    start_date: date,
    end_date: date,
    convention: DayCountConvention,
    ref_start: date | None = None,
    ref_end: date | None = None,
    frequency: int = 2,
) -> float:
    """Float64 wrapper over exact Decimal year fraction."""
    return float(
        year_fraction_decimal(
            start_date, end_date, convention, ref_start, ref_end, frequency
        )
    )
