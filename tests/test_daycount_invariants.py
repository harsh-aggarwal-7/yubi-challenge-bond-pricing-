"""Invariant tests for day-count fractions and business-day calendars."""

from datetime import date
from decimal import Decimal
import unittest

from src.daycount import (
    BusinessDayConvention,
    DayCountConvention,
    HolidayCalendar,
    year_fraction_decimal,
)


class TestDayCountInvariants(unittest.TestCase):
    def test_zero_and_antisymmetry_all_conventions(self) -> None:
        d1 = date(2024, 2, 29)
        d2 = date(2026, 8, 31)
        for conv in DayCountConvention:
            self.assertEqual(year_fraction_decimal(d1, d1, conv), Decimal("0"))
            fwd = year_fraction_decimal(d1, d2, conv)
            rev = year_fraction_decimal(d2, d1, conv)
            self.assertEqual(fwd, -rev, msg=f"Anti-symmetry failed for {conv}")
            self.assertGreater(fwd, Decimal("0"))

    def test_additivity_across_leap_boundary(self) -> None:
        a = date(2023, 11, 15)
        b = date(2024, 2, 29)
        c = date(2025, 3, 10)
        for conv in (
            DayCountConvention.ACT_360,
            DayCountConvention.ACT_365F,
            DayCountConvention.ACT_ACT_ISDA,
        ):
            left = year_fraction_decimal(a, b, conv) + year_fraction_decimal(b, c, conv)
            right = year_fraction_decimal(a, c, conv)
            self.assertAlmostEqual(float(left), float(right), places=14)

    def test_act_act_isda_full_leap_and_non_leap_years(self) -> None:
        self.assertEqual(
            year_fraction_decimal(date(2024, 1, 1), date(2025, 1, 1), DayCountConvention.ACT_ACT_ISDA),
            Decimal("1"),
        )
        self.assertEqual(
            year_fraction_decimal(date(2025, 1, 1), date(2026, 1, 1), DayCountConvention.ACT_ACT_ISDA),
            Decimal("1"),
        )

    def test_thirty_360_variants(self) -> None:
        self.assertEqual(
            year_fraction_decimal(date(2026, 1, 31), date(2026, 7, 31), DayCountConvention.THIRTY_360_US),
            Decimal("0.5"),
        )
        self.assertEqual(
            year_fraction_decimal(date(2026, 1, 31), date(2026, 7, 31), DayCountConvention.THIRTY_E_360),
            Decimal("0.5"),
        )

    def test_modified_following_never_crosses_month(self) -> None:
        # 2026-10-31 is Saturday; Following is Nov 2, Modified Following must roll back to Oct 30 (Friday)
        cal = HolidayCalendar()
        d = date(2026, 10, 31)
        adj = cal.adjust(d, BusinessDayConvention.MODIFIED_FOLLOWING)
        self.assertEqual(adj, date(2026, 10, 30))
        self.assertTrue(cal.is_business_day(adj))

        # Custom holiday on Friday Oct 30 pushes Modified Following to Thursday Oct 29
        cal_hol = HolidayCalendar.from_iterable(["2026-10-30"])
        self.assertEqual(
            cal_hol.adjust(d, BusinessDayConvention.MODIFIED_FOLLOWING),
            date(2026, 10, 29),
        )

    def test_act_act_icma_zero_coupon_multi_year_period(self) -> None:
        # Zero-coupon bond with frequency=0 must not divide by total multi-year span
        yf = year_fraction_decimal(
            date(2026, 12, 7),
            date(2028, 12, 1),
            DayCountConvention.ACT_ACT_ICMA,
            ref_start=date(2025, 12, 1),
            ref_end=date(2028, 12, 1),
            frequency=0,
        )
        self.assertGreater(float(yf), 1.95)
        self.assertLess(float(yf), 2.02)


if __name__ == "__main__":
    unittest.main()
