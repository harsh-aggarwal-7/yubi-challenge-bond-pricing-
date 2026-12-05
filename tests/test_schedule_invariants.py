"""Invariant tests for cash-flow schedule generation, stubs, EOM, and accrued interest."""

from datetime import date
from decimal import Decimal
import unittest

from src.daycount import BusinessDayConvention, DayCountConvention, HolidayCalendar
from src.schedule import (
    AmortizationEntry,
    BondTermSheet,
    CouponType,
    StubConvention,
    compute_accrued_interest,
    generate_cash_flow_schedule,
)


class TestScheduleInvariants(unittest.TestCase):
    def test_principal_conservation_amortizing_and_fixed(self) -> None:
        amort = BondTermSheet(
            bond_id="AMORT",
            name="Amortizing",
            face_value=Decimal("1000"),
            coupon_rate=Decimal("0.085"),
            issue_date=date(2026, 1, 15),
            maturity_date=date(2029, 1, 15),
            frequency=4,
            coupon_type=CouponType.AMORTIZING,
            amortization_schedule=(
                AmortizationEntry(date(2027, 7, 15), Decimal("0.20")),
                AmortizationEntry(date(2028, 1, 15), Decimal("0.20")),
                AmortizationEntry(date(2028, 7, 15), Decimal("0.20")),
                AmortizationEntry(date(2029, 1, 15), Decimal("0.40")),
            ),
        )
        sched = generate_cash_flow_schedule(amort)
        total_principal = sum((cf.principal_amount for cf in sched), Decimal("0"))
        self.assertEqual(total_principal, Decimal("1000"))

        # Decreasing notional implies decreasing coupon amounts on constant rate
        coupons = [cf.coupon_amount for cf in sched]
        self.assertGreater(coupons[0], coupons[-1])

    def test_eom_preservation_across_leap_february(self) -> None:
        term = BondTermSheet(
            bond_id="EOM-TEST",
            name="EOM",
            face_value=Decimal("100"),
            coupon_rate=Decimal("0.06"),
            issue_date=date(2024, 2, 29),
            maturity_date=date(2026, 8, 31),
            frequency=2,
            business_day_convention=BusinessDayConvention.UNADJUSTED,
        )
        sched = generate_cash_flow_schedule(term)
        accrual_ends = [cf.accrual_end for cf in sched]
        self.assertEqual(
            accrual_ends,
            [
                date(2024, 8, 31),
                date(2025, 2, 28),
                date(2025, 8, 31),
                date(2026, 2, 28),
                date(2026, 8, 31),
            ],
        )

    def test_short_vs_long_front_stub(self) -> None:
        short_stub = BondTermSheet(
            bond_id="SF",
            name="SF",
            face_value=Decimal("100"),
            coupon_rate=Decimal("0.08"),
            issue_date=date(2026, 3, 1),
            maturity_date=date(2028, 1, 15),
            frequency=2,
            stub_convention=StubConvention.SHORT_FRONT,
        )
        long_stub = BondTermSheet(
            bond_id="LF",
            name="LF",
            face_value=Decimal("100"),
            coupon_rate=Decimal("0.08"),
            issue_date=date(2026, 3, 1),
            maturity_date=date(2028, 1, 15),
            frequency=2,
            stub_convention=StubConvention.LONG_FRONT,
        )
        s_sched = generate_cash_flow_schedule(short_stub)
        l_sched = generate_cash_flow_schedule(long_stub)
        self.assertEqual(len(s_sched), 4)
        self.assertEqual(len(l_sched), 3)
        self.assertGreater(l_sched[0].coupon_amount, s_sched[0].coupon_amount)

    def test_accrued_interest_monotonicity_and_boundaries(self) -> None:
        term = BondTermSheet(
            bond_id="ACC",
            name="ACC",
            face_value=Decimal("100"),
            coupon_rate=Decimal("0.08"),
            issue_date=date(2026, 1, 1),
            maturity_date=date(2028, 1, 1),
            frequency=2,
            day_count=DayCountConvention.ACT_365F,
        )
        cal = HolidayCalendar()
        sched = generate_cash_flow_schedule(term, cal)
        self.assertEqual(compute_accrued_interest(term, date(2026, 1, 1), sched, cal), Decimal("0"))
        self.assertEqual(compute_accrued_interest(term, date(2026, 7, 1), sched, cal), Decimal("0"))
        a1 = compute_accrued_interest(term, date(2026, 3, 1), sched, cal)
        a2 = compute_accrued_interest(term, date(2026, 5, 1), sched, cal)
        self.assertGreater(a2, a1)
        self.assertLess(a2, sched[0].coupon_amount)


if __name__ == "__main__":
    unittest.main()
