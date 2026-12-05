"""Invariant tests for exact Decimal pricing, YTM round-trips, Greeks, and curve bootstrapping."""

from datetime import date
from decimal import Decimal
import unittest

from src.curve import CurveInterpolation, ParInstrument, ZeroCurve
from src.daycount import BusinessDayConvention, DayCountConvention
from src.pricer_exact import (
    price_from_ytm_decimal,
    price_on_zero_curve,
    solve_ytm_decimal,
    solve_z_spread_bps,
)
from src.schedule import BondTermSheet, CouponType


class TestPricingInvariants(unittest.TestCase):
    def setUp(self) -> None:
        self.term = BondTermSheet(
            bond_id="PAR-TEST",
            name="Par Test Bond",
            face_value=Decimal("100"),
            coupon_rate=Decimal("0.08"),
            issue_date=date(2025, 1, 15),
            maturity_date=date(2030, 1, 15),
            frequency=2,
            day_count=DayCountConvention.THIRTY_360_US,
            business_day_convention=BusinessDayConvention.UNADJUSTED,
        )

    def test_dirty_equals_clean_plus_accrued(self) -> None:
        settle = date(2026, 10, 10)
        dirty, clean, accrued, *_ = price_from_ytm_decimal(self.term, settle, Decimal("0.0725"))
        self.assertEqual(dirty, clean + accrued)
        self.assertGreater(accrued, Decimal("0"))

    def test_par_bond_identity_on_coupon_date(self) -> None:
        settle = date(2026, 1, 15)
        dirty, clean, accrued, *_ = price_from_ytm_decimal(self.term, settle, Decimal("0.08"))
        self.assertEqual(accrued, Decimal("0"))
        self.assertAlmostEqual(float(clean), 100.0, places=12)
        self.assertAlmostEqual(float(dirty), 100.0, places=12)

    def test_monotonicity_and_positive_convexity(self) -> None:
        settle = date(2026, 12, 7)
        yields = [Decimal("-0.01"), Decimal("0.02"), Decimal("0.07"), Decimal("0.15"), Decimal("0.35")]
        prices = []
        for y in yields:
            d, _, _, mac, mod, conv, dv01 = price_from_ytm_decimal(self.term, settle, y)
            prices.append(d)
            self.assertGreater(mac, Decimal("0"))
            self.assertGreater(mod, Decimal("0"))
            self.assertGreater(conv, Decimal("0"))
            self.assertGreater(dv01, Decimal("0"))
        for i in range(len(prices) - 1):
            self.assertGreater(prices[i], prices[i + 1])

    def test_ytm_round_trip_extreme_yields(self) -> None:
        settle = date(2026, 12, 7)
        for y_true in (Decimal("-0.02"), Decimal("0.0"), Decimal("0.08125"), Decimal("0.45")):
            d_true, *_ = price_from_ytm_decimal(self.term, settle, y_true)
            y_solved = solve_ytm_decimal(self.term, settle, d_true)
            self.assertAlmostEqual(float(y_solved), float(y_true), places=11)

    def test_dv01_and_taylor_convexity_parity(self) -> None:
        settle = date(2026, 12, 7)
        y0 = Decimal("0.075")
        dy = Decimal("0.0001")  # 1 bp
        p0, _, _, _, mod, conv, dv01 = price_from_ytm_decimal(self.term, settle, y0)
        p_up, *_ = price_from_ytm_decimal(self.term, settle, y0 + dy)
        p_dn, *_ = price_from_ytm_decimal(self.term, settle, y0 - dy)

        fd_dv01 = (p_dn - p_up) / Decimal("2")
        self.assertAlmostEqual(float(dv01), float(fd_dv01), places=6)

        # 50 bps shock Taylor approximation check
        big_dy = Decimal("0.005")
        p_shock, *_ = price_from_ytm_decimal(self.term, settle, y0 + big_dy)
        actual_dp = p_shock - p0
        taylor_dp = (-mod * p0 * big_dy) + (Decimal("0.5") * conv * p0 * big_dy * big_dy)
        self.assertAlmostEqual(float(actual_dp), float(taylor_dp), places=3)

    def test_zero_curve_bootstrap_reprices_par_instruments(self) -> None:
        insts = [
            ParInstrument(0.25, 0.062, frequency=0),
            ParInstrument(0.50, 0.064, frequency=0),
            ParInstrument(1.0, 0.066, frequency=2),
            ParInstrument(2.0, 0.068, frequency=2),
            ParInstrument(5.0, 0.071, frequency=2),
            ParInstrument(10.0, 0.073, frequency=2),
        ]
        curve = ZeroCurve.bootstrap_from_par_instruments(insts, CurveInterpolation.LOG_LINEAR_DF)
        # Verify Discount Factor monotonicity (no negative forward arbitrage)
        dfs = [curve.discount_factor(t) for t in (0.1, 0.5, 1.0, 2.0, 5.0, 10.0)]
        for i in range(len(dfs) - 1):
            self.assertGreater(dfs[i], dfs[i + 1])

        # Verify each par coupon instrument reprices to 1.0
        for inst in insts:
            if inst.frequency == 0:
                df = curve.discount_factor(inst.tenor_years)
                self.assertAlmostEqual(df * (1.0 + inst.par_rate * inst.tenor_years), 1.0, places=10)
            else:
                n = round(inst.tenor_years * inst.frequency)
                pv = sum(
                    (inst.par_rate / inst.frequency + (1.0 if k == n else 0.0))
                    * curve.discount_factor(k / inst.frequency)
                    for k in range(1, n + 1)
                )
                self.assertAlmostEqual(pv, 1.0, places=10)

        # Verify Z-spread round-trip
        settle = date(2026, 12, 7)
        target_p, _ = price_on_zero_curve(self.term, settle, curve, Decimal("125.5"))
        solved_z = solve_z_spread_bps(self.term, settle, curve, target_p)
        self.assertAlmostEqual(float(solved_z), 125.5, places=6)

    def test_zero_coupon_bond_pricing(self) -> None:
        zcb = BondTermSheet(
            bond_id="ZCB",
            name="ZCB",
            face_value=Decimal("100"),
            coupon_rate=Decimal("0"),
            issue_date=date(2025, 12, 7),
            maturity_date=date(2028, 12, 7),
            frequency=0,
            day_count=DayCountConvention.ACT_365F,
            coupon_type=CouponType.ZERO,
        )
        settle = date(2026, 12, 7)
        d, c, acc, mac, _, _, _ = price_from_ytm_decimal(zcb, settle, Decimal("0.08"))
        self.assertEqual(acc, Decimal("0"))
        self.assertEqual(d, c)
        self.assertAlmostEqual(float(mac), 2.002739726, places=4)


if __name__ == "__main__":
    unittest.main()
