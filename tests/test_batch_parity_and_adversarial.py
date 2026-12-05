"""Dual-engine numerical parity and randomized adversarial generalization tests."""

from datetime import date, timedelta
from decimal import Decimal
import random
import unittest

import numpy as np

from src.daycount import BusinessDayConvention, DayCountConvention, HolidayCalendar
from src.pricer_batch import (
    pack_bonds_to_soa,
    price_batch_soa,
    solve_batch_ytm_soa,
    warmup_kernels,
)
from src.pricer_exact import price_from_ytm_decimal, solve_ytm_decimal
from src.schedule import BondTermSheet, CouponType, StubConvention


class TestBatchParityAndAdversarial(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        warmup_kernels()

    def test_randomized_adversarial_dual_engine_parity(self) -> None:
        """Verify Numba float64 batch engine matches 28-digit Decimal across 80 random bonds."""
        rng = random.Random(20261205)
        val_date = date(2026, 12, 7)
        cal = HolidayCalendar.from_iterable(["2026-12-25", "2027-01-26", "2028-02-29"])
        dcs = list(DayCountConvention)
        bdcs = list(BusinessDayConvention)
        stubs = list(StubConvention)

        terms: list[BondTermSheet] = []
        for i in range(80):
            issue = val_date - timedelta(days=rng.randint(1, 1500))
            maturity = val_date + timedelta(days=rng.randint(30, 3650))
            freq = rng.choice([0, 1, 2, 4, 12])
            ctype = CouponType.ZERO if freq == 0 else CouponType.FIXED
            cpn = Decimal("0") if ctype == CouponType.ZERO else Decimal(f"{rng.uniform(0.0, 0.16):.4f}")
            ytm = Decimal(f"{rng.uniform(-0.015, 0.25):.5f}")
            terms.append(
                BondTermSheet(
                    bond_id=f"ADV-{i:03d}",
                    name=f"Adversarial {i}",
                    face_value=Decimal(rng.choice(["100", "1000", "50000"])),
                    coupon_rate=cpn,
                    issue_date=issue,
                    maturity_date=maturity,
                    frequency=freq,
                    day_count=rng.choice(dcs),
                    business_day_convention=rng.choice(bdcs),
                    stub_convention=rng.choice(stubs),
                    coupon_type=ctype,
                    market_ytm=ytm,
                )
            )

        batch = pack_bonds_to_soa(terms, val_date, cal)
        out1 = price_batch_soa(batch)
        out2 = price_batch_soa(batch)

        # Bit-exact determinism across invocations
        np.testing.assert_array_equal(out1.dirty_prices, out2.dirty_prices)
        np.testing.assert_array_equal(out1.modified_durations, out2.modified_durations)

        # Solve YTM back from dirty prices using perturbed initial guesses
        solved_ytms = solve_batch_ytm_soa(batch, out1.dirty_prices, batch.ytms * 0.7 + 0.02)

        for idx, term in enumerate(terms):
            d_ex, c_ex, acc_ex, mac_ex, mod_ex, conv_ex, dv01_ex = price_from_ytm_decimal(
                term, val_date, term.market_ytm, calendar=cal
            )
            rel_err = abs(out1.dirty_prices[idx] - float(d_ex)) / max(abs(float(d_ex)), 1e-12)
            self.assertLess(rel_err, 1e-10, msg=f"Dirty parity failed for {term.bond_id}")
            self.assertAlmostEqual(out1.clean_prices[idx], float(c_ex), delta=float(term.face_value) * 1e-10)
            self.assertAlmostEqual(out1.modified_durations[idx], float(mod_ex), places=8)
            self.assertAlmostEqual(out1.convexities[idx], float(conv_ex), places=7)
            self.assertAlmostEqual(out1.dv01s[idx], float(dv01_ex), places=7)

            y_ex = solve_ytm_decimal(term, val_date, d_ex, calendar=cal)
            self.assertAlmostEqual(float(solved_ytms[idx]), float(y_ex), places=9)


if __name__ == "__main__":
    unittest.main()
