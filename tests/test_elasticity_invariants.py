"""Invariant tests for price elasticity of demand and primary auction clearing."""

import unittest

from src.elasticity import (
    AuctionMechanism,
    InvestorBid,
    clear_primary_auction,
    evaluate_isoelastic_demand,
    evaluate_logistic_demand_curve,
    find_optimal_clearing_price_logistic,
)


class TestElasticityInvariants(unittest.TestCase):
    def test_isoelastic_monotonicity_and_point_elasticity(self) -> None:
        prices = [96.0, 98.0, 100.0, 102.0, 104.0]
        pts = [
            evaluate_isoelastic_demand(p, 100.0, 500.0, -2.2, modified_duration=4.5, ytm=0.075)
            for p in prices
        ]
        for i in range(len(pts) - 1):
            self.assertGreater(pts[i].quantity_demanded, pts[i + 1].quantity_demanded)
        # Finite-difference log-derivative check around P=100
        q_lo = pts[1].quantity_demanded
        q_hi = pts[3].quantity_demanded
        arc_ed = ((q_hi - q_lo) / (0.5 * (q_hi + q_lo))) / (
            (102.0 - 98.0) / (0.5 * (102.0 + 98.0))
        )
        self.assertAlmostEqual(arc_ed, -2.2, delta=0.02)

    def test_logistic_demand_and_unit_elastic_revenue_optimum(self) -> None:
        prices = [95.0, 98.0, 100.0, 102.0, 105.0]
        pts = evaluate_logistic_demand_curve(prices, q_max=1000.0, p_mid=100.0, steepness_beta=0.35)
        for i in range(len(pts) - 1):
            self.assertGreater(pts[i].quantity_demanded, pts[i + 1].quantity_demanded)
            self.assertLess(pts[i].point_price_elasticity, 0.0)

        p_clear, p_opt = find_optimal_clearing_price_logistic(
            issue_size=400.0, q_max=1000.0, p_mid=100.0, steepness_beta=0.35
        )
        opt_pt = evaluate_logistic_demand_curve([p_opt], 1000.0, 100.0, 0.35)[0]
        self.assertAlmostEqual(opt_pt.point_price_elasticity, -1.0, places=5)
        self.assertGreater(p_clear, 100.0)

    def test_auction_conservation_and_pro_rata_fairness(self) -> None:
        bids = [
            InvestorBid("InvA", 101.0, 100.0),
            InvestorBid("InvB", 100.5, 150.0),
            InvestorBid("InvC", 100.5, 150.0),
            InvestorBid("InvD", 99.5, 200.0),
        ]
        res = clear_primary_auction(bids, issue_size=250.0, face_value=100.0, mechanism=AuctionMechanism.UNIFORM_DUTCH)
        self.assertAlmostEqual(res.total_allocated, 250.0, places=9)
        self.assertEqual(res.clearing_price, 100.5)

        by_inv = {a.investor: a for a in res.allocations}
        self.assertAlmostEqual(by_inv["InvA"].allocated_quantity, 100.0)
        # InvB and InvC tie at cutoff 100.5 -> equal 50% pro-rata fill (75 each)
        self.assertAlmostEqual(by_inv["InvB"].allocated_quantity, 75.0)
        self.assertAlmostEqual(by_inv["InvC"].allocated_quantity, 75.0)
        self.assertAlmostEqual(by_inv["InvD"].allocated_quantity, 0.0)

        for a in res.allocations:
            self.assertGreaterEqual(a.allocated_quantity, 0.0)
            self.assertLessEqual(a.allocated_quantity, a.requested_quantity + 1e-9)
            self.assertEqual(a.execution_price, res.clearing_price)

        # Discriminatory proceeds must be >= Uniform Dutch proceeds on same cleared bids
        disc = clear_primary_auction(bids, issue_size=250.0, face_value=100.0, mechanism=AuctionMechanism.DISCRIMINATORY)
        self.assertGreaterEqual(disc.total_proceeds, res.total_proceeds)


if __name__ == "__main__":
    unittest.main()
