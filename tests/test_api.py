"""End-to-end REST API & Dashboard verification tests."""

import unittest

from fastapi.testclient import TestClient

from src.api import app


class TestAPI(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.client = TestClient(app)

    def test_health_and_dashboard(self) -> None:
        r_health = self.client.get("/api/health")
        self.assertEqual(r_health.status_code, 200)
        self.assertEqual(r_health.json()["status"], "ok")

        r_home = self.client.get("/")
        self.assertEqual(r_home.status_code, 200)
        self.assertIn("Yubi High-Precision Bond Pricing", r_home.text)

    def test_sample_portfolio_and_custom_price(self) -> None:
        r_sample = self.client.get("/api/sample-portfolio")
        self.assertEqual(r_sample.status_code, 200)
        data = r_sample.json()
        self.assertGreaterEqual(len(data["bonds"]), 5)
        self.assertGreaterEqual(len(data["curve"]), 5)

        r_price = self.client.post(
            "/api/price",
            json={
                "face_value": 100.0,
                "coupon_rate": 0.08,
                "issue_date": "2025-01-15",
                "maturity_date": "2030-01-15",
                "settlement_date": "2026-01-15",
                "frequency": 2,
                "day_count": "30/360_US",
                "business_day_convention": "UNADJUSTED",
                "market_ytm": 0.08,
            },
        )
        self.assertEqual(r_price.status_code, 200)
        p = r_price.json()
        self.assertAlmostEqual(p["clean_price"], 100.0, places=5)
        self.assertGreater(len(p["schedule"]), 0)

    def test_elasticity_and_benchmark_endpoints(self) -> None:
        r_el = self.client.post(
            "/api/elasticity",
            json={
                "issue_size": 200.0,
                "face_value": 100.0,
                "mechanism": "UNIFORM_DUTCH",
                "reference_price": 100.0,
                "base_demand": 250.0,
                "elasticity_epsilon": -2.4,
                "bids": [
                    {"investor": "A", "limit_dirty_price": 101.0, "quantity": 120.0},
                    {"investor": "B", "limit_dirty_price": 100.2, "quantity": 150.0},
                ],
            },
        )
        self.assertEqual(r_el.status_code, 200)
        self.assertAlmostEqual(r_el.json()["total_allocated"], 200.0, places=4)

        r_bench = self.client.get("/api/benchmark?count=1000")
        self.assertEqual(r_bench.status_code, 200)
        b = r_bench.json()
        self.assertEqual(b["n_bonds"], 1000)
        self.assertGreater(b["throughput_bonds_per_sec"], 1000)


if __name__ == "__main__":
    unittest.main()
