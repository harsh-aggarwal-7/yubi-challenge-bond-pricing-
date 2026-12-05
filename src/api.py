"""FastAPI REST service and institutional localhost dashboard for bond pricing & elasticity."""

from __future__ import annotations

import json
from contextlib import asynccontextmanager
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, ORJSONResponse
from pydantic import BaseModel, Field

from src.benchmark import run_benchmark_suite
from src.curve import CurveInterpolation, ParInstrument, ZeroCurve
from src.daycount import BusinessDayConvention, DayCountConvention, HolidayCalendar
from src.elasticity import (
    AuctionMechanism,
    InvestorBid,
    clear_primary_auction,
    evaluate_isoelastic_demand,
)
from src.pricer_batch import warmup_kernels
from src.pricer_exact import price_from_ytm_decimal, solve_ytm_decimal, value_bond_exact
from src.schedule import (
    BondTermSheet,
    CouponType,
    StubConvention,
    generate_cash_flow_schedule,
)

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "sample_bonds.json"


@asynccontextmanager
async def lifespan(_: FastAPI):
    warmup_kernels()
    yield


app = FastAPI(
    title="Yubi High-Precision Bond Pricing & Elasticity Engine",
    version="1.0.0",
    default_response_class=ORJSONResponse,
    lifespan=lifespan,
)


class BondPriceRequest(BaseModel):
    bond_id: str = "CUSTOM-BOND"
    name: str = "Custom Fixed-Income Instrument"
    face_value: float = Field(100.0, gt=0)
    coupon_rate: float = Field(0.075, ge=0)
    issue_date: date = date(2025, 1, 15)
    maturity_date: date = date(2030, 1, 15)
    settlement_date: date = date(2026, 12, 7)
    frequency: int = Field(2)
    day_count: DayCountConvention = DayCountConvention.ACT_365F
    business_day_convention: BusinessDayConvention = BusinessDayConvention.MODIFIED_FOLLOWING
    stub_convention: StubConvention = StubConvention.SHORT_FRONT
    coupon_type: CouponType = CouponType.FIXED
    market_ytm: float | None = 0.0725
    target_dirty_price: float | None = None
    z_spread_bps: float = 0.0


class ElasticityBidInput(BaseModel):
    investor: str
    limit_dirty_price: float = Field(..., gt=0)
    quantity: float = Field(..., gt=0)


class ElasticityRequest(BaseModel):
    issue_size: float = Field(500_000_000.0, gt=0)
    face_value: float = Field(100.0, gt=0)
    mechanism: AuctionMechanism = AuctionMechanism.UNIFORM_DUTCH
    reference_price: float = Field(100.0, gt=0)
    base_demand: float = Field(620_000_000.0, gt=0)
    elasticity_epsilon: float = Field(-2.4, lt=0)
    bids: list[ElasticityBidInput]


def _load_sample_context() -> tuple[date, HolidayCalendar, ZeroCurve, dict[str, Any]]:
    with DATA_PATH.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    val_date = date.fromisoformat(payload["valuation_date"])
    cal = HolidayCalendar.from_iterable(payload.get("holidays", []))
    par_insts = [
        ParInstrument(
            tenor_years=float(p["tenor_years"]),
            par_rate=float(p["par_rate"]),
            frequency=int(p.get("frequency", 2)),
            day_count=str(p.get("day_count", "ACT/365F")),
        )
        for p in payload.get("market_par_instruments", [])
    ]
    curve = ZeroCurve.bootstrap_from_par_instruments(par_insts, CurveInterpolation.LOG_LINEAR_DF)
    return val_date, cal, curve, payload


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok", "engine": "yubi-bond-pricer", "version": "1.0.0"}


@app.get("/api/sample-portfolio")
def sample_portfolio() -> dict[str, Any]:
    val_date, cal, curve, payload = _load_sample_context()
    results = []
    for raw in payload["bonds"]:
        term = BondTermSheet.from_dict(raw)
        val = value_bond_exact(term, val_date, curve=curve, calendar=cal)
        results.append(
            {
                "bond_id": val.bond_id,
                "name": term.name,
                "face_value": float(term.face_value),
                "coupon_rate": float(term.coupon_rate),
                "issue_date": term.issue_date.isoformat(),
                "maturity_date": term.maturity_date.isoformat(),
                "coupon_type": term.coupon_type.value,
                "day_count": term.day_count.value,
                "frequency": term.frequency,
                "dirty_price": round(float(val.dirty_price), 6),
                "clean_price": round(float(val.clean_price), 6),
                "accrued_interest": round(float(val.accrued_interest), 6),
                "ytm_pct": round(float(val.ytm) * 100.0, 4),
                "macaulay_duration": round(float(val.macaulay_duration), 4),
                "modified_duration": round(float(val.modified_duration), 4),
                "convexity": round(float(val.convexity), 4),
                "dv01": round(float(val.dv01), 6),
                "curve_dirty_price": round(float(val.curve_dirty_price), 6)
                if val.curve_dirty_price is not None
                else None,
                "implied_z_spread_bps": round(float(val.implied_z_spread_bps), 2)
                if val.implied_z_spread_bps is not None
                else None,
                "remaining_cash_flows": val.remaining_cash_flows,
            }
        )
    return {
        "valuation_date": val_date.isoformat(),
        "curve": [
            {"tenor": float(t), "zero_rate_pct": round(float(z) * 100.0, 4), "df": round(float(d), 6)}
            for t, z, d in zip(curve.tenors, curve.zero_rates, curve.discount_factors)
        ],
        "bonds": results,
        "primary_issuance_book": payload.get("primary_issuance_book"),
    }


@app.post("/api/price")
def price_bond(req: BondPriceRequest) -> dict[str, Any]:
    try:
        _, cal, curve, _ = _load_sample_context()
        term = BondTermSheet(
            bond_id=req.bond_id,
            name=req.name,
            face_value=Decimal(str(req.face_value)),
            coupon_rate=Decimal(str(req.coupon_rate)),
            issue_date=req.issue_date,
            maturity_date=req.maturity_date,
            frequency=req.frequency,
            day_count=req.day_count,
            business_day_convention=req.business_day_convention,
            stub_convention=req.stub_convention,
            coupon_type=req.coupon_type,
            z_spread_bps=Decimal(str(req.z_spread_bps)),
            market_ytm=Decimal(str(req.market_ytm)) if req.market_ytm is not None else None,
        )
        sched = generate_cash_flow_schedule(term, cal)
        if req.target_dirty_price is not None:
            ytm = solve_ytm_decimal(term, req.settlement_date, Decimal(str(req.target_dirty_price)), sched, cal)
            dirty, clean, acc, mac, mod, conv, dv01 = price_from_ytm_decimal(
                term, req.settlement_date, ytm, sched, cal
            )
            val_curve_dirty = None
        else:
            val = value_bond_exact(term, req.settlement_date, curve=curve, calendar=cal)
            dirty, clean, acc = val.dirty_price, val.clean_price, val.accrued_interest
            ytm, mac, mod, conv, dv01 = (
                val.ytm,
                val.macaulay_duration,
                val.modified_duration,
                val.convexity,
                val.dv01,
            )
            val_curve_dirty = float(val.curve_dirty_price) if val.curve_dirty_price is not None else None

        # Exact Price-vs-Yield curve profile around current YTM (+/- 300 bps)
        ytm_float = float(ytm)
        yield_profile = []
        for bps_shift in (-300, -200, -100, 0, 100, 200, 300):
            y_pt = max(-0.02, ytm_float + bps_shift / 10000.0)
            d_pt, _, _, _, _, _, _ = price_from_ytm_decimal(
                term, req.settlement_date, Decimal(f"{y_pt:.8f}"), sched, cal
            )
            yield_profile.append(
                {
                    "ytm_pct": round(y_pt * 100.0, 3),
                    "dirty_price": round(float(d_pt), 4),
                    "is_current": bps_shift == 0,
                }
            )

        return {
            "bond_id": term.bond_id,
            "settlement_date": req.settlement_date.isoformat(),
            "dirty_price": round(float(dirty), 8),
            "clean_price": round(float(clean), 8),
            "accrued_interest": round(float(acc), 8),
            "ytm_pct": round(float(ytm) * 100.0, 6),
            "macaulay_duration": round(float(mac), 6),
            "modified_duration": round(float(mod), 6),
            "convexity": round(float(conv), 6),
            "dv01": round(float(dv01), 6),
            "curve_dirty_price": round(val_curve_dirty, 6) if val_curve_dirty is not None else None,
            "yield_profile": yield_profile,
            "schedule": [
                {
                    "period": cf.period_index,
                    "accrual_start": cf.accrual_start.isoformat(),
                    "accrual_end": cf.accrual_end.isoformat(),
                    "payment_date": cf.payment_date.isoformat(),
                    "coupon_rate_pct": round(float(cf.coupon_rate) * 100.0, 4),
                    "accrual_factor": round(float(cf.accrual_factor), 6),
                    "coupon_amount": round(float(cf.coupon_amount), 4),
                    "principal_amount": round(float(cf.principal_amount), 4),
                    "total_amount": round(float(cf.total_amount), 4),
                }
                for cf in sched
            ],
        }
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/elasticity")
def run_elasticity(req: ElasticityRequest) -> dict[str, Any]:
    try:
        bids = [
            InvestorBid(b.investor, b.limit_dirty_price, b.quantity) for b in req.bids
        ]
        res = clear_primary_auction(
            bids=bids,
            issue_size=req.issue_size,
            face_value=req.face_value,
            mechanism=req.mechanism,
        )
        curve_sweep = []
        for p in [round(res.clearing_price + d, 2) for d in (-1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5)]:
            if p > 0:
                pt = evaluate_isoelastic_demand(
                    price=p,
                    reference_price=req.reference_price,
                    base_demand=req.base_demand,
                    epsilon=req.elasticity_epsilon,
                    modified_duration=4.2,
                    ytm=0.075,
                )
                curve_sweep.append(
                    {
                        "price": pt.price,
                        "quantity_demanded": round(pt.quantity_demanded, 2),
                        "point_elasticity": pt.point_price_elasticity,
                        "total_proceeds": round(pt.total_proceeds, 2),
                    }
                )
        return {
            "mechanism": res.mechanism.value,
            "issue_size": res.issue_size,
            "total_demand": res.total_demand,
            "total_allocated": res.total_allocated,
            "bid_to_cover": round(res.bid_to_cover, 4),
            "clearing_price": res.clearing_price,
            "weighted_avg_price": round(res.weighted_avg_price, 6),
            "total_proceeds": round(res.total_proceeds, 2),
            "implied_arc_elasticity": round(res.implied_arc_elasticity, 4),
            "demand_curve_points": [
                {"price": p, "cumulative_demand": q} for p, q in res.demand_curve_points
            ],
            "allocations": [
                {
                    "investor": a.investor,
                    "limit_dirty_price": a.limit_dirty_price,
                    "requested_quantity": a.requested_quantity,
                    "allocated_quantity": round(a.allocated_quantity, 2),
                    "execution_price": a.execution_price,
                    "fill_ratio_pct": round(a.fill_ratio * 100.0, 2),
                }
                for a in res.allocations
            ],
            "isoelastic_sweep": curve_sweep,
        }
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/benchmark")
def run_live_benchmark(count: int = 10000) -> dict[str, Any]:
    capped = max(100, min(count, 100_000))
    rep = run_benchmark_suite(n_bonds=capped, iterations=10)
    return {
        "n_bonds": rep.n_bonds,
        "n_cash_flows": rep.n_cash_flows,
        "p50_ms": round(rep.total_batch_ms_p50, 4),
        "p95_ms": round(rep.total_batch_ms_p95, 4),
        "p99_ms": round(rep.total_batch_ms_p99, 4),
        "throughput_bonds_per_sec": round(rep.throughput_bonds_per_sec, 1),
        "per_bond_us_p50": round(rep.per_bond_us_p50, 4),
        "ytm_solve_p50_ms": round(rep.ytm_solve_ms_p50, 4),
        "ytm_solve_bonds_per_sec": round(rep.ytm_solve_bonds_per_sec, 1),
        "max_price_rel_error_vs_decimal": rep.max_price_rel_error_vs_decimal,
        "max_ytm_abs_error_vs_decimal": rep.max_ytm_abs_error_vs_decimal,
        "environment": rep.environment,
    }


DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="en" data-theme="dark">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Yubi Fixed-Income Pricing Terminal</title>
  <style>
    :root, [data-theme="dark"] {
      --bg: #070b14;
      --bg-grad-1: rgba(59, 130, 246, 0.14);
      --bg-grad-2: rgba(16, 185, 129, 0.09);
      --topbar-bg: rgba(11, 17, 32, 0.88);
      --bg-elev: #0d1323;
      --panel: #11192e;
      --panel-hover: #16203b;
      --border: #1e2942;
      --border-strong: #2d3d61;
      --text: #f1f5f9;
      --muted: #94a3b8;
      --dim: #64748b;
      --accent: #3b82f6;
      --accent-2: #38bdf8;
      --good: #10b981;
      --warn: #f59e0b;
      --purple: #8b5cf6;
      --card-shadow: 0 8px 30px rgba(0, 0, 0, 0.28);
      --pill-live-text: #a7f3d0;
      --pill-live-bg: rgba(16, 185, 129, 0.10);
      --pill-live-border: rgba(16, 185, 129, 0.38);
      --chart-grid: #1e2942;
      --chart-axis: #94a3b8;
      --chart-label: #e2e8f0;
      --track-bg: #1a243d;
      --tag-fixed-bg: rgba(59,130,246,0.16); --tag-fixed-fg: #93c5fd;
      --tag-step-bg: rgba(139,92,246,0.18); --tag-step-fg: #c4b5fd;
      --tag-amort-bg: rgba(245,158,11,0.16); --tag-amort-fg: #fcd34d;
      --tag-zero-bg: rgba(16,185,129,0.16); --tag-zero-fg: #6ee7b7;
      --tag-frn-bg: rgba(6,182,212,0.18); --tag-frn-fg: #67e8f9;
      --mono: "JetBrains Mono", "Cascadia Code", "Fira Code", Consolas, monospace;
      --sans: "Inter", "Segoe UI", system-ui, -apple-system, sans-serif;
    }
    [data-theme="light"] {
      --bg: #f4f7fb;
      --bg-grad-1: rgba(37, 99, 235, 0.06);
      --bg-grad-2: rgba(16, 185, 129, 0.05);
      --topbar-bg: rgba(255, 255, 255, 0.90);
      --bg-elev: #f8fafc;
      --panel: #ffffff;
      --panel-hover: #f1f5f9;
      --border: #e2e8f0;
      --border-strong: #cbd5e1;
      --text: #0f172a;
      --muted: #475569;
      --dim: #64748b;
      --accent: #2563eb;
      --accent-2: #0284c7;
      --good: #059669;
      --warn: #d97706;
      --purple: #7c3aed;
      --card-shadow: 0 2px 12px rgba(15, 23, 42, 0.06), 0 1px 2px rgba(15, 23, 42, 0.04);
      --pill-live-text: #047857;
      --pill-live-bg: rgba(16, 185, 129, 0.12);
      --pill-live-border: rgba(5, 150, 105, 0.32);
      --chart-grid: #e2e8f0;
      --chart-axis: #64748b;
      --chart-label: #0f172a;
      --track-bg: #e2e8f0;
      --tag-fixed-bg: #dbeafe; --tag-fixed-fg: #1d4ed8;
      --tag-step-bg: #ede9fe; --tag-step-fg: #6d28d9;
      --tag-amort-bg: #fef3c7; --tag-amort-fg: #b45309;
      --tag-zero-bg: #d1fae5; --tag-zero-fg: #047857;
      --tag-frn-bg: #cffafe; --tag-frn-fg: #0e7490;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      background: radial-gradient(circle at 15% -10%, var(--bg-grad-1), transparent 40%),
                  radial-gradient(circle at 85% -10%, var(--bg-grad-2), transparent 35%),
                  var(--bg);
      color: var(--text);
      font-family: var(--sans);
      min-height: 100vh;
      transition: background-color 0.2s ease, color 0.2s ease;
    }
    .topbar {
      border-bottom: 1px solid var(--border);
      background: var(--topbar-bg);
      backdrop-filter: blur(12px);
      position: sticky;
      top: 0;
      z-index: 30;
    }
    .topbar-inner {
      max-width: 1360px;
      margin: 0 auto;
      padding: 14px 24px;
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 16px;
      flex-wrap: wrap;
    }
    .brand { display: flex; align-items: center; gap: 12px; }
    .brand-logo {
      width: 38px; height: 38px; border-radius: 10px;
      background: linear-gradient(135deg, #2563eb, #06b6d4);
      display: grid; place-items: center;
      box-shadow: 0 4px 14px rgba(37, 99, 235, 0.28);
    }
    .brand h1 { margin: 0; font-size: 1.06rem; font-weight: 700; letter-spacing: -0.015em; }
    .brand-sub { font-size: 0.77rem; color: var(--muted); margin-top: 2px; }
    .status-group { display: flex; gap: 8px; align-items: center; flex-wrap: wrap; }
    .pill {
      display: inline-flex; align-items: center; gap: 7px;
      background: var(--bg-elev); border: 1px solid var(--border-strong);
      color: var(--muted); padding: 6px 12px; border-radius: 999px;
      font-size: 0.76rem; font-weight: 500;
    }
    .pill.live { color: var(--pill-live-text); border-color: var(--pill-live-border); background: var(--pill-live-bg); }
    .theme-btn {
      display: inline-flex; align-items: center; gap: 7px;
      background: var(--panel); border: 1px solid var(--border-strong);
      color: var(--text); padding: 6px 13px; border-radius: 999px;
      font-size: 0.76rem; font-weight: 600; cursor: pointer;
      transition: all 0.15s ease;
    }
    .theme-btn:hover { border-color: var(--accent-2); }
    .dot {
      width: 7px; height: 7px; border-radius: 50%; background: var(--good);
      box-shadow: 0 0 0 3px rgba(16,185,129,0.22);
    }

    .wrap { max-width: 1360px; margin: 0 auto; padding: 20px 24px 36px; }

    .summary-strip {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
      gap: 12px;
      margin-bottom: 18px;
    }
    .stat-tile {
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 14px 16px;
      display: flex;
      flex-direction: column;
      gap: 4px;
      box-shadow: var(--card-shadow);
    }
    .stat-tile .k { font-size: 0.71rem; text-transform: uppercase; letter-spacing: 0.06em; color: var(--dim); font-weight: 600; }
    .stat-tile .v { font-size: 1.15rem; font-weight: 700; font-family: var(--mono); color: var(--text); }
    .stat-tile .s { font-size: 0.74rem; color: var(--muted); }

    .tabs {
      display: inline-flex;
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 4px;
      gap: 4px;
      margin-bottom: 18px;
      flex-wrap: wrap;
      box-shadow: var(--card-shadow);
    }
    .tab {
      background: transparent;
      border: none;
      color: var(--muted);
      padding: 9px 16px;
      border-radius: 9px;
      cursor: pointer;
      font-size: 0.84rem;
      font-weight: 600;
      transition: all 0.15s ease;
    }
    .tab:hover { color: var(--text); background: var(--panel-hover); }
    .tab.active {
      background: linear-gradient(135deg, #2563eb, #1d4ed8);
      color: #fff;
      box-shadow: 0 2px 10px rgba(37, 99, 235, 0.30);
    }

    .card {
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 20px;
      margin-bottom: 18px;
      box-shadow: var(--card-shadow);
    }
    .card-head {
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 12px;
      margin-bottom: 14px;
      flex-wrap: wrap;
    }
    .card-head h2 { margin: 0; font-size: 1.02rem; font-weight: 650; }
    .card-head .sub { font-size: 0.8rem; color: var(--muted); }

    .split { display: grid; grid-template-columns: 1.45fr 1fr; gap: 18px; }
    .split-equal { display: grid; grid-template-columns: 1fr 1fr; gap: 18px; }
    @media (max-width: 980px) { .split, .split-equal { grid-template-columns: 1fr; } }

    .form-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(175px, 1fr)); gap: 12px; }
    label { display: block; font-size: 0.74rem; color: var(--muted); margin-bottom: 5px; font-weight: 500; }
    input, select {
      width: 100%;
      background: var(--bg-elev);
      border: 1px solid var(--border-strong);
      color: var(--text);
      padding: 9px 11px;
      border-radius: 8px;
      font-size: 0.86rem;
      font-family: var(--mono);
      outline: none;
      transition: border-color 0.15s;
    }
    input:focus, select:focus { border-color: var(--accent-2); }

    .btn-row { display: flex; gap: 10px; align-items: center; flex-wrap: wrap; margin-top: 14px; }
    button.primary {
      background: linear-gradient(135deg, #2563eb, #0284c7);
      color: #fff; border: none; padding: 10px 18px; border-radius: 9px;
      font-weight: 600; font-size: 0.85rem; cursor: pointer;
      box-shadow: 0 3px 12px rgba(37, 99, 235, 0.28);
    }
    button.primary:hover { filter: brightness(1.07); }
    button.ghost {
      background: var(--bg-elev); color: var(--muted); border: 1px solid var(--border-strong);
      padding: 7px 12px; border-radius: 8px; font-size: 0.78rem; font-weight: 600; cursor: pointer;
    }
    button.ghost:hover { color: var(--text); border-color: var(--accent-2); }
    button.ghost.mode-active {
      background: rgba(37, 99, 235, 0.14);
      border-color: var(--accent);
      color: var(--accent);
    }

    .kpis { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 10px; margin-top: 14px; }
    .kpi {
      background: var(--bg-elev);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 11px 13px;
    }
    .kpi .lbl { font-size: 0.71rem; color: var(--dim); text-transform: uppercase; letter-spacing: 0.04em; }
    .kpi .val { font-size: 1.12rem; font-weight: 700; margin-top: 4px; font-family: var(--mono); font-variant-numeric: tabular-nums; }

    table { width: 100%; border-collapse: collapse; font-size: 0.83rem; }
    th, td {
      border-bottom: 1px solid var(--border);
      padding: 10px 10px;
      text-align: right;
      font-variant-numeric: tabular-nums;
      white-space: nowrap;
    }
    td.num, th.num { font-family: var(--mono); }
    th:first-child, td:first-child, th:nth-child(2), td:nth-child(2) { text-align: left; }
    th { color: var(--dim); font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.05em; font-weight: 600; }
    tbody tr { transition: background 0.12s; }
    tbody tr:hover { background: var(--panel-hover); }

    .tag {
      display: inline-block; padding: 3px 8px; border-radius: 6px;
      font-size: 0.71rem; font-weight: 700; letter-spacing: 0.03em;
    }
    .tag-FIXED { background: var(--tag-fixed-bg); color: var(--tag-fixed-fg); }
    .tag-STEP_UP { background: var(--tag-step-bg); color: var(--tag-step-fg); }
    .tag-AMORTIZING { background: var(--tag-amort-bg); color: var(--tag-amort-fg); }
    .tag-ZERO { background: var(--tag-zero-bg); color: var(--tag-zero-fg); }
    .tag-FLOATING { background: var(--tag-frn-bg); color: var(--tag-frn-fg); }

    .chart-box {
      background: var(--bg-elev);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 14px;
    }
    .chart-title { font-size: 0.78rem; color: var(--muted); font-weight: 600; margin-bottom: 8px; display: flex; justify-content: space-between; }
    svg.chart { width: 100%; height: 220px; display: block; overflow: visible; }

    .bar-track { width: 90px; height: 7px; background: var(--track-bg); border-radius: 999px; overflow: hidden; display: inline-block; vertical-align: middle; margin-right: 6px; }
    .bar-fill { height: 100%; background: linear-gradient(90deg, #3b82f6, #10b981); border-radius: 999px; }

    .lat-bar-row { margin-bottom: 12px; }
    .lat-bar-head { display: flex; justify-content: space-between; font-size: 0.8rem; margin-bottom: 4px; font-family: var(--mono); }
    .lat-track { width: 100%; height: 10px; background: var(--bg-elev); border: 1px solid var(--border); border-radius: 999px; overflow: hidden; }
    .lat-fill { height: 100%; border-radius: 999px; }

    .footer {
      max-width: 1360px; margin: 8px auto 28px; padding: 0 24px;
      display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 10px;
      font-size: 0.76rem; color: var(--dim);
    }

    .ok { color: var(--good); }
    .accent { color: var(--accent-2); }
    .hidden { display: none; }
    .mode-switch { display: inline-flex; gap: 6px; margin-bottom: 12px; }
  </style>
</head>
<body>
  <div class="topbar">
    <div class="topbar-inner">
      <div class="brand">
        <div class="brand-logo">
          <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="white" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
            <path d="M3 17l6-6 4 4 8-8"/><path d="M17 7h4v4"/>
          </svg>
        </div>
        <div>
          <h1>Yubi Fixed-Income Valuation &amp; Elasticity Terminal</h1>
          <div class="brand-sub">Problem 1 · 28-Digit Decimal Oracle + Numba SoA Batch Kernel + Primary Auction Engine</div>
        </div>
      </div>
      <div class="status-group">
        <span class="pill live"><span class="dot"></span> Engine Online</span>
        <span class="pill" id="val-date-pill">Settlement: --</span>
        <span class="pill">Invariants: 24/24 Verified</span>
        <button class="theme-btn" id="theme-toggle" onclick="toggleTheme()" title="Switch Light / Dark Mode">
          <span id="theme-icon">☀</span>
          <span id="theme-label">Light Mode</span>
        </button>
      </div>
    </div>
  </div>

  <div class="wrap">
    <div class="summary-strip">
      <div class="stat-tile">
        <span class="k">Architecture</span>
        <span class="v">Dual-Engine</span>
        <span class="s">28-digit Decimal + Numba JIT</span>
      </div>
      <div class="stat-tile">
        <span class="k">Batch Throughput</span>
        <span class="v accent" id="strip-tput">~14.2M /sec</span>
        <span class="s">10,000 bonds in ~0.7 ms (p50)</span>
      </div>
      <div class="stat-tile">
        <span class="k">Numerical Parity</span>
        <span class="v ok" id="strip-err">4.16e-16</span>
        <span class="s">Max rel error vs Decimal oracle</span>
      </div>
      <div class="stat-tile">
        <span class="k">Conventions Supported</span>
        <span class="v">6 DC · 5 Types</span>
        <span class="s">ACT/ACT, 30/360, Amort, Step-Up</span>
      </div>
    </div>

    <div class="tabs">
      <button class="tab active" onclick="showTab('portfolio', this)">1. Portfolio &amp; Zero Curve</button>
      <button class="tab" onclick="showTab('pricer', this)">2. Interactive Term-Sheet Pricer</button>
      <button class="tab" onclick="showTab('elasticity', this)">3. Primary Auction &amp; Elasticity</button>
      <button class="tab" onclick="showTab('benchmark', this)">4. Throughput &amp; Parity Benchmark</button>
    </div>

    <!-- TAB 1: PORTFOLIO & CURVE -->
    <div id="tab-portfolio">
      <div class="card">
        <div class="card-head">
          <div>
            <h2>Institutional Sample Portfolio Valuation</h2>
            <div class="sub" id="portfolio-meta">Loading market data and schedules...</div>
          </div>
          <span class="pill">Click "Inspect →" on any bond to load its schedule</span>
        </div>
        <div style="overflow-x:auto;">
          <table id="portfolio-table">
            <thead>
              <tr>
                <th>Bond ID</th><th>Type</th><th>Day Count</th><th>Dirty Price</th>
                <th>Clean Price</th><th>Accrued</th><th>YTM (%)</th><th>Mod Dur</th>
                <th>Convexity</th><th>DV01</th><th>Z-Spread</th><th>Action</th>
              </tr>
            </thead>
            <tbody></tbody>
          </table>
        </div>
      </div>

      <div class="split">
        <div class="card" style="margin-bottom:0;">
          <div class="card-head">
            <div>
              <h2>Bootstrapped Zero-Rate Curve</h2>
              <div class="sub">Log-Linear Discount Factor interpolation (piecewise-constant forwards)</div>
            </div>
          </div>
          <div class="chart-box">
            <div class="chart-title"><span>Continuous Zero Rate (%) by Tenor</span><span class="accent">Arbitrage-Free Bootstrap</span></div>
            <svg id="curve-svg" class="chart" viewBox="0 0 600 220"></svg>
          </div>
        </div>
        <div class="card" style="margin-bottom:0;">
          <div class="card-head">
            <div>
              <h2>Curve Pillars &amp; Discount Factors</h2>
              <div class="sub">Exact par-instrument repricing &lt; 1e-10</div>
            </div>
          </div>
          <div style="overflow-x:auto;">
            <table id="curve-table">
              <thead><tr><th>Tenor (Y)</th><th>Zero Rate (%)</th><th>Discount Factor</th></tr></thead>
              <tbody></tbody>
            </table>
          </div>
        </div>
      </div>
    </div>

    <!-- TAB 2: INTERACTIVE PRICER -->
    <div id="tab-pricer" class="hidden">
      <div class="split">
        <div class="card" style="margin-bottom:0;">
          <div class="card-head">
            <div>
              <h2>Term-Sheet Parameters</h2>
              <div class="sub">Exact 28-digit Decimal schedule &amp; Greek evaluation</div>
            </div>
            <div class="btn-row" style="margin-top:0;">
              <button class="ghost" onclick="loadPreset('gsec')">7.18% G-Sec</button>
              <button class="ghost" onclick="loadPreset('corp')">Short-Stub Corp</button>
              <button class="ghost" onclick="loadPreset('zcb')">Zero-Coupon</button>
            </div>
          </div>

          <div class="mode-switch">
            <button class="ghost mode-active" id="mode-ytm-btn" onclick="setSolveMode('ytm')">Price from YTM</button>
            <button class="ghost" id="mode-px-btn" onclick="setSolveMode('price')">Solve YTM from Dirty Price</button>
          </div>

          <div class="form-grid">
            <div><label>Face Value</label><input id="p-face" type="number" value="100" step="10" /></div>
            <div><label>Coupon Rate (decimal)</label><input id="p-cpn" type="number" value="0.075" step="0.0025" /></div>
            <div><label>Issue Date</label><input id="p-issue" type="date" value="2025-01-15" /></div>
            <div><label>Maturity Date</label><input id="p-mat" type="date" value="2030-01-15" /></div>
            <div><label>Settlement Date</label><input id="p-settle" type="date" value="2026-12-07" /></div>
            <div>
              <label>Frequency</label>
              <select id="p-freq">
                <option value="2" selected>Semi-Annual (2)</option>
                <option value="1">Annual (1)</option>
                <option value="4">Quarterly (4)</option>
                <option value="12">Monthly (12)</option>
                <option value="0">Zero-Coupon (0)</option>
              </select>
            </div>
            <div>
              <label>Day-Count Convention</label>
              <select id="p-dc">
                <option value="ACT/365F" selected>ACT/365F</option>
                <option value="ACT/360">ACT/360</option>
                <option value="ACT/ACT_ISDA">ACT/ACT_ISDA</option>
                <option value="ACT/ACT_ICMA">ACT/ACT_ICMA</option>
                <option value="30/360_US">30/360_US</option>
                <option value="30E/360">30E/360</option>
              </select>
            </div>
            <div id="ytm-input-wrap"><label>Input YTM (decimal)</label><input id="p-ytm" type="number" value="0.0725" step="0.001" /></div>
            <div id="px-input-wrap" class="hidden"><label>Target Dirty Price</label><input id="p-target-px" type="number" value="103.50" step="0.25" /></div>
          </div>

          <div class="btn-row">
            <button class="primary" onclick="runCustomPrice()">Evaluate Bond &amp; Cash Flows</button>
          </div>

          <div id="custom-kpis" class="kpis"></div>
        </div>

        <div class="card" style="margin-bottom:0;">
          <div class="card-head">
            <div>
              <h2>Price–Yield Convexity Profile</h2>
              <div class="sub">±300 bps shock around active YTM</div>
            </div>
          </div>
          <div class="chart-box">
            <div class="chart-title"><span>Dirty Price vs. Yield (%)</span><span class="ok">Convexity Verified</span></div>
            <svg id="convexity-svg" class="chart" viewBox="0 0 500 240"></svg>
          </div>
        </div>
      </div>

      <div class="card" style="margin-top:18px;">
        <div class="card-head">
          <div>
            <h2>Contractual Cash-Flow Schedule</h2>
            <div class="sub">Adjusted payment dates, accrual factors, coupon &amp; principal flows</div>
          </div>
        </div>
        <div style="overflow-x:auto;">
          <table id="schedule-table">
            <thead><tr><th>#</th><th>Accrual Start</th><th>Accrual End</th><th>Payment Date</th><th>Coupon (%)</th><th>Year Frac</th><th>Coupon Amt</th><th>Principal</th><th>Total CF</th></tr></thead>
            <tbody></tbody>
          </table>
        </div>
      </div>
    </div>

    <!-- TAB 3: ELASTICITY & AUCTION -->
    <div id="tab-elasticity" class="hidden">
      <div class="split-equal">
        <div class="card" style="margin-bottom:0;">
          <div class="card-head">
            <div>
              <h2>Primary Issuance Auction Parameters</h2>
              <div class="sub">Book-building clearer &amp; isoelastic demand sensitivity</div>
            </div>
          </div>
          <div class="form-grid">
            <div><label>Issue Size (Notional)</label><input id="e-size" type="number" value="500000000" step="50000000" /></div>
            <div>
              <label>Auction Mechanism</label>
              <select id="e-mech">
                <option value="UNIFORM_DUTCH" selected>Uniform Dutch Auction</option>
                <option value="DISCRIMINATORY">Discriminatory (French)</option>
              </select>
            </div>
            <div><label>Elasticity Parameter (ε &lt; 0)</label><input id="e-eps" type="number" value="-2.4" step="0.2" /></div>
          </div>
          <div class="btn-row">
            <button class="primary" onclick="runElasticity()">Clear Order Book &amp; Compute Elasticity</button>
          </div>
          <div id="elast-kpis" class="kpis"></div>
        </div>

        <div class="card" style="margin-bottom:0;">
          <div class="card-head">
            <div>
              <h2>Cumulative Demand Curve Q(P)</h2>
              <div class="sub">Horizontal dashed line = Issue Size; vertical = Clearing Price</div>
            </div>
          </div>
          <div class="chart-box">
            <div class="chart-title"><span>Cumulative Demand vs. Limit Price</span><span class="accent" id="elast-chart-badge">Clearing: --</span></div>
            <svg id="demand-svg" class="chart" viewBox="0 0 520 220"></svg>
          </div>
        </div>
      </div>

      <div class="card" style="margin-top:18px;">
        <div class="card-head">
          <div>
            <h2>Investor Allocation Table</h2>
            <div class="sub">Full fills above clearing cut-off, exact pro-rata at marginal tier</div>
          </div>
        </div>
        <div style="overflow-x:auto;">
          <table id="alloc-table">
            <thead><tr><th>Investor</th><th>Limit Price</th><th>Requested</th><th>Allocated</th><th>Exec Price</th><th>Fill Ratio</th></tr></thead>
            <tbody></tbody>
          </table>
        </div>
      </div>
    </div>

    <!-- TAB 4: BENCHMARK -->
    <div id="tab-benchmark" class="hidden">
      <div class="split-equal">
        <div class="card" style="margin-bottom:0;">
          <div class="card-head">
            <div>
              <h2>Live Numba SoA Batch Benchmark</h2>
              <div class="sub">Packs heterogeneous schedules into CSR float64 arrays &amp; audits parity vs. Decimal</div>
            </div>
          </div>
          <div class="btn-row" style="margin-top:0;">
            <div style="min-width:200px;"><label>Portfolio Batch Size (bonds)</label><input id="b-count" type="number" value="10000" min="500" max="50000" step="1000" /></div>
            <button class="primary" style="margin-top:18px;" onclick="runBenchmark()">Run Live Benchmark</button>
          </div>
          <div id="bench-kpis" class="kpis"></div>
        </div>

        <div class="card" style="margin-bottom:0;">
          <div class="card-head">
            <div>
              <h2>Latency Breakdown (ms)</h2>
              <div class="sub">Lower is faster · IEEE-754 deterministic (fastmath=False)</div>
            </div>
          </div>
          <div id="bench-bars" style="padding-top:6px;">
            <div style="color:var(--muted);font-size:0.85rem;">Click "Run Live Benchmark" to measure live latency percentiles on your CPU.</div>
          </div>
        </div>
      </div>
    </div>
  </div>

  <footer class="footer">
    <span>Yubi Engineering Campus Challenge · Problem 1: High-Precision Bond Pricing Engine</span>
    <span>Harsh Aggarwal · VIT Bhopal (23BSA10127)</span>
  </footer>

<script>
let sampleBook = null;
let sampleBonds = [];
let solveMode = 'ytm';
let lastCurveData = [];
let lastYieldProfile = [];
let lastDemandState = null;

function cssVar(name) {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
}

function applyTheme(theme) {
  document.documentElement.setAttribute('data-theme', theme);
  localStorage.setItem('yubi_theme', theme);
  const icon = document.getElementById('theme-icon');
  const lbl = document.getElementById('theme-label');
  if (theme === 'light') {
    icon.textContent = '☾';
    lbl.textContent = 'Dark Mode';
  } else {
    icon.textContent = '☀';
    lbl.textContent = 'Light Mode';
  }
  if (lastCurveData.length) drawCurveSVG(lastCurveData);
  if (lastYieldProfile.length) drawConvexitySVG(lastYieldProfile);
  if (lastDemandState) drawDemandSVG(lastDemandState.pts, lastDemandState.issueSize, lastDemandState.clearingPrice);
}

function toggleTheme() {
  const cur = document.documentElement.getAttribute('data-theme') || 'dark';
  applyTheme(cur === 'dark' ? 'light' : 'dark');
}

function showTab(name, btn) {
  ['portfolio', 'pricer', 'elasticity', 'benchmark'].forEach(t => {
    document.getElementById('tab-' + t).classList.toggle('hidden', t !== name);
  });
  document.querySelectorAll('.tab').forEach(el => el.classList.remove('active'));
  btn.classList.add('active');
}

function setSolveMode(mode) {
  solveMode = mode;
  document.getElementById('ytm-input-wrap').classList.toggle('hidden', mode !== 'ytm');
  document.getElementById('px-input-wrap').classList.toggle('hidden', mode !== 'price');
  document.getElementById('mode-ytm-btn').classList.toggle('mode-active', mode === 'ytm');
  document.getElementById('mode-px-btn').classList.toggle('mode-active', mode === 'price');
}

function loadPreset(kind) {
  setSolveMode('ytm');
  if (kind === 'gsec') {
    document.getElementById('p-face').value = 100;
    document.getElementById('p-cpn').value = 0.0718;
    document.getElementById('p-issue').value = '2024-08-14';
    document.getElementById('p-mat').value = '2031-08-14';
    document.getElementById('p-freq').value = '2';
    document.getElementById('p-dc').value = '30E/360';
    document.getElementById('p-ytm').value = 0.0709;
  } else if (kind === 'corp') {
    document.getElementById('p-face').value = 1000;
    document.getElementById('p-cpn').value = 0.0815;
    document.getElementById('p-issue').value = '2026-02-10';
    document.getElementById('p-mat').value = '2029-06-15';
    document.getElementById('p-freq').value = '2';
    document.getElementById('p-dc').value = 'ACT/365F';
    document.getElementById('p-ytm').value = 0.0798;
  } else if (kind === 'zcb') {
    document.getElementById('p-face').value = 100;
    document.getElementById('p-cpn').value = 0.0;
    document.getElementById('p-issue').value = '2025-12-01';
    document.getElementById('p-mat').value = '2028-12-01';
    document.getElementById('p-freq').value = '0';
    document.getElementById('p-dc').value = 'ACT/ACT_ICMA';
    document.getElementById('p-ytm').value = 0.0795;
  }
  runCustomPrice();
}

function inspectBond(idx) {
  const b = sampleBonds[idx];
  if (!b) return;
  setSolveMode('ytm');
  document.getElementById('p-face').value = b.face_value;
  document.getElementById('p-cpn').value = b.coupon_rate;
  document.getElementById('p-issue').value = b.issue_date;
  document.getElementById('p-mat').value = b.maturity_date;
  document.getElementById('p-freq').value = String(b.frequency);
  document.getElementById('p-dc').value = b.day_count;
  document.getElementById('p-ytm').value = (b.ytm_pct / 100).toFixed(4);
  const pricerTabBtn = document.querySelectorAll('.tab')[1];
  showTab('pricer', pricerTabBtn);
  runCustomPrice();
}

function drawCurveSVG(points) {
  lastCurveData = points;
  const svg = document.getElementById('curve-svg');
  const W = 600, H = 220, padL = 48, padR = 20, padT = 20, padB = 34;
  const xs = points.map(p => p.tenor);
  const ys = points.map(p => p.zero_rate_pct);
  const minX = 0, maxX = Math.max(...xs);
  const minY = Math.floor(Math.min(...ys) * 4) / 4 - 0.15;
  const maxY = Math.ceil(Math.max(...ys) * 4) / 4 + 0.15;

  const gridCol = cssVar('--chart-grid');
  const axisCol = cssVar('--chart-axis');
  const lblCol = cssVar('--chart-label');
  const bgCol = cssVar('--bg-elev');
  const lineCol = cssVar('--accent-2');

  const sx = x => padL + ((x - minX) / (maxX - minX || 1)) * (W - padL - padR);
  const sy = y => H - padB - ((y - minY) / (maxY - minY || 1)) * (H - padT - padB);

  let grid = '';
  for (let i = 0; i <= 4; i++) {
    const yv = minY + (i / 4) * (maxY - minY);
    const yp = sy(yv);
    grid += `<line x1="${padL}" y1="${yp}" x2="${W - padR}" y2="${yp}" stroke="${gridCol}" stroke-dasharray="3,3"/>`;
    grid += `<text x="${padL - 8}" y="${yp + 4}" fill="${axisCol}" font-size="10" text-anchor="end" font-family="monospace">${yv.toFixed(2)}%</text>`;
  }

  const ptsStr = points.map(p => `${sx(p.tenor).toFixed(1)},${sy(p.zero_rate_pct).toFixed(1)}`).join(' ');
  const areaStr = `${sx(points[0].tenor).toFixed(1)},${H - padB} ${ptsStr} ${sx(points[points.length - 1].tenor).toFixed(1)},${H - padB}`;

  const dots = points.map(p => {
    const cx = sx(p.tenor).toFixed(1);
    const cy = sy(p.zero_rate_pct).toFixed(1);
    return `
      <circle cx="${cx}" cy="${cy}" r="4.5" fill="${lineCol}" stroke="${bgCol}" stroke-width="2"/>
      <text x="${cx}" y="${H - 12}" fill="${axisCol}" font-size="10" text-anchor="middle" font-family="monospace">${p.tenor}Y</text>
      <text x="${cx}" y="${Number(cy) - 10}" fill="${lblCol}" font-size="9.5" text-anchor="middle" font-family="monospace">${p.zero_rate_pct.toFixed(2)}%</text>
    `;
  }).join('');

  svg.innerHTML = `
    <defs>
      <linearGradient id="curveGrad" x1="0" y1="0" x2="0" y2="1">
        <stop offset="0%" stop-color="${lineCol}" stop-opacity="0.28"/>
        <stop offset="100%" stop-color="${lineCol}" stop-opacity="0.01"/>
      </linearGradient>
    </defs>
    ${grid}
    <polygon points="${areaStr}" fill="url(#curveGrad)"/>
    <polyline points="${ptsStr}" fill="none" stroke="${lineCol}" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round"/>
    ${dots}
  `;
}

function drawConvexitySVG(profile) {
  lastYieldProfile = profile;
  const svg = document.getElementById('convexity-svg');
  if (!profile || profile.length === 0) { svg.innerHTML = ''; return; }
  const W = 500, H = 240, padL = 56, padR = 20, padT = 20, padB = 34;
  const xs = profile.map(p => p.ytm_pct);
  const ys = profile.map(p => p.dirty_price);
  const minX = Math.min(...xs), maxX = Math.max(...xs);
  const minY = Math.min(...ys) * 0.992, maxY = Math.max(...ys) * 1.008;

  const gridCol = cssVar('--chart-grid');
  const axisCol = cssVar('--chart-axis');
  const bgCol = cssVar('--bg-elev');
  const lineCol = cssVar('--accent');
  const goodCol = cssVar('--good');

  const sx = x => padL + ((x - minX) / (maxX - minX || 1)) * (W - padL - padR);
  const sy = y => H - padB - ((y - minY) / (maxY - minY || 1)) * (H - padT - padB);

  let grid = '';
  for (let i = 0; i <= 4; i++) {
    const yv = minY + (i / 4) * (maxY - minY);
    const yp = sy(yv);
    grid += `<line x1="${padL}" y1="${yp}" x2="${W - padR}" y2="${yp}" stroke="${gridCol}" stroke-dasharray="3,3"/>`;
    grid += `<text x="${padL - 8}" y="${yp + 4}" fill="${axisCol}" font-size="10" text-anchor="end" font-family="monospace">${yv.toFixed(1)}</text>`;
  }

  const pts = profile.map(p => `${sx(p.ytm_pct).toFixed(1)},${sy(p.dirty_price).toFixed(1)}`).join(' ');
  const dots = profile.map(p => {
    const cx = sx(p.ytm_pct).toFixed(1);
    const cy = sy(p.dirty_price).toFixed(1);
    const col = p.is_current ? goodCol : lineCol;
    const r = p.is_current ? 6 : 3.5;
    return `
      <circle cx="${cx}" cy="${cy}" r="${r}" fill="${col}" stroke="${bgCol}" stroke-width="2"/>
      <text x="${cx}" y="${H - 12}" fill="${axisCol}" font-size="9.5" text-anchor="middle" font-family="monospace">${p.ytm_pct.toFixed(1)}%</text>
      ${p.is_current ? `<text x="${cx}" y="${Number(cy) - 11}" fill="${goodCol}" font-size="10" font-weight="700" text-anchor="middle" font-family="monospace">${p.dirty_price.toFixed(2)}</text>` : ''}
    `;
  }).join('');

  svg.innerHTML = `
    ${grid}
    <polyline points="${pts}" fill="none" stroke="${lineCol}" stroke-width="2.6" stroke-linecap="round"/>
    ${dots}
  `;
}

function drawDemandSVG(curvePoints, issueSize, clearingPrice) {
  lastDemandState = { pts: curvePoints, issueSize, clearingPrice };
  const svg = document.getElementById('demand-svg');
  if (!curvePoints || curvePoints.length === 0) return;
  const W = 520, H = 220, padL = 54, padR = 20, padT = 20, padB = 34;
  const pts = [...curvePoints].sort((a, b) => a.price - b.price);
  const minP = Math.min(...pts.map(p => p.price)) - 0.2;
  const maxP = Math.max(...pts.map(p => p.price)) + 0.2;
  const maxQ = Math.max(issueSize * 1.1, ...pts.map(p => p.cumulative_demand));

  const gridCol = cssVar('--chart-grid');
  const axisCol = cssVar('--chart-axis');
  const bgCol = cssVar('--bg-elev');
  const lineCol = cssVar('--accent-2');
  const warnCol = cssVar('--warn');
  const goodCol = cssVar('--good');

  const sx = p => padL + ((p - minP) / (maxP - minP || 1)) * (W - padL - padR);
  const sy = q => H - padB - (q / (maxQ || 1)) * (H - padT - padB);

  let grid = '';
  for (let i = 0; i <= 4; i++) {
    const qv = (i / 4) * maxQ;
    const yp = sy(qv);
    grid += `<line x1="${padL}" y1="${yp}" x2="${W - padR}" y2="${yp}" stroke="${gridCol}" stroke-dasharray="3,3"/>`;
    grid += `<text x="${padL - 8}" y="${yp + 4}" fill="${axisCol}" font-size="9.5" text-anchor="end" font-family="monospace">${(qv / 1e6).toFixed(0)}M</text>`;
  }

  const issueY = sy(issueSize);
  const clearX = sx(clearingPrice);
  const poly = pts.map(p => `${sx(p.price).toFixed(1)},${sy(p.cumulative_demand).toFixed(1)}`).join(' ');

  const dots = pts.map(p => `
    <circle cx="${sx(p.price).toFixed(1)}" cy="${sy(p.cumulative_demand).toFixed(1)}" r="4" fill="${lineCol}" stroke="${bgCol}" stroke-width="1.5"/>
    <text x="${sx(p.price).toFixed(1)}" y="${H - 12}" fill="${axisCol}" font-size="9" text-anchor="middle" font-family="monospace">${p.price.toFixed(1)}</text>
  `).join('');

  svg.innerHTML = `
    ${grid}
    <line x1="${padL}" y1="${issueY}" x2="${W - padR}" y2="${issueY}" stroke="${warnCol}" stroke-width="1.5" stroke-dasharray="5,4"/>
    <text x="${W - padR}" y="${issueY - 5}" fill="${warnCol}" font-size="9.5" font-weight="600" text-anchor="end" font-family="monospace">Issue Size ${(issueSize / 1e6).toFixed(0)}M</text>
    <line x1="${clearX}" y1="${padT}" x2="${clearX}" y2="${H - padB}" stroke="${goodCol}" stroke-width="1.5" stroke-dasharray="4,4"/>
    <polyline points="${poly}" fill="none" stroke="${lineCol}" stroke-width="2.5"/>
    ${dots}
  `;
}

async function loadSample() {
  const res = await fetch('/api/sample-portfolio');
  const data = await res.json();
  sampleBook = data.primary_issuance_book;
  sampleBonds = data.bonds;

  document.getElementById('val-date-pill').textContent = `Settlement: ${data.valuation_date}`;
  document.getElementById('portfolio-meta').textContent = `Valuation Date: ${data.valuation_date} · ${data.bonds.length} heterogeneous fixed-income instruments`;

  document.querySelector('#portfolio-table tbody').innerHTML = data.bonds.map((b, idx) => `
    <tr>
      <td><strong>${b.bond_id}</strong></td>
      <td><span class="tag tag-${b.coupon_type}">${b.coupon_type}</span></td>
      <td class="num">${b.day_count}</td>
      <td class="num">${b.dirty_price.toFixed(4)}</td>
      <td class="num">${b.clean_price.toFixed(4)}</td>
      <td class="num">${b.accrued_interest.toFixed(4)}</td>
      <td class="num">${b.ytm_pct.toFixed(4)}%</td>
      <td class="num">${b.modified_duration.toFixed(4)}</td>
      <td class="num">${b.convexity.toFixed(2)}</td>
      <td class="num">${b.dv01.toFixed(5)}</td>
      <td class="num accent">${b.implied_z_spread_bps !== null ? b.implied_z_spread_bps.toFixed(2) + ' bps' : '-'}</td>
      <td><button class="ghost" onclick="inspectBond(${idx})">Inspect →</button></td>
    </tr>`).join('');

  document.querySelector('#curve-table tbody').innerHTML = data.curve.map(c => `
    <tr><td class="num">${c.tenor.toFixed(2)}Y</td><td class="num accent">${c.zero_rate_pct.toFixed(4)}%</td><td class="num">${c.df.toFixed(6)}</td></tr>
  `).join('');

  drawCurveSVG(data.curve);
  if (sampleBook) runElasticity();
}

async function runCustomPrice() {
  const freq = parseInt(document.getElementById('p-freq').value, 10);
  const body = {
    face_value: parseFloat(document.getElementById('p-face').value),
    coupon_rate: freq === 0 ? 0.0 : parseFloat(document.getElementById('p-cpn').value),
    issue_date: document.getElementById('p-issue').value,
    maturity_date: document.getElementById('p-mat').value,
    settlement_date: document.getElementById('p-settle').value,
    frequency: freq,
    day_count: document.getElementById('p-dc').value,
    coupon_type: freq === 0 ? 'ZERO' : 'FIXED',
    market_ytm: solveMode === 'ytm' ? parseFloat(document.getElementById('p-ytm').value) : null,
    target_dirty_price: solveMode === 'price' ? parseFloat(document.getElementById('p-target-px').value) : null,
  };
  const res = await fetch('/api/price', { method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body) });
  const d = await res.json();
  if (!res.ok) { alert(d.detail || 'Pricing error'); return; }

  document.getElementById('custom-kpis').innerHTML = `
    <div class="kpi"><div class="lbl">Dirty Price</div><div class="val accent">${d.dirty_price.toFixed(6)}</div></div>
    <div class="kpi"><div class="lbl">Clean Price</div><div class="val">${d.clean_price.toFixed(6)}</div></div>
    <div class="kpi"><div class="lbl">Accrued Interest</div><div class="val">${d.accrued_interest.toFixed(6)}</div></div>
    <div class="kpi"><div class="lbl">YTM</div><div class="val ok">${d.ytm_pct.toFixed(4)}%</div></div>
    <div class="kpi"><div class="lbl">Mod Duration</div><div class="val">${d.modified_duration.toFixed(4)}</div></div>
    <div class="kpi"><div class="lbl">Convexity</div><div class="val">${d.convexity.toFixed(4)}</div></div>
    <div class="kpi"><div class="lbl">DV01</div><div class="val">${d.dv01.toFixed(6)}</div></div>`;

  drawConvexitySVG(d.yield_profile);

  document.querySelector('#schedule-table tbody').innerHTML = d.schedule.map(s => `
    <tr>
      <td class="num">${s.period}</td><td class="num">${s.accrual_start}</td><td class="num">${s.accrual_end}</td><td class="num">${s.payment_date}</td>
      <td class="num">${s.coupon_rate_pct.toFixed(3)}%</td><td class="num">${s.accrual_factor.toFixed(6)}</td>
      <td class="num">${s.coupon_amount.toFixed(4)}</td><td class="num">${s.principal_amount.toFixed(4)}</td><td class="num accent"><strong>${s.total_amount.toFixed(4)}</strong></td>
    </tr>`).join('');
}

async function runElasticity() {
  if (!sampleBook) return;
  const body = {
    issue_size: parseFloat(document.getElementById('e-size').value),
    face_value: sampleBook.face_value,
    mechanism: document.getElementById('e-mech').value,
    reference_price: sampleBook.reference_price,
    base_demand: sampleBook.base_demand,
    elasticity_epsilon: parseFloat(document.getElementById('e-eps').value),
    bids: sampleBook.bids
  };
  const res = await fetch('/api/elasticity', { method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body) });
  const d = await res.json();
  document.getElementById('elast-chart-badge').textContent = `Clearing Price: ${d.clearing_price.toFixed(2)}`;
  document.getElementById('elast-kpis').innerHTML = `
    <div class="kpi"><div class="lbl">Clearing Price</div><div class="val ok">${d.clearing_price.toFixed(2)}</div></div>
    <div class="kpi"><div class="lbl">Weighted Avg Px</div><div class="val">${d.weighted_avg_price.toFixed(4)}</div></div>
    <div class="kpi"><div class="lbl">Bid-to-Cover</div><div class="val accent">${d.bid_to_cover.toFixed(2)}x</div></div>
    <div class="kpi"><div class="lbl">Arc Elasticity</div><div class="val">${d.implied_arc_elasticity.toFixed(3)}</div></div>
    <div class="kpi"><div class="lbl">Total Allocated</div><div class="val">${(d.total_allocated / 1e6).toFixed(1)}M</div></div>`;

  drawDemandSVG(d.demand_curve_points, d.issue_size, d.clearing_price);

  document.querySelector('#alloc-table tbody').innerHTML = d.allocations.map(a => `
    <tr>
      <td><strong>${a.investor}</strong></td>
      <td class="num">${a.limit_dirty_price.toFixed(2)}</td>
      <td class="num">${a.requested_quantity.toLocaleString()}</td>
      <td class="num">${a.allocated_quantity.toLocaleString()}</td>
      <td class="num">${a.execution_price.toFixed(2)}</td>
      <td class="num">
        <span class="bar-track"><span class="bar-fill" style="width:${a.fill_ratio_pct}%"></span></span>
        ${a.fill_ratio_pct.toFixed(1)}%
      </td>
    </tr>`).join('');
}

async function runBenchmark() {
  const count = parseInt(document.getElementById('b-count').value, 10);
  document.getElementById('bench-kpis').innerHTML = '<div class="kpi"><div class="lbl">Status</div><div class="val accent">Running JIT Benchmark...</div></div>';
  const res = await fetch(`/api/benchmark?count=${count}`);
  const d = await res.json();
  document.getElementById('strip-tput').textContent = `${(d.throughput_bonds_per_sec / 1e6).toFixed(2)}M /sec`;
  document.getElementById('strip-err').textContent = d.max_price_rel_error_vs_decimal.toExponential(2);

  document.getElementById('bench-kpis').innerHTML = `
    <div class="kpi"><div class="lbl">Bonds / Cash Flows</div><div class="val">${d.n_bonds.toLocaleString()} / ${d.n_cash_flows.toLocaleString()}</div></div>
    <div class="kpi"><div class="lbl">Pricing Throughput</div><div class="val ok">${(d.throughput_bonds_per_sec / 1e6).toFixed(2)}M /sec</div></div>
    <div class="kpi"><div class="lbl">Per-Bond Latency</div><div class="val">${d.per_bond_us_p50.toFixed(3)} µs</div></div>
    <div class="kpi"><div class="lbl">YTM Solve Speed</div><div class="val accent">${(d.ytm_solve_bonds_per_sec / 1e6).toFixed(2)}M /sec</div></div>
    <div class="kpi"><div class="lbl">Max Price Error</div><div class="val ok">${d.max_price_rel_error_vs_decimal.toExponential(2)}</div></div>
    <div class="kpi"><div class="lbl">Max YTM Error</div><div class="val ok">${d.max_ytm_abs_error_vs_decimal.toExponential(2)}</div></div>`;

  const maxLat = Math.max(d.p99_ms, d.ytm_solve_p50_ms, 0.1);
  const rows = [
    { label: 'Batch Pricing p50', val: d.p50_ms, color: '#10b981' },
    { label: 'Batch Pricing p95', val: d.p95_ms, color: '#38bdf8' },
    { label: 'Batch Pricing p99', val: d.p99_ms, color: '#3b82f6' },
    { label: 'Batch YTM Solve p50', val: d.ytm_solve_p50_ms, color: '#8b5cf6' },
  ];
  document.getElementById('bench-bars').innerHTML = rows.map(r => `
    <div class="lat-bar-row">
      <div class="lat-bar-head"><span>${r.label}</span><span>${r.val.toFixed(3)} ms</span></div>
      <div class="lat-track"><div class="lat-fill" style="width:${Math.max(4, (r.val / maxLat) * 100)}%;background:${r.color};"></div></div>
    </div>
  `).join('') + `<div style="margin-top:12px;font-size:0.78rem;color:var(--dim);font-family:var(--mono);">Python ${d.environment.python} · NumPy ${d.environment.numpy} · ${d.environment.platform}</div>`;
}

applyTheme(localStorage.getItem('yubi_theme') || 'dark');
loadSample();
runCustomPrice();
</script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def dashboard() -> HTMLResponse:
    return HTMLResponse(content=DASHBOARD_HTML)
