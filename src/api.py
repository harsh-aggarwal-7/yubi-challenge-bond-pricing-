"""FastAPI REST service and interactive localhost dashboard for bond pricing & elasticity."""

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
    }


DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Yubi High-Precision Bond Pricing Engine</title>
  <style>
    :root {
      --bg: #0b1020;
      --panel: #131a30;
      --border: #253055;
      --text: #e8eefc;
      --muted: #93a3c8;
      --accent: #4f8cff;
      --good: #22c55e;
      --warn: #f59e0b;
    }
    * { box-sizing: border-box; font-family: Inter, Segoe UI, system-ui, sans-serif; }
    body { margin: 0; background: var(--bg); color: var(--text); padding: 20px; }
    .wrap { max-width: 1280px; margin: 0 auto; }
    header { display: flex; justify-content: space-between; align-items: center; margin-bottom: 20px; flex-wrap: wrap; gap: 12px; }
    h1 { margin: 0; font-size: 1.45rem; }
    .badge { background: #19264a; border: 1px solid var(--accent); color: #a7c5ff; padding: 6px 12px; border-radius: 999px; font-size: 0.8rem; }
    .tabs { display: flex; gap: 8px; margin-bottom: 16px; flex-wrap: wrap; }
    .tab { background: var(--panel); border: 1px solid var(--border); color: var(--muted); padding: 10px 16px; border-radius: 8px; cursor: pointer; font-weight: 600; }
    .tab.active { background: var(--accent); color: #fff; border-color: var(--accent); }
    .card { background: var(--panel); border: 1px solid var(--border); border-radius: 12px; padding: 18px; margin-bottom: 18px; }
    .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 12px; }
    label { display: block; font-size: 0.78rem; color: var(--muted); margin-bottom: 4px; }
    input, select { width: 100%; background: #0d1326; border: 1px solid var(--border); color: var(--text); padding: 8px 10px; border-radius: 6px; }
    button.primary { background: var(--accent); color: #fff; border: none; padding: 10px 18px; border-radius: 8px; font-weight: 600; cursor: pointer; }
    button.primary:hover { opacity: 0.92; }
    table { width: 100%; border-collapse: collapse; font-size: 0.86rem; margin-top: 10px; }
    th, td { border-bottom: 1px solid var(--border); padding: 8px 10px; text-align: right; }
    th:first-child, td:first-child, th:nth-child(2), td:nth-child(2) { text-align: left; }
    th { color: var(--muted); font-weight: 600; }
    .kpis { display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 12px; margin-top: 12px; }
    .kpi { background: #0d1326; border: 1px solid var(--border); border-radius: 8px; padding: 12px; }
    .kpi .lbl { font-size: 0.75rem; color: var(--muted); }
    .kpi .val { font-size: 1.2rem; font-weight: 700; margin-top: 4px; color: #fff; }
    .hidden { display: none; }
    .ok { color: var(--good); }
  </style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>Yubi High-Precision Bond Pricing &amp; Elasticity Engine</h1>
      <div style="color: var(--muted); font-size: 0.85rem;">28-Digit Decimal Exact Oracle + Numba SoA Batch Engine + Zero-Curve Bootstrap + Demand Elasticity</div>
    </div>
    <span class="badge">Live Localhost Verification UI</span>
  </header>

  <div class="tabs">
    <button class="tab active" onclick="showTab('portfolio', this)">1. Sample Portfolio &amp; Yield Curve</button>
    <button class="tab" onclick="showTab('pricer', this)">2. Interactive Bond Pricer &amp; Cash Flows</button>
    <button class="tab" onclick="showTab('elasticity', this)">3. Primary Issuance &amp; Demand Elasticity</button>
    <button class="tab" onclick="showTab('benchmark', this)">4. Throughput &amp; Parity Benchmark</button>
  </div>

  <div id="tab-portfolio" class="card">
    <h3 style="margin-top:0">Institutional Sample Portfolio Valuation</h3>
    <div id="portfolio-meta" style="color:var(--muted); font-size:0.85rem;">Loading...</div>
    <div style="overflow-x:auto;">
      <table id="portfolio-table">
        <thead>
          <tr>
            <th>Bond ID</th><th>Type</th><th>Day Count</th><th>Dirty Price</th>
            <th>Clean Price</th><th>Accrued</th><th>YTM (%)</th><th>Mod Dur</th>
            <th>Convexity</th><th>DV01</th><th>Z-Spread (bps)</th>
          </tr>
        </thead>
        <tbody></tbody>
      </table>
    </div>
    <h4 style="margin-bottom:6px;">Bootstrapped Zero-Rate Curve (Log-Linear DF)</h4>
    <div style="overflow-x:auto;">
      <table id="curve-table">
        <thead><tr><th>Tenor (Years)</th><th>Zero Rate (%)</th><th>Discount Factor</th></tr></thead>
        <tbody></tbody>
      </table>
    </div>
  </div>

  <div id="tab-pricer" class="card hidden">
    <h3 style="margin-top:0">Interactive Term-Sheet Pricer</h3>
    <div class="grid">
      <div><label>Face Value</label><input id="p-face" type="number" value="100" step="10" /></div>
      <div><label>Coupon Rate (decimal, e.g. 0.075)</label><input id="p-cpn" type="number" value="0.075" step="0.0025" /></div>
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
      <div><label>Input YTM (decimal, e.g. 0.0725)</label><input id="p-ytm" type="number" value="0.0725" step="0.001" /></div>
    </div>
    <div style="margin-top:14px;">
      <button class="primary" onclick="runCustomPrice()">Compute Exact Price, Greeks &amp; Schedule</button>
    </div>
    <div id="custom-kpis" class="kpis"></div>
    <div style="overflow-x:auto; margin-top:14px;">
      <table id="schedule-table">
        <thead><tr><th>#</th><th>Accrual Start</th><th>Accrual End</th><th>Payment Date</th><th>Coupon (%)</th><th>Year Frac</th><th>Coupon</th><th>Principal</th><th>Total CF</th></tr></thead>
        <tbody></tbody>
      </table>
    </div>
  </div>

  <div id="tab-elasticity" class="card hidden">
    <h3 style="margin-top:0">Primary Issuance Book-Building &amp; Price Elasticity of Demand</h3>
    <div class="grid">
      <div><label>Issue Size</label><input id="e-size" type="number" value="500000000" step="50000000" /></div>
      <div>
        <label>Auction Mechanism</label>
        <select id="e-mech">
          <option value="UNIFORM_DUTCH" selected>Uniform Dutch Auction</option>
          <option value="DISCRIMINATORY">Discriminatory (French) Auction</option>
        </select>
      </div>
      <div><label>Isoelastic Parameter (epsilon &lt; 0)</label><input id="e-eps" type="number" value="-2.4" step="0.2" /></div>
    </div>
    <div style="margin-top:14px;">
      <button class="primary" onclick="runElasticity()">Clear Auction &amp; Evaluate Elasticity</button>
    </div>
    <div id="elast-kpis" class="kpis"></div>
    <div style="overflow-x:auto; margin-top:14px;">
      <table id="alloc-table">
        <thead><tr><th>Investor</th><th>Limit Price</th><th>Requested</th><th>Allocated</th><th>Exec Price</th><th>Fill (%)</th></tr></thead>
        <tbody></tbody>
      </table>
    </div>
  </div>

  <div id="tab-benchmark" class="card hidden">
    <h3 style="margin-top:0">Numba SoA High-Throughput &amp; Decimal Parity Benchmark</h3>
    <div style="display:flex; gap:12px; align-items:end; flex-wrap:wrap;">
      <div><label>Portfolio Batch Size (bonds)</label><input id="b-count" type="number" value="10000" min="500" max="50000" step="1000" /></div>
      <button class="primary" onclick="runBenchmark()">Run Live Benchmark</button>
    </div>
    <div id="bench-kpis" class="kpis"></div>
  </div>
</div>

<script>
let sampleBook = null;

function showTab(name, btn) {
  document.querySelectorAll('[id^="tab-"]').forEach(el => el.classList.add('hidden'));
  document.querySelectorAll('.tab').forEach(el => el.classList.remove('active'));
  document.getElementById('tab-' + name).classList.remove('hidden');
  btn.classList.add('active');
}

async function loadSample() {
  const res = await fetch('/api/sample-portfolio');
  const data = await res.json();
  sampleBook = data.primary_issuance_book;
  document.getElementById('portfolio-meta').textContent = `Valuation Date: ${data.valuation_date} | ${data.bonds.length} heterogeneous instruments`;
  const tbody = document.querySelector('#portfolio-table tbody');
  tbody.innerHTML = data.bonds.map(b => `
    <tr>
      <td><strong>${b.bond_id}</strong></td><td>${b.coupon_type}</td><td>${b.day_count}</td>
      <td>${b.dirty_price.toFixed(4)}</td><td>${b.clean_price.toFixed(4)}</td><td>${b.accrued_interest.toFixed(4)}</td>
      <td>${b.ytm_pct.toFixed(4)}%</td><td>${b.modified_duration.toFixed(4)}</td>
      <td>${b.convexity.toFixed(2)}</td><td>${b.dv01.toFixed(5)}</td>
      <td>${b.implied_z_spread_bps !== null ? b.implied_z_spread_bps.toFixed(2) : '-'}</td>
    </tr>`).join('');

  document.querySelector('#curve-table tbody').innerHTML = data.curve.map(c => `
    <tr><td>${c.tenor.toFixed(2)}</td><td>${c.zero_rate_pct.toFixed(4)}%</td><td>${c.df.toFixed(6)}</td></tr>
  `).join('');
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
    market_ytm: parseFloat(document.getElementById('p-ytm').value),
  };
  const res = await fetch('/api/price', { method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body) });
  const d = await res.json();
  if (!res.ok) { alert(d.detail || 'Pricing error'); return; }
  document.getElementById('custom-kpis').innerHTML = `
    <div class="kpi"><div class="lbl">Dirty Price</div><div class="val">${d.dirty_price.toFixed(6)}</div></div>
    <div class="kpi"><div class="lbl">Clean Price</div><div class="val">${d.clean_price.toFixed(6)}</div></div>
    <div class="kpi"><div class="lbl">Accrued Interest</div><div class="val">${d.accrued_interest.toFixed(6)}</div></div>
    <div class="kpi"><div class="lbl">Modified Duration</div><div class="val">${d.modified_duration.toFixed(4)}</div></div>
    <div class="kpi"><div class="lbl">Convexity</div><div class="val">${d.convexity.toFixed(4)}</div></div>
    <div class="kpi"><div class="lbl">DV01</div><div class="val">${d.dv01.toFixed(6)}</div></div>`;
  document.querySelector('#schedule-table tbody').innerHTML = d.schedule.map(s => `
    <tr>
      <td>${s.period}</td><td>${s.accrual_start}</td><td>${s.accrual_end}</td><td>${s.payment_date}</td>
      <td>${s.coupon_rate_pct.toFixed(3)}%</td><td>${s.accrual_factor.toFixed(6)}</td>
      <td>${s.coupon_amount.toFixed(4)}</td><td>${s.principal_amount.toFixed(4)}</td><td>${s.total_amount.toFixed(4)}</td>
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
  document.getElementById('elast-kpis').innerHTML = `
    <div class="kpi"><div class="lbl">Clearing Price</div><div class="val">${d.clearing_price.toFixed(2)}</div></div>
    <div class="kpi"><div class="lbl">Weighted Avg Price</div><div class="val">${d.weighted_avg_price.toFixed(4)}</div></div>
    <div class="kpi"><div class="lbl">Bid-to-Cover</div><div class="val">${d.bid_to_cover.toFixed(2)}x</div></div>
    <div class="kpi"><div class="lbl">Implied Arc Elasticity</div><div class="val">${d.implied_arc_elasticity.toFixed(3)}</div></div>
    <div class="kpi"><div class="lbl">Total Allocated</div><div class="val">${d.total_allocated.toLocaleString()}</div></div>`;
  document.querySelector('#alloc-table tbody').innerHTML = d.allocations.map(a => `
    <tr>
      <td>${a.investor}</td><td>${a.limit_dirty_price.toFixed(2)}</td>
      <td>${a.requested_quantity.toLocaleString()}</td><td>${a.allocated_quantity.toLocaleString()}</td>
      <td>${a.execution_price.toFixed(2)}</td><td>${a.fill_ratio_pct.toFixed(1)}%</td>
    </tr>`).join('');
}

async function runBenchmark() {
  const count = parseInt(document.getElementById('b-count').value, 10);
  document.getElementById('bench-kpis').innerHTML = '<div class="kpi"><div class="lbl">Status</div><div class="val">Running...</div></div>';
  const res = await fetch(`/api/benchmark?count=${count}`);
  const d = await res.json();
  document.getElementById('bench-kpis').innerHTML = `
    <div class="kpi"><div class="lbl">Bonds / Cash Flows</div><div class="val">${d.n_bonds.toLocaleString()} / ${d.n_cash_flows.toLocaleString()}</div></div>
    <div class="kpi"><div class="lbl">p50 / p95 / p99 Latency</div><div class="val">${d.p50_ms} / ${d.p95_ms} / ${d.p99_ms} ms</div></div>
    <div class="kpi"><div class="lbl">Pricing Throughput</div><div class="val ok">${d.throughput_bonds_per_sec.toLocaleString()} /sec</div></div>
    <div class="kpi"><div class="lbl">YTM Solve Throughput</div><div class="val ok">${d.ytm_solve_bonds_per_sec.toLocaleString()} /sec</div></div>
    <div class="kpi"><div class="lbl">Max Price Err vs Decimal</div><div class="val">${d.max_price_rel_error_vs_decimal.toExponential(2)}</div></div>
    <div class="kpi"><div class="lbl">Max YTM Err vs Decimal</div><div class="val">${d.max_ytm_abs_error_vs_decimal.toExponential(2)}</div></div>`;
}

loadSample();
runCustomPrice();
</script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def dashboard() -> HTMLResponse:
    return HTMLResponse(content=DASHBOARD_HTML)
