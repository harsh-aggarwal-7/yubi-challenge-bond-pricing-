"""One-command CLI entrypoint for evaluation, benchmarking, verification, and serving."""

from __future__ import annotations

import json
import sys
import unittest
from datetime import date
from pathlib import Path

import typer
import uvicorn
from rich.console import Console
from rich.table import Table

from src.benchmark import run_benchmark_suite
from src.curve import CurveInterpolation, ParInstrument, ZeroCurve
from src.daycount import HolidayCalendar
from src.elasticity import AuctionMechanism, InvestorBid, clear_primary_auction, evaluate_isoelastic_demand
from src.pricer_exact import value_bond_exact
from src.schedule import BondTermSheet

app = typer.Typer(help="Yubi High-Precision Bond Pricing & Elasticity Engine")
console = Console(width=140)


def load_evaluation_payload(input_path: Path) -> dict:
    with input_path.open("r", encoding="utf-8") as f:
        return json.load(f)


@app.command()
def run(
    input: Path = typer.Option(Path("data/sample_bonds.json"), "--input", "-i", help="Sample evaluation JSON file"),
    bench_count: int = typer.Option(10000, "--bench-count", help="Number of bonds for throughput benchmark"),
    skip_tests: bool = typer.Option(False, "--skip-tests", help="Skip automated invariant test suite"),
) -> None:
    """Run end-to-end evaluation: invariant tests, sample portfolio valuation, auction clearing & benchmarks."""
    console.rule("[bold cyan]Yubi High-Precision Bond Pricing Engine — End-to-End Run[/bold cyan]")

    if not skip_tests:
        console.print("[bold]1. Running Automated Invariant & Edge-Case Verification Suite...[/bold]")
        loader = unittest.TestLoader()
        suite = loader.discover("tests")
        runner = unittest.TextTestRunner(verbosity=1)
        result = runner.run(suite)
        if not result.wasSuccessful():
            console.print("[bold red]Invariant verification FAILED.[/bold red]")
            raise typer.Exit(code=1)
        console.print(f"[bold green]All {result.testsRun} invariant & unit tests PASSED.[/bold green]\n")

    payload = load_evaluation_payload(input)
    val_date = date.fromisoformat(payload["valuation_date"])
    cal = HolidayCalendar.from_iterable(payload.get("holidays", []))

    par_instruments = [
        ParInstrument(
            tenor_years=float(p["tenor_years"]),
            par_rate=float(p["par_rate"]),
            frequency=int(p.get("frequency", 2)),
            day_count=str(p.get("day_count", "ACT/365F")),
        )
        for p in payload.get("market_par_instruments", [])
    ]
    curve = (
        ZeroCurve.bootstrap_from_par_instruments(par_instruments, CurveInterpolation.LOG_LINEAR_DF)
        if par_instruments
        else None
    )

    if curve is not None:
        curve_table = Table(title="2. Bootstrapped Zero-Rate & Discount Curve")
        curve_table.add_column("Tenor (Y)", justify="right")
        curve_table.add_column("Zero Rate (%)", justify="right")
        curve_table.add_column("Discount Factor", justify="right")
        for t, z, df in zip(curve.tenors, curve.zero_rates, curve.discount_factors):
            curve_table.add_row(f"{t:.2f}", f"{z * 100:.4f}%", f"{df:.6f}")
        console.print(curve_table)

    terms = [BondTermSheet.from_dict(b) for b in payload["bonds"]]
    bond_table = Table(title=f"3. Exact Valuation Portfolio (Settlement: {val_date})")
    bond_table.add_column("Bond ID")
    bond_table.add_column("Type")
    bond_table.add_column("Day Count")
    bond_table.add_column("Dirty Price", justify="right")
    bond_table.add_column("Clean Price", justify="right")
    bond_table.add_column("Accrued", justify="right")
    bond_table.add_column("YTM (%)", justify="right")
    bond_table.add_column("Mod Dur", justify="right")
    bond_table.add_column("Convexity", justify="right")
    bond_table.add_column("DV01", justify="right")
    bond_table.add_column("Z-Sprd (bps)", justify="right")

    for term in terms:
        res = value_bond_exact(term, val_date, curve=curve, calendar=cal)
        bond_table.add_row(
            res.bond_id,
            term.coupon_type.value,
            term.day_count.value,
            f"{res.dirty_price:.6f}",
            f"{res.clean_price:.6f}",
            f"{res.accrued_interest:.6f}",
            f"{res.ytm * 100:.4f}",
            f"{res.modified_duration:.4f}",
            f"{res.convexity:.4f}",
            f"{res.dv01:.5f}",
            f"{res.implied_z_spread_bps:.2f}" if res.implied_z_spread_bps is not None else "-",
        )
    console.print(bond_table)

    if "primary_issuance_book" in payload:
        book = payload["primary_issuance_book"]
        bids = [
            InvestorBid(
                investor=b["investor"],
                limit_dirty_price=float(b["limit_dirty_price"]),
                quantity=float(b["quantity"]),
            )
            for b in book["bids"]
        ]
        clearing = clear_primary_auction(
            bids=bids,
            issue_size=float(book["issue_size"]),
            face_value=float(book.get("face_value", 100.0)),
            mechanism=AuctionMechanism.UNIFORM_DUTCH,
        )
        iso = evaluate_isoelastic_demand(
            price=clearing.clearing_price,
            reference_price=float(book.get("reference_price", 100.0)),
            base_demand=float(book.get("base_demand", book["issue_size"])),
            epsilon=float(book.get("elasticity_epsilon", -2.4)),
            modified_duration=4.2,
            ytm=0.075,
        )
        console.print("\n[bold]4. Primary Issuance Auction Clearing & Demand Elasticity[/bold]")
        console.print(
            f"  Mechanism: {clearing.mechanism.value} | Issue Size: {clearing.issue_size:,.0f} | "
            f"Bid-to-Cover: {clearing.bid_to_cover:.2f}x | Clearing Price: {clearing.clearing_price:.2f} | "
            f"Implied Arc Elasticity: {clearing.implied_arc_elasticity:.3f} | "
            f"Isoelastic Point Q(P_clear): {iso.quantity_demanded:,.0f} (Ed={iso.point_price_elasticity:.2f})"
        )

    console.print(f"\n[bold]5. Running High-Throughput Batch Benchmark ({bench_count:,} bonds)...[/bold]")
    rep = run_benchmark_suite(n_bonds=bench_count, iterations=12, base_terms=terms, settlement_date=val_date, calendar=cal)
    bench_table = Table(title="Numba SoA Batch Engine Performance & Decimal Parity")
    bench_table.add_column("Metric")
    bench_table.add_column("Value", justify="right")
    bench_table.add_row("Bonds / Cash Flows", f"{rep.n_bonds:,} / {rep.n_cash_flows:,}")
    bench_table.add_row("Batch Pricing Latency (p50 / p95 / p99)", f"{rep.total_batch_ms_p50:.3f} / {rep.total_batch_ms_p95:.3f} / {rep.total_batch_ms_p99:.3f} ms")
    bench_table.add_row("Pricing Throughput", f"{rep.throughput_bonds_per_sec:,.0f} bonds/sec ({rep.per_bond_us_p50:.3f} us/bond)")
    bench_table.add_row("Batch YTM Solve Latency (p50)", f"{rep.ytm_solve_ms_p50:.3f} ms ({rep.ytm_solve_bonds_per_sec:,.0f} bonds/sec)")
    bench_table.add_row("Max Rel Price Error vs 28-digit Decimal", f"{rep.max_price_rel_error_vs_decimal:.3e}")
    bench_table.add_row("Max Abs YTM Error vs 28-digit Decimal", f"{rep.max_ytm_abs_error_vs_decimal:.3e}")
    console.print(bench_table)


@app.command()
def benchmark(count: int = typer.Option(10000, "--count", "-n", help="Number of bonds")) -> None:
    """Run standalone throughput & parity benchmark."""
    rep = run_benchmark_suite(n_bonds=count, iterations=15)
    console.print_json(
        json.dumps(
            {
                "n_bonds": rep.n_bonds,
                "n_cash_flows": rep.n_cash_flows,
                "p50_ms": rep.total_batch_ms_p50,
                "p95_ms": rep.total_batch_ms_p95,
                "p99_ms": rep.total_batch_ms_p99,
                "throughput_bonds_per_sec": rep.throughput_bonds_per_sec,
                "ytm_solve_p50_ms": rep.ytm_solve_ms_p50,
                "max_price_rel_error_vs_decimal": rep.max_price_rel_error_vs_decimal,
                "max_ytm_abs_error_vs_decimal": rep.max_ytm_abs_error_vs_decimal,
                "environment": rep.environment,
            }
        )
    )


@app.command()
def verify() -> None:
    """Run full automated invariant test suite."""
    loader = unittest.TestLoader()
    suite = loader.discover("tests")
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():
        sys.exit(1)


@app.command()
def serve(
    host: str = typer.Option("127.0.0.1", "--host"),
    port: int = typer.Option(8000, "--port"),
) -> None:
    """Start the FastAPI REST API + Interactive Web Dashboard."""
    uvicorn.run("src.api:app", host=host, port=port, log_level="info")


if __name__ == "__main__":
    app()
