# Yubi High-Precision Bond Pricing & Elasticity Engine

**Problem Statement 1 — High-Precision Bond Pricing Engine**

A deterministic, high-throughput fixed-income valuation engine supporting market yield-curve bootstrapping, complex term-sheet conventions, exact day-count fractions, cash-flow schedule generation, analytical risk sensitivities (Macaulay/Modified Duration, Convexity, DV01, Z-spread), and primary-issuance price elasticity of demand modeling.

---

## One-Command Execution Routine

Run the complete verification suite, zero-curve bootstrap, sample portfolio valuation, primary auction clearing, and 10,000-bond throughput benchmark in a single command (completes in <10 seconds):

```bash
make run
```

Or directly via Python:

```bash
python -m src.cli run --input data/sample_bonds.json
```

Or via Docker (reproducible container build + execution):

```bash
docker build -t yubi-bond-pricer:latest . && docker run --rm yubi-bond-pricer:latest
```

---

## Interactive Localhost Web Dashboard & REST API

Start the FastAPI server and interactive browser dashboard on `http://127.0.0.1:8000`:

```bash
python -m uvicorn src.api:app --host 127.0.0.1 --port 8000
```

Or via Docker:

```bash
docker run --rm -p 8000:8000 yubi-bond-pricer:latest serve --host 0.0.0.0 --port 8000
```

Available endpoints:
- `GET /` — Interactive Web UI (Sample Portfolio, Custom Term-Sheet Pricer, Elasticity Auction Simulator, Live Benchmarks)
- `GET /api/sample-portfolio` — Valuations and bootstrapped zero curve for `data/sample_bonds.json`
- `POST /api/price` — Price any custom term-sheet or solve YTM from dirty price + full cash-flow schedule
- `POST /api/elasticity` — Primary auction clearing (Uniform Dutch / Discriminatory) and isoelastic demand sweep
- `GET /api/benchmark?count=10000` — Live Numba SoA throughput & Decimal parity benchmark

---

## Architectural Execution Flow

1. **Market Data & Curve Bootstrap (`src/curve.py`)**: Sequentially bootstraps continuously compounded zero rates from money-market bills and par coupon bonds using bracketed bisection with `LOG_LINEAR_DF` (piecewise-constant positive forward rates) or `CUBIC_ZERO` splines.
2. **Calendars & Day-Count Fractions (`src/daycount.py`)**: Implements `ACT/360`, `ACT/365F`, `ACT/ACT_ISDA`, `ACT/ACT_ICMA`, `30/360_US`, and `30E/360` in 28-digit `Decimal` precision with `UNADJUSTED`, `FOLLOWING`, `MODIFIED_FOLLOWING`, and `PRECEDING` holiday adjustments.
3. **Cash-Flow Schedule Engine (`src/schedule.py`)**: Generates deterministic coupon/principal schedules supporting `FIXED`, `ZERO`, `STEP_UP`, `AMORTIZING`, and `FLOATING` bonds, EOM preservation, and `SHORT/LONG` front/back stubs.
4. **Dual-Engine Valuation (`src/pricer_exact.py`, `src/pricer_batch.py`)**:
   - **Reference Oracle**: 28-digit `Decimal` cash-flow discounting, analytical Duration/Convexity/DV01, safeguarded Newton-Brent YTM solver, and Z-spread solver.
   - **High-Throughput Batch Kernel**: Packs heterogeneous schedules into contiguous Structure-of-Arrays (SoA) CSR buffers evaluated by deterministic (`fastmath=False`) Numba `@njit` kernels.
5. **Price Elasticity & Primary Clearing (`src/elasticity.py`)**: Models isoelastic and logistic institutional demand curves ($E_d$, marginal proceeds, unit-elastic optimum) and clears primary auctions with deterministic pro-rata conservation.

---

## Automated Verification

```bash
python -m unittest discover -s tests -v
```

Covers day-count additivity & leap-year boundaries, schedule principal conservation, par/monotonicity/Taylor-convexity identities, curve repricing, auction allocation conservation, and randomized adversarial dual-engine parity against the 28-digit `Decimal` oracle.
