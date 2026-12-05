# Yubi High-Precision Bond Pricing & Elasticity Engine

**Problem Statement 1 — High-Precision Bond Pricing Engine**  
*Deterministic Fixed-Income Valuation, Yield Curve Bootstrapping, and Primary-Issuance Demand Elasticity*

[![Python 3.12](https://img.shields.io/badge/Python-3.12.5-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Numba JIT](https://img.shields.io/badge/Kernel-Numba%20SoA%20JIT-00A3E0)](https://numba.pydata.org/)
[![FastAPI](https://img.shields.io/badge/API%20%26%20UI-FastAPI-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Invariants](https://img.shields.io/badge/Invariants-24%2F24%20Passing-22C55E)](#verification--benchmarks)

---

## Overview

Institutional fixed-income platforms require deterministic financial precision across heterogeneous term sheets without sacrificing portfolio-scale throughput. This engine decouples **numerical auditability** from **execution speed** via a verified **Dual-Engine Architecture**:

* **28-Digit `Decimal` Reference Oracle (`src/pricer_exact.py`)** — Performs exact contractual schedule discounting, safeguarded Newton-Bisection YTM/Z-spread inversion, and analytical risk sensitivities (Macaulay Duration, Modified Duration, Convexity, DV01).
* **Numba Structure-of-Arrays (SoA) Batch Engine (`src/pricer_batch.py`)** — Packs variable-length cash-flow schedules into contiguous Compressed Sparse Row (CSR) `float64` arrays evaluated by deterministic (`fastmath=False`) JIT-compiled IEEE-754 kernels, achieving **14.96M bonds/sec** at `0.669 ms` (`p50`) for 10,000 bonds with **`4.162e-16` max relative error** against the `Decimal` oracle.

---

## One-Command Execution

Execute the automated invariant test suite, par-to-zero curve bootstrap, sample portfolio valuation, primary auction clearing, and 10,000-bond throughput benchmark in a single command (<10 seconds):

```bash
make run
```

Alternative direct invocations:

```bash
# Python CLI
python -m src.cli run --input data/sample_bonds.json

# Reproducible Docker container
docker build -t yubi-bond-pricer:latest . && docker run --rm yubi-bond-pricer:latest
```

---

## Architecture Diagrams

### 1. End-to-End Platform Pipeline

```mermaid
flowchart LR
    IN["1. Inputs: Market Rates, Holidays & Bond Rules"] --> CORE["2. Schedule & Curve Builder"]
    CORE --> DUAL["3. Dual Valuation Engine (Exact + Fast Batch)"]
    DUAL --> ELAST["4. Primary Auction & Demand Elasticity"]
    ELAST --> OUT["5. Verified CLI, REST API & Web Dashboard"]
```

* **What it does:** Takes market interest rates and bond contract rules, generates exact future payment dates, prices the bonds using two cross-checked engines, clears primary investor demand, and serves verified outputs via CLI or a live web dashboard.

---

### 2. Dual-Engine Design: Solving Accuracy vs. Speed

```mermaid
flowchart TB
    SCHED["Contractual Cash-Flow Schedule"] --> EXACT["Exact Path: 28-Digit Decimal Oracle"]
    SCHED --> FAST["Fast Path: Flat Arrays + Numba Compiled Kernel"]
    EXACT -->|"Single-Trade Audit (28-digit Decimal)"| CHECK{"Automated Parity Check"}
    FAST -->|"10,000 Bonds in 0.669 ms (14.96M bonds/sec)"| CHECK
    CHECK -->|"Max Difference: 4.16e-16"| PASS["Zero Floating-Point Drift Guaranteed"]
```

* **Why it matters:** Standard `float64` math is fast but risks rounding drift; Python `Decimal` math is exact but slow at scale. Pairing both lets us price **10,000+ bonds in under 1 millisecond** while proving every number matches 28-digit financial arithmetic.

---

### 3. Primary Bond Issuance & Price Elasticity Flow

```mermaid
sequenceDiagram
    participant Issuer as Bond Issuer (Supply = Issue Size)
    participant Engine as Elasticity & Auction Engine
    participant Investors as Institutional Investors (Bids)

    Investors->>Engine: Submit limit prices & bid quantities
    Engine->>Engine: Build monotonic demand curve Q(P) & compute elasticity Ed
    Engine->>Engine: Find market-clearing cut-off price
    Engine-->>Investors: Allocate full fills above cut-off + fair pro-rata at cut-off
    Engine-->>Issuer: Report clearing price, bid-to-cover & optimal proceeds
```

* **Business impact:** Models how investor demand changes with bond price (`Ed`), clears primary bond auctions fairly without over-allocation, and identifies the proceeds-maximizing clearing price.

---

## Domain & Quantitative Coverage

| Module | Capabilities & Standards |
| :--- | :--- |
| **`src/daycount.py`** | `ACT/360`, `ACT/365F`, `ACT/ACT_ISDA`, `ACT/ACT_ICMA`, `30/360_US`, `30E/360`; `UNADJUSTED`, `FOLLOWING`, `MODIFIED_FOLLOWING`, `PRECEDING` calendar roll rules |
| **`src/schedule.py`** | `FIXED`, `ZERO`, `STEP_UP`, `AMORTIZING`, `FLOATING` instruments; EOM preservation; `SHORT_FRONT`, `LONG_FRONT`, `SHORT_BACK`, `LONG_BACK` stub periods |
| **`src/curve.py`** | Sequential par-to-zero bootstrapping; `LOG_LINEAR_DF` (piecewise-constant forwards), `LINEAR_ZERO`, and `CUBIC_ZERO` natural splines; parallel curve shifts |
| **`src/pricer_exact.py`** | 28-digit `Decimal` cash-flow discounting, Dirty/Clean parity, analytical Macaulay/Modified Duration, Convexity, DV01, safeguarded Newton-Bisection YTM & Z-spread solvers |
| **`src/pricer_batch.py`** | Zero-allocation CSR SoA packing and deterministic Numba `@njit(fastmath=False)` batch pricing and YTM inversion |
| **`src/elasticity.py`** | Isoelastic and logistic institutional demand models, unit-elastic proceeds optimization, and pro-rata `UNIFORM_DUTCH` / `DISCRIMINATORY` auction clearing |

---

## Verification & Benchmarks

### Core System Invariants Enforced (`tests/`)
* **Day-Count Invariants:** Exact anti-symmetry (`yf(a, b) = -yf(b, a)`), additivity across leap-year boundaries (`2024-02-29`), and month-end boundary protection under `MODIFIED_FOLLOWING`.
* **Schedule Conservation:** Exact principal conservation (`sum(principal) == face_value`) across amortizing/step-up/stubbed bonds and end-of-month date preservation.
* **Pricing & Greek Identities:** `Dirty = Clean + Accrued`, Par-Bond identity (`Coupon == YTM => Clean == Face`), strict price-yield monotonicity, YTM round-trip accuracy (`< 1e-10`), and second-order Taylor convexity parity.
* **Curve & Auction Integrity:** Exact par-instrument repricing (`1.00000000`) on bootstrapped curves, discount-factor monotonicity, and exact pro-rata auction allocation conservation.
* **Adversarial Generalization:** 80 randomized term-sheets (negative yields, short stubs, leap dates, zero-coupons) cross-verified for bit-exact determinism and parity against `Decimal`.

### Observed Performance (Python 3.12.5, NumPy 2.0.2, Numba 0.60.0)

| Metric | Observed Result |
| :--- | :--- |
| **Automated Test Suite (`tests/`)** | **24 / 24 passing** (`ruff check src tests` clean) |
| **Batch Pricing Latency (`p50` / `p95` / `p99`)** | `0.669 ms` / `0.757 ms` / `0.784 ms` (10,000 bonds / 78,341 cash flows) |
| **Pricing Throughput** | `14,955,507 bonds/sec` (`0.067 µs/bond`) |
| **Batch YTM Inversion (`p50`)** | `2.722 ms` (`3,673,904 bonds/sec`) |
| **Max Relative Price Error vs. `Decimal`** | `4.162e-16` |
| **Max Absolute YTM Error vs. `Decimal`** | `8.465e-16` |

<details>
<summary><strong>Sample Output: <code>python -m src.cli run --input data/sample_bonds.json</code></strong></summary>

```text
All 24 invariant & unit tests PASSED.

Portfolio Valuation (Settlement: 2026-12-07)
- IN-GSEC-2031-7.18  | FIXED      | 30E/360      | Dirty: 102.590668 | Clean: 100.336946 | ModDur: 3.8400 | Z-Sprd:   2.35 bps
- AAA-CORP-NCD-2029  | FIXED      | ACT/365F     | Dirty: 1042.856577| Clean: 1003.781234| ModDur: 2.1586 | Z-Sprd: 103.69 bps
- STEPUP-NBFC-2030   | STEP_UP    | ACT/ACT_ISDA | Dirty: 101.238307 | Clean: 99.861594  | ModDur: 2.8403 | Z-Sprd: 148.06 bps
- AMORT-PTC-2029     | AMORTIZING | ACT/360      | Dirty: 1012.152400| Clean: 999.049622 | ModDur: 1.2552 | Z-Sprd: 216.45 bps
- ZCB-CORP-2028      | ZERO       | ACT/ACT_ICMA | Dirty: 85.919773  | Clean: 85.919773  | ModDur: 1.8377 | Z-Sprd:  91.00 bps
- FRN-MIBOR-2030     | FLOATING   | 30/360_US    | Dirty: 102.431656 | Clean: 100.258323 | ModDur: 2.7386 | Z-Sprd: 104.74 bps

Primary Auction Clearing:
- Mechanism: UNIFORM_DUTCH | Issue Size: 500,000,000 | Bid-to-Cover: 2.02x | Clearing Price: 100.00 | Ed: -2.40

Batch Benchmark (10,000 bonds / 78,341 cash flows):
- Pricing Latency (p50/p95/p99): 0.669 / 0.757 / 0.784 ms | Throughput: 14,955,507 bonds/sec
- Max Rel Price Error vs 28-digit Decimal: 4.162e-16
```

</details>

Run the test suite directly:

```bash
python -m unittest discover -s tests -v
```

---

## Interactive Web Dashboard & REST API

Start the local FastAPI service on `http://127.0.0.1:8000`:

```bash
python -m uvicorn src.api:app --host 127.0.0.1 --port 8000
```

| Endpoint | Description |
| :--- | :--- |
| `GET /` | 4-tab interactive dashboard (Sample Portfolio, Custom Pricer, Auction Elasticity, Live Benchmark) |
| `GET /api/sample-portfolio` | Bootstrapped zero curve and exact valuations for `data/sample_bonds.json` |
| `POST /api/price` | Term-sheet valuation, YTM inversion, and full cash-flow schedule |
| `POST /api/elasticity` | Primary auction clearing and isoelastic demand sweep |
| `GET /api/benchmark?count=10000` | Live Numba SoA throughput and `Decimal` parity benchmark |

<details>
<summary><strong>Example REST Call: <code>POST /api/price</code></strong></summary>

```bash
curl -X POST http://127.0.0.1:8000/api/price \
  -H "Content-Type: application/json" \
  -d '{
    "face_value": 100.0,
    "coupon_rate": 0.08,
    "issue_date": "2025-01-15",
    "maturity_date": "2030-01-15",
    "settlement_date": "2026-01-15",
    "frequency": 2,
    "day_count": "30/360_US",
    "market_ytm": 0.08
  }'
```

</details>

---

## Repository Structure

```text
yubi-challenge-bond-pricing-/
├── README.md                 # System architecture, execution commands & benchmarks
├── SUBMISSION.md             # Technical engineering write-up (724 words)
├── Dockerfile                # Reproducible Python 3.12.5 container specification
├── pyproject.toml            # Pinned dependencies & Ruff configuration
├── requirements.txt          # Pinned runtime and API test dependencies
├── Makefile                  # `run`, `test`, `serve`, `benchmark`, `docker-build`
├── data/sample_bonds.json    # Benchmark par curve, sample bonds & auction order book
├── src/                      # Modular pricing, curve, batch, elasticity, CLI & API
└── tests/                    # Unit, invariant, randomized adversarial & API tests
```
