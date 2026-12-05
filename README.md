# Yubi High-Precision Bond Pricing & Elasticity Engine

> **Yubi Engineering Campus Challenge — Problem Statement 1**  
> **28-digit `Decimal` financial exactness meets ~15M bonds/sec Numba SoA throughput.**

[![Python 3.12](https://img.shields.io/badge/Python-3.12.5-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Numba JIT](https://img.shields.io/badge/Kernel-Numba%20SoA%20JIT-00A3E0)](https://numba.pydata.org/)
[![FastAPI](https://img.shields.io/badge/API%20%26%20UI-FastAPI-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Invariants](https://img.shields.io/badge/Invariant%20Tests-24%2F24%20Passing-22C55E)](#empirical-proof--benchmarks)

---

## Why This Architecture?

Fixed-income systems usually force an uncomfortable compromise: **exact decimal math that stalls at portfolio scale**, or **fast `float64` loops that silently drift on day-count and stub boundaries**.

This engine resolves that trade-off with a **Dual-Engine Architecture**:
1. **28-Digit `Decimal` Reference Oracle (`src/pricer_exact.py`)** — Audits single-bond valuations, contractual schedules, YTM/Z-spread inversions, and analytical Greeks to machine-verified financial precision.
2. **Numba-Compiled Structure-of-Arrays (SoA) Kernel (`src/pricer_batch.py`)** — Packs heterogeneous cash-flow schedules into contiguous CSR `float64` buffers (`fastmath=False` for strict IEEE-754 determinism) and evaluates **10,000 bonds in `0.669 ms` (`p50`)** with **`4.162e-16` max relative error** against the `Decimal` oracle.

---

## Quick Start — One-Command Execution

Run the full invariant suite, zero-curve bootstrap, 6-bond institutional portfolio valuation, primary auction clearing, and 10,000-bond throughput benchmark in **one command** (<10 seconds):

```bash
make run
```

Or run directly with Python:

```bash
python -m src.cli run --input data/sample_bonds.json
```

Or run inside a clean, pinned Docker container:

```bash
docker build -t yubi-bond-pricer:latest . && docker run --rm yubi-bond-pricer:latest
```

---

## System Architecture

```mermaid
flowchart TB
    subgraph Inputs["1. Market Data & Term-Sheets"]
        M["Market Par Quotes & Holiday Calendar"]
        T["Bond Term-Sheets (Fixed / Zero / Step-Up / Amortizing / FRN)"]
        BIDS["Primary Book-Building Bids & Elasticity Params"]
    end

    subgraph Core["2. Deterministic Domain Core"]
        CURVE["ZeroCurve Bootstrapper (src/curve.py)"]
        DC["Day-Count & Business-Day Engine (src/daycount.py)"]
        SCHED["Cash-Flow Schedule Generator (src/schedule.py)"]
    end

    subgraph Engines["3. Dual Valuation & Clearing Engines"]
        EXACT["28-Digit Decimal Oracle (src/pricer_exact.py)"]
        PACK["CSR Structure-of-Arrays Packer (src/pricer_batch.py)"]
        JIT["Numba JIT IEEE-754 Kernels (pricer_batch.py)"]
        ELAST["Demand Elasticity & Auction Clearer (src/elasticity.py)"]
    end

    subgraph Surfaces["4. Verification & Delivery Surfaces"]
        TESTS["24 Invariant & Adversarial Tests (tests/)"]
        CLI["One-Command CLI & Benchmarker (src/cli.py)"]
        API["FastAPI REST + 4-Tab Web Dashboard (src/api.py)"]
    end

    M --> CURVE
    T --> DC
    DC --> SCHED
    CURVE --> EXACT
    SCHED --> EXACT
    SCHED --> PACK
    PACK --> JIT
    EXACT <-->|"Cross-Verified Error <= 4.16e-16"| JIT
    EXACT --> ELAST
    BIDS --> ELAST
    EXACT --> TESTS
    JIT --> TESTS
    ELAST --> CLI
    JIT --> CLI
    EXACT --> API
    ELAST --> API
    JIT --> API
```

---

## Memory Layout: Why the Batch Kernel Hits 14.96M Bonds/Sec

Instead of iterating over scattered Python `CashFlow` objects (pointer chasing + cache misses), `pack_bonds_to_soa()` flattens variable-length bond schedules into contiguous **Compressed Sparse Row (CSR)** `float64` arrays so the Numba kernel streams sequentially through CPU L1/L2 cache:

```mermaid
flowchart LR
    B0["Bond 0 (2 CFs)"] --> OFF["cf_offsets: [0, 2, 6, ...]"]
    B1["Bond 1 (4 CFs)"] --> OFF
    OFF --> TIM["cf_times: [0.50, 1.00, 0.25, 0.50, 0.75, 1.00, ...]"]
    OFF --> AMT["cf_amounts: [4.0, 104.0, 2.1, 2.1, 2.1, 102.1, ...]"]
    TIM --> KERNEL["@njit(fastmath=False) Single-Pass Price + Greeks Kernel"]
    AMT --> KERNEL
    KERNEL --> OUT["dirty / clean / mac_dur / mod_dur / convexity / dv01"]
```

---

## Request Lifecycle: Valuation & Primary Auction Clearing

```mermaid
sequenceDiagram
    actor User as Institutional User / Evaluator
    participant API as FastAPI / CLI (api.py, cli.py)
    participant Curve as ZeroCurve (curve.py)
    participant Exact as Decimal Oracle (pricer_exact.py)
    participant Elast as Auction Engine (elasticity.py)

    User->>API: Submit portfolio JSON / custom term-sheet + bids
    API->>Curve: Bootstrap par quotes (Log-Linear DF bisection)
    Curve-->>API: Arbitrage-free ZeroCurve (tenors, zero rates, DFs)
    API->>Exact: Generate schedules + compute price, Greeks, Z-spread
    Exact-->>API: 28-digit Decimal Dirty/Clean Price, Dur, Conv, DV01
    API->>Elast: Clear investor limit bids (Uniform Dutch / Discriminatory)
    Elast-->>API: Clearing price, pro-rata fills & implied elasticity
    API-->>User: Structured JSON / Rich CLI tables / Dashboard KPIs
```

---

## Observed Quantitative Charts

### 1. Bootstrapped Zero-Rate Curve (`data/sample_bonds.json`)

```mermaid
xychart-beta
    title "Bootstrapped Continuous Zero-Rate Curve (Log-Linear DF)"
    x-axis ["0.25Y", "0.50Y", "1Y", "2Y", "3Y", "5Y", "7Y", "10Y"]
    y-axis "Zero Rate (%)" 6.0 --> 7.5
    bar [6.3985, 6.4741, 6.6118, 6.7409, 6.8324, 6.9793, 7.0663, 7.1583]
    line [6.3985, 6.4741, 6.6118, 6.7409, 6.8324, 6.9793, 7.0663, 7.1583]
```

### 2. Batch Latency Profile (10,000 Heterogeneous Bonds / 78,341 Cash Flows)

```mermaid
xychart-beta
    title "10,000-Bond Numba SoA Kernel Latency (ms, lower is better)"
    x-axis ["Pricing p50", "Pricing p95", "Pricing p99", "YTM Solve p50"]
    y-axis "Latency (ms)" 0 --> 3.0
    bar [0.669, 0.757, 0.784, 2.722]
```

---

## Interactive Web Dashboard (`localhost:8000`)

Launch the zero-CDN FastAPI dashboard & REST API to inspect valuations interactively:

```bash
python -m uvicorn src.api:app --host 127.0.0.1 --port 8000
```

| Tab / Endpoint | What You Can Explore Live |
| :--- | :--- |
| **`/` (Dashboard)** | 4-tab dark UI: Sample Portfolio, Custom Pricer, Auction Elasticity, Live Benchmark |
| `GET /api/sample-portfolio` | Bootstrapped zero-rate curve + 6 diverse bonds (`FIXED`, `STEP_UP`, `AMORTIZING`, `ZERO`, `FLOATING`) |
| `POST /api/price` | Price any custom term-sheet or invert YTM + inspect the full cash-flow schedule |
| `POST /api/elasticity` | Clear primary book-building auctions (`UNIFORM_DUTCH` / `DISCRIMINATORY`) + isoelastic demand sweep |
| `GET /api/benchmark?count=10000` | Trigger a live Numba SoA throughput & `Decimal` parity audit |

---

## Core Capabilities

| Pillar | What's Implemented |
| :--- | :--- |
| **Day-Count & Calendars** | `ACT/360`, `ACT/365F`, `ACT/ACT_ISDA`, `ACT/ACT_ICMA`, `30/360_US`, `30E/360` + `UNADJUSTED`, `FOLLOWING`, `MODIFIED_FOLLOWING`, `PRECEDING` |
| **Complex Term-Sheets** | `FIXED`, `ZERO`, `STEP_UP`, `AMORTIZING`, `FLOATING` + EOM preservation + `SHORT_FRONT`, `LONG_FRONT`, `SHORT_BACK`, `LONG_BACK` stubs |
| **Yield Curves** | Sequential par-to-zero bootstrapping with `LOG_LINEAR_DF` (positive piecewise-constant forwards), `LINEAR_ZERO`, and `CUBIC_ZERO` splines |
| **Pricing & Risk Greeks** | Dirty/Clean Price, Accrued Interest, Safeguarded Newton-Bisection YTM & Z-Spread solvers, Macaulay/Modified Duration, Convexity, DV01 |
| **Price Elasticity of Demand** | Isoelastic $Q(P)=Q_0(P/P_0)^\varepsilon$ & logistic demand models, unit-elastic revenue optimum, and pro-rata Dutch/Discriminatory auction clearing |

---

## Empirical Proof & Benchmarks

Verified on Python 3.12.5, NumPy 2.0.2, Numba 0.60.0 (`10,000` heterogeneous bonds / `78,341` cash flows):

| Metric | Observed Result |
| :--- | :--- |
| **Automated Invariant Suite (`tests/`)** | **24 / 24 passing** (`ruff check src tests` clean) |
| **Batch Pricing Latency (`p50` / `p95` / `p99`)** | **`0.669 ms` / `0.757 ms` / `0.784 ms`** |
| **Pricing Throughput** | **`14,955,507 bonds/sec`** (`0.067 µs/bond`) |
| **Batch YTM Solver (`p50`)** | **`2.722 ms`** (`3,673,904 bonds/sec`) |
| **Max Price Error vs. 28-digit `Decimal`** | **`4.162e-16`** |
| **Max YTM Error vs. 28-digit `Decimal`** | **`8.465e-16`** |

Run the automated test suite directly:

```bash
python -m unittest discover -s tests -v
```

---

## Repository Layout

```text
yubi-challenge-bond-pricing-/
├── README.md                 # Architecture diagrams, charts, quick start & benchmarks
├── SUBMISSION.md             # Concise 8-section engineering report (724 words)
├── Dockerfile                # Reproducible Python 3.12.5 container
├── pyproject.toml            # Strict == pinned dependencies & Ruff config
├── requirements.txt          # Pinned runtime + TestClient dependencies
├── Makefile                  # `make run`, `make test`, `make serve`, `make benchmark`
├── data/sample_bonds.json    # Market par curve, 6 diverse bonds & auction book
├── src/                      # Modular pricing, curve, batch, elasticity, CLI & API
└── tests/                    # 24 unit, invariant, adversarial & API tests
```
