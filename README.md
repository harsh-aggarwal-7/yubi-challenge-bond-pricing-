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

## System Architecture

```mermaid
flowchart TB
    subgraph Inputs["Market Data & Term-Sheet Ingestion"]
        M["Market Par Instruments & Holiday Calendar"]
        T["Term-Sheets (Fixed / Zero / Step-Up / Amortizing / FRN)"]
        BIDS["Primary Book-Building Bids & Elasticity Parameters"]
    end

    subgraph Core["Deterministic Financial Core"]
        CURVE["ZeroCurve Bootstrapper (src/curve.py)"]
        DC["Day-Count & Calendar Engine (src/daycount.py)"]
        SCHED["Cash-Flow Schedule Generator (src/schedule.py)"]
    end

    subgraph Engines["Dual Valuation & Clearing Engines"]
        EXACT["28-Digit Decimal Reference Oracle (src/pricer_exact.py)"]
        PACK["CSR SoA Buffer Packer (src/pricer_batch.py)"]
        JIT["Numba JIT IEEE-754 Kernels (src/pricer_batch.py)"]
        ELAST["Demand Elasticity & Auction Clearer (src/elasticity.py)"]
    end

    subgraph Delivery["Verification & Service Layer"]
        TESTS["Invariant & Adversarial Test Suite (tests/)"]
        CLI["CLI Evaluation Runner (src/cli.py)"]
        API["FastAPI REST Service & Dashboard (src/api.py)"]
    end

    M --> CURVE
    T --> DC
    DC --> SCHED
    CURVE --> EXACT
    SCHED --> EXACT
    SCHED --> PACK
    PACK --> JIT
    EXACT <-->|"Parity <= 4.16e-16"| JIT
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

### Contiguous CSR Memory Layout (Batch Kernel)

Variable-length bond cash flows are packed into flat CSR `float64` arrays prior to kernel dispatch to eliminate Python object traversal and preserve L1/L2 cache locality:

```mermaid
flowchart LR
    B0["Bond 0 (2 Cash Flows)"] --> OFF["cf_offsets: [0, 2, 6, ...]"]
    B1["Bond 1 (4 Cash Flows)"] --> OFF
    OFF --> TIM["cf_times: [t0, t1, t2, ...]"]
    OFF --> AMT["cf_amounts: [cf0, cf1, cf2, ...]"]
    TIM --> KERNEL["@njit(fastmath=False) Single-Pass Valuation & Greeks"]
    AMT --> KERNEL
    KERNEL --> OUT["dirty_price | clean_price | mac_dur | mod_dur | convexity | dv01"]
```

### Valuation & Auction Clearing Flow

```mermaid
sequenceDiagram
    participant Client as CLI / REST Client
    participant Engine as API / Runner
    participant Curve as ZeroCurve
    participant Oracle as Decimal Oracle
    participant Auction as Elasticity Engine

    Client->>Engine: Portfolio JSON / Custom Term-Sheet + Bids
    Engine->>Curve: Bootstrap par rates (Log-Linear DF bisection)
    Curve-->>Engine: Arbitrage-free ZeroCurve
    Engine->>Oracle: Generate schedule, price, Greeks & Z-spread
    Oracle-->>Engine: 28-digit Decimal valuation metrics
    Engine->>Auction: Clear limit bids & evaluate demand elasticity
    Auction-->>Engine: Clearing price, pro-rata allocations & Ed
    Engine-->>Client: Structured JSON / CLI Tables / Web UI
```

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

Measured on Python 3.12.5, NumPy 2.0.2, and Numba 0.60.0 (`10,000` heterogeneous bonds / `78,341` cash flows):

| Metric | Observed Result |
| :--- | :--- |
| **Automated Test Suite (`tests/`)** | **24 / 24 passing** (`ruff check src tests` clean) |
| **Batch Pricing Latency (`p50` / `p95` / `p99`)** | `0.669 ms` / `0.757 ms` / `0.784 ms` |
| **Pricing Throughput** | `14,955,507 bonds/sec` (`0.067 µs/bond`) |
| **Batch YTM Inversion (`p50`)** | `2.722 ms` (`3,673,904 bonds/sec`) |
| **Max Relative Price Error vs. `Decimal`** | `4.162e-16` |
| **Max Absolute YTM Error vs. `Decimal`** | `8.465e-16` |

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
