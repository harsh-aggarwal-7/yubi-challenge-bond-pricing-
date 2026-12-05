**Submission Header:** Problem 1 – High-Precision Bond Pricing Engine  
**Candidate Name:** [REPLACE_WITH_FULL_NAME]  
**Institution & Roll Identifier:** [REPLACE_WITH_COLLEGE_NAME | REPLACE_WITH_ROLL_NUMBER]  
**GitHub Repository Link:** [REPLACE_WITH_PUBLIC_GITHUB_URL]  
**Target Commit Hash:** [REPLACE_WITH_7_TO_40_CHAR_COMMIT_SHA]  

---

### 1. Problem Definition
Institutional debt platforms require a deterministic, low-latency bond pricing engine that prevents floating-point drift across complex term-sheets while scaling to portfolio-wide risk runs and primary-issuance clearing. The system must bootstrap arbitrage-free yield curves from market par instruments, generate exact cash-flow schedules under varied day-count and stub conventions, compute prices, yields, and Greeks accurately, and model price elasticity of demand.

### 2. Solution Approach with Usecase
From an institutional user's perspective, the workflow has four steps:
1. **Market Calibration:** Ingest benchmark par quotes and holiday calendars to bootstrap a continuous zero-rate curve.
2. **Term-Sheet Valuation:** Parse fixed, zero-coupon, step-up, amortizing, or floating term-sheets, build cash-flow schedules, and compute dirty/clean prices, accrued interest, YTM, Duration, Convexity, DV01, and Z-spread.
3. **Batch Risk Scoring:** Pack heterogeneous schedules into contiguous buffers for compiled portfolio repricing.
4. **Primary Book-Building:** Input investor limit bids and elasticity parameters to clear primary auctions and quantify demand sensitivity ($E_d$).

**Decision Trade-Off:** We chose a **dual-engine architecture**—a 28-digit `Decimal` reference oracle paired with a Numba-compiled `float64` Structure-of-Arrays (SoA) batch kernel—instead of pure `Decimal` everywhere (too slow at scale) or `float64` alone (harder to audit rounding boundaries).

### 3. User Interface Design
A zero-CDN FastAPI dashboard (`/` on `localhost:8000`) provides four tabs: (1) Sample Portfolio & Zero Curve table, (2) Interactive Term-Sheet Pricer with cash-flow schedule, (3) Primary Auction Clearing & Elasticity simulator, and (4) Live Batch Throughput & Parity benchmarker.

### 4. System Architecture & Technical Approach
* **Mathematical Formulation:** Dirty price discounts cash flows $CF_k$ at year fractions $t_k$ via $P = \sum_k CF_k (1 + y/m)^{-m t_k}$, with analytical Macaulay/Modified Duration, Convexity, and $DV01 = D_{mod} P \cdot 10^{-4}$. Curves use log-linear discount-factor interpolation ($\ln DF(t)$ linear), guaranteeing piecewise-constant forward rates and arbitrage monotonicity. Demand elasticity evaluates isoelastic $Q(P) = Q_0 (P/P_0)^\varepsilon$ and logistic models alongside discrete Dutch/discriminatory clearing.
* **Data Structures & Primitives:** `src/pricer_exact.py` uses 28-digit `Decimal` arithmetic. `src/pricer_batch.py` packs schedules into Compressed Sparse Row (CSR) `float64` buffers (`cf_offsets`, `cf_times`, `cf_amounts`) processed by `@numba.njit(fastmath=False)` kernels for cache-local execution and IEEE-754 determinism. YTM inversion uses safeguarded Newton-Raphson with bisection fallback.

### 5. Invariants, Concurrency & Edge Conditions
Verified invariants in `tests/`:
* **Day-Count Additivity & Anti-Symmetry:** $yf(a,b)+yf(b,c)=yf(a,c)$ across leap years (`2024-02-29`).
* **Pricing & Greek Identities:** $P_{dirty} = P_{clean} + AI$, Par Bond identity ($C=y \implies P_{clean}=F$), strict monotonicity ($\partial P/\partial y < 0$), $|P(YTM(P))-P| < 10^{-10}$, and second-order Taylor convexity parity.
* **Auction Conservation:** $\sum alloc_i = \min(\text{IssueSize}, \sum req_i)$ with deterministic pro-rata marginal fills.
* **Edge & Adversarial Cases:** Negative yields ($-2\%$), zero-coupon/step-up/amortizing schedules, Feb 29 EOM preservation, Modified Following month-end rollbacks, and 80 randomized adversarial term-sheets cross-checked against `Decimal`.
* **Concurrency:** Term-sheets, calendars, and results are immutable (`frozen=True` dataclasses); SoA kernels read immutable buffers and write pre-allocated thread-safe outputs.

### 6. Empirical Benchmarks & Performance Metrics
*Environment:* Python 3.12.5, NumPy 2.0.2, Numba 0.60.0 on Windows x86_64 (10,000 heterogeneous bonds, 78,341 cash flows, 12–15 iterations post-warmup):
* **Invariant Suite:** 24/24 tests passing in 1.99s; `ruff` lint clean.
* **Batch Pricing Latency (`p50` / `p95` / `p99`):** `0.669 ms` / `0.757 ms` / `0.784 ms` (`14.96M bonds/sec`, `0.067 µs/bond`).
* **Batch YTM Solve (`p50`):** `2.722 ms` (`3.67M bonds/sec`).
* **Dual-Engine Parity:** Max relative price error vs. `Decimal` is `4.162e-16`; max YTM error is `8.465e-16`.

### 7. Trade-Off Analysis & Scalability Limits
* **Trade-Offs:** Pre-packing schedules into CSR SoA buffers trades an $O(\text{CF})$ Python marshalling step for microsecond pricing/shocking; `fastmath=False` sacrifices ~10–15% FMA speed for cross-CPU determinism.
* **10× Scale Bottlenecks & Remediation:** At 100k+ bonds (1M+ cash flows), Python object-to-CSR packing (`pack_bonds_to_soa`) dominates runtime. **Remediation:** ingest Arrow/Parquet columnar feeds directly into CSR buffers and enable `@njit(parallel=True)` `prange` sharding across cores.

### 8. AI Assistance Audit Log (Mandatory)
* **AI Tools Utilized:** Antigravity (Gemini 4 Hydrogen).
* **Diagnosed Flaw & Fix:** During initial validation on `ZCB-CORP-2028` (`ACT/ACT_ICMA`, 3-year zero-coupon bond), `_time_to_cashflows` clamped `frequency = max(term.frequency, 1)` and passed the 3-year `(issue_date, maturity_date)` span as `ref_start`/`ref_end`. Consequently, `_act_act_icma_decimal` saw `settlement_date` inside `[ref_start, ref_end]` and divided remaining days by the 3-year span—returning `t = 0.661` (`ModDur = 0.6`) instead of `~1.98` years. **Fix:** Updated `_act_act_icma_decimal` to delegate `frequency <= 0` to `ACT/ACT_ISDA` and reject multi-year reference spans, verified via `test_act_act_icma_zero_coupon_multi_year_period`.
