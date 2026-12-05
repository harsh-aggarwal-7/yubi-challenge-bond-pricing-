"""Price elasticity of demand modeling & primary issuance auction clearing engine."""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Sequence


class AuctionMechanism(str, Enum):
    UNIFORM_DUTCH = "UNIFORM_DUTCH"
    DISCRIMINATORY = "DISCRIMINATORY"


@dataclass(frozen=True)
class InvestorBid:
    investor: str
    limit_dirty_price: float
    quantity: float

    def __post_init__(self) -> None:
        if self.limit_dirty_price <= 0.0:
            raise ValueError("limit_dirty_price must be positive")
        if self.quantity <= 0.0:
            raise ValueError("quantity must be positive")


@dataclass(frozen=True)
class BidAllocation:
    investor: str
    limit_dirty_price: float
    requested_quantity: float
    allocated_quantity: float
    execution_price: float
    fill_ratio: float


@dataclass(frozen=True)
class AuctionClearingResult:
    mechanism: AuctionMechanism
    issue_size: float
    total_demand: float
    total_allocated: float
    bid_to_cover: float
    clearing_price: float
    weighted_avg_price: float
    total_proceeds: float
    implied_arc_elasticity: float
    allocations: tuple[BidAllocation, ...]
    demand_curve_points: tuple[tuple[float, float], ...]


@dataclass(frozen=True)
class ContinuousElasticityPoint:
    price: float
    quantity_demanded: float
    point_price_elasticity: float
    marginal_proceeds: float
    total_proceeds: float
    yield_elasticity_approx: float | None = None


def evaluate_isoelastic_demand(
    price: float,
    reference_price: float,
    base_demand: float,
    epsilon: float,
    modified_duration: float | None = None,
    ytm: float | None = None,
) -> ContinuousElasticityPoint:
    """Evaluate isoelastic demand Q(P) = Q0 * (P / P0)^epsilon for epsilon < 0."""
    if price <= 0.0 or reference_price <= 0.0 or base_demand <= 0.0:
        raise ValueError("price, reference_price, and base_demand must be positive")
    if epsilon >= 0.0:
        raise ValueError(f"Demand elasticity epsilon must be negative, got {epsilon}")

    q = base_demand * ((price / reference_price) ** epsilon)
    marginal_rev = q * (1.0 + epsilon)
    y_elast = (
        -epsilon * modified_duration * ytm
        if (modified_duration is not None and ytm is not None)
        else None
    )
    return ContinuousElasticityPoint(
        price=price,
        quantity_demanded=q,
        point_price_elasticity=epsilon,
        marginal_proceeds=marginal_rev,
        total_proceeds=price * q,
        yield_elasticity_approx=y_elast,
    )


def evaluate_logistic_demand_curve(
    prices: Sequence[float],
    q_max: float,
    p_mid: float,
    steepness_beta: float,
    modified_duration: float | None = None,
    ytm: float | None = None,
) -> list[ContinuousElasticityPoint]:
    """Evaluate S-curve institutional demand Q(P) = Q_max / (1 + exp(beta*(P - P_mid)))."""
    if q_max <= 0.0 or p_mid <= 0.0 or steepness_beta <= 0.0:
        raise ValueError("q_max, p_mid, and steepness_beta must be strictly positive")

    points: list[ContinuousElasticityPoint] = []
    for p in prices:
        if p <= 0.0:
            raise ValueError("All prices must be positive")
        z = max(min(steepness_beta * (p - p_mid), 60.0), -60.0)
        share = 1.0 / (1.0 + math.exp(z))
        q = q_max * share
        # Exact analytical derivative: dQ/dP = -beta * Q * (1 - share) => E_d = -beta * P * (1 - share)
        ed = -steepness_beta * p * (1.0 - share)
        mr = q * (1.0 + ed)
        y_elast = (
            -ed * modified_duration * ytm
            if (modified_duration is not None and ytm is not None)
            else None
        )
        points.append(
            ContinuousElasticityPoint(
                price=p,
                quantity_demanded=q,
                point_price_elasticity=ed,
                marginal_proceeds=mr,
                total_proceeds=p * q,
                yield_elasticity_approx=y_elast,
            )
        )
    return points


def find_optimal_clearing_price_logistic(
    issue_size: float,
    q_max: float,
    p_mid: float,
    steepness_beta: float,
    p_min: float = 80.0,
    p_max: float = 120.0,
) -> tuple[float, float]:
    """Find highest feasible clearing price where Q(P) >= issue_size (capped by unit-elastic optimum)."""
    if issue_size <= 0.0 or issue_size > q_max:
        raise ValueError("issue_size must lie in (0, q_max]")

    # Exact clearing price solving Q(P) = issue_size
    ratio = (q_max / issue_size) - 1.0
    p_clear = p_mid + (math.log(ratio) / steepness_beta if ratio > 0 else -1e9)
    p_clear = max(p_min, min(p_max, p_clear))

    # Proceeds-maximizing unconstrained price where E_d(P*) = -1 via bisection
    lo, hi = p_min, p_max
    for _ in range(70):
        mid = 0.5 * (lo + hi)
        pt = evaluate_logistic_demand_curve([mid], q_max, p_mid, steepness_beta)[0]
        if pt.point_price_elasticity < -1.0:
            hi = mid
        else:
            lo = mid
    p_rev_opt = 0.5 * (lo + hi)
    return p_clear, p_rev_opt


def clear_primary_auction(
    bids: Sequence[InvestorBid],
    issue_size: float,
    face_value: float = 100.0,
    mechanism: AuctionMechanism = AuctionMechanism.UNIFORM_DUTCH,
) -> AuctionClearingResult:
    """Clear a primary bond book-building auction with exact pro-rata conservation."""
    if issue_size <= 0.0:
        raise ValueError("issue_size must be positive")
    if not bids:
        raise ValueError("At least one bid is required")

    # Sort descending by limit price; deterministic tie-breaking by investor name
    sorted_bids = sorted(
        bids, key=lambda b: (-b.limit_dirty_price, b.investor)
    )
    total_demand = sum(b.quantity for b in sorted_bids)

    # Group by distinct price levels to construct exact monotonic cumulative demand curve
    price_levels: list[float] = []
    level_qtys: list[float] = []
    for b in sorted_bids:
        if not price_levels or abs(price_levels[-1] - b.limit_dirty_price) > 1e-12:
            price_levels.append(b.limit_dirty_price)
            level_qtys.append(b.quantity)
        else:
            level_qtys[-1] += b.quantity

    cum_demand: list[float] = []
    running = 0.0
    for q in level_qtys:
        running += q
        cum_demand.append(running)

    demand_curve = tuple(zip(price_levels, cum_demand))

    # Determine cut-off clearing price
    cutoff_idx = len(price_levels) - 1
    for i, cd in enumerate(cum_demand):
        if cd >= issue_size - 1e-9:
            cutoff_idx = i
            break
    clearing_price = price_levels[cutoff_idx]

    # Allocate deterministically with exact pro-rata at marginal cutoff tier
    remaining = issue_size
    allocs: list[BidAllocation] = []

    # Group allocations per price tier
    for p_lvl, tier_qty in zip(price_levels, level_qtys):
        tier_bids = [b for b in sorted_bids if abs(b.limit_dirty_price - p_lvl) <= 1e-12]
        if p_lvl > clearing_price + 1e-12:
            take_ratio = 1.0 if remaining >= tier_qty else remaining / tier_qty
        elif abs(p_lvl - clearing_price) <= 1e-12:
            take_ratio = min(1.0, remaining / tier_qty) if tier_qty > 0 else 0.0
        else:
            take_ratio = 0.0

        tier_taken = 0.0
        for b in tier_bids:
            qty_alloc = b.quantity * take_ratio
            tier_taken += qty_alloc
            exec_p = (
                clearing_price
                if mechanism == AuctionMechanism.UNIFORM_DUTCH
                else b.limit_dirty_price
            )
            allocs.append(
                BidAllocation(
                    investor=b.investor,
                    limit_dirty_price=b.limit_dirty_price,
                    requested_quantity=b.quantity,
                    allocated_quantity=qty_alloc,
                    execution_price=exec_p,
                    fill_ratio=qty_alloc / b.quantity,
                )
            )
        remaining = max(0.0, remaining - tier_taken)

    total_allocated = sum(a.allocated_quantity for a in allocs)
    total_proceeds = sum(
        a.allocated_quantity * (a.execution_price / face_value) for a in allocs
    )
    weighted_avg_price = (
        (total_proceeds / total_allocated) * face_value if total_allocated > 0 else 0.0
    )

    # Arc elasticity around clearing level using midpoint formula
    if len(price_levels) >= 2:
        idx_hi = max(0, cutoff_idx - 1)
        idx_lo = min(len(price_levels) - 1, cutoff_idx + 1)
        if idx_hi == idx_lo:
            arc_e = 0.0
        else:
            p1, q1 = price_levels[idx_hi], cum_demand[idx_hi]
            p2, q2 = price_levels[idx_lo], cum_demand[idx_lo]
            dp_mid = (p2 - p1) / (0.5 * (p1 + p2))
            dq_mid = (q2 - q1) / (0.5 * (q1 + q2))
            arc_e = dq_mid / dp_mid if abs(dp_mid) > 1e-12 else 0.0
    else:
        arc_e = 0.0

    return AuctionClearingResult(
        mechanism=mechanism,
        issue_size=issue_size,
        total_demand=total_demand,
        total_allocated=total_allocated,
        bid_to_cover=total_demand / issue_size,
        clearing_price=clearing_price,
        weighted_avg_price=weighted_avg_price,
        total_proceeds=total_proceeds,
        implied_arc_elasticity=arc_e,
        allocations=tuple(allocs),
        demand_curve_points=demand_curve,
    )
