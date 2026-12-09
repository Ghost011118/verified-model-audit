"""Label-free planning and label-dependent certificates for a finite audit batch."""
from dataclasses import dataclass
from fractions import Fraction

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linprog, milp


@dataclass(frozen=True)
class Design:
    membership: np.ndarray
    incidence: np.ndarray
    sizes: np.ndarray


def design(incumbent, candidates, groups):
    membership = np.tile(groups, (1, candidates.shape[1]))
    disagreement = np.repeat(candidates != incumbent[:, None], groups.shape[1], axis=1)
    sizes = membership.sum(axis=0)
    if np.any(sizes == 0):
        raise ValueError("audit groups must be nonempty")
    return Design(membership, membership & disagreement, sizes)


def demands(batch, width_pp):
    # Width 2r/n is at most width_pp/100 exactly when r <= floor(width_pp*n/200).
    unresolved_cap = width_pp * batch.sizes // 200
    return np.maximum(0, batch.incidence.sum(axis=0) - unresolved_cap)


def verify_plan(incidence, need, indices):
    indices = np.asarray(indices, dtype=np.int64)
    if len(indices) != len(np.unique(indices)):
        raise ValueError("duplicate audit rows")
    if np.any(indices < 0) or np.any(indices >= len(incidence)):
        raise ValueError("audit row out of bounds")
    if not np.all(incidence[indices].sum(axis=0) >= need):
        raise ValueError("at least one width target is missed")


def verify_dual(signatures, counts, need, multipliers, scale):
    """Evaluate a rational lower bound with exact Python integers."""
    if scale <= 0 or any(x < 0 for x in multipliers) or len(multipliers) != len(need):
        raise ValueError("invalid dual multipliers")
    price = sum(int(d) * x for d, x in zip(need, multipliers))
    for signature, capacity in zip(signatures, counts):
        charge = sum(x for included, x in zip(signature, multipliers) if included)
        price -= int(capacity) * max(0, charge - scale)
    return Fraction(price, scale)


def exact_plan(incidence, need):
    if not need.any():
        return np.array([], dtype=np.int64), {
            "signatures": 0, "dual_numerator": 0, "dual_denominator": 1,
            "dual_ceiling": 0, "dual_multipliers": [0] * len(need), "dual_scale": 1,
            "solver_gap": 0.0,
        }

    active = np.flatnonzero(incidence.any(axis=1))
    signatures, inverse, counts = np.unique(
        incidence[active], axis=0, return_inverse=True, return_counts=True
    )
    matrix = signatures.T.astype(float)
    cost = np.ones(len(counts))
    result = milp(
        cost, integrality=np.ones(len(counts)), bounds=Bounds(0, counts),
        constraints=LinearConstraint(matrix, need, np.inf),
        options={"mip_rel_gap": 0},
    )
    if result.status != 0 or result.x is None:
        raise RuntimeError(f"integer solve failed: {result.message}")
    allocation = np.rint(result.x).astype(int)
    if np.any(allocation < 0) or np.any(allocation > counts):
        raise ValueError("solver allocation exceeds available rows")
    index_order = np.argsort(inverse, kind="stable")
    groups = np.split(active[index_order], np.cumsum(counts)[:-1])
    selected = np.sort(np.concatenate([group[:k] for group, k in zip(groups, allocation)]))
    verify_plan(incidence, need, selected)

    relaxation = linprog(cost, A_ub=-matrix, b_ub=-need,
                        bounds=list(zip(np.zeros(len(counts)), counts)), method="highs")
    if not relaxation.success:
        raise RuntimeError(f"relaxation failed: {relaxation.message}")
    scale = 1_000_000
    multipliers = [max(0, round(-x * scale)) for x in relaxation.ineqlin.marginals]
    lower_bound = verify_dual(signatures, counts, need, multipliers, scale)
    ceiling = -(-lower_bound.numerator // lower_bound.denominator)
    if ceiling > len(selected):
        raise AssertionError("certified lower bound exceeds feasible plan")
    return selected, {
        "signatures": len(signatures), "dual_numerator": lower_bound.numerator,
        "dual_denominator": lower_bound.denominator, "dual_ceiling": ceiling,
        "dual_multipliers": multipliers, "dual_scale": scale,
        "solver_gap": float(result.mip_gap),
    }


def sequential_plan(incidence, need, order):
    included = np.zeros(len(incidence), dtype=bool)
    for col, target in enumerate(need):
        deficit = target - incidence[included, col].sum()
        if deficit > 0:
            pool = order[incidence[order, col] & ~included[order]]
            included[pool[:deficit]] = True
    return np.flatnonzero(included)


def greedy_plan(incidence, need):
    active = np.flatnonzero(incidence.any(axis=1))
    signatures, inverse, counts = np.unique(
        incidence[active], axis=0, return_inverse=True, return_counts=True
    )
    if not need.any():
        return np.array([], dtype=np.int64)
    order = np.argsort(inverse, kind="stable")
    pools = np.split(active[order], np.cumsum(counts)[:-1])
    used = np.zeros(len(pools), dtype=int)
    deficit = need.copy()
    selected = []
    while deficit.any():
        gain = signatures[:, deficit > 0].sum(axis=1)
        gain[used == counts] = 0
        signature = int(np.argmax(gain))
        if not gain[signature]:
            raise ValueError("width targets infeasible")
        selected.append(pools[signature][used[signature]])
        used[signature] += 1
        deficit = np.maximum(0, deficit - signatures[signature])
    return np.sort(selected)


def prefix_plan(incidence, need, order):
    if not need.any():
        return np.array([], dtype=np.int64)
    works = np.all(np.cumsum(incidence[order], axis=0) >= need, axis=1)
    if not works.any():
        raise ValueError("order cannot meet the width targets")
    return order[:np.argmax(works) + 1]


def certificate(batch, incumbent, candidates, indices, audited_labels):
    """Return integer lower/upper numerators and unresolved counts."""
    selected = np.asarray(indices, dtype=np.int64)
    if len(selected) != len(audited_labels):
        raise ValueError("one label per selected row is required")
    num_groups = batch.membership.shape[1] // candidates.shape[1]
    errors = (candidates[selected] != audited_labels[:, None]).astype(np.int64)
    errors -= (incumbent[selected] != audited_labels)[:, None]
    signed = np.repeat(errors, num_groups, axis=1)
    center = (signed * batch.membership[selected]).sum(axis=0)
    remaining = batch.incidence.sum(axis=0) - batch.incidence[selected].sum(axis=0)
    return center - remaining, center + remaining, remaining
