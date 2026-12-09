"""Independent exhaustive checks on small cases with an exact comparator."""
from itertools import combinations, product

import numpy as np

from audit import certificate, demands, design, exact_plan, greedy_plan, verify_dual, verify_plan


def subsets(n):
    for size in range(n + 1):
        for indices in combinations(range(n), size):
            yield np.asarray(indices, dtype=int)


def check_interval(rng):
    n = int(rng.integers(1, 8))
    incumbent = rng.integers(2, size=n)
    candidates = rng.integers(2, size=(n, 3))
    groups = np.column_stack((np.ones(n, bool), rng.random((n, 2)) < 0.55))
    groups[0, :] = True
    batch = design(incumbent, candidates, groups)
    reviewed = np.flatnonzero(rng.random(n) < 0.5)
    remaining = np.setdiff1d(np.arange(n), reviewed)
    truth = rng.integers(2, size=n)
    lower, upper, _ = certificate(batch, incumbent, candidates, reviewed, truth[reviewed])
    exact = []
    for bits in product((0, 1), repeat=len(remaining)):
        outcome = truth.copy()
        outcome[remaining] = bits
        gap = (candidates != outcome[:, None]).astype(int) - (incumbent != outcome)[:, None]
        exact.append((gap.T @ groups).ravel())
    np.testing.assert_array_equal(lower, np.min(exact, axis=0))
    np.testing.assert_array_equal(upper, np.max(exact, axis=0))
    return len(exact)


def check_cover(rng):
    n = int(rng.integers(1, 9))
    incumbent = rng.integers(2, size=n)
    candidates = rng.integers(2, size=(n, 3))
    groups = np.column_stack((np.ones(n, bool), rng.random((n, 2)) < 0.6))
    groups[0, :] = True
    batch = design(incumbent, candidates, groups)
    width_pp = int(rng.integers(0, 201))
    need = demands(batch, width_pp)
    minimum = n
    for subset in subsets(n):
        # Count unknown disagreements directly from labels that are still unrevealed.
        is_left = np.ones(n, bool)
        is_left[subset] = False
        mismatch = (candidates != incumbent[:, None]) & is_left[:, None]
        leftover = (mismatch.astype(int).T @ groups).ravel()
        acceptable = bool(np.all(200 * leftover <= width_pp * batch.sizes))
        covered = bool(np.all(batch.incidence[subset].sum(axis=0) >= need))
        if acceptable != covered:
            raise AssertionError("cover condition disagrees with actual width condition")
        if acceptable:
            minimum = min(minimum, len(subset))
    selected, proof = exact_plan(batch.incidence, need)
    greedy = greedy_plan(batch.incidence, need)
    verify_plan(batch.incidence, need, greedy)
    patterns, multiplicities = np.unique(
        batch.incidence[batch.incidence.any(axis=1)], axis=0, return_counts=True
    )
    lower = verify_dual(patterns, multiplicities, need, proof["dual_multipliers"], proof["dual_scale"])
    if len(selected) != minimum or not lower <= minimum <= len(greedy):
        raise AssertionError("compressed solver or dual disagrees with exhaustive optimum")
    return 2 ** n


def main():
    rng = np.random.default_rng(104729)
    completions = sum(check_interval(rng) for _ in range(256))
    audit_sets = sum(check_cover(rng) for _ in range(128))
    print(f"256 interval problems, {completions} concrete label completions")
    print(f"128 covering problems, {audit_sets} audit subsets")
    print("All interval endpoints, width equivalences, compressed optima and dual bounds passed.")


if __name__ == "__main__":
    main()
