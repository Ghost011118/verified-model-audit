"""Recheck released plans and exact optimality witnesses without calling the solver."""
import argparse
import csv
import json
from fractions import Fraction
from pathlib import Path

import numpy as np

from audit import verify_dual, verify_plan


def verify(directory):
    summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    counts, verified_intervals = 0, 0
    for dataset in summary["datasets"]:
        for run in dataset["settings"]:
            stem = f'{dataset["data"]}-{run["width_pp"]}pp'
            with np.load(directory / f"{stem}-plan.npz", allow_pickle=False) as plan:
                matrix, need, selected = (plan[key] for key in ("incidence", "need", "audited_rows"))
            if matrix.dtype != np.bool_ or len(matrix) != dataset["audit"]:
                raise AssertionError(f"{stem}: invalid incidence matrix")
            with (directory / f"{stem}-intervals.csv").open(encoding="utf-8", newline="") as input_file:
                rows = list(csv.DictReader(input_file))
            group_sizes = np.array([int(r["n"]) for r in rows])
            expected = np.maximum(0, matrix.sum(axis=0) - run["width_pp"] * group_sizes // 200)
            np.testing.assert_array_equal(need, expected)
            verify_plan(matrix, need, selected)
            signatures, capacities = np.unique(matrix[matrix.any(axis=1)], axis=0, return_counts=True)
            bound = verify_dual(signatures, capacities, need, run["dual_multipliers"], run["dual_scale"])
            if bound != Fraction(run["dual_numerator"], run["dual_denominator"]):
                raise AssertionError(f"{stem}: lower-bound record mismatch")
            ceiling = -(-bound.numerator // bound.denominator)
            if ceiling != len(selected) or len(selected) != run["review"]:
                raise AssertionError(f"{stem}: optimality not established")
            residual = matrix.sum(axis=0) - matrix[selected].sum(axis=0)
            for i, row in enumerate(rows):
                lo, hi, truth = (int(row[field]) for field in ("lower_num", "upper_num", "full_num"))
                if not lo <= truth <= hi or hi - lo != 2 * residual[i]:
                    raise AssertionError(f"{stem}: inconsistent interval evidence")
                if 100 * (hi - lo) > run["width_pp"] * group_sizes[i]:
                    raise AssertionError(f"{stem}: interval exceeds registered width")
            counts += 1
            verified_intervals += len(rows)
            print(f"{stem}: lower bound = feasible plan = {len(selected)}")
    if counts != 6 or verified_intervals != 120:
        raise AssertionError("results must contain six settings and 120 intervals")
    print(f"{counts} exact budgets and {verified_intervals} interval records verified.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    verify(parser.parse_args().directory)
