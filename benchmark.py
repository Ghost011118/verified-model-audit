"""Train frozen classifier families and replay labeling on two public UCI tasks."""
import argparse
import csv
import hashlib
import json
import platform
from io import BytesIO
from pathlib import Path
from time import perf_counter
from urllib.request import urlretrieve
from zipfile import ZipFile

import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from audit import certificate, demands, design, exact_plan, greedy_plan, prefix_plan
from audit import sequential_plan, verify_plan


SEED = 20261209
MODELS = ("HGB", "RF", "ET", "DT")
WIDTHS = (2, 5, 10)
URLS = {
    "adult": "https://archive.ics.uci.edu/static/public/2/adult.zip",
    "bank": "https://archive.ics.uci.edu/static/public/222/bank+marketing.zip",
}
ADULT_COLUMNS = (
    "age workclass fnlwgt education education_num marital_status occupation "
    "relationship race sex capital_gain capital_loss hours_per_week native_country income"
).split()


def adult_frames(path):
    with ZipFile(path) as archive:
        train = pd.read_csv(archive.open("adult.data"), names=ADULT_COLUMNS, skipinitialspace=True)
        test = pd.read_csv(archive.open("adult.test"), names=ADULT_COLUMNS,
                           skipinitialspace=True, skiprows=1)
    # Keep sex for group auditing. Exclude it and the survey weight from model features.
    cols = ["income", "fnlwgt", "sex"]
    groups = [test.age < 40, test.age >= 40, test.sex == "Female", test.sex == "Male"]
    return (train.drop(columns=cols), test.drop(columns=cols),
            train.income.str.strip().eq(">50K").to_numpy(),
            test.income.str.strip().str.rstrip(".").eq(">50K").to_numpy(),
            groups, ["age_lt_40", "age_ge_40", "female", "male"])


def bank_frames(path):
    with ZipFile(path) as archive, ZipFile(BytesIO(archive.read("bank.zip"))) as nested:
        frame = pd.read_csv(nested.open("bank-full.csv"), sep=";")
    # The test split is fixed without consulting its labels.
    train, test = train_test_split(frame, test_size=0.30, random_state=SEED)
    cols = ["y", "duration"]
    groups = [test.age < 40, test.age >= 40, test.pdays < 0, test.pdays >= 0]
    return (train.drop(columns=cols), test.drop(columns=cols),
            train.y.eq("yes").to_numpy(), test.y.eq("yes").to_numpy(),
            groups, ["age_lt_40", "age_ge_40", "no_prior_contact", "prior_contact"])


def train_models(train, audit, labels):
    numeric = train.select_dtypes(include="number").columns
    categorical = train.columns.difference(numeric)
    preprocessor = ColumnTransformer([
        ("numeric", StandardScaler(), numeric),
        ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical),
    ])
    train_x = preprocessor.fit_transform(train)
    audit_x = preprocessor.transform(audit)
    incumbent = LogisticRegression(max_iter=750)
    candidates = (
        HistGradientBoostingClassifier(max_iter=100, max_leaf_nodes=15, random_state=SEED),
        RandomForestClassifier(n_estimators=80, max_depth=12, min_samples_leaf=5,
                               n_jobs=1, random_state=SEED),
        ExtraTreesClassifier(n_estimators=80, max_depth=12, min_samples_leaf=5,
                             n_jobs=1, random_state=SEED),
        DecisionTreeClassifier(max_depth=6, min_samples_leaf=30, random_state=SEED),
    )
    predictions = [model.fit(train_x, labels).predict(audit_x)
                   for model in (incumbent, *candidates)]
    return predictions[0], np.column_stack(predictions[1:])


def replay(name, path, output):
    train, test, train_labels, truth, group_masks, group_names = (
        adult_frames(path) if name == "adult" else bank_frames(path)
    )
    incumbent, candidates = train_models(train, test, train_labels)
    groups = np.column_stack((np.ones(len(test), bool), *group_masks))
    group_names = ["all", *group_names]
    batch = design(incumbent, candidates, groups)
    pool = np.flatnonzero(batch.incidence.any(axis=1))
    orders = [np.random.default_rng(SEED + i).permutation(pool) for i in range(20)]
    universe = np.arange(len(test), dtype=np.int64)
    rng = np.random.default_rng(SEED + 100)
    uniform_all = [rng.permutation(universe) for _ in range(20)]
    settings = []
    # Choose the plans for all registered targets before replaying any test label.
    for width in WIDTHS:
        need = demands(batch, width)
        start = perf_counter()
        selected, proof = exact_plan(batch.incidence, need)
        seconds = perf_counter() - start
        greedy = greedy_plan(batch.incidence, need)
        sequential = [sequential_plan(batch.incidence, need, order) for order in orders]
        random_disagreement = [prefix_plan(batch.incidence, need, order) for order in orders]
        random_all = [prefix_plan(batch.incidence, need, order) for order in uniform_all]
        plans = [selected, greedy, pool, *sequential, *random_disagreement, *random_all]
        for plan in plans:
            verify_plan(batch.incidence, need, plan)
        settings.append((width, need, selected, proof, seconds, greedy,
                         sequential, random_disagreement, random_all))
    full, full_hi, _ = certificate(batch, incumbent, candidates, universe, truth)
    if not np.array_equal(full, full_hi):
        raise AssertionError("fully labeled interval is not a point")
    output_rows = []
    rows_by_group = [(m, g) for m in MODELS for g in group_names]
    for width, need, selected, proof, seconds, greedy, sequential, rand_dis, rand_all in settings:
        lower, upper, residual = certificate(batch, incumbent, candidates, selected, truth[selected])
        if not np.all((lower <= full) & (full <= upper)):
            raise AssertionError("a full-label result fell outside the calculated interval")
        if not np.all(100 * (upper - lower) <= width * batch.sizes):
            raise AssertionError("certificate exceeds the width target")
        acceptable = (100 * upper <= batch.sizes).reshape(len(MODELS), -1).all(axis=1)
        worse = (100 * lower > batch.sizes).reshape(len(MODELS), -1).any(axis=1)
        with (output / f"{name}-{width}pp-intervals.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(["candidate", "group", "n", "required", "unresolved",
                             "lower_num", "upper_num", "full_num"])
            for i, key in enumerate(rows_by_group):
                writer.writerow([*key, batch.sizes[i], need[i], residual[i], lower[i], upper[i], full[i]])
        np.savez_compressed(output / f"{name}-{width}pp-plan.npz", audited_rows=selected,
                            incidence=batch.incidence, need=need)
        output_rows.append({
            "width_pp": width, "review": len(selected), "greedy": len(greedy),
            "all_disagreement": len(pool), "sequential": [len(x) for x in sequential],
            "random_disagreement": [len(x) for x in rand_dis],
            "random_all": [len(x) for x in rand_all], "solve_seconds": seconds,
            "certified_candidates_at_1pp": [m for m, b in zip(MODELS, acceptable) if b],
            "rejected_candidates_at_1pp": [m for m, b in zip(MODELS, worse) if b],
            **proof,
        })
    return {
        "data": name, "source": URLS[name], "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "train": len(train), "audit": len(test), "groups": dict(zip(group_names, groups.sum(axis=0).tolist())),
        "incumbent_accuracy": float(np.mean(incumbent == truth)),
        "candidate_accuracy": dict(zip(MODELS, np.mean(candidates == truth[:, None], axis=0).tolist())),
        "settings": output_rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adult", type=Path)
    parser.add_argument("--bank", type=Path)
    parser.add_argument("--output", type=Path, default=Path("replay-results"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    datasets = []
    for name in URLS:
        path = getattr(args, name)
        if path is None:
            path = args.output / f"{name}.zip"
            if not path.exists():
                urlretrieve(URLS[name], path)
        data = replay(name, path, args.output)
        datasets.append(data)
        for row in data["settings"]:
            print(name, row["width_pp"], row["review"], row["greedy"], row["all_disagreement"],
                  row["dual_ceiling"], "audits (exact, greedy, all disagreements, lower bound)",
                  flush=True)
    result = {"seed": SEED, "python": platform.python_version(), "numpy": np.__version__,
              "scipy": scipy.__version__, "pandas": pd.__version__,
              "sklearn": sklearn.__version__, "datasets": datasets}
    (args.output / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
