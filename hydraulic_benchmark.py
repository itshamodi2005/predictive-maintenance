"""Reproducible benchmark on measured UCI hydraulic test-rig cycles.

Source: Helwig, Pignanelli & Schütze (2015), doi:10.24432/C5CW21, CC BY 4.0.
No data is downloaded at import time. Run the CLI with a local archive or --download.
"""
import argparse
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
from urllib.request import urlopen
from zipfile import ZipFile
import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, balanced_accuracy_score, confusion_matrix, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SOURCE = "https://archive.ics.uci.edu/static/public/447/condition%2Bmonitoring%2Bof%2Bhydraulic%2Bsystems.zip"
SENSORS = ("TS1", "TS2", "TS3", "TS4", "VS1", "FS1", "FS2")
STATS = ("mean", "std", "min", "max", "delta")
MAX_ARCHIVE = 100 * 1024 * 1024

def download(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".partial")
    try:
        with urlopen(SOURCE, timeout=90) as response, temporary.open("wb") as target:
            count = 0
            while chunk := response.read(1024 * 1024):
                count += len(chunk)
                if count > MAX_ARCHIVE:
                    raise ValueError("Archive exceeds size limit")
                target.write(chunk)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)

def _members(archive):
    names = {PurePosixPath(name).name: name for name in archive.namelist() if not name.endswith("/")}
    required = {"profile.txt", *(f"{sensor}.txt" for sensor in SENSORS)}
    if required.issubset(names):
        return archive, names
    # Some distribution archives wrap the original files in a second zip.
    for name in archive.namelist():
        if name.lower().endswith(".zip") and archive.getinfo(name).file_size <= MAX_ARCHIVE:
            inner = ZipFile(io.BytesIO(archive.read(name)))
            inner_names = {PurePosixPath(n).name: n for n in inner.namelist() if not n.endswith("/")}
            if required.issubset(inner_names):
                return inner, inner_names
            inner.close()
    raise ValueError("Missing required sensor or profile files")

def load_cycles(path):
    with ZipFile(path) as outer:
        archive, names = _members(outer)
        try:
            def read(name):
                if archive.getinfo(names[name]).file_size > 32 * 1024 * 1024:
                    raise ValueError("Selected sensor file exceeds limit")
                with archive.open(names[name]) as stream:
                    return np.loadtxt(stream, ndmin=2)
            profile = read("profile.txt")
            if profile.shape[1] != 5 or not np.isfinite(profile).all():
                raise ValueError("Invalid condition profile")
            if not np.isin(profile[:, 2], [0, 1, 2]).all():
                raise ValueError("Unexpected pump leakage labels")
            blocks = []
            for sensor in SENSORS:
                values = read(f"{sensor}.txt")
                expected_width = 600 if sensor.startswith("FS") else 60
                if values.shape != (len(profile), expected_width) or not np.isfinite(values).all():
                    raise ValueError(f"Invalid sensor matrix: {sensor}")
                blocks.append(np.column_stack([
                    values.mean(axis=1), values.std(axis=1), values.min(axis=1),
                    values.max(axis=1), values[:, -1] - values[:, 0]
                ]))
        finally:
            if archive is not outer:
                archive.close()
    # Predict any internal pump leakage from measured sensors only.
    # Condition labels define grouping and target, never model input.
    y = (profile[:, 2] > 0).astype(int)
    _, groups = np.unique(profile[:, :4], axis=0, return_inverse=True)
    return np.column_stack(blocks), y, groups

def benchmark(x, y, groups):
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    # First predefined fold only; do not select folds based on model performance.
    train, test = next(splitter.split(x, y, groups))
    if len(np.unique(y[train])) != 2 or len(np.unique(y[test])) != 2:
        raise ValueError("Predefined fold lacks a target class")
    if set(groups[train]) & set(groups[test]):
        raise AssertionError("Group leakage")
    models = {
        "Prior baseline": DummyClassifier(strategy="prior"),
        "Logistic regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42)),
        "Random forest": RandomForestClassifier(n_estimators=160, min_samples_leaf=4, max_depth=10, class_weight="balanced", random_state=42, n_jobs=1),
    }
    results = {}
    for name, model in models.items():
        model.fit(x[train], y[train])
        scores = model.predict_proba(x[test])[:, 1]
        pred = scores >= .5
        results[name] = {
            "average_precision": float(average_precision_score(y[test], scores)),
            "roc_auc": float(roc_auc_score(y[test], scores)),
            "balanced_accuracy": float(balanced_accuracy_score(y[test], pred)),
            "precision": float(precision_score(y[test], pred, zero_division=0)),
            "recall": float(recall_score(y[test], pred, zero_division=0)),
            "confusion_matrix": confusion_matrix(y[test], pred, labels=[0,1]).tolist(),
        }
    return {"cycles": int(len(y)), "features": int(x.shape[1]), "train_cycles": int(len(train)),
            "test_cycles": int(len(test)), "train_groups": int(len(np.unique(groups[train]))),
            "test_groups": int(len(np.unique(groups[test]))), "test_positive": int(y[test].sum()),
            "threshold": .5, "models": results}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("data/hydraulic.zip"))
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("reports/hydraulic_results.json"))
    args = parser.parse_args()
    if args.download and not args.archive.exists():
        download(args.archive)
    x, y, groups = load_cycles(args.archive)
    if len(y) != 2205:
        raise ValueError(f"Expected 2205 cycles, got {len(y)}")
    result = benchmark(x, y, groups)
    with args.archive.open("rb") as stream:
        result["archive_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
    result["source_doi"] = "10.24432/C5CW21"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))

if __name__ == "__main__":
    main()
