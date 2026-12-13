"""Build the advanced dashboard on the existing QM9 formula split."""

import argparse
import hashlib
import inspect
import json
import os
import time

import joblib
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .chemistry import DESCRIPTORS, FEATURES, parse_smiles, vector
from .train import ARTIFACTS, SEED, model_specs, pipeline, scores

COMPARISONS = ARTIFACTS / "comparisons.joblib"
BANDS = ["Low", "Medium", "High"]


def manifest_hash():
    return hashlib.sha256((ARTIFACTS / "splits.csv").read_bytes()).hexdigest()


def metrics(y, predictions, ranking, macro=False):
    avg = "macro" if macro else "binary"
    auc = roc_auc_score(y, ranking, multi_class="ovr", average="macro") if macro else roc_auc_score(y, ranking)
    return {
        "accuracy": accuracy_score(y, predictions),
        "balanced_accuracy": balanced_accuracy_score(y, predictions),
        "precision": precision_score(y, predictions, average=avg, zero_division=0),
        "recall": recall_score(y, predictions, average=avg, zero_division=0),
        "f1": f1_score(y, predictions, average=avg, zero_division=0),
        "auc": auc,
    }


def band_probabilities(model, x):
    probabilities = np.asarray(model.predict_proba(x), dtype=float)
    return probabilities / probabilities.sum(axis=1, keepdims=True)


def train_bands(x, target, train, validation, test):
    cutoffs = np.quantile(target[train], [1/3, 2/3])
    labels = np.searchsorted(cutoffs, target, side="left")
    names = ["Majority baseline", "Logistic regression", "Logistic + PCA", "KNN scaled",
             "Gaussian Naive Bayes", "Decision tree", "Random forest", "Histogram gradient boosting"]
    specs = model_specs()[0]
    board = []
    for name in names:
        model = pipeline(specs[name]).fit(x.iloc[train], labels[train])
        v = x.iloc[validation]
        board.append({"name": name, "validation": metrics(labels[validation], model.predict(v),
                                                         band_probabilities(model, v), macro=True)})
    board.sort(key=lambda row: row["validation"]["f1"], reverse=True)
    print(f"Three-band validation winner: {board[0]['name']}", flush=True)
    development = np.concatenate([train, validation])
    models = {}
    for row in board:
        name = row["name"]
        model = pipeline(specs[name]).fit(x.iloc[development], labels[development])
        test_x, test_y = x.iloc[test], labels[test]
        pred, proba = model.predict(test_x), band_probabilities(model, test_x)
        row["test"] = metrics(test_y, pred, proba, macro=True)
        row["confusion"] = confusion_matrix(test_y, pred, labels=[0, 1, 2]).tolist()
        row["roc"] = {}
        for index, band in enumerate(BANDS):
            fpr, tpr, _ = roc_curve(test_y == index, proba[:, index])
            take = np.linspace(0, len(fpr)-1, min(120, len(fpr)), dtype=int)
            row["roc"][band] = np.column_stack([fpr[take], tpr[take]]).tolist()
        models[name] = model
    return {"cutoffs": cutoffs.tolist(), "labels": BANDS, "models": board,
            "distribution": {name: np.bincount(labels[idx], minlength=3).tolist()
                             for name, idx in [("train", train), ("validation", validation), ("test", test)]}}, models


def grouped_cv(x, rows, labels, train, name):
    subset = np.random.default_rng(SEED).choice(train, min(4000, len(train)), replace=False)
    x_cv, y_cv = x.iloc[subset], labels[subset]
    groups = rows.iloc[subset].formula.to_numpy()
    spec = model_specs()[0][name]
    output = []
    for index, (fit, check) in enumerate(GroupKFold(5).split(x_cv, y_cv, groups), 1):
        model = pipeline(spec).fit(x_cv.iloc[fit], y_cv[fit])
        prediction = model.predict(x_cv.iloc[check])
        output.append({"fold": index, "fit_rows": len(fit), "validation_rows": len(check),
                       "validation_formulas": len(set(groups[check])),
                       "formula_overlap": len(set(groups[fit]).intersection(groups[check])),
                       "f1": f1_score(y_cv[check], prediction, zero_division=0)})
    return {"model": name, "rows": len(subset), "folds": output,
            "mean": float(np.mean([item["f1"] for item in output])),
            "std": float(np.std([item["f1"] for item in output]))}


def pca_and_features(x, labels, train, validation, report):
    scaler = StandardScaler().fit(x.iloc[train])
    fitted = PCA().fit(scaler.transform(x.iloc[train]))
    cumulative = fitted.explained_variance_ratio_.cumsum()
    subset = np.random.default_rng(SEED).choice(validation, min(750, len(validation)), replace=False)
    projection = fitted.transform(scaler.transform(x.iloc[subset]))[:, :2]
    loadings = {}
    for i in range(2):
        ordered = sorted(zip(FEATURES, fitted.components_[i]), key=lambda row: -abs(row[1]))
        loadings[f"PC{i+1}"] = [[name, float(value)] for name, value in ordered[:12]]
    descriptor_x = x[DESCRIPTORS]
    fit_x, y = descriptor_x.iloc[train], labels[train]
    standard = StandardScaler().fit_transform(fit_x)
    forest = RandomForestClassifier(n_estimators=65, min_samples_leaf=3, random_state=SEED).fit(fit_x, y)
    supports_penalty = "penalty" in inspect.signature(LogisticRegression).parameters
    penalty = {"penalty": "l1"} if supports_penalty else {"l1_ratio": 1}
    l1 = LogisticRegression(solver="saga", C=.2, max_iter=1500, random_state=SEED, **penalty).fit(standard, y)
    scores_table = pd.DataFrame({
        "correlation": fit_x.apply(lambda col: col.corr(pd.Series(y, index=fit_x.index))).fillna(0).abs(),
        "forest": forest.feature_importances_,
        "l1": np.abs(l1.coef_[0]),
        "mutual_information": dict(report["feature"]["mutual_information"]),
    }, index=DESCRIPTORS)
    scores_table["composite"] = scores_table.rank(pct=True).mean(axis=1)
    cluster_set = np.random.default_rng(SEED).choice(train, 45, replace=False)
    scaled = StandardScaler().fit_transform(descriptor_x.iloc[cluster_set])
    tree = dendrogram(linkage(scaled, method="ward"), no_plot=True)
    return {
        "pca": {"full": len(FEATURES), "at_90": int(np.searchsorted(cumulative, .90)+1),
                "at_95": int(np.searchsorted(cumulative, .95)+1), "cumulative": cumulative.tolist(),
                "projection": projection.tolist(), "reference_class": labels[subset].tolist(), "loadings": loadings},
        "feature_ranks": scores_table.rename_axis("name").reset_index().to_dict("records"),
        "dendrogram": {"rows": len(cluster_set), "segments": [
            np.column_stack([a, b]).tolist() for a, b in zip(tree["icoord"], tree["dcoord"])]},
    }


def main():
    start = time.perf_counter()
    rows = pd.read_csv(ARTIFACTS / "splits.csv", float_precision="round_trip")
    report = json.loads((ARTIFACTS / "report.json").read_text(encoding="utf-8"))
    x = pd.DataFrame([vector(parse_smiles(smiles)) for smiles in rows.smiles], columns=FEATURES)
    train, validation, test = (rows.index[rows.split == name].to_numpy()
                               for name in ("train", "validation", "test"))
    target = rows.gap_ev.to_numpy()
    labels = (target <= report["cutoff_ev"]).astype(int)
    analysis = pca_and_features(x, labels, train, validation, report)
    print("Computed PCA, feature ranks, and Ward dendrogram", flush=True)
    bands, band_models = train_bands(x, target, train, validation, test)
    validation_scores = {}
    for entry in report["classification"]:
        name = entry["name"]
        model = pipeline(model_specs()[0][name]).fit(x.iloc[train], labels[train])
        v = x.iloc[validation]
        validation_scores[name] = metrics(labels[validation], model.predict(v), scores(model, v))
        print(f"Computed six validation metrics for {name}", flush=True)
    winner = report["classification"][0]["name"]
    extra = {"validation": validation_scores, "bands": bands,
             "cv": grouped_cv(x, rows, labels, train, winner), **analysis}
    extra.update({"manifest_sha256": manifest_hash(), "seconds": time.perf_counter()-start})
    temporary = COMPARISONS.with_suffix(".tmp")
    joblib.dump({"report": extra, "band_models": band_models}, temporary, compress=3)
    os.replace(temporary, COMPARISONS)
    print(f"Saved comparison bundle in {extra['seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ensure", action="store_true", help="Skip a bundle built from the current split")
    args = parser.parse_args()
    if args.ensure and COMPARISONS.exists() and joblib.load(COMPARISONS)["report"]["manifest_sha256"] == manifest_hash():
        raise SystemExit(0)
    with threadpool_limits(limits=2):
        main()
