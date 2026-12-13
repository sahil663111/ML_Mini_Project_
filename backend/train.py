"""CPU benchmark with a formula-grouped holdout and saved provenance."""

import argparse
import hashlib
import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import rdkit
import sklearn
from rdkit import Chem
from sklearn.base import clone
from sklearn.cluster import AgglomerativeClustering, DBSCAN, KMeans, SpectralClustering
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (AdaBoostClassifier, BaggingClassifier, ExtraTreesRegressor,
                              HistGradientBoostingClassifier, HistGradientBoostingRegressor,
                              RandomForestClassifier)
from sklearn.feature_selection import SelectFromModel, SequentialFeatureSelector, mutual_info_classif
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import (accuracy_score, completeness_score, confusion_matrix, f1_score,
                             homogeneity_score, mean_absolute_error, mean_squared_error,
                             precision_score, r2_score, recall_score, roc_auc_score, roc_curve,
                             silhouette_score)
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, cross_val_score
from sklearn.naive_bayes import GaussianNB, MultinomialNB
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, PolynomialFeatures, StandardScaler
from sklearn.svm import LinearSVC, LinearSVR, SVC, SVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from threadpoolctl import threadpool_limits

from .chemistry import DESCRIPTORS, FEATURES, HARTREE_TO_EV, parse_smiles, structure_info, vector

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/qm9.csv"
ARTIFACTS = ROOT / "artifacts"
SOURCE = "https://huggingface.co/datasets/n0w0f/qm9-csv"
REVISION = "7864259"
SEED = 42


def benchmark_rows(limit):
    raw = pd.read_csv(DATA)
    valid = raw["smiles"].notna() & np.isfinite(pd.to_numeric(raw["gap"], errors="coerce"))
    clean = raw.loc[valid, ["smiles", "gap", "homo", "lumo"]]
    chosen = clean.sample(n=min(limit, len(clean)), random_state=SEED)
    entries, features, seen = [], [], set()
    invalid = duplicates = 0
    for idx, row in chosen.iterrows():
        try:
            mol = parse_smiles(row.smiles)
        except ValueError:
            invalid += 1
            continue
        canonical, formula = structure_info(mol)
        if mol.GetNumHeavyAtoms() > 9:
            invalid += 1
            continue
        # Group formula also binds stereoisomers and constitutional isomers.
        if canonical in seen:
            duplicates += 1
            continue
        seen.add(canonical)
        entries.append((int(idx), canonical, formula, row.gap * HARTREE_TO_EV))
        features.append(vector(mol))
    rows = pd.DataFrame(entries, columns=["source_row", "smiles", "formula", "gap_ev"])
    x = pd.DataFrame(features, columns=FEATURES)
    residual = (clean["gap"] - (clean["lumo"] - clean["homo"])).abs()
    audit = {
        "source": SOURCE, "revision": REVISION, "rows": len(raw), "columns": raw.columns.tolist(),
        "bytes": DATA.stat().st_size, "sha256": hashlib.file_digest(DATA.open("rb"), "sha256").hexdigest(),
        "missing": {name: int(v) for name, v in raw.isna().sum().items()},
        "duplicate_rows": int(raw.duplicated().sum()), "valid_target_rows": len(clean),
        "source_gap_range_ev": [float(clean.gap.min() * HARTREE_TO_EV), float(clean.gap.max() * HARTREE_TO_EV)],
        "gap_consistency_max_hartree": float(residual.max()),
        "sample_before_structure_filter": len(chosen), "invalid_or_outside_qm9": invalid,
        "duplicate_structures_in_sample": duplicates, "benchmark_rows": len(rows),
    }
    return rows, x, audit


def group_split(rows):
    train, remainder = next(GroupShuffleSplit(n_splits=1, test_size=.40, random_state=SEED)
                            .split(rows, groups=rows.formula))
    valid_index, test_index = next(GroupShuffleSplit(n_splits=1, test_size=.50, random_state=SEED)
                                  .split(rows.iloc[remainder], groups=rows.formula.iloc[remainder]))
    return train, remainder[valid_index], remainder[test_index]


def model_specs():
    classes = {
        "Majority baseline": ("raw", DummyClassifier()),
        "Logistic regression": ("standard", LogisticRegression(max_iter=1500)),
        "Logistic + PCA": ("standard", make_pipeline(PCA(.95), LogisticRegression(max_iter=1500))),
        "KNN unscaled": ("raw", KNeighborsClassifier(11)),
        "KNN scaled": ("standard", KNeighborsClassifier(11)),
        "Gaussian Naive Bayes": ("standard", GaussianNB()),
        "Multinomial Naive Bayes": ("positive", MultinomialNB()),
        "SVM linear": ("standard", LinearSVC(C=.1, random_state=SEED, dual=False)),
        **{f"SVM {kernel}": ("standard", SVC(kernel=kernel, C=2, cache_size=250, max_iter=16000))
           for kernel in ["rbf", "poly", "sigmoid"]},
        "Decision tree": ("raw", DecisionTreeClassifier(max_depth=12, min_samples_leaf=5, random_state=SEED)),
        "Bagging": ("raw", BaggingClassifier(n_estimators=20, random_state=SEED, n_jobs=1)),
        "Random forest": ("raw", RandomForestClassifier(n_estimators=70, min_samples_leaf=2, random_state=SEED, n_jobs=1)),
        "AdaBoost": ("raw", AdaBoostClassifier(n_estimators=60, random_state=SEED)),
        "Histogram gradient boosting": ("raw", HistGradientBoostingClassifier(max_iter=125, random_state=SEED)),
        "MLP classifier": ("standard", MLPClassifier(hidden_layer_sizes=(40, 20), alpha=.03, max_iter=180, random_state=SEED)),
    }
    poly_inputs = ["Heavy atoms", "Nitrogen", "Oxygen", "Rings", "Aromatic rings", "Fraction sp3"]
    regressors = {
        "Mean baseline": ("raw", DummyRegressor()),
        "Linear regression": ("standard", LinearRegression()),
        "Ridge regression": ("standard", Ridge(alpha=10)),
        **{f"Polynomial degree {degree}": ("raw", make_pipeline(
            ColumnTransformer([("summary", StandardScaler(), poly_inputs)]),
            PolynomialFeatures(degree, include_bias=False), Ridge(alpha=10, solver="lsqr", max_iter=1200)))
           for degree in [2, 3, 4]},
        "KNN regression": ("standard", KNeighborsRegressor(11, weights="distance")),
        "Decision tree regression": ("raw", DecisionTreeRegressor(max_depth=14, min_samples_leaf=6, random_state=SEED)),
        "Extra trees regression": ("raw", ExtraTreesRegressor(n_estimators=70, min_samples_leaf=2, random_state=SEED, n_jobs=1)),
        "Histogram boosting regression": ("raw", HistGradientBoostingRegressor(max_iter=125, random_state=SEED)),
        "MLP regression": ("standard", MLPRegressor(hidden_layer_sizes=(40, 20), alpha=.03, max_iter=200, random_state=SEED)),
        "SVR linear": ("standard", LinearSVR(C=1, epsilon=.2, dual=False,
                                                loss="squared_epsilon_insensitive", max_iter=3000,
                                                random_state=SEED)),
        **{f"SVR {kernel}": ("standard", SVR(kernel=kernel, C=1, epsilon=.2,
                                             cache_size=250, max_iter=18000))
           for kernel in ["rbf", "poly"]},
    }
    return classes, regressors


def pipeline(spec):
    pre, model = spec
    scaler = {"raw": "passthrough", "standard": StandardScaler(), "positive": MinMaxScaler(clip=True)}
    return make_pipeline(scaler[pre], clone(model))


def scores(model, x):
    return model.predict_proba(x)[:, 1] if hasattr(model, "predict_proba") else model.decision_function(x)


def compare_models(x, rows, partitions, cutoff):
    train, valid, test = partitions
    dev = np.concatenate([train, valid])
    gap = rows.gap_ev.to_numpy()
    low = (gap <= cutoff).astype(int)
    classes, regressors = model_specs()
    results, saved = {}, {}
    for kind, specs, y in [("classification", classes, low), ("regression", regressors, gap)]:
        validation = []
        for name, spec in specs.items():
            start = time.perf_counter()
            model = pipeline(spec).fit(x.iloc[train], y[train])
            val = model.predict(x.iloc[valid])
            if kind == "classification":
                row = {"validation_f1": f1_score(y[valid], val, zero_division=0),
                       "train_f1": f1_score(y[train], model.predict(x.iloc[train]), zero_division=0)}
            else:
                row = {"validation_rmse": np.sqrt(mean_squared_error(y[valid], val))}
            validation.append(({"name": name, "train_seconds": time.perf_counter() - start, **row}, spec))
            print(kind, name, "validated in", round(validation[-1][0]["train_seconds"], 1), "seconds", flush=True)
        metric = "validation_f1" if kind == "classification" else "validation_rmse"
        validation.sort(key=lambda item: item[0][metric], reverse=kind == "classification")
        results[kind], saved[kind] = [], {}
        # Validation ranking is frozen before test metrics are computed.
        for row, spec in validation:
            model = pipeline(spec).fit(x.iloc[dev], y[dev])
            pred, true = model.predict(x.iloc[test]), y[test]
            if kind == "classification":
                rank_score = scores(model, x.iloc[test])
                fpr, tpr, _ = roc_curve(true, rank_score)
                take = np.linspace(0, len(fpr)-1, min(160, len(fpr)), dtype=int)
                row.update(f1=f1_score(true, pred, zero_division=0), accuracy=accuracy_score(true, pred),
                           precision=precision_score(true, pred, zero_division=0),
                           recall=recall_score(true, pred, zero_division=0), auc=roc_auc_score(true, rank_score),
                           confusion=confusion_matrix(true, pred, labels=[0, 1]).tolist(),
                           roc=np.column_stack([fpr[take], tpr[take]]).tolist())
            else:
                mse = mean_squared_error(true, pred)
                take = np.random.default_rng(SEED).choice(len(true), min(650, len(true)), replace=False)
                row.update(rmse=np.sqrt(mse), mae=mean_absolute_error(true, pred), mse=mse, r2=r2_score(true, pred),
                           residuals=np.column_stack([true[take], (pred-true)[take]]).tolist())
            saved[kind][row["name"]] = model
            results[kind].append(row)
        print(f"{kind}: completed test evaluation for {len(validation)} configurations", flush=True)
    return results, saved, low


def feature_lab(x, rows, y, partitions, name):
    train, valid, _ = partitions
    spec = model_specs()[0][name]
    model = pipeline(spec).fit(x.iloc[train], y[train])
    rng = np.random.default_rng(SEED)
    va = rng.choice(valid, min(600, len(valid)), replace=False)
    # Perturb the interpretable columns only; keep fingerprint bits as a separate representation.
    baseline = f1_score(y[va], model.predict(x.iloc[va]), zero_division=0)
    frame = x.iloc[va].copy()
    importance = []
    for col in DESCRIPTORS:
        drops = []
        for _ in range(4):
            frame[col] = rng.permutation(x.iloc[va][col].to_numpy())
            drops.append(baseline - f1_score(y[va], model.predict(frame), zero_division=0))
        frame[col] = x.iloc[va][col]
        importance.append({"name": col, "mean": float(np.mean(drops)), "std": float(np.std(drops))})
    tr = rng.choice(train, min(2500, len(train)), replace=False)
    scope = DESCRIPTORS[:]
    fit_x, fit_y = x.loc[tr, scope], y[tr]
    groups = rows.formula.iloc[tr]
    folds = list(GroupKFold(3).split(fit_x, fit_y, groups))
    selectors = {}
    for direction in ["forward", "backward"]:
        selection = SequentialFeatureSelector(make_pipeline(StandardScaler(), LogisticRegression(max_iter=800)),
                                              n_features_to_select=6, direction=direction,
                                              scoring="f1", cv=folds).fit(fit_x, fit_y)
        selectors[direction] = list(fit_x.columns[selection.get_support()])
    embedded = SelectFromModel(RandomForestClassifier(n_estimators=45, random_state=SEED)).fit(fit_x, fit_y)
    selectors["embedded"] = list(fit_x.columns[embedded.get_support()])
    discrete = [name not in {"Molecular weight", "Polar surface area", "LogP", "Fraction sp3"} for name in scope]
    mi = mutual_info_classif(fit_x, fit_y, discrete_features=discrete, random_state=SEED)
    dev = np.concatenate([train, valid])
    sample = rng.choice(dev, min(3200, len(dev)), replace=False)
    cv = cross_val_score(pipeline(spec), x.iloc[sample], y[sample], groups=rows.formula.iloc[sample],
                         cv=GroupKFold(3), scoring="f1")
    return {"importance": sorted(importance, key=lambda v: -v["mean"]),
            "mutual_information": sorted(zip(scope, mi.tolist()), key=lambda v: -v[1]),
            "selection": selectors, "importance_rows": len(va), "selection_rows": len(tr),
            "cv_rows": len(sample), "cv_f1": cv.tolist()}


def clustering(x, rows, low):
    idx = np.random.default_rng(SEED).choice(len(rows), min(1400, len(rows)), replace=False)
    z = StandardScaler().fit_transform(x.iloc[idx][DESCRIPTORS])
    pca = PCA(2).fit(z)
    elbow = []
    for k in range(1, 9):
        model = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(z)
        elbow.append({"k": k, "inertia": model.inertia_,
                      "silhouette": silhouette_score(z, model.labels_) if k > 1 else None})
    k = max(elbow[1:], key=lambda v: v["silhouette"])["k"]
    specs = {
        "K-means": KMeans(n_clusters=k, n_init=10, random_state=SEED),
        "DBSCAN": DBSCAN(eps=1.65, min_samples=8),
        "Spectral": SpectralClustering(n_clusters=k, affinity="nearest_neighbors", n_neighbors=20, random_state=SEED),
        "Ward agglomerative": AgglomerativeClustering(n_clusters=k),
        "Complete linkage": AgglomerativeClustering(n_clusters=k, linkage="complete"),
    }
    metrics, labels = [], {}
    for name, model in specs.items():
        lab = model.fit_predict(z)
        mask = lab != -1
        count = len(np.unique(lab[mask]))
        labels[name] = lab.tolist()
        profile = rows.iloc[idx][["gap_ev"]].assign(label=lab, heavy=x.iloc[idx]["Heavy atoms"].to_numpy())
        metrics.append({"name": name, "clusters": count, "noise": int((~mask).sum()),
                        "silhouette": silhouette_score(z[mask], lab[mask]) if 1 < count < mask.sum() else None,
                        "homogeneity": homogeneity_score(low[idx], lab),
                        "completeness": completeness_score(low[idx], lab),
                        "profiles": profile.groupby("label").agg(size=("gap_ev", "size"),
                            gap_ev=("gap_ev", "mean"), heavy_atoms=("heavy", "mean")).reset_index().to_dict("records")})
    return {"points": pca.transform(z).tolist(), "explained": pca.explained_variance_ratio_.tolist(),
            "examples": rows.iloc[idx][["smiles", "formula", "gap_ev"]].to_dict("records"),
            "labels": labels, "elbow": elbow, "results": metrics}


def main(limit):
    started = time.perf_counter()
    rows, x, audit = benchmark_rows(limit)
    tr, va, te = partitions = group_split(rows)
    cutoff = float(rows.gap_ev.iloc[tr].median())
    print(f"{len(rows):,} eligible benchmark molecules. Split: {len(tr)}, {len(va)}, {len(te)}", flush=True)
    results, models, low = compare_models(x, rows, partitions, cutoff)
    feature = feature_lab(x, rows, low, partitions, results["classification"][0]["name"])
    split_labels = ["train", "validation", "test"]
    assignment = np.empty(len(rows), dtype=object)
    split_report = {}
    for part, name in zip(partitions, split_labels):
        assignment[part] = name
        split_report[name] = {"rows": len(part), "formulas": rows.formula.iloc[part].nunique(),
                              "lower_gap_rate": float(low[part].mean())}
    dev = np.concatenate([tr, va])
    preview = rows.assign(split=assignment)
    benchmark = preview.sample(min(18, len(rows)), random_state=SEED).to_dict("records")
    examples = preview.iloc[te].sample(min(8, len(te)), random_state=SEED+1).to_dict("records")
    correlation = x[DESCRIPTORS].corr().fillna(0)
    hist, edges = np.histogram(rows.gap_ev, bins=24)
    report = {
        "project": "ORBITAL", "audit": audit, "split": split_report, "features": DESCRIPTORS,
        "examples": examples, "preview": benchmark, "cutoff_ev": cutoff, "seed": SEED,
        "gap_histogram": {"counts": hist.tolist(), "edges": edges.tolist()},
        "element_counts": {name: int((x[name] > 0).sum()) for name in ["Carbon", "Nitrogen", "Oxygen", "Fluorine"]},
        "feature": feature, "correlation": correlation.to_dict(), **results,
        "clustering": clustering(x, rows, low), "training_seconds": time.perf_counter()-started,
        "environment": {"python": platform.python_version(), "sklearn": sklearn.__version__,
                        "rdkit": rdkit.__version__, "numpy": np.__version__, "pandas": pd.__version__},
        "generated_utc": datetime.now(timezone.utc).isoformat(),
    }
    ARTIFACTS.mkdir(exist_ok=True)
    preview.to_csv(ARTIFACTS / "splits.csv", index=False)
    joblib.dump({"models": models, "development": preview.iloc[dev].to_dict("records"),
                 "fingerprints": x.iloc[dev, len(DESCRIPTORS):].to_numpy(dtype=np.uint8)},
                ARTIFACTS / "models.joblib", compress=3)
    (ARTIFACTS / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False,
        default=lambda value: value.item() if isinstance(value, np.generic) else None), encoding="utf-8")
    print(f"Finished in {report['training_seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", type=int, default=14000, help="Source rows sampled before structure filtering")
    args = parser.parse_args()
    if not 4000 <= args.sample <= 25000:
        parser.error("Choose between 4000 and 25000 rows for the CPU benchmark.")
    with threadpool_limits(limits=2):
        main(args.sample)
