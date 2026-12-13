import hashlib

import pandas as pd
import pytest
from fastapi.testclient import TestClient

import backend.app as server
from backend.chemistry import DESCRIPTORS, FEATURES, parse_smiles, vector
from backend.train import ARTIFACTS, DATA


@pytest.fixture(scope="module")
def app_client(tmp_path_factory):
    old = server.DB
    server.DB = tmp_path_factory.mktemp("orbital") / "history.sqlite"
    try:
        with TestClient(server.app) as client:
            yield client
    finally:
        server.DB = old


def test_structure_representation():
    first, second = vector(parse_smiles("CCO")), vector(parse_smiles("OCC"))
    assert len(first) == len(FEATURES)
    assert (first == second).all()
    assert len(DESCRIPTORS) == 16
    assert {"homo", "lumo", "gap"}.isdisjoint(FEATURES)


def test_formula_holdout_and_source(app_client):
    dataset = pd.read_csv(ARTIFACTS / "splits.csv")
    report = app_client.get("/api/report").json()
    assert len(dataset) == report["audit"]["benchmark_rows"]
    assert dataset.groupby("formula").split.nunique().max() == 1
    assert dataset.smiles.is_unique
    assert set(dataset.split) == {"train", "validation", "test"}
    assert report["cutoff_ev"] == pytest.approx(dataset.loc[dataset.split == "train", "gap_ev"].median())
    assert len(report["classification"]) == 17 and len(report["regression"]) == 14
    assert report["classification"][0]["validation_f1"] == max(v["validation_f1"] for v in report["classification"])
    assert report["regression"][0]["validation_rmse"] == min(v["validation_rmse"] for v in report["regression"])
    assert all(v["split"] == "test" for v in report["examples"])
    with DATA.open("rb") as stream:
        assert hashlib.file_digest(stream, "sha256").hexdigest() == report["audit"]["sha256"]


def test_inference_matches_saved_pipeline(app_client):
    report = app_client.get("/api/report").json()
    example = report["examples"][0]
    response = app_client.post("/api/predict", json={"smiles": example["smiles"]})
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["formula"] == example["formula"]
    assert 0 <= result["nearest"]["similarity"] <= 1
    assert result["nearest"]["split"] in {"train", "validation"}
    champion = report["regression"][0]["name"]
    x = pd.DataFrame([vector(parse_smiles(example["smiles"]))], columns=FEATURES)
    model = server.app.state.bundle["models"]["regression"][champion]
    assert result["regression"][0]["gap_ev"] == pytest.approx(model.predict(x)[0])
    assert app_client.get("/api/history").json()[0]["id"] == result["id"]


def test_threshold_changes_only_probability_decisions(app_client):
    payload = {"smiles": "CCO"}
    low = app_client.post("/api/predict", json={**payload, "threshold": .05}).json()["classification"]
    high = app_client.post("/api/predict", json={**payload, "threshold": .95}).json()["classification"]
    for a, b in zip(low, high):
        assert a["score"] == b["score"]
        if a["kind"] == "margin":
            assert a["lower"] == b["lower"]
        else:
            assert a["lower"] >= b["lower"]


@pytest.mark.parametrize("smiles", ["abc", "C.C", "ClC", "CCCCCCCCCC", "[NH4+]", "[13CH4]", "C methane"])
def test_invalid_or_out_of_domain_smiles(app_client, smiles):
    assert app_client.post("/api/predict", json={"smiles": smiles}).status_code == 422


def test_assets_and_exports(app_client):
    for route in ["/", "/app.js", "/styles.css", "/docs", "/api/health", "/api/export/splits",
                  "/api/export/report", "/api/export/classification", "/api/export/regression"]:
        assert app_client.get(route).status_code == 200
    illustration = app_client.get("/api/drawing", params={"smiles": "CCO"})
    assert illustration.headers["content-type"] == "image/svg+xml"
    assert "<svg" in illustration.text


def test_comparison_scores_follow_existing_formula_split(app_client):
    import numpy as np

    original = app_client.get("/api/report").json()
    response = app_client.get("/api/comparisons")
    assert response.status_code == 200, response.text
    comparison = response.json()
    validation = comparison["validation"]
    assert set(validation) == {row["name"] for row in original["classification"]}
    assert all(validation[row["name"]]["f1"] == pytest.approx(row["validation_f1"])
               for row in original["classification"])
    assert len(comparison["cv"]["folds"]) == 5
    assert all(fold["formula_overlap"] == 0 for fold in comparison["cv"]["folds"])
    splits = pd.read_csv(ARTIFACTS / "splits.csv")
    bands = comparison["bands"]
    assert bands["cutoffs"] == pytest.approx(
        np.quantile(splits.loc[splits.split == "train", "gap_ev"], [1/3, 2/3]))
    assert bands["models"][0]["validation"]["f1"] == max(row["validation"]["f1"] for row in bands["models"])
    for row in bands["models"]:
        assert sum(map(sum, row["confusion"])) == original["split"]["test"]["rows"]
        assert set(row["roc"]) == {"Low", "Medium", "High"}
    assert app_client.get("/api/export/bands").status_code == 200
    assert app_client.get("/api/export/comparisons").status_code == 200


def test_three_band_inference_and_coordinates(app_client):
    import numpy as np

    prediction = app_client.post("/api/predict", json={"smiles": "CCO"}).json()
    bands = prediction["bands"]
    assert len(bands) == 8
    for item in bands:
        values = item["probabilities"]
        assert sum(values.values()) == pytest.approx(1)
        assert item["label"] == max(values, key=values.get)
    response = app_client.get("/api/structure", params={"smiles": "CCO"})
    assert response.status_code == 200, response.text
    geometry = response.json()
    assert geometry["formula"] == "C2H6O"
    positions = np.asarray([atom["position"] for atom in geometry["atoms"]])
    assert positions.shape == (9, 3)
    assert np.isfinite(positions).all() and np.linalg.matrix_rank(positions - positions.mean(0)) == 3
    assert len(geometry["bonds"]) == 8
    assert app_client.get("/api/structure", params={"smiles": "CCCCCCCCCC"}).status_code == 422
