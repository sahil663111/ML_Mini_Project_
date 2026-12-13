"""Local FastAPI inference, research results, and SQLite experiment history."""

import csv
import io
import json
import os
import sqlite3
from contextlib import asynccontextmanager, closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field
from threadpoolctl import threadpool_limits

from .chemistry import DESCRIPTORS, FEATURES, describe, drawing, geometry, parse_smiles, structure_info, vector
from .comparisons import BANDS, COMPARISONS, band_probabilities, manifest_hash
from .train import ARTIFACTS, ROOT

DB = Path("/tmp/history.sqlite") if os.environ.get("VERCEL") else ARTIFACTS / "history.sqlite"


def connect():
    conn = sqlite3.connect(DB)
    conn.row_factory = sqlite3.Row
    return conn


@asynccontextmanager
async def lifespan(app):
    app.state.report = None
    app.state.comparisons = None
    report, bundle = ARTIFACTS / "report.json", ARTIFACTS / "models.joblib"
    if report.exists() and bundle.exists():
        app.state.report = json.loads(report.read_text(encoding="utf-8"))
        app.state.bundle = joblib.load(bundle)
        if COMPARISONS.exists() and (ARTIFACTS / "splits.csv").exists():
            comparisons = joblib.load(COMPARISONS)
            if comparisons["report"]["manifest_sha256"] == manifest_hash():
                app.state.comparisons = comparisons
        with closing(connect()) as conn, conn:
            conn.execute("CREATE TABLE IF NOT EXISTS trials (id INTEGER PRIMARY KEY, created TEXT, inputs TEXT, output TEXT)")
    with threadpool_limits(limits=2):
        yield


app = FastAPI(title="ORBITAL · Molecular Intelligence API", version="1.0", lifespan=lifespan)


class Experiment(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, str_strip_whitespace=True)
    smiles: str = Field(min_length=1, max_length=250)
    threshold: float = Field(default=.5, ge=.05, le=.95)


def ready():
    if not getattr(app.state, "report", None):
        raise HTTPException(503, "Train the models before starting inference.")
    return app.state.report


def molecule(smiles):
    try:
        return parse_smiles(smiles.strip())
    except ValueError as error:
        raise HTTPException(422, str(error)) from error


def qm9_molecule(smiles):
    mol = molecule(smiles)
    if mol.GetNumHeavyAtoms() > 9:
        raise HTTPException(422, "The QM9 models support at most nine heavy atoms per molecule.")
    return mol


def comparison_bundle():
    ready()
    if not getattr(app.state, "comparisons", None):
        raise HTTPException(503, "Run python -m backend.comparisons to build the expanded results.")
    return app.state.comparisons


@app.get("/api/health")
def health():
    return {"status": "ready" if getattr(app.state, "report", None) else "not_trained"}


@app.get("/api/report")
def report():
    return ready()


@app.get("/api/comparisons")
def comparisons():
    return comparison_bundle()["report"]


@app.get("/api/drawing")
def diagram(smiles: str):
    return Response(drawing(molecule(smiles)), media_type="image/svg+xml",
                    headers={"Content-Security-Policy": "default-src 'none'; style-src 'unsafe-inline'"})


@app.get("/api/structure")
def structure(smiles: str):
    mol = qm9_molecule(smiles)
    canonical, formula = structure_info(mol)
    try:
        return {"smiles": canonical, "formula": formula, **geometry(mol)}
    except ValueError as error:
        raise HTTPException(422, str(error)) from error


@app.post("/api/predict")
def predict(trial: Experiment):
    result = ready()
    mol = qm9_molecule(trial.smiles)
    canonical, formula = structure_info(mol)
    feature = vector(mol)
    x = pd.DataFrame([feature], columns=FEATURES)
    bundle = app.state.bundle
    classifier, regressor = [], []
    for row in result["classification"]:
        name = row["name"]
        model = bundle["models"]["classification"][name]
        if hasattr(model, "predict_proba"):
            score = float(model.predict_proba(x)[0, 1])
            classifier.append({"name": name, "score": score, "kind": "probability", "lower": score >= trial.threshold})
        else:
            score = float(model.decision_function(x)[0])
            classifier.append({"name": name, "score": score, "kind": "margin", "lower": bool(model.predict(x)[0])})
    for row in result["regression"]:
        name = row["name"]
        gap = float(bundle["models"]["regression"][name].predict(x)[0])
        regressor.append({"name": name, "gap_ev": gap})
    query = feature[len(DESCRIPTORS):].astype(np.uint8)
    fingerprints = bundle["fingerprints"]
    intersection = (fingerprints & query).sum(axis=1)
    union = (fingerprints | query).sum(axis=1)
    similarity = np.divide(intersection, union, out=np.zeros_like(intersection, dtype=float), where=union != 0)
    best = int(similarity.argmax())
    nearest = {**bundle["development"][best], "similarity": float(similarity[best])}
    output = {"smiles": canonical, "formula": formula, "descriptors": dict(zip(DESCRIPTORS, describe(mol))),
              "classification": classifier, "regression": regressor, "nearest": nearest,
              "cutoff_ev": result["cutoff_ev"], "threshold": trial.threshold}
    comparisons = app.state.comparisons
    if comparisons:
        output["bands"] = []
        for name, model in comparisons["band_models"].items():
            probabilities = band_probabilities(model, x)[0]
            output["bands"].append({"name": name, "label": BANDS[int(probabilities.argmax())],
                                    "probabilities": dict(zip(BANDS, probabilities.tolist()))})
        output["band_cutoffs"] = comparisons["report"]["bands"]["cutoffs"]
    with closing(connect()) as conn, conn:
        cursor = conn.execute("INSERT INTO trials(created,inputs,output) VALUES (?,?,?)",
                              (datetime.now(timezone.utc).isoformat(), trial.model_dump_json(), json.dumps(output)))
        output["id"] = cursor.lastrowid
    return output


@app.get("/api/history")
def history():
    ready()
    with closing(connect()) as conn:
        rows = conn.execute("SELECT id, created, inputs, output FROM trials ORDER BY id DESC LIMIT 30").fetchall()
    return [{"id": row["id"], "created": row["created"], "inputs": json.loads(row["inputs"]),
             "output": json.loads(row["output"])} for row in rows]


@app.get("/api/export/{kind}")
def export(kind: Literal["report", "classification", "regression", "splits", "comparisons", "bands"]):
    result = ready()
    if kind in {"report", "splits"}:
        ext = "json" if kind == "report" else "csv"
        return FileResponse(ARTIFACTS / f"{kind}.{ext}", filename=f"qm9-{kind}.{ext}")
    if kind == "comparisons":
        return JSONResponse(comparison_bundle()["report"],
                            headers={"Content-Disposition": 'attachment; filename="qm9-comparisons.json"'})
    if kind == "bands":
        rows = [{"name": row["name"], **{f"{split}_{key}": value for split in ("validation", "test")
                 for key, value in row[split].items()}}
                for row in comparison_bundle()["report"]["bands"]["models"]]
    else:
        rows = result[kind]
    columns = [key for key, value in rows[0].items() if not isinstance(value, (list, dict))]
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)
    return Response(stream.getvalue(), media_type="text/csv",
                    headers={"Content-Disposition": f'attachment; filename="qm9-{kind}.csv"'})


app.mount("/", StaticFiles(directory=ROOT / "frontend", html=True), name="frontend")
