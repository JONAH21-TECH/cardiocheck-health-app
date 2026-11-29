import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from api.index import app, predict  # noqa: E402

VALID = {"age": 55, "sex": "Male", "blood_pressure": 130, "cholesterol": 220, "bmi": 27.5, "smoker": "No",
         "diabetes": "No", "physical_activity": 2, "family_history": "Yes", "stress_level": 5}


@pytest.fixture()
def client():
    return app.test_client()


def test_pages_and_pwa_files(client):
    assert client.get("/").status_code == 200
    assert client.get("/manifest.webmanifest").status_code == 200
    sw = client.get("/sw.js")
    assert sw.status_code == 200 and sw.headers["Service-Worker-Allowed"] == "/"
    assert client.get("/api/health").json == {"status": "ok"}


def test_valid_prediction(client):
    r = client.post("/api/predict", json=VALID)
    assert r.status_code == 200
    assert r.json["prediction"] in (0, 1)
    assert sum(r.json["probabilities"].values()) == pytest.approx(1.0)


@pytest.mark.parametrize("bad", [dict(VALID, age=500), dict(VALID, sex="Other"), dict(VALID, bmi="abc"),
                                 {k: v for k, v in VALID.items() if k != "smoker"}, dict(VALID, age=50.5)])
def test_invalid_inputs_rejected(client, bad):
    r = client.post("/api/predict", json=bad)
    assert r.status_code == 422 and r.json["errors"]


def test_non_json_rejected(client):
    assert client.post("/api/predict", data="x").status_code == 400


def test_out_of_training_range_warns(client):
    r = client.post("/api/predict", json=dict(VALID, age=95))
    assert r.status_code == 200 and len(r.json["warnings"]) == 1


def test_metrics_endpoint(client):
    j = client.get("/api/metrics").json
    assert j["accuracy"] == pytest.approx(0.5) and j["baseline"] > j["accuracy"]


def test_matches_scikit_learn_pipeline_on_all_rows():
    """Light numpy model must equal the original joblib pipeline for every patient."""
    joblib = pytest.importorskip("joblib")
    path = ROOT.parent / "health_classification" / "model_training"
    if not (path / "models" / "health_model.joblib").exists():
        pytest.skip("original training folder not present")
    model = joblib.load(path / "models" / "health_model.joblib")
    df = pd.read_csv(path / "hospital_dataset.csv")
    X = df.drop(columns="heart_disease")
    ref_pred, ref_proba = model.predict(X), model.predict_proba(X)
    for i in range(len(X)):
        row = {k: (v.item() if hasattr(v, "item") else v) for k, v in X.iloc[i].to_dict().items()}
        pred, probs = predict(row)
        assert pred == ref_pred[i]
        assert np.allclose(list(probs.values()), ref_proba[i])
