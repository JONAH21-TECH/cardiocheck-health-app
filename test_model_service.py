import pytest

from app.services import model_service as ms

VALID = {"age": 55, "sex": "Male", "blood_pressure": 130, "cholesterol": 220, "bmi": 27.5, "smoker": "No",
         "diabetes": "No", "physical_activity": 2, "family_history": "Yes", "stress_level": 5}


def test_valid_inputs_pass():
    errors, warnings = ms.validate_inputs(VALID)
    assert errors == [] and warnings == []


def test_missing_and_invalid_inputs_blocked():
    bad = dict(VALID, sex=None, age=500)
    errors, _ = ms.validate_inputs(bad)
    assert len(errors) == 2


def test_outside_training_range_warns_but_allowed():
    errors, warnings = ms.validate_inputs(dict(VALID, age=90))
    assert errors == [] and len(warnings) == 1


def test_prediction_shape_and_probabilities_sum_to_one():
    out = ms.predict_health(VALID)
    assert out["prediction"] in (0, 1)
    assert pytest.approx(sum(out["probabilities"].values())) == 1.0


def test_wrong_features_rejected():
    with pytest.raises(ValueError):
        ms.predict_health({"age": 50})


def test_matches_notebook_on_heldout_rows():
    import joblib, pandas as pd
    from sklearn.model_selection import train_test_split
    from app.core.config import ROOT
    df = pd.read_csv(ROOT.parent / "model_training" / "hospital_dataset.csv")
    X, y = df.drop(columns="heart_disease"), df["heart_disease"]
    _, X_test, _, _ = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    model = ms.load_model()
    for i in range(5):
        row = X_test.iloc[i].to_dict()
        row = {k: (v.item() if hasattr(v, "item") else v) for k, v in row.items()}
        assert ms.predict_health(row)["prediction"] == int(model.predict(X_test.iloc[[i]])[0])
