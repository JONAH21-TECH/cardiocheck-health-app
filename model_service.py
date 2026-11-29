"""Loads the trained pipeline and produces real predictions. Nothing is fabricated."""
from __future__ import annotations

import joblib
import pandas as pd
import streamlit as st

from app.core.config import (CLASS_LABELS, COMPARISON_PATH, FIELDS, METADATA_PATH, METRICS_PATH,
                             MODEL_PATH, load_json)


class ModelUnavailableError(RuntimeError):
    pass


@st.cache_resource(show_spinner=False)
def load_model():
    if not MODEL_PATH.exists():
        raise ModelUnavailableError(f"Model file not found: {MODEL_PATH.name}")
    return joblib.load(MODEL_PATH)  # trusted artifact exported by our own notebook


@st.cache_data(show_spinner=False)
def load_metadata() -> dict:
    return load_json(METADATA_PATH)


@st.cache_data(show_spinner=False)
def load_metrics() -> dict:
    return load_json(METRICS_PATH)


@st.cache_data(show_spinner=False)
def load_comparison() -> pd.DataFrame:
    return pd.read_csv(COMPARISON_PATH)


def choice_options(name: str) -> list[str]:
    for feat in load_metadata()["feature_schema"]:
        if feat["name"] == name:
            return list(feat.get("options", []))
    return []


def training_range(name: str):
    for feat in load_metadata()["feature_schema"]:
        if feat["name"] == name and feat["type"] == "numerical":
            return feat["training_min"], feat["training_max"]
    return None


def validate_inputs(values: dict) -> tuple[list[str], list[str]]:
    """Return (errors, warnings). Errors block prediction; warnings only inform."""
    errors, warnings = [], []
    for name, spec in FIELDS.items():
        value = values.get(name)
        if value is None or value == "":
            errors.append(f"{spec['label']} is required.")
            continue
        if spec["kind"] in ("int", "float"):
            if not spec["min"] <= value <= spec["max"]:
                errors.append(f"{spec['label']} must be between {spec['min']} and {spec['max']}.")
                continue
            rng = training_range(name)
            if rng and not rng[0] <= value <= rng[1]:
                warnings.append(f"{spec['label']} is outside the range the model was trained on "
                                f"({rng[0]:g} to {rng[1]:g}), so the result is less reliable.")
        elif value not in choice_options(name):
            errors.append(f"{spec['label']} has an invalid value.")
    return errors, warnings


def predict_health(input_data: dict) -> dict:
    model = load_model()
    features = model.feature_names_in_.tolist()
    if set(input_data) != set(features):
        raise ValueError("Assessment inputs do not match model features.")
    frame = pd.DataFrame([input_data], columns=features)
    prediction = model.predict(frame)[0]
    probabilities = model.predict_proba(frame)[0]
    return {
        "prediction": int(prediction),
        "label": CLASS_LABELS[int(prediction)],
        "probabilities": {CLASS_LABELS[int(c)]: float(p) for c, p in zip(model.classes_, probabilities)},
    }
