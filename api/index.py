"""CardioCheck web API (Flask on Vercel). Needs only Flask and numpy at runtime."""
import csv
import json
import os

import numpy as np
from flask import Flask, jsonify, render_template, request, send_from_directory

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
app = Flask(__name__, template_folder=os.path.join(ROOT, "templates"),
            static_folder=os.path.join(ROOT, "static"), static_url_path="/static")

MODELS = os.path.join(ROOT, "models")


def _load(name):
    with open(os.path.join(MODELS, name), "r", encoding="utf-8") as fh:
        return json.load(fh)


MODEL = _load("knn_model.json")
METRICS = _load("model_metrics.json")
METADATA = _load("model_metadata.json")
TRAIN_X = np.array(MODEL["train_X"], dtype=float)
TRAIN_Y = np.array(MODEL["train_y"], dtype=int)
MEAN = np.array(MODEL["mean"], dtype=float)
SCALE = np.array(MODEL["scale"], dtype=float)
with open(os.path.join(MODELS, "model_comparison.csv"), newline="", encoding="utf-8") as fh:
    COMPARISON = [{"model": r["Model"], "cv_f1": float(r["CV F1 Score"]), "std": float(r["Standard Deviation"])}
                  for r in csv.DictReader(fh)]

CLASS_LABELS = {0: "No heart disease recorded", 1: "Heart disease recorded"}

# Hard limits only block impossible entries. Training ranges are guidance, not medical limits.
FIELDS = [
    {"name": "age", "label": "Age (years)", "kind": "int", "min": 1, "max": 120, "default": 50, "group": "Demographics",
     "help": "Age of the patient in years."},
    {"name": "sex", "label": "Sex", "kind": "choice", "group": "Demographics", "help": "As recorded in the dataset."},
    {"name": "blood_pressure", "label": "Blood pressure reading", "kind": "int", "min": 50, "max": 250, "default": 120,
     "group": "Clinical measurements", "help": "Single value as used in the dataset (units not stated)."},
    {"name": "cholesterol", "label": "Cholesterol level", "kind": "int", "min": 50, "max": 500, "default": 200,
     "group": "Clinical measurements", "help": "Value as used in the dataset (units not stated)."},
    {"name": "bmi", "label": "Body mass index (BMI)", "kind": "float", "min": 10, "max": 70, "default": 25,
     "group": "Clinical measurements", "help": "Weight in kg divided by height in metres squared."},
    {"name": "smoker", "label": "Smoker", "kind": "choice", "group": "Lifestyle", "help": "Does the patient smoke?"},
    {"name": "physical_activity", "label": "Physical activity score (0 to 4)", "kind": "int", "min": 0, "max": 4,
     "default": 2, "group": "Lifestyle", "help": "0 = least active, 4 = most active."},
    {"name": "stress_level", "label": "Stress level (1 to 9)", "kind": "int", "min": 1, "max": 9, "default": 5,
     "group": "Lifestyle", "help": "1 = lowest stress, 9 = highest stress."},
    {"name": "diabetes", "label": "Diabetes", "kind": "choice", "group": "Medical and family history",
     "help": "Has the patient been recorded as diabetic?"},
    {"name": "family_history", "label": "Family history of heart disease", "kind": "choice",
     "group": "Medical and family history", "help": "Any family history recorded?"},
]
CHOICES = dict(zip(MODEL["categorical"], MODEL["categories"]))
TRAIN_RANGE = {f["name"]: (f["training_min"], f["training_max"])
               for f in METADATA["feature_schema"] if f["type"] == "numerical"}


def validate(payload):
    errors, warnings, clean = {}, [], {}
    for f in FIELDS:
        name, raw = f["name"], payload.get(f["name"])
        if raw is None or raw == "":
            errors[name] = f"{f['label']} is required."
            continue
        if f["kind"] == "choice":
            if raw not in CHOICES[name]:
                errors[name] = f"{f['label']} must be one of: {', '.join(CHOICES[name])}."
            else:
                clean[name] = raw
            continue
        try:
            value = float(raw)
        except (TypeError, ValueError):
            errors[name] = f"{f['label']} must be a number."
            continue
        if not np.isfinite(value) or not f["min"] <= value <= f["max"]:
            errors[name] = f"{f['label']} must be between {f['min']} and {f['max']}."
            continue
        if f["kind"] == "int" and value != int(value):
            errors[name] = f"{f['label']} must be a whole number."
            continue
        clean[name] = value
        lo, hi = TRAIN_RANGE[name]
        if not lo <= value <= hi:
            warnings.append(f"{f['label']} is outside the range the model was trained on ({lo:g} to {hi:g}), "
                            "so the result is less reliable.")
    return errors, warnings, clean


def encode(clean):
    numeric = (np.array([clean[c] for c in MODEL["numerical"]], dtype=float) - MEAN) / SCALE
    onehot = []
    for col, cats in zip(MODEL["categorical"], MODEL["categories"]):
        onehot.extend(1.0 if clean[col] == c else 0.0 for c in cats)
    return np.concatenate([numeric, np.array(onehot)])


def predict(clean):
    """KNN with Euclidean distance and uniform votes, matching the scikit-learn pipeline exactly."""
    x = encode(clean)
    dist = np.sqrt(((TRAIN_X - x) ** 2).sum(axis=1))
    nearest = np.argsort(dist, kind="stable")[: MODEL["k"]]
    votes = np.bincount(TRAIN_Y[nearest], minlength=len(MODEL["classes"]))
    probs = votes / votes.sum()
    pred = int(MODEL["classes"][int(np.argmax(probs))])
    return pred, {CLASS_LABELS[c]: float(p) for c, p in zip(MODEL["classes"], probs)}


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/manifest.webmanifest")
def manifest():
    return send_from_directory(app.static_folder, "manifest.webmanifest", mimetype="application/manifest+json")


@app.route("/sw.js")
def service_worker():
    resp = send_from_directory(app.static_folder, "sw.js", mimetype="application/javascript")
    resp.headers["Service-Worker-Allowed"] = "/"
    resp.headers["Cache-Control"] = "no-cache"
    return resp


@app.route("/api/schema")
def schema():
    fields = []
    for f in FIELDS:
        item = dict(f)
        if f["kind"] == "choice":
            item["options"] = CHOICES[f["name"]]
        else:
            item["training_range"] = list(TRAIN_RANGE[f["name"]])
        fields.append(item)
    return jsonify({"fields": fields})


@app.route("/api/predict", methods=["POST"])
def api_predict():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"error": "Send a JSON object with the ten patient fields."}), 400
    errors, warnings, clean = validate(payload)
    if errors:
        return jsonify({"errors": errors}), 422
    pred, probs = predict(clean)
    return jsonify({"prediction": pred, "label": CLASS_LABELS[pred], "probabilities": probs, "warnings": warnings})


@app.route("/api/metrics")
def api_metrics():
    report = METRICS["classification_report"]
    per_class = [{"label": CLASS_LABELS[int(k)], "precision": v["precision"], "recall": v["recall"],
                  "f1": v["f1-score"], "support": int(v["support"])} for k, v in report.items() if k in ("0", "1")]
    return jsonify({"model_name": METRICS["model_name"], "accuracy": METRICS["accuracy"],
                    "precision_macro": METRICS["precision_macro"], "recall_macro": METRICS["recall_macro"],
                    "f1_macro": METRICS["f1_macro"], "baseline": METRICS["majority_baseline_accuracy"],
                    "confusion_matrix": METRICS["confusion_matrix"], "per_class": per_class,
                    "comparison": COMPARISON, "sklearn_version": METADATA["sklearn_version"]})


@app.route("/api/health")
def health():
    return jsonify({"status": "ok"})
