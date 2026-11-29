"""Paths, labels and input rules for the health classification app."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = ROOT / "models"
MODEL_PATH = MODEL_DIR / "health_model.joblib"
METADATA_PATH = MODEL_DIR / "model_metadata.json"
METRICS_PATH = MODEL_DIR / "model_metrics.json"
COMPARISON_PATH = MODEL_DIR / "model_comparison.csv"

APP_NAME = "CardioCheck"
DISCLAIMER = (
    "Educational project only. This tool is not clinically validated and does not give "
    "a medical diagnosis. Do not use it to make health decisions."
)

# Label meanings come from the dataset target column heart_disease.
CLASS_LABELS = {0: "No heart disease recorded", 1: "Heart disease recorded"}

# Hard limits only guard against impossible entries. The dataset's own ranges
# (from model_metadata.json) are shown as guidance, not as medical limits.
# The dataset documentation does not state units for blood pressure or cholesterol.
FIELDS = {
    "age": {"label": "Age (years)", "kind": "int", "min": 1, "max": 120, "default": 50,
            "group": "Demographics", "help": "Age of the patient in years."},
    "sex": {"label": "Sex", "kind": "choice", "group": "Demographics",
            "help": "As recorded in the dataset."},
    "blood_pressure": {"label": "Blood pressure reading", "kind": "int", "min": 50, "max": 250,
                       "default": 120, "group": "Clinical measurements",
                       "help": "Single blood pressure value as used in the dataset (units not stated)."},
    "cholesterol": {"label": "Cholesterol level", "kind": "int", "min": 50, "max": 500,
                    "default": 200, "group": "Clinical measurements",
                    "help": "Cholesterol value as used in the dataset (units not stated)."},
    "bmi": {"label": "Body mass index (BMI)", "kind": "float", "min": 10.0, "max": 70.0,
            "default": 25.0, "group": "Clinical measurements", "help": "Weight in kg divided by height in metres squared."},
    "smoker": {"label": "Smoker", "kind": "choice", "group": "Lifestyle", "help": "Does the patient smoke?"},
    "physical_activity": {"label": "Physical activity score (0 to 4)", "kind": "int", "min": 0, "max": 4,
                          "default": 2, "group": "Lifestyle", "help": "0 = least active, 4 = most active."},
    "stress_level": {"label": "Stress level (1 to 9)", "kind": "int", "min": 1, "max": 9,
                     "default": 5, "group": "Lifestyle", "help": "1 = lowest stress, 9 = highest stress."},
    "diabetes": {"label": "Diabetes", "kind": "choice", "group": "Medical and family history",
                 "help": "Has the patient been recorded as diabetic?"},
    "family_history": {"label": "Family history of heart disease", "kind": "choice",
                       "group": "Medical and family history", "help": "Any family history recorded?"},
}
GROUP_ORDER = ["Demographics", "Clinical measurements", "Lifestyle", "Medical and family history"]


def load_json(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)
