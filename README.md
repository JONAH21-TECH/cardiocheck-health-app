# CardioCheck: heart disease classification web app

Educational Flask web app, hosted on Vercel and installable on phones (PWA). It classifies ten patient
measurements with the KNN model trained in the notebook. The dataset is synthetic and the model performs at
chance level (50% accuracy vs a 53% majority baseline), so results must never be used for health decisions.

## Run locally
```
python -m venv .venv
.venv\Scripts\activate          # Windows (macOS/Linux: source .venv/bin/activate)
python -m pip install -r requirements.txt
python app.py
```
Open http://127.0.0.1:5000

## Deploy on Vercel
1. Put these files at the root of your GitHub repository (replace the old Streamlit files, then commit and push to `main`).
2. In Vercel, import the repository. No framework preset or build command is needed; `vercel.json` routes every request to `api/index.py`.
3. Every push to `main` redeploys automatically.

## Install on a phone
Open the Vercel address in Chrome (Android) or Safari (iPhone), then choose Install app or Add to Home Screen.
The app shell works offline; predictions need a connection.

## Tests
```
python -m pip install pytest pandas scikit-learn joblib
python -m pytest
```
The last test checks that the lightweight model gives the same predictions and probabilities as the original
scikit-learn pipeline for all 500 patients (it is skipped if the training folder is not next to this one).

## Structure
- `api/index.py` Flask app and JSON API (`/api/schema`, `/api/predict`, `/api/metrics`, `/api/health`)
- `templates/index.html`, `static/` single-page interface, service worker, manifest and icons
- `models/knn_model.json` the trained model as plain data (runtime needs only Flask and numpy, which keeps the
  Vercel bundle small); `model_metrics.json`, `model_metadata.json`, `model_comparison.csv` for the performance tab
- `vercel.json`, `requirements.txt` deployment settings
