# CardioCheck: heart disease classification app

Educational Streamlit app that loads a trained scikit-learn pipeline and classifies patient measurements.
The dataset is synthetic and the model performs at chance level (50% accuracy vs a 53% majority baseline),
so results must never be used for health decisions.

## Run locally
```
python -m venv .venv
.venv\Scripts\activate        # Windows (use: source .venv/bin/activate on macOS/Linux)
python -m pip install -r requirements.txt
python -m streamlit run app/main.py
```
Open http://localhost:8501. On a phone on the same Wi-Fi, open `http://<your-computer-IP>:8501`.

## Tests
```
python -m pytest
```

## Structure
- `app/main.py` navigation and page setup
- `app/views/` Home, Assessment, Results, Model Performance, About
- `app/services/model_service.py` loads the saved pipeline, validates inputs, predicts
- `models/` exported files from the training notebook (`health_model.joblib`, `model_metadata.json`, `model_metrics.json`, `model_comparison.csv`)

## Model integration
The saved pipeline already contains preprocessing, so the app passes raw inputs in the dataset's original
columns and does not repeat any scaling or encoding. Library versions are pinned in `requirements.txt` to match
training (scikit-learn 1.9.1, pandas 3.0.5, numpy 2.5.3, joblib 1.6.0). To replace the model, retrain in the
notebook and copy the four exported files into `models/`.

## Deploy (Streamlit Community Cloud)
Push `health_app` to GitHub, create a new app on share.streamlit.io, and set the main file to `app/main.py`.
The result is a public web address that also opens on any phone. Do not publish real patient data.
