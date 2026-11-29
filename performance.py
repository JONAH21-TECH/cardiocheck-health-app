import pandas as pd
import plotly.express as px
import streamlit as st

from app.services import model_service as ms


def render():
    st.title("Model performance")
    try:
        metrics, comparison, meta = ms.load_metrics(), ms.load_comparison(), ms.load_metadata()
    except Exception:
        st.error("Metrics files are missing. Copy model_metrics.json and model_comparison.csv into the models folder.")
        return
    st.write(f"Selected algorithm: **{metrics['model_name']}**. All figures come from the 100 patients held back from training.")
    c = st.columns(2)
    c[0].metric("Accuracy", f"{metrics['accuracy']:.1%}")
    c[1].metric("Majority baseline", f"{metrics['majority_baseline_accuracy']:.1%}")
    c = st.columns(3)
    c[0].metric("Precision (macro)", f"{metrics['precision_macro']:.1%}")
    c[1].metric("Recall (macro)", f"{metrics['recall_macro']:.1%}")
    c[2].metric("F1 (macro)", f"{metrics['f1_macro']:.1%}")
    st.subheader("Confusion matrix")
    labels = ["No disease (0)", "Disease (1)"]
    cm = pd.DataFrame(metrics["confusion_matrix"], index=[f"Actual {l}" for l in labels], columns=[f"Predicted {l}" for l in labels])
    fig = px.imshow(cm, text_auto=True, color_continuous_scale="Blues", aspect="auto")
    fig.update_layout(height=300, margin=dict(l=0, r=0, t=10, b=0), coloraxis_showscale=False)
    st.plotly_chart(fig, use_container_width=True)
    st.subheader("Classification report")
    rep = metrics["classification_report"]
    rows = [{"Class": labels[int(k)], "Precision": v["precision"], "Recall": v["recall"], "F1-score": v["f1-score"], "Patients": int(v["support"])}
            for k, v in rep.items() if k in ("0", "1")]
    st.dataframe(pd.DataFrame(rows).round(4), hide_index=True, use_container_width=True)
    st.subheader("Model comparison (5-fold cross-validation, training set)")
    fig2 = px.bar(comparison.sort_values("CV F1 Score"), x="CV F1 Score", y="Model", orientation="h",
                  range_x=[0, 1], text_auto=".3f", color_discrete_sequence=["#0B4F6C"])
    fig2.update_layout(height=300, margin=dict(l=0, r=0, t=10, b=0), yaxis_title=None)
    st.plotly_chart(fig2, use_container_width=True)
    st.subheader("Methodology")
    st.markdown("""
- 500 synthetic patient records, split 80/20 with stratification (400 train, 100 test).
- One pipeline handles missing values, scaling and one-hot encoding, fitted on training data only.
- Five algorithms were compared; the highest cross-validated macro F1 was selected.
""")
    st.subheader("What the metrics mean")
    st.markdown("""
- **Accuracy:** share of test patients classified correctly.
- **Precision:** when the model says a class, how often it is right.
- **Recall:** of the patients truly in a class, how many the model finds.
- **F1:** a single score that is low if either precision or recall is low.
""")
    st.subheader("Limitations")
    st.warning("The dataset is synthetic and its inputs have almost no relationship with the outcome (every correlation is below 0.07). "
               "The model performs at chance level, the test set is small, and no clinical validation was done.")
    st.caption(f"Trained with scikit-learn {meta['sklearn_version']}, pandas {meta['pandas_version']}.")
