import streamlit as st
import pandas as pd
import numpy as np
import xgboost as xgb

st.set_page_config(page_title="APS Failure Diagnosis", layout="wide")
st.title("🚛 APS Failure Diagnosis Tool")
st.write("Upload a truck sensor readings CSV to predict whether failure is APS-related.")

CHOSEN_THRESHOLD = 0.22  # from cost-optimization sweep

@st.cache_resource
def load_model():
    model = xgb.XGBClassifier()
    model.load_model("xgb_model.json")
    return model

model = load_model()

uploaded_file = st.file_uploader("Upload CSV ", type="csv")

if uploaded_file is not None:
    # Auto-detect where the real header starts (skips any license/comment block)
    content = uploaded_file.read().decode('utf-8')
    lines = content.splitlines()
    header_row = next(i for i, line in enumerate(lines) if line.startswith('class,'))
    uploaded_file.seek(0)
    df = pd.read_csv(uploaded_file, skiprows=header_row, na_values='na')

    # same feature engineering as training: drop constant col, add missingness flags
    heavy_missing = ['ab_000','bn_000','bo_000','bp_000','bq_000','br_000','cr_000']
    X = df.drop(columns=['cd_000','class'], errors='ignore')
    for c in heavy_missing:
        if c in X.columns:
            X[c + '_missing'] = X[c].isna().astype(int)

    proba = model.predict_proba(X)[:, 1]
    pred = (proba >= CHOSEN_THRESHOLD).astype(int)

    results = df.copy()
    results['APS_failure_probability'] = proba.round(3)
    results['Predicted_APS_Failure'] = np.where(pred == 1, "Yes — inspect APS", "No — check other system")
    results = results.sort_values('APS_failure_probability', ascending=False)

    st.subheader(f"Results — {pred.sum()} of {len(pred)} trucks flagged for APS inspection")
    st.dataframe(results[['APS_failure_probability', 'Predicted_APS_Failure']])

    st.download_button("Download results as CSV", results.to_csv(index=False), "aps_predictions.csv")
else:
    st.info("Waiting for a CSV upload.")

st.caption(f"Decision threshold: {CHOSEN_THRESHOLD} (cost-optimized: minimizes 10×FP + 500×FN)")