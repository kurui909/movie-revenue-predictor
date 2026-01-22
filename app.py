import streamlit as st
import pandas as pd
import numpy as np
import joblib

# --------------------------------------------------
# Load trained model and feature columns
# --------------------------------------------------
model = joblib.load("boxoffice_model.pkl")
feature_columns = joblib.load("feature_columns.pkl")

# --------------------------------------------------
# App UI
# --------------------------------------------------
st.set_page_config(page_title="Movie Revenue Predictor", layout="centered")

st.title("🎬 Movie Revenue Prediction App")
st.write(
    "Predict **domestic box office revenue** based on movie release details."
)

# --------------------------------------------------
# User Inputs
# --------------------------------------------------
st.header("🎥 Movie Details")

opening_theaters = st.number_input(
    "Opening Theaters",
    min_value=1,
    max_value=5000,
    value=3000,
    step=50
)

release_days = st.number_input(
    "Release Days",
    min_value=1,
    max_value=365,
    value=100,
    step=5
)

# Extract genre columns from feature list
genre_columns = [
    col for col in feature_columns
    if col not in ['opening_theaters', 'release_days']
]

selected_genres = st.multiselect(
    "Select Genres",
    options=genre_columns
)

# --------------------------------------------------
# Prediction Logic
# --------------------------------------------------
if st.button("Predict Revenue 💰"):
    # Create empty input row
    X_new = pd.DataFrame(0, index=[0], columns=feature_columns)

    # Fill numeric values
    X_new['opening_theaters'] = opening_theaters
    X_new['release_days'] = release_days

    # Fill selected genres
    for genre in selected_genres:
        X_new[genre] = 1

    # Predict (log scale)
    log_prediction = model.predict(X_new)

    # Convert back to real revenue
    predicted_revenue = np.expm1(log_prediction)[0]

    # Display result
    st.success(
        f"💵 Predicted Domestic Revenue: **${predicted_revenue:,.2f}**"
    )

    st.caption(
        "Prediction is based on historical box office data and pre-release features."
    )

# --------------------------------------------------
# Footer
# --------------------------------------------------
st.markdown("---")
st.markdown(
    "📊 Built using **Machine Learning + Streamlit**"
)
