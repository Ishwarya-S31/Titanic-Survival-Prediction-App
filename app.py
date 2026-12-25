
import streamlit as st
import pandas as pd
import joblib

FEATURES = ["pclass", "sex", "age", "fare"]

@st.cache_resource
def load_model():
    return joblib.load("model.joblib")

st.set_page_config(
    page_title="Titanic Survival Prediction",
    page_icon="🚢",
    layout="centered"
)

st.title("🚢 Titanic Survival Prediction")
st.subheader("Machine Learning Web App")

st.write(
    "Enter passenger details to predict "
    "the estimated survival probability."
)

pclass = st.selectbox(
    "Passenger Class",
    [1, 2, 3]
)

sex = st.radio(
    "Gender",
    ["Female", "Male"]
)

age = st.slider(
    "Age",
    1,
    80,
    30
)

fare = st.slider(
    "Ticket Fare",
    0,
    500,
    30
)

if st.button("Predict Survival"):

    model = load_model()

    gender = 1 if sex == "Female" else 0

    input_data = pd.DataFrame(
        [[pclass, gender, age, fare]],
        columns=FEATURES
    )

    probability = model.predict_proba(
        input_data
    )[0][1]

    st.metric(
        "Survival Probability",
        f"{probability:.0%}"
    )

    if probability >= 0.5:
        st.success("Higher predicted survival probability")
    else:
        st.warning("Lower predicted survival probability")

st.caption(
    "Educational project based on sample Titanic data. "
    "Predictions are not guarantees."
)
