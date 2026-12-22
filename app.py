
import streamlit as st
import pandas as pd
import pickle
import tensorflow as tf

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Disaster Prediction System",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------- CUSTOM DESIGN ----------------
st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #101c35, #172b46, #123b4a);
    color: white;
}

.main-title {
    font-size: 42px;
    font-weight: 900;
    color: #ffffff;
    text-align: center;
    margin-bottom: 5px;
}

.subtitle {
    text-align: center;
    color: #b9d8e8;
    font-size: 17px;
    margin-bottom: 30px;
}

.section-title {
    background: linear-gradient(90deg, #e63946, #ff8c42);
    color: white;
    padding: 12px 18px;
    border-radius: 10px;
    font-size: 21px;
    font-weight: bold;
    margin-top: 15px;
}

.result-card {
    background: linear-gradient(120deg, #163c50, #176b70);
    padding: 25px;
    border-radius: 18px;
    text-align: center;
    border: 1px solid #55c6b0;
    margin-top: 20px;
}

div.stButton > button {
    background: linear-gradient(90deg, #e63946, #ff8c42);
    color: white;
    font-size: 18px;
    font-weight: bold;
    border-radius: 12px;
    padding: 12px 25px;
    border: none;
    width: 100%;
}

div.stButton > button:hover {
    background: linear-gradient(90deg, #ff8c42, #e63946);
    color: white;
}

[data-testid="stSidebar"] {
    background: #10243a;
}

label, p, h1, h2, h3 {
    color: white !important;
}
</style>
""", unsafe_allow_html=True)


# ---------------- LOAD MODEL ----------------
@st.cache_resource
def load_artifacts():

    with open("preprocessing.pkl", "rb") as file:
        preprocessor = pickle.load(file)

    with open("metadata.pkl", "rb") as file:
        metadata = pickle.load(file)

    model = tf.keras.models.load_model("model.keras")

    return preprocessor, model, metadata


try:
    preprocessor, model, metadata = load_artifacts()
    threshold = float(metadata.get("threshold", 0.5))

except Exception as e:
    st.error("Unable to load model or preprocessing files.")
    st.code(str(e))
    st.stop()


# ---------------- SIDEBAR ----------------
with st.sidebar:

    st.markdown("## 🌍 Disaster AI")
    st.markdown("---")

    st.markdown("### 🚨 About the System")

    st.write(
        "An Artificial Neural Network application "
        "designed to predict whether a disaster event "
        "is a major disaster."
    )

    st.markdown("---")

    st.markdown("### 📊 Project Information")

    st.write("**Model:** Artificial Neural Network")
    st.write("**Task:** Binary Classification")
    st.write("**Target:** is_major_disaster")

    st.markdown("---")

    st.info(
        "This application provides model-based predictions "
        "for educational and demonstration purposes."
    )


# ---------------- MAIN HEADER ----------------
st.markdown(
    '<div class="main-title">🌍 MAJOR DISASTER PREDICTION</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Artificial Intelligence Based Disaster Monitoring & Prediction System'
    '</div>',
    unsafe_allow_html=True
)

st.markdown("""
<div style="background:linear-gradient(90deg,#b42332,#e76f32);
padding:18px;border-radius:14px;text-align:center;margin-bottom:25px;">

<h3 style="color:white;margin:0;">
🚨 Disaster Risk Assessment Portal
</h3>

<p style="color:white;margin:5px 0 0 0;">
Enter disaster event details to predict whether it is a major disaster.
</p>

</div>
""", unsafe_allow_html=True)


# ---------------- INPUT FORM ----------------
st.markdown(
    '<div class="section-title">📍 Disaster Event Information</div>',
    unsafe_allow_html=True
)

with st.form("disaster_form"):

    st.markdown("### 🌪️ Disaster Details")

    col1, col2 = st.columns(2)

    with col1:

        disaster_type = st.text_input(
            "Disaster Type",
            value="Flood"
        )

        location = st.text_input(
            "Location",
            value="Hyderabad"
        )

        event_date = st.date_input(
            "Disaster Event Date"
        )

        latitude = st.number_input(
            "Latitude",
            value=17.3850,
            format="%.6f"
        )

        longitude = st.number_input(
            "Longitude",
            value=78.4867,
            format="%.6f"
        )

    with col2:

        severity_level = st.selectbox(
            "Severity Level",
            ["Low", "Medium", "High", "Critical"]
        )

        affected_population = st.number_input(
            "Affected Population",
            min_value=0,
            value=5000,
            step=100
        )

        estimated_economic_loss_usd = st.number_input(
            "Estimated Economic Loss (USD)",
            min_value=0.0,
            value=1000000.0,
            step=10000.0
        )

    st.markdown("### 🏥 Emergency Response Information")

    col3, col4 = st.columns(2)

    with col3:

        response_time_hours = st.number_input(
            "Response Time (Hours)",
            min_value=0.0,
            value=5.0,
            step=0.5
        )

        aid_provided = st.selectbox(
            "Was Aid Provided?",
            ["Yes", "No"]
        )

    with col4:

        infrastructure_damage_index = st.slider(
            "Infrastructure Damage Index",
            min_value=0.0,
            max_value=1.0,
            value=0.5,
            step=0.01
        )

    st.markdown("---")

    submitted = st.form_submit_button(
        "🚨 PREDICT DISASTER SEVERITY"
    )


# ---------------- PREDICTION ----------------
if submitted:

    try:

        # Input data
        input_data = {
            "disaster_type": disaster_type,
            "location": location,
            "latitude": latitude,
            "longitude": longitude,
            "severity_level": severity_level,
            "affected_population": affected_population,
            "estimated_economic_loss_usd": estimated_economic_loss_usd,
            "response_time_hours": response_time_hours,
            "aid_provided": aid_provided,
            "infrastructure_damage_index": infrastructure_damage_index,

            # Date features
            "event_year": event_date.year,
            "event_month": event_date.month,
            "event_dayofweek": event_date.weekday()
        }

        input_df = pd.DataFrame([input_data])

        # Get original training feature columns
        feature_columns = metadata["feature_columns"]

        # Check for missing features
        missing_columns = [
            col for col in feature_columns
            if col not in input_df.columns
        ]

        if missing_columns:
            raise ValueError(
                f"Missing input features: {missing_columns}"
            )

        # Arrange features in training order
        input_df = input_df[feature_columns]

        # Apply preprocessing
        processed_data = preprocessor.transform(input_df)

        # ANN prediction
        prediction = model.predict(
            processed_data,
            verbose=0
        )

        probability = float(prediction.reshape(-1)[0])

        # ---------------- RESULTS ----------------
        st.markdown("---")

        st.markdown(
            '<div class="section-title">📊 Prediction Results</div>',
            unsafe_allow_html=True
        )

        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                "Major Disaster Probability",
                f"{probability * 100:.2f}%"
            )

        with col2:
            st.metric(
                "Not Major Disaster Probability",
                f"{(1 - probability) * 100:.2f}%"
            )

        st.progress(
            max(0.0, min(1.0, probability))
        )

        # Classification
        if probability >= threshold:

            st.markdown("""
            <div class="result-card">
                <h1>🚨 MAJOR DISASTER</h1>
                <h3>High Priority Alert</h3>
                <p>
                The model predicts that this event is a major disaster.
                </p>
            </div>
            """, unsafe_allow_html=True)

            st.warning(
                "Consider reviewing emergency response "
                "and relief requirements."
            )

        else:

            st.markdown("""
            <div class="result-card">
                <h1>✅ NOT A MAJOR DISASTER</h1>
                <h3>Lower Priority Classification</h3>
                <p>
                The model predicts that this event is not a major disaster.
                </p>
            </div>
            """, unsafe_allow_html=True)

        st.caption(
            "Prediction is based on the trained ANN model. "
            "It is not an official emergency warning."
        )

    except Exception as e:

        st.error("Prediction could not be completed.")

        st.write(
            "Please check the input columns, "
            "category values and preprocessing files."
        )

        st.code(str(e))


# ---------------- FOOTER ----------------
st.markdown("---")

st.markdown(
    "<p style='text-align:center;color:#b9d8e8;'>"
    "🌍 Major Disaster Prediction System | "
    "Powered by Artificial Neural Networks"
    "</p>",
    unsafe_allow_html=True
)
