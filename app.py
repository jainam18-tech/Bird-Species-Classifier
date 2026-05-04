import streamlit as st
import numpy as np
import joblib
from utils.preprocessing import preprocess_input

# -------------------- CONFIG --------------------
st.set_page_config(
    page_title="Bird Species Identifier",
    page_icon="🐦",
    layout="centered"
)

# -------------------- LOAD MODEL --------------------
@st.cache_resource
def load_model():
    return joblib.load("model/Species_classification_model1.pkl")

model = load_model()

# -------------------- SESSION STATE --------------------
if "prediction_done" not in st.session_state:
    st.session_state.prediction_done = False

if "result" not in st.session_state:
    st.session_state.result = None

if "confidence" not in st.session_state:
    st.session_state.confidence = None

if "probabilities" not in st.session_state:
    st.session_state.probabilities = None


# -------------------- HEADER --------------------
st.markdown("""
<div style='text-align: center;'>
    <h1>🐦 Bird Species Identification</h1>
    <h4> AI-Based Morphological Classification</h4>
</div>
""", unsafe_allow_html=True)

st.markdown("---")


# ==================== INPUT SCREEN ====================
if not st.session_state.prediction_done:

    st.markdown("<h3 style='text-align: center;'>📥 Enter Features</h3>", unsafe_allow_html=True)

    with st.form("input_form"):

        col1, col2 = st.columns(2)

        with col1:
            height = st.number_input("Height (cm)", min_value=0.0, format="%.2f")
            weight = st.number_input("Weight (g)", min_value=0.0, format="%.2f")

        with col2:
            wing_length = st.number_input("Wing Length (cm)", min_value=0.0, format="%.2f")
            beak_size = st.number_input("Beak Size (cm)", min_value=0.0, format="%.2f")

        st.markdown("<br>", unsafe_allow_html=True)

        submit = st.form_submit_button("🔍 Analyze")

    if submit:

        if height == 0 or weight == 0 or wing_length == 0 or beak_size == 0:
            st.warning("⚠️ Please fill all fields properly.")
            st.stop()

        input_data = {
            "Height_cm": height,
            "Weight_g": weight,
            "Wing_Length_cm": wing_length,
            "Beak_Size_cm": beak_size
        }

        processed = preprocess_input(input_data)

        prediction = model.predict(processed)[0]
        probabilities = model.predict_proba(processed)[0]
        confidence = float(np.max(probabilities))

        # Save state
        st.session_state.prediction_done = True
        st.session_state.result = prediction
        st.session_state.confidence = confidence
        st.session_state.probabilities = probabilities

        st.rerun()


# ==================== RESULT SCREEN ====================
else:

    st.markdown("<h3 style='text-align: center;'>📊 Prediction Result</h3>", unsafe_allow_html=True)

    prediction = st.session_state.result
    confidence = st.session_state.confidence
    probabilities = st.session_state.probabilities
    classes = model.classes_

    # Centered result
    if confidence >= 0.8:
        st.success(f"🟢 Predicted Species: {prediction}")
    elif confidence >= 0.5:
        st.warning(f"🟡 Predicted Species: {prediction}")
    else:
        st.error(f"🔴 Predicted Species: {prediction}")

    st.metric("📈 Confidence Score", f"{confidence*100:.2f}%")
    st.progress(confidence)

    st.markdown("---")

    # Probabilities
    st.subheader("📊 Class Probabilities")

    for i, prob in enumerate(probabilities):
        st.write(f"🧬 {classes[i]}")
        st.progress(float(prob))

    st.markdown("---")

    # RESET BUTTON
    if st.button("🔄 Reset"):
        st.session_state.prediction_done = False
        st.session_state.result = None
        st.session_state.confidence = None
        st.session_state.probabilities = None
        st.rerun()


# -------------------- FOOTER --------------------
st.markdown("---")
st.caption("🐦 Intelligent Species Classification System | Powered by AI 🧠")