
import streamlit as st
import tensorflow as tf
import numpy as np

from pathlib import Path
from PIL import Image, ImageOps

from config import IMG_SIZE, CLASS_NAMES, TREATMENT


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="PawScan AI | Dog Skin Analysis",
    page_icon="🐾",
    layout="wide",
    initial_sidebar_state="expanded"
)

MODEL_PATH = (
    Path(__file__).resolve().parent
    / "outputs"
    / "checkpoints"
    / "dog_skin_cnn_6class.h5"
)


# --------------------------------------------------
# CUSTOM DESIGN
# --------------------------------------------------

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background: #0b1020;
    color: #edf2ff;
}

header[data-testid="stHeader"] {
    background: transparent;
}

.block-container {
    max-width: 1250px;
    padding-top: 2rem;
    padding-bottom: 4rem;
}

[data-testid="stSidebar"] {
    background: #111a2e;
    border-right: 1px solid #25314b;
}

.hero {
    padding: 30px;
    border-radius: 22px;
    background: linear-gradient(120deg, #182b46, #14283a, #183c3a);
    border: 1px solid #2b4a5a;
    margin-bottom: 25px;
}

.hero-tag {
    color: #77e2c1;
    font-size: 12px;
    font-weight: 800;
    letter-spacing: 2px;
}

.hero h1 {
    color: #ffffff;
    font-size: 38px;
    font-weight: 800;
    margin: 12px 0 8px 0;
}

.hero p {
    color: #bdcddd;
    font-size: 15px;
    margin-bottom: 0;
}

.section-title {
    font-size: 21px;
    font-weight: 800;
    color: #f0f5ff;
    margin: 15px 0;
}

.panel {
    background: #131e32;
    border: 1px solid #273752;
    padding: 22px;
    border-radius: 17px;
    margin-bottom: 18px;
}

.metric-card {
    background: #131e32;
    border: 1px solid #273752;
    border-radius: 16px;
    padding: 18px;
    min-height: 115px;
}

.metric-label {
    color: #9cacc5;
    font-size: 12px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 1px;
}

.metric-value {
    color: #ffffff;
    font-size: 27px;
    font-weight: 800;
    margin-top: 9px;
}

.muted {
    color: #9cacc5;
    font-size: 13px;
}

.prediction {
    background: linear-gradient(120deg, #173d39, #142d35);
    border: 1px solid #286c5d;
    border-radius: 18px;
    padding: 24px;
}

.prediction-label {
    color: #81e5c5;
    font-size: 12px;
    font-weight: 800;
    letter-spacing: 1.5px;
}

.prediction-name {
    font-size: 29px;
    color: white;
    font-weight: 800;
    margin: 8px 0;
}

.score {
    font-size: 36px;
    font-weight: 800;
    color: #83e9c8;
}

.stButton > button {
    border-radius: 10px;
    font-weight: 700;
    min-height: 45px;
}

hr {
    border-color: #273752;
}

footer {
    visibility: hidden;
}

#MainMenu {
    visibility: hidden;
}
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# MODEL LOADING
# --------------------------------------------------

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}"
        )

    return tf.keras.models.load_model(
        str(MODEL_PATH),
        compile=False
    )


# --------------------------------------------------
# IMAGE PREPROCESSING
# --------------------------------------------------

def prepare_image(image):
    image = ImageOps.exif_transpose(image)
    image = image.convert("RGB")
    image = image.resize(IMG_SIZE)

    image_array = np.array(image, dtype=np.float32)

    image_array = tf.keras.applications.efficientnet.preprocess_input(
        image_array
    )

    return np.expand_dims(image_array, axis=0)


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

with st.sidebar:

    st.markdown("## 🐾 PawScan AI")
    st.caption("DOG SKIN ANALYSIS PLATFORM")

    st.markdown("---")

    st.markdown("### 🔬 Supported Conditions")

    condition_descriptions = {
        "Demodicosis": "A mite-associated skin condition.",
        "Dermatitis": "Skin inflammation and irritation.",
        "Fungal Infections": "Skin conditions associated with fungi.",
        "Healthy": "No target condition detected by the model.",
        "Hypersensitivity": "Possible allergic skin reaction.",
        "Ringworm": "A fungal skin infection."
    }

    for condition in CLASS_NAMES:
        with st.expander(condition):
            st.write(
                condition_descriptions.get(
                    condition,
                    "Model classification category."
                )
            )

    st.markdown("---")

    st.markdown("### ⚙️ Model Information")
    st.write("**Architecture:** EfficientNetB3")
    st.write("**Input size:** 224 × 224")
    st.write("**Output classes:** 6")
    st.write("**Framework:** TensorFlow / Keras")

    st.markdown("---")

    st.caption("Developed as an experimental AI/ML project.")


# --------------------------------------------------
# MAIN HERO
# --------------------------------------------------

st.markdown("""
<div class="hero">
    <div class="hero-tag">ARTIFICIAL INTELLIGENCE · COMPUTER VISION</div>
    <h1>🐾 PawScan AI</h1>
    <p>
        Intelligent dog skin image classification powered by
        deep learning. Upload an image to explore the model's prediction.
    </p>
</div>
""", unsafe_allow_html=True)


# --------------------------------------------------
# TOP METRICS
# --------------------------------------------------

c1, c2, c3 = st.columns(3)

with c1:
    st.markdown("""
    <div class="metric-card">
        <div class="metric-label">Model architecture</div>
        <div class="metric-value">EfficientNetB3</div>
        <div class="muted">Transfer learning</div>
    </div>
    """, unsafe_allow_html=True)

with c2:
    st.markdown("""
    <div class="metric-card">
        <div class="metric-label">Classification classes</div>
        <div class="metric-value">06</div>
        <div class="muted">Skin condition categories</div>
    </div>
    """, unsafe_allow_html=True)

with c3:
    st.markdown("""
    <div class="metric-card">
        <div class="metric-label">Held-out test accuracy</div>
        <div class="metric-value">88.44%</div>
        <div class="muted">Experimental test-set result</div>
    </div>
    """, unsafe_allow_html=True)


st.markdown("<br>", unsafe_allow_html=True)


# --------------------------------------------------
# DISCLAIMER
# --------------------------------------------------

st.info(
    "Research prototype: PawScan AI is an experimental image "
    "classification project. It cannot diagnose diseases or "
    "replace a veterinary examination."
)


# --------------------------------------------------
# UPLOAD SECTION
# --------------------------------------------------

st.markdown(
    '<div class="section-title">📸 Analyse a skin image</div>',
    unsafe_allow_html=True
)

left, right = st.columns([1.5, 1])

with left:

    st.markdown('<div class="panel">', unsafe_allow_html=True)

    uploaded_file = st.file_uploader(
        "Upload a clear photograph of your dog's skin",
        type=["jpg", "jpeg", "png"],
        help="Use a well-lit, focused image of the affected area."
    )

    st.caption(
        "Supported formats: JPG, JPEG, PNG · "
        "For best results, avoid blurry or heavily edited images."
    )

    st.markdown('</div>', unsafe_allow_html=True)

with right:

    st.markdown("""
    <div class="panel">
        <h4>💡 Image quality tips</h4>
        <p class="muted">01 · Use natural lighting.</p>
        <p class="muted">02 · Keep the affected area in focus.</p>
        <p class="muted">03 · Avoid filters and excessive zoom.</p>
        <p class="muted">04 · Capture the skin clearly.</p>
    </div>
    """, unsafe_allow_html=True)


# --------------------------------------------------
# PREDICTION
# --------------------------------------------------

if uploaded_file is not None:

    image = Image.open(uploaded_file)
    image = ImageOps.exif_transpose(image).convert("RGB")

    st.markdown("---")
    st.markdown(
        '<div class="section-title">🖼️ Uploaded image</div>',
        unsafe_allow_html=True
    )

    image_col, action_col = st.columns([1.15, 1])

    with image_col:
        st.image(
            image,
            caption="Image submitted for classification",
            use_container_width=True
        )

    with action_col:

        st.markdown("""
        <div class="panel">
            <h4>Ready for analysis</h4>
            <p class="muted">
                Your image will be processed by the trained
                EfficientNetB3 classification model.
            </p>
        </div>
        """, unsafe_allow_html=True)

        analyse = st.button(
            "🔍 Analyse Image",
            type="primary",
            use_container_width=True
        )

    if analyse:

        try:
            with st.spinner("Analysing image with PawScan AI..."):

                model = load_model()

                processed_image = prepare_image(image)

                predictions = model.predict(
                    processed_image,
                    verbose=0
                )[0]

                if len(predictions) != len(CLASS_NAMES):
                    raise ValueError(
                        "Model output does not match the six classes."
                    )

                predicted_index = int(np.argmax(predictions))
                predicted_class = CLASS_NAMES[predicted_index]

                confidence = float(predictions[predicted_index]) * 100

                ranked_indices = np.argsort(predictions)[::-1]

            st.success("Image analysis completed.")

            st.markdown("---")
            st.markdown(
                '<div class="section-title">📊 Analysis results</div>',
                unsafe_allow_html=True
            )

            result_col, confidence_col = st.columns([1.5, 1])

            with result_col:

                st.markdown(f"""
                <div class="prediction">
                    <div class="prediction-label">TOP MODEL PREDICTION</div>
                    <div class="prediction-name">{predicted_class}</div>
                    <div class="muted">Model confidence score</div>
                    <div class="score">{confidence:.2f}%</div>
                </div>
                """, unsafe_allow_html=True)

            with confidence_col:

                st.markdown("""
                <div class="panel">
                    <h4>What does this mean?</h4>
                    <p class="muted">
                        This is the model's highest classification
                        score for the uploaded image. It is not a
                        verified disease probability or diagnosis.
                    </p>
                </div>
                """, unsafe_allow_html=True)

            if confidence < 45:
                st.warning(
                    "The model's top score is relatively low. "
                    "Treat this prediction with extra caution."
                )
            elif confidence < 75:
                st.info(
                    "The model shows some uncertainty. "
                    "A veterinary examination is recommended."
                )
            else:
                st.info(
                    "The model strongly favours this category, "
                    "but the result still requires veterinary assessment."
                )

            # ------------------------------------------
            # CLASS SCORE BREAKDOWN
            # ------------------------------------------

            st.markdown("---")
            st.markdown(
                '<div class="section-title">📈 Class score breakdown</div>',
                unsafe_allow_html=True
            )

            st.caption(
                "Scores are model outputs. They should not be interpreted "
                "as calibrated probabilities of disease."
            )

            for index in ranked_indices:

                class_name = CLASS_NAMES[index]
                score = float(predictions[index]) * 100

                st.write(
                    f"**{class_name}** — {score:.2f}%"
                )

                st.progress(
                    min(max(score / 100, 0.0), 1.0)
                )

            # ------------------------------------------
            # NEXT STEPS
            # ------------------------------------------

            st.markdown("---")
            st.markdown(
                '<div class="section-title">🩺 Suggested next steps</div>',
                unsafe_allow_html=True
            )

            treatment_message = TREATMENT.get(
                predicted_class,
                "Consult a qualified veterinarian for assessment."
            )

            st.markdown('<div class="panel">', unsafe_allow_html=True)

            st.write("**General guidance**")
            st.write(treatment_message)

            st.warning(
                "Do not start medication or treatment based only "
                "on an AI prediction. A veterinarian should identify "
                "the underlying cause."
            )

            st.markdown('</div>', unsafe_allow_html=True)

            # ------------------------------------------
            # TECHNICAL DETAILS
            # ------------------------------------------

            with st.expander("View technical prediction details"):

                st.write("**Model:** EfficientNetB3")
                st.write("**Input dimensions:** 224 × 224 × 3")
                st.write("**Number of classes:** 6")

                for index in ranked_indices:
                    st.write(
                        f"{CLASS_NAMES[index]}: "
                        f"{float(predictions[index]):.6f}"
                    )

        except Exception as error:
            st.error("Unable to analyse this image.")
            st.exception(error)


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.markdown("---")

st.markdown("""
<div style="text-align:center; padding:20px 0;">
    <div style="font-size:19px; font-weight:800;">
        🐾 PawScan AI
    </div>
    <p style="color:#8fa0b8; font-size:12px;">
        Built with Python · TensorFlow · EfficientNetB3 · Streamlit
    </p>
    <p style="color:#71819a; font-size:11px;">
        Experimental AI research project · Not a veterinary diagnostic tool
    </p>
</div>
""", unsafe_allow_html=True)
