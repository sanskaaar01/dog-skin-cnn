"""
app.py — Streamlit web app for Dog Skin Disease Detection.

Run:
    streamlit run app.py
"""
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
from config import MODEL_PATH, IMG_SIZE, CLASS_NAMES, TREATMENT

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="🐾 Dog Skin Disease Detector",
    page_icon="🐾",
    layout="centered",
)

# ── Load model (cached) ────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    return tf.keras.models.load_model(str(MODEL_PATH))

model = load_model()

# ── Header ─────────────────────────────────────────────────────────────────────
st.title("🐾 Dog Skin Disease Detection")
st.markdown(
    "Upload a clear photo of your dog's skin area. "
    "The AI will analyse it and suggest a possible condition along with treatment guidance.\n\n"
    "> ⚠️ **Disclaimer:** This tool is for informational purposes only and does **not** replace "
    "professional veterinary advice. Always consult a licensed veterinarian for diagnosis and treatment."
)

# ── Sidebar: class info ────────────────────────────────────────────────────────
with st.sidebar:
    st.header("ℹ️ Detectable Conditions")
    for cls in CLASS_NAMES:
        with st.expander(cls.title()):
            st.write(TREATMENT[cls])

# ── File upload ────────────────────────────────────────────────────────────────
uploaded_file = st.file_uploader(
    "Upload a dog skin image",
    type=["jpg", "jpeg", "png"],
    help="Best results with well-lit, close-up photos of the affected area.",
)

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_column_width=True)

    with st.spinner("Analysing..."):
        # ── Preprocess ──────────────────────────────────────────────────────────
        img = image.resize(IMG_SIZE)
        arr = np.array(img, dtype=np.float32)
        arr = tf.keras.applications.efficientnet.preprocess_input(arr)
        arr = np.expand_dims(arr, axis=0)

        # ── Predict ─────────────────────────────────────────────────────────────
        probs = model.predict(arr, verbose=0)[0]

    top_index  = int(np.argmax(probs))
    top_class  = CLASS_NAMES[top_index]
    confidence = float(probs[top_index]) * 100

    # ── Primary result ──────────────────────────────────────────────────────────
    st.divider()
    col1, col2 = st.columns([2, 1])
    with col1:
        st.subheader("🔍 Predicted Condition")
        st.markdown(f"### {top_class.title()}")
    with col2:
        # Colour-coded confidence
        colour = "green" if confidence >= 70 else ("orange" if confidence >= 45 else "red")
        st.metric("Confidence", f"{confidence:.1f}%")

    # Confidence bar for all classes
    st.subheader("📊 Probability Breakdown")
    sorted_indices = np.argsort(probs)[::-1]
    for i in sorted_indices:
        pct = float(probs[i]) * 100
        st.write(f"**{CLASS_NAMES[i].title()}**  —  {pct:.1f}%")
        st.progress(pct / 100)

    # ── Treatment ───────────────────────────────────────────────────────────────
    st.divider()
    st.subheader("💊 Treatment Guidance")

    if top_class == "healthy":
        st.success(TREATMENT["healthy"])
    elif confidence < 45:
        st.warning(
            "⚠️ The model is uncertain about this image. "
            "Please upload a clearer, well-lit photo or consult a vet directly."
        )
        st.info(TREATMENT[top_class])
    else:
        st.error(TREATMENT[top_class])

    st.divider()
    st.caption(
        "Model: EfficientNetB3 fine-tuned on the Dog Skin Disease Dataset v1 "
        "(bacterial dermatosis · fungal infection · healthy · hypersensitivity dermatitis)"
    )
