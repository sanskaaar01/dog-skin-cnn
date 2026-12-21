
import streamlit as st
import tensorflow as tf
import numpy as np

from pathlib import Path
from PIL import Image

from config import IMG_SIZE, CLASS_NAMES, TREATMENT

st.set_page_config(
    page_title="Dog Skin Disease Detection",
    page_icon="🐾",
    layout="centered",
)

MODEL_PATH = (
    Path(__file__).resolve().parent
    / "outputs"
    / "checkpoints"
    / "dog_skin_cnn_6class.keras"
)


@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}"
        )

    return tf.keras.models.load_model(
        str(MODEL_PATH),
        compile=False,
    )


st.title("🐾 Dog Skin Disease Detection")

st.markdown(
    """
    Upload a clear photograph of your dog's skin.
    The AI model predicts one of six possible categories.

    **Disclaimer:** This is an experimental AI project, not a
    veterinary diagnostic tool. Always consult a qualified veterinarian.
    """
)

with st.sidebar:
    st.header("Detectable Conditions")

    for cls in CLASS_NAMES:
        with st.expander(cls):
            st.write(TREATMENT[cls])

try:
    with st.spinner("Loading AI model..."):
        model = load_model()

    st.success("AI model loaded successfully!")

except Exception as e:
    st.error("Unable to load the AI model.")
    st.exception(e)
    st.stop()


uploaded_file = st.file_uploader(
    "Upload a dog skin image",
    type=["jpg", "jpeg", "png"],
)

if uploaded_file:
    try:
        image = Image.open(uploaded_file).convert("RGB")

        st.image(
            image,
            caption="Uploaded Image",
            use_container_width=True,
        )

        with st.spinner("Analysing image..."):
            img = image.resize(IMG_SIZE)
            arr = np.array(img, dtype=np.float32)
            arr = tf.keras.applications.efficientnet.preprocess_input(arr)
            arr = np.expand_dims(arr, axis=0)

            probs = model.predict(arr, verbose=0)[0]

        if len(probs) != len(CLASS_NAMES):
            raise ValueError("Model output does not match six classes.")

        top_index = int(np.argmax(probs))
        top_class = CLASS_NAMES[top_index]
        confidence = float(probs[top_index]) * 100

        st.divider()
        st.subheader("🔍 Prediction")
        st.markdown(f"## {top_class}")

        st.metric("Model confidence", f"{confidence:.2f}%")

        if confidence < 45:
            st.warning(
                "The model is uncertain. Do not rely on this prediction."
            )

        st.divider()
        st.subheader("📊 Probability Breakdown")

        for i in np.argsort(probs)[::-1]:
            percentage = float(probs[i]) * 100
            st.write(f"**{CLASS_NAMES[i]}** — {percentage:.2f}%")
            st.progress(float(probs[i]))

        st.divider()
        st.subheader("ℹ️ Information")

        st.info(
            "This is an image classification result, not a confirmed "
            "diagnosis. Consult a veterinarian before treatment."
        )

        st.write(TREATMENT[top_class])

        st.caption(
            "EfficientNetB3 | Six-class classification | Experimental AI"
        )

    except Exception as e:
        st.error("Unable to process this image.")
        st.exception(e)
