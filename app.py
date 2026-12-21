
import streamlit as st
import tensorflow as tf
import numpy as np

from pathlib import Path
from PIL import Image

from config import IMG_SIZE, CLASS_NAMES, TREATMENT


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Dog Skin Disease Detection",
    page_icon="🐾",
    layout="centered",
)


# --------------------------------------------------
# MODEL PATH
# --------------------------------------------------

MODEL_PATH = (
    Path(__file__).resolve().parent
    / "outputs"
    / "checkpoints"
    / "dog_skin_cnn_6class.h5"
)


# --------------------------------------------------
# LOAD MODEL
# --------------------------------------------------

@st.cache_resource
def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}"
        )

    model = tf.keras.models.load_model(
        str(MODEL_PATH),
        compile=False
    )

    return model


# --------------------------------------------------
# HEADER
# --------------------------------------------------

st.title("🐾 Dog Skin Disease Detection")

st.markdown(
    """
    Upload a clear photograph of your dog's skin.

    Our EfficientNetB3 deep learning model analyses the
    image and predicts one of six possible categories.

    **Disclaimer:** This is an experimental AI project,
    not a veterinary diagnostic tool. Always consult a
    qualified veterinarian for diagnosis and treatment.
    """
)


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

with st.sidebar:

    st.header("🐶 Detectable Conditions")

    for cls in CLASS_NAMES:

        with st.expander(cls):
            st.write(TREATMENT[cls])


# --------------------------------------------------
# MODEL INITIALIZATION
# --------------------------------------------------

try:

    with st.spinner("Loading AI model..."):

        model = load_model()

    st.success("AI model loaded successfully!")

except Exception as e:

    st.error("Unable to load the AI model.")
    st.exception(e)

    st.stop()


# --------------------------------------------------
# IMAGE UPLOAD
# --------------------------------------------------

uploaded_file = st.file_uploader(
    "Upload a dog skin image",
    type=["jpg", "jpeg", "png"]
)


# --------------------------------------------------
# PREDICTION
# --------------------------------------------------

if uploaded_file is not None:

    try:

        image = Image.open(uploaded_file).convert("RGB")

        st.image(
            image,
            caption="Uploaded Dog Skin Image",
            use_container_width=True
        )

        with st.spinner("Analysing image..."):

            # Resize image
            img = image.resize(IMG_SIZE)

            # Convert to NumPy array
            arr = np.array(img, dtype=np.float32)

            # EfficientNet preprocessing
            arr = tf.keras.applications.efficientnet.preprocess_input(arr)

            # Add batch dimension
            arr = np.expand_dims(arr, axis=0)

            # Predict
            probs = model.predict(arr, verbose=0)[0]


        # Validate output
        if len(probs) != len(CLASS_NAMES):

            raise ValueError(
                "Model output does not match the six classes."
            )


        # Get prediction
        top_index = int(np.argmax(probs))

        top_class = CLASS_NAMES[top_index]

        confidence = float(probs[top_index]) * 100


        # --------------------------------------------------
        # RESULTS
        # --------------------------------------------------

        st.divider()

        st.subheader("🔍 Prediction")

        st.markdown(f"## {top_class}")

        st.metric(
            label="Model Confidence",
            value=f"{confidence:.2f}%"
        )


        if confidence < 45:

            st.warning(
                "The model is uncertain. Please do not rely "
                "on this prediction."
            )


        # --------------------------------------------------
        # PROBABILITY BREAKDOWN
        # --------------------------------------------------

        st.divider()

        st.subheader("📊 Probability Breakdown")

        sorted_indices = np.argsort(probs)[::-1]

        for i in sorted_indices:

            percentage = float(probs[i]) * 100

            st.write(
                f"**{CLASS_NAMES[i]}** — {percentage:.2f}%"
            )

            st.progress(float(probs[i]))


        # --------------------------------------------------
        # CONDITION INFORMATION
        # --------------------------------------------------

        st.divider()

        st.subheader("ℹ️ Information")

        st.info(
            "This is an image classification result, "
            "not a confirmed diagnosis. Consult a "
            "veterinarian before making treatment decisions."
        )

        st.write(TREATMENT[top_class])


        # --------------------------------------------------
        # FOOTER
        # --------------------------------------------------

        st.caption(
            "EfficientNetB3 | Six-Class Classification | "
            "Experimental Deep Learning Project"
        )

    except Exception as e:

        st.error("Unable to process this image.")

        st.exception(e)
