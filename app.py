import streamlit as st
import tensorflow as tf
import numpy as np
import pandas as pd

from pathlib import Path
from PIL import Image, ImageOps
from config import IMG_SIZE, CLASS_NAMES, TREATMENT

# ---------------------------------------------------------
# PAWSCOPE | CANINE SKIN EXPLORER
# ---------------------------------------------------------
st.set_page_config(
    page_title="PAWSCOPE | Canine Skin Explorer",
    page_icon="🐾",
    layout="wide",
    initial_sidebar_state="expanded",
)

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "outputs" / "checkpoints" / "dog_skin_cnn_6class.h5"

# All navigation is handled inside Streamlit; no extra package required.
PAGES = [
    "Home",
    "Body Explorer",
    "Skin Anatomy",
    "Skin Conditions",
    "AI Analysis",
    "Model Insights",
]

def navigate_to(target):
    st.session_state["navigation"] = target

if "navigation" not in st.session_state:
    st.session_state["navigation"] = "Home"

CONDITIONS = {
    "Demodicosis": {
        "short": "A mite-associated skin condition.",
        "about": "Demodicosis is associated with Demodex mites. Its appearance can vary, and a veterinary examination with appropriate skin testing is needed for confirmation.",
        "guidance": TREATMENT.get("Demodicosis", ""),
        "group": "Parasitic"
    },
    "Dermatitis": {
        "short": "Inflammation and irritation of the skin.",
        "about": "Dermatitis describes skin inflammation rather than one single cause. Irritants, parasites, infection and allergies can produce overlapping signs.",
        "guidance": TREATMENT.get("Dermatitis", ""),
        "group": "Inflammatory"
    },
    "Fungal Infections": {
        "short": "Skin conditions associated with fungi.",
        "about": "Fungal skin conditions can cause changes to the coat and skin. A veterinarian may need laboratory testing to identify the organism.",
        "guidance": TREATMENT.get("Fungal Infections", ""),
        "group": "Infectious"
    },
    "Healthy": {
        "short": "No target condition detected by the model.",
        "about": "This category means the submitted image most closely matched the model's healthy training category. It does not rule out every skin or health problem.",
        "guidance": TREATMENT.get("Healthy", ""),
        "group": "Reference class"
    },
    "Hypersensitivity": {
        "short": "A possible allergic skin reaction.",
        "about": "Hypersensitivity can be associated with itching, redness and irritation. Similar signs can have several causes, so veterinary assessment matters.",
        "guidance": TREATMENT.get("Hypersensitivity", ""),
        "group": "Allergic"
    },
    "Ringworm": {
        "short": "A fungal skin infection.",
        "about": "Despite its name, ringworm is caused by fungi, not worms. It can spread to people and other animals, so suspected cases should be assessed by a veterinarian.",
        "guidance": TREATMENT.get("Ringworm", ""),
        "group": "Infectious"
    },
}

ANATOMY = {
    "Epidermis": "The outermost skin layer. It forms a protective barrier between the body and the environment.",
    "Dermis": "The supportive layer beneath the epidermis. It contains structures such as blood vessels, nerves and hair follicles.",
    "Hair follicle": "A small structure in the skin from which a hair grows.",
    "Sebaceous gland": "A gland associated with a hair follicle that produces sebum, an oily substance that helps condition the skin and coat.",
    "Blood vessels": "Tiny vessels that supply the skin with oxygen and nutrients and help regulate temperature.",
}

BODY_REGIONS = {
    "Head & ears": "The head and ear margins can be affected by irritation, parasites, infection and allergic skin disease. Observe both sides and note changes in the coat or skin.",
    "Neck": "The neck is often covered by a dense coat. Part the fur gently and look for redness, scaling, hair loss or signs of scratching.",
    "Back": "The back and trunk can show coat changes, scaling, redness or patches of hair loss. Check the whole area rather than one spot.",
    "Abdomen": "The abdomen may have thinner hair coverage, making skin changes easier to see. Redness and irritation can have many different causes.",
    "Paws": "Check between the toes, around the pads and along the top of each paw. Licking, redness or swelling deserves veterinary attention.",
    "Tail": "Inspect the tail base and underside for coat changes, irritation or persistent scratching.",
}

# ----------------------------- STYLE -----------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Playfair+Display:wght@500;600;700&display=swap');

:root {
  --cream:#F7F5EF; --paper:#FFFEFA; --green:#174B39; --green2:#28634C;
  --ink:#1D3028; --muted:#68766D; --line:#E5E0D4; --coral:#C96F4C;
  --sage:#E8EEE5; --sand:#F1E8D8;
}
.stApp { background:var(--cream); color:var(--ink); }
html, body, [class*="css"] { font-family:'DM Sans',sans-serif; }
.block-container { max-width:1320px; padding-top:1.4rem; padding-bottom:3rem; }
[data-testid="stSidebar"] { background:var(--green); border-right:0; }
[data-testid="stSidebar"] * { color:#F8F4E9 !important; }
[data-testid="stSidebar"] [data-testid="stRadio"] label {
  padding:8px 10px; border-radius:10px; margin:2px 0;
}
h1,h2,h3 { color:var(--green); }
h1,h2,.serif { font-family:'Playfair Display',Georgia,serif !important; }
p { line-height:1.65; }
div[data-testid="stMetric"] {
  background:var(--paper); border:1px solid var(--line);
  padding:15px 18px; border-radius:15px;
}
div[data-testid="stMetric"] label { color:var(--muted); }
div[data-testid="stMetric"] [data-testid="stMetricValue"] { color:var(--green); }
.stButton > button {
  border-radius:11px; border:1px solid #C9D5C9; min-height:43px;
  font-weight:650; background:var(--paper); color:var(--green);
}
.stButton > button[kind="primary"] {
  background:var(--green); color:white; border:1px solid var(--green);
}
.stProgress > div > div > div > div { background:var(--green2); }
div[data-testid="stFileUploader"] {
  background:var(--paper); border:1px dashed #AAB9AA; border-radius:15px; padding:12px;
}
hr { border-color:var(--line); }
[data-testid="stAlert"] { border-radius:12px; }
.smallcaps { color:var(--coral); font-weight:700; letter-spacing:2px; font-size:11px; }
.hero {
  background:linear-gradient(110deg,#FFFDF7 0%,#F3EBDD 100%);
  border:1px solid var(--line); border-radius:22px; padding:30px;
}
.hero-title { font-family:'Playfair Display',Georgia,serif; color:var(--green);
  font-size:clamp(34px,4vw,55px); line-height:1.06; font-weight:700; margin:8px 0 14px; }
.hero-copy { color:#53665B; font-size:16px; max-width:590px; }
.panel {
  background:var(--paper); border:1px solid var(--line); border-radius:17px;
  padding:20px; height:100%;
}
.panel h3 { font-family:'Playfair Display',Georgia,serif; margin-top:4px; }
.kicker { color:var(--coral); font-size:11px; font-weight:700; letter-spacing:1.5px; }
.result-card {
  background:#EAF0E8; border:1px solid #C8D8C8; border-radius:18px; padding:23px;
}
.result-name { font-family:'Playfair Display',Georgia,serif; font-size:32px;
  font-weight:700; color:var(--green); }
.footer-note { color:#78847B; font-size:12px; text-align:center; padding:20px 0 5px; }
div[data-testid="stExpander"] { background:var(--paper); border:1px solid var(--line); border-radius:12px; }
</style>
""", unsafe_allow_html=True)

# ----------------------------- MODEL -----------------------------
@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")
    return tf.keras.models.load_model(str(MODEL_PATH), compile=False)

def prepare_image(image):
    image = ImageOps.exif_transpose(image).convert("RGB").resize(IMG_SIZE)
    arr = np.asarray(image, dtype=np.float32)
    arr = tf.keras.applications.efficientnet.preprocess_input(arr)
    return np.expand_dims(arr, axis=0)

def run_prediction(image):
    model = load_model()
    scores = model.predict(prepare_image(image), verbose=0)[0]
    if len(scores) != len(CLASS_NAMES):
        raise ValueError("The model output does not match the six configured classes.")
    order = np.argsort(scores)[::-1]
    return CLASS_NAMES[int(order[0])], float(scores[order[0]]) * 100, scores, order

# ----------------------------- SIDEBAR -----------------------------
with st.sidebar:
    st.markdown("<div style='font-size:35px;text-align:center;margin-top:8px'>🐾</div>", unsafe_allow_html=True)
    st.markdown("<h2 style='color:#F8F4E9;text-align:center;font-family:Playfair Display,Georgia,serif;margin:0'>PAWSCOPE</h2>", unsafe_allow_html=True)
    st.markdown("<p style='text-align:center;color:#D5E1D5;font-size:12px'>THE CANINE SKIN EXPLORER</p>", unsafe_allow_html=True)
    st.markdown("---")
    page = st.radio("EXPLORE", PAGES, key="navigation", label_visibility="collapsed")
    st.markdown("---")
    st.markdown("**RESEARCH PROJECT**")
    st.caption("An educational computer-vision prototype for exploring canine skin categories.")
    st.caption("Not a veterinary diagnostic tool.")

# ----------------------------- REUSABLE UI -----------------------------
def page_heading(eyebrow, title, subtitle):
    st.markdown(f"<div class='smallcaps'>{eyebrow}</div><h1 class='serif' style='font-size:38px;margin:5px 0 4px'>{title}</h1><p style='color:#68766D;margin-top:0'>{subtitle}</p>", unsafe_allow_html=True)

def footer():
    st.markdown("---")
    st.markdown("<div class='footer-note'>PAWSCOPE · CANINE SKIN EXPLORER &nbsp; · &nbsp; Experimental AI research project · Not a veterinary diagnosis</div>", unsafe_allow_html=True)

# ----------------------------- HOME -----------------------------
if page == "Home":
    left, right = st.columns([1.03, 1.1], gap="large")
    with left:
        st.markdown("""
        <div class="hero" style="min-height:390px">
          <div class="smallcaps">CANINE DERMATOLOGY × COMPUTER VISION</div>
          <div class="hero-title">Understand what's happening <span style="color:#C96F4C;font-style:italic">beneath the fur.</span></div>
          <div class="hero-copy">Explore your dog's skin anatomy, learn about common skin conditions and use an experimental AI model to classify skin photographs.</div>
        </div>
        """, unsafe_allow_html=True)
        st.write("")
        a, b = st.columns(2)
        with a:
            st.button(
                "🔬  Analyse a skin image",
                type="primary",
                use_container_width=True,
                on_click=navigate_to,
                args=("AI Analysis",),
            )
        with b:
            st.button(
                "Explore anatomy  →",
                use_container_width=True,
                on_click=navigate_to,
                args=("Body Explorer",),
            )
    with right:
        st.markdown("""
        <div class="panel" style="background:#EEF0E4;min-height:390px;display:flex;flex-direction:column;justify-content:center;align-items:center;text-align:center">
          <div style="font-size:120px;line-height:1.25">🐕</div>
          <div class="kicker">A CLOSER LOOK AT CANINE SKIN</div>
          <h3 style="font-size:25px">Explore from nose to tail</h3>
          <p style="color:#68766D;max-width:350px">Select a body region to learn what to observe and when to seek veterinary advice.</p>
          <div style="font-size:13px;color:#28634C">HEAD · EARS · BACK · PAWS · TAIL</div>
        </div>
        """, unsafe_allow_html=True)

    st.write("")
    st.markdown("<div class='smallcaps'>START EXPLORING</div><h2 class='serif'>Three ways to learn</h2>", unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    cards = [
        ("01", "Body explorer", "Explore common body regions and learn what to observe.", "Body Explorer"),
        ("02", "Skin anatomy", "Discover the layers and structures beneath the coat.", "Skin Anatomy"),
        ("03", "AI image analysis", "Submit a photograph to see the model's classification.", "AI Analysis"),
    ]
    for col, (num, title, desc, target) in zip([c1,c2,c3], cards):
        with col:
            st.markdown(f"<div class='panel'><div class='kicker'>EXPERIENCE {num}</div><h3>{title}</h3><p style='color:#68766D'>{desc}</p></div>", unsafe_allow_html=True)
            st.button(
                f"Open {title} →",
                key=f"home_{num}",
                use_container_width=True,
                on_click=navigate_to,
                args=(target,),
            )

    st.write("")
    st.markdown("<div class='smallcaps'>THE MODEL</div><h2 class='serif'>Built with computer vision</h2>", unsafe_allow_html=True)
    m1, m2, m3 = st.columns(3)
    m1.metric("Held-out test accuracy", "88.44%")
    m2.metric("Classification categories", "6")
    m3.metric("Architecture", "EfficientNetB3")
    st.caption("Reported experimental test-set performance. It is not evidence of clinical accuracy or real-world diagnostic performance.")

# ----------------------------- BODY EXPLORER -----------------------------
elif page == "Body Explorer":
    page_heading("INTERACTIVE LEARNING", "Explore the canine body", "Choose a region to learn what skin and coat changes may be worth noticing.")
    region = st.selectbox("Choose an anatomical region", list(BODY_REGIONS.keys()))
    st.markdown("<div class='panel' style='background:#EEF0E4'>", unsafe_allow_html=True)
    st.markdown(f"<div class='kicker'>BODY REGION · {region.upper()}</div><h2 class='serif'>{region}</h2>", unsafe_allow_html=True)
    st.write(BODY_REGIONS[region])
    st.markdown("</div>", unsafe_allow_html=True)
    st.info("This is an educational guide, not a tool for identifying disease from body location. A veterinarian should assess persistent, painful, spreading or worsening skin changes.")
    st.markdown("### A simple observation checklist")
    st.checkbox("Notice whether the area is red or irritated", key="body_red")
    st.checkbox("Look for changes in coat density or hair loss", key="body_hair")
    st.checkbox("Check for scaling, crusting or unusual discharge", key="body_scale")
    st.checkbox("Note scratching, licking or discomfort", key="body_itch")

# ----------------------------- SKIN ANATOMY -----------------------------
elif page == "Skin Anatomy":
    page_heading("LEARN THE STRUCTURE", "A closer look beneath the fur", "Explore the main structures that help protect and support the skin.")
    anatomy_col, detail_col = st.columns([1.1, 1], gap="large")
    with anatomy_col:
        st.markdown("""
        <div class="panel" style="background:#F1E8D8">
          <div class="kicker">ILLUSTRATIVE SKIN CROSS-SECTION</div>
          <div style="margin:20px 0 12px">
            <div style="background:#E9B7A1;padding:15px;border-radius:10px 10px 0 0;color:#653D32;font-weight:700">EPIDERMIS</div>
            <div style="background:#D98970;padding:32px 15px;color:#512F2A;font-weight:700;position:relative">DERMIS
              <div style="margin-top:15px;background:#F2C5A8;border-radius:12px;padding:14px;color:#653D32">Hair follicle · Sebaceous gland</div>
              <div style="margin-top:12px;border-top:3px solid #B85E55;padding-top:8px;color:#653D32">Blood vessels</div>
            </div>
            <div style="background:#E5C98F;padding:17px;border-radius:0 0 10px 10px;color:#684F2A;font-weight:700">SUBCUTANEOUS TISSUE</div>
          </div>
          <p style="font-size:12px;color:#78665A">Simplified educational illustration. Not to scale.</p>
        </div>
        """, unsafe_allow_html=True)
    with detail_col:
        selected = st.radio("Select a structure", list(ANATOMY.keys()))
        st.markdown(f"<div class='panel'><div class='kicker'>SKIN STRUCTURE</div><h2 class='serif'>{selected}</h2><p>{ANATOMY[selected]}</p></div>", unsafe_allow_html=True)
        st.caption("The diagram is conceptual and does not represent a diagnostic image.")

# ----------------------------- CONDITIONS -----------------------------
elif page == "Skin Conditions":
    page_heading("REFERENCE LIBRARY", "Six classification categories", "Learn what each model label represents. Similar-looking skin changes can have different causes.")
    selected = st.selectbox("Choose a category", CLASS_NAMES)
    item = CONDITIONS[selected]
    st.markdown(f"<div class='panel'><div class='kicker'>{item['group'].upper()} · MODEL CATEGORY</div><h2 class='serif'>{selected}</h2><p style='font-size:17px'>{item['short']}</p><p>{item['about']}</p></div>", unsafe_allow_html=True)
    st.markdown("### General guidance")
    st.info(item["guidance"])
    st.warning("These descriptions are educational. The model's category is not a diagnosis. Do not begin treatment based on an image classification.")

    with st.expander("Browse all six categories"):
        for name in CLASS_NAMES:
            st.markdown(f"**{name}** — {CONDITIONS[name]['short']}")

# ----------------------------- AI ANALYSIS -----------------------------
elif page == "AI Analysis":
    page_heading("COMPUTER VISION", "Analyse a skin photograph", "Upload a clear image and review the six-class model output.")
    st.info("Research prototype only. The model cannot diagnose disease, rule out illness or replace veterinary assessment.")
    upload_col, guide_col = st.columns([1.2, 0.8], gap="large")
    with upload_col:
        uploaded = st.file_uploader("Choose a dog skin photograph", type=["jpg", "jpeg", "png"])
        if uploaded:
            image = ImageOps.exif_transpose(Image.open(uploaded)).convert("RGB")
            st.image(image, caption="Image submitted for classification", use_container_width=True)
    with guide_col:
        st.markdown("""
        <div class="panel">
          <div class="kicker">FOR A USEFUL IMAGE</div>
          <h3>Before you upload</h3>
          <p>01 · Use natural, even lighting.</p>
          <p>02 · Keep the affected area in focus.</p>
          <p>03 · Avoid filters and heavy editing.</p>
          <p>04 · Include enough context to understand the area.</p>
        </div>
        """, unsafe_allow_html=True)
    if uploaded:
        if st.button("Run image analysis", type="primary", use_container_width=True):
            try:
                with st.spinner("Loading the model and analysing the image..."):
                    predicted_class, confidence, scores, order = run_prediction(image)
                st.session_state["last_prediction"] = {
                    "class": predicted_class,
                    "confidence": confidence,
                    "scores": [float(x) for x in scores],
                }
                st.success("Classification completed.")
                result_col, note_col = st.columns([1.1, 0.9])
                with result_col:
                    st.markdown(f"<div class='result-card'><div class='kicker'>TOP MODEL PREDICTION</div><div class='result-name'>{predicted_class}</div><div style='font-size:13px;color:#68766D'>Model score</div><div style='font-size:38px;font-weight:700;color:#28634C'>{confidence:.2f}%</div></div>", unsafe_allow_html=True)
                with note_col:
                    st.markdown("<div class='panel'><h3>How to read this</h3><p>The score represents the model's output for this image. It is not a calibrated probability that the dog has the condition.</p></div>", unsafe_allow_html=True)
                st.markdown("### Classification score breakdown")
                st.caption("Scores are model outputs and may be overconfident. They are not clinical probabilities.")
                for idx in order:
                    score = float(scores[idx]) * 100
                    st.write(f"**{CLASS_NAMES[idx]}** · {score:.2f}%")
                    st.progress(min(max(score / 100, 0), 1))
                st.markdown("### General information")
                st.info(TREATMENT.get(predicted_class, "Consult a qualified veterinarian."))
                st.warning("Seek veterinary care for persistent, painful, spreading or worsening skin changes. Do not medicate based on this result.")
            except Exception as exc:
                st.error("The image could not be analysed.")
                st.exception(exc)
    else:
        st.caption("Your image preview and analysis controls will appear here after upload.")

# ----------------------------- MODEL INSIGHTS -----------------------------
elif page == "Model Insights":
    page_heading("MODEL EVALUATION", "Inside the model", "A transparent summary of the current experimental evaluation.")
    a, b, c = st.columns(3)
    a.metric("Test accuracy", "88.44%")
    b.metric("Macro F1", "0.8809")
    c.metric("Weighted F1", "0.8838")
    st.markdown("### Class-wise F1 scores")
    f1 = pd.DataFrame({
        "Class": ["Demodicosis", "Dermatitis", "Fungal Infections", "Healthy", "Hypersensitivity", "Ringworm"],
        "F1 score": [0.9775, 0.8197, 0.8398, 0.9784, 0.9279, 0.7418],
    }).set_index("Class")
    st.bar_chart(f1, horizontal=True, x_label="F1 score", y_label="Category")
    st.caption("Ringworm had the lowest class-wise F1 score in this evaluation and was often confused with Fungal Infections.")
    with st.expander("Model configuration"):
        st.write("**Architecture:** EfficientNetB3")
        st.write("**Input:** 224 × 224 × 3")
        st.write("**Classes:** " + ", ".join(CLASS_NAMES))
        st.write("**Training approach:** transfer learning followed by fine-tuning.")
        st.write("**Test set:** 761 images.")
    st.warning("These are the recorded results of this dataset split. They do not establish clinical validity or generalisation to all dogs, cameras, breeds or lighting conditions.")

footer()
