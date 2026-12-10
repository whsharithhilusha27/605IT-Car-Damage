import hashlib
import html
import json
from pathlib import Path

import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps, UnidentifiedImageError

st.set_page_config(page_title="Vehicle Damage Classifier", page_icon="🚗", layout="wide")

MODEL_FOLDER = Path(__file__).resolve().parent / "models"
# Preserve the checkpoint used by the app you uploaded.
MODEL_FILENAME = "mobilenetv2_best.keras"
DEMO_PRICES = {"Dent": "£100–£400", "Scratch": "£80–£300", "Cracked": "£150–£600"}

st.markdown("""
<style>
:root {color-scheme: light;}
.stApp {background: #f4f7fb; color: #142b45;}
.block-container {max-width: 1220px; padding-top: 2.5rem; padding-bottom: 3rem;}
h1,h2,h3,p,label {color: #142b45;}
.hero {background: #10253f; border-radius: 20px; padding: 2.3rem 2.5rem; margin-bottom: 1.5rem;}
.hero .eyebrow {color: #94d9dd; font-size: .78rem; font-weight: 700; letter-spacing: .15em;}
.hero h1 {color: #fff; font-size: clamp(1.9rem, 4vw, 2.8rem); margin: .6rem 0; padding: 0;}
.hero p {color: #d8e4ef; max-width: 720px; margin-bottom: 0; line-height: 1.7;}
.steps {display: flex; gap: 1.8rem; flex-wrap: wrap; padding: 0 .2rem 1.5rem; color: #526477; font-size: .94rem;}
.steps b {color: #007f88; margin-right: .45rem;}
div[data-testid="stVerticalBlockBorderWrapper"] > div {border-color: #dce5ee !important; border-radius: 16px !important;}
div[data-testid="stFileUploader"] section {background: #eef5f8; border: 1px dashed #7795ab; border-radius: 12px;}
.stButton > button[kind="primary"] {background: #007f88; border: 1px solid #007f88; color: white; border-radius: 10px; min-height: 3rem; font-weight: 700;}
.stButton > button[kind="primary"]:hover {background: #00656d; border-color: #00656d; color: white;}
.stButton > button:focus-visible {outline: 3px solid #18b8c2; outline-offset: 3px;}
.result {background: #e5f3f2; border-left: 5px solid #007f88; padding: 1.2rem 1.4rem; border-radius: 10px; margin: .6rem 0 1rem;}
.result .label {font-size: .8rem; color: #355b64; text-transform: uppercase; letter-spacing: .09em;}
.result .value {font-size: 2.2rem; font-weight: 750; color: #10253f; margin-top: .2rem;}
.price {font-size: 1.9rem; font-weight: 700; color: #007f88; padding: .2rem 0 .5rem;}
.empty {padding: 3.8rem 1rem; text-align: center; background: #eef3f8; border-radius: 12px; margin: .7rem 0 1rem;}
.empty h3 {font-size: 1.25rem; margin-bottom: .7rem;}
.empty p {color: #526477; margin: 0 auto; max-width: 330px;}
.footer {border-top: 1px solid #dce5ee; padding-top: 1rem; margin-top: 2rem; color: #526477; font-size: .85rem;}
@media(max-width: 700px) {.block-container {padding-top: 1rem;} .hero {padding: 1.5rem;} .steps {gap: .7rem 1.3rem;} }

    [data-testid="stExpander"] summary {
        background: #eaf1f7 !important;
        color: #142b45 !important;
    }
    [data-testid="stExpander"] summary p {
        color: #142b45 !important;
    }
    </style>
    
""", unsafe_allow_html=True)


@st.cache_resource
def load_classifier():
    model = tf.keras.models.load_model(MODEL_FOLDER / MODEL_FILENAME, compile=False)
    with open(MODEL_FOLDER / "mobilenetv2_classes.json", encoding="utf-8") as file:
        classes = json.load(file)
    if not isinstance(classes, list) or len(classes) != 3 or set(classes) != set(DEMO_PRICES):
        raise ValueError("The class mapping must contain Dent, Scratch and Cracked exactly once.")
    return model, classes


st.markdown("""
<div class="hero">
  <div class="eyebrow">COMPUTER VISION PROTOTYPE</div>
  <h1>Vehicle Damage Classifier</h1>
  <p>Take a closer look at one damaged area. Upload a crop to explore a model prediction and an illustrative repair-price band.</p>
</div>
<div class="steps"><span><b>01</b> Upload a crop</span><span><b>02</b> Classify damage</span><span><b>03</b> Explore the result</span></div>
""", unsafe_allow_html=True)

image = None
image_key = None
left, right = st.columns([1.08, 1], gap="large")

with left:
    with st.container(border=True):
        st.subheader("Upload your image")
        st.caption("Choose a clear crop around one damaged area. PNG or JPG.")
        uploaded = st.file_uploader("Choose a damage crop", type=["png", "jpg", "jpeg"], key="damage_upload")
        if uploaded is not None:
            image_key = hashlib.sha256(uploaded.getvalue()).hexdigest()
            try:
                with Image.open(uploaded) as source:
                    image = ImageOps.exif_transpose(source).convert("RGB")
            except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
                st.error("This file could not be opened as an image. Please choose another PNG or JPG.")
            if image is not None:
                st.image(image, caption="Your uploaded crop", width="stretch")
                st.caption(f"Image dimensions: {image.width} × {image.height} pixels")
                if min(image.size) < 8:
                    st.error("Use a crop at least 8 pixels wide and 8 pixels high.")
                    image = None
        else:
            st.markdown('<div class="empty"><h3>Start with a close-up</h3><p>Keep the damaged region in view and reduce surrounding background.</p></div>', unsafe_allow_html=True)

        # Drop an old prediction whenever the uploaded image changes or is removed.
        if st.session_state.get("damage_image_key") != image_key:
            st.session_state.pop("damage_result", None)
            st.session_state["damage_image_key"] = image_key

        classify = st.button("Classify damage", type="primary", disabled=image is None, width="stretch")
        if classify and image is not None:
            st.session_state.pop("damage_result", None)
            try:
                with st.spinner("Analysing the damage crop..."):
                    model, classes = load_classifier()
                    # Keep exactly the uploaded app's RGB, 0–255 float input and bilinear resize.
                    pixels = tf.convert_to_tensor(np.asarray(image), dtype=tf.float32)
                    pixels = tf.image.resize(pixels, (128, 128), method="bilinear")
                    # The saved model already performs rescaling internally.
                    scores = model(pixels[None, ...], training=False).numpy()[0]
                    if scores.shape != (len(classes),) or not np.all(np.isfinite(scores)):
                        raise ValueError("The model returned invalid class scores.")
                    st.session_state["damage_result"] = {
                        "image_key": image_key,
                        "prediction": classes[int(np.argmax(scores))],
                        "classes": classes,
                        "scores": [float(score) for score in scores],
                    }
            except Exception as error:
                st.error(f"Unable to run the classifier: {error}")

with right:
    with st.container(border=True):
        st.subheader("Your result")
        result = st.session_state.get("damage_result")
        if result and image is not None and result["image_key"] == image_key:
            prediction = result["prediction"]
            st.markdown(f'<div class="result"><div class="label">Predicted damage</div><div class="value">{html.escape(prediction)}</div></div>', unsafe_allow_html=True)
            st.caption("This is a model prediction and may be incorrect, including on clear photographs.")
            st.markdown("#### Model scores")
            for label, score in zip(result["classes"], result["scores"]):
                st.write(f"**{label}** — {score:.3f}")
                st.progress(min(1.0, max(0.0, score)))
            st.caption("Scores are not calibrated probabilities of correctness.")
            st.divider()
            st.markdown("#### Illustrative repair-price band")
            st.markdown(f'<div class="price">{DEMO_PRICES[prediction]}</div>', unsafe_allow_html=True)
            st.markdown(
    '<div style="background:#fff4d6; color:#593d00; '
    'border:1px solid #dfbf69; border-radius:10px; '
    'padding:16px; line-height:1.6;">'
    '<strong>Illustrative prices only</strong><br>'
    'Fictional demonstration band only. This fixed lookup '
    'is not a repair quote. The model does not estimate '
    'repair cost or damage severity.</div>',
    unsafe_allow_html=True
)
        else:
            st.markdown('<div class="empty"><h3>Your prediction will appear here</h3><p>Upload a crop, then select Classify damage to see the predicted class and model scores.</p></div>', unsafe_allow_html=True)
            st.caption("Classes: Dent, Scratch and Cracked")

with st.expander("Before you use this prototype", expanded=True):
    st.write("Upload one cropped damage region. The classifier does not locate damage in a whole-car photograph or recognise undamaged images. It always selects one of its three classes.")
    st.write("The model has misclassified external scratch photographs as Dent. Blurred crops and regions containing several damage types can also be difficult to classify.")
