import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps

# =====================================================================
#  SETTINGS  (✏️ CHANGE these to make the app your own)
# =====================================================================
MODEL_FILE = "my_flower_model.keras"
IMG_SIZE = (180, 180)                       # must match your training
CLASS_NAMES = ["daisy", "dandelion", "roses", "sunflowers", "tulips"]
CONFIDENCE_LIMIT = 0.60                     # below this the app says "Not sure"

INFO = {
    "daisy": ("#4CC9F0", "Daisies close their petals at night and open again with the morning sun."),
    "dandelion": ("#F9C74F", "Every part of a dandelion is edible, and its seeds travel far on the wind."),
    "roses": ("#EF476F", "Roses have been grown for thousands of years and come in thousands of varieties."),
    "sunflowers": ("#FF9F1C", "Young sunflowers turn to follow the sun across the sky."),
    "tulips": ("#B565D9", "In 1630s Holland, tulip bulbs became so valuable that people traded them like gold."),
}

st.set_page_config(page_title="Flower Recognition", page_icon="🌸", layout="centered")

st.markdown(
    """
    <style>
    .hero {background: linear-gradient(90deg, #7C5CFF, #FF5C93); padding: 26px 30px;
           border-radius: 18px; color: white; margin-bottom: 18px;}
    .hero h1 {margin: 0; font-size: 2.1rem; color: white;}
    .hero p {margin: 4px 0 0 0; opacity: 0.92;}
    .name {font-size: 2.4rem; font-weight: 800; margin: 0; line-height: 1.1;}
    .row {display: flex; align-items: center; gap: 10px; margin: 9px 0;}
    .lbl {width: 100px; font-weight: 500;}
    .trough {flex: 1; background: rgba(128,128,128,0.22); border-radius: 8px; height: 14px; overflow: hidden;}
    .fill {height: 100%; border-radius: 8px;}
    .pct {width: 44px; text-align: right; font-weight: 700; opacity: 0.75;}
    </style>
    <div class="hero">
      <h1>✿ Flower Recognition</h1>
      <p>Pick a photo and let the AI name the flower</p>
    </div>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading the AI model...")
def load_model():
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), MODEL_FILE)
    return tf.keras.models.load_model(path)


def predict(model, img):
    arr = np.expand_dims(np.array(img.resize(IMG_SIZE), dtype="float32"), axis=0)
    return tf.nn.softmax(model.predict(arr, verbose=0)[0]).numpy()


model = load_model()

with st.sidebar:
    st.header("About")
    st.write(
        "A deep learning model trained with **transfer learning** "
        "(MobileNetV2) in TensorFlow/Keras to recognise 5 kinds of flowers."
    )
    st.write("**Flowers:** " + ", ".join(n.capitalize() for n in CLASS_NAMES))
    st.caption(
        "The model only knows these 5 flowers. Any other flower will be matched "
        "to the closest one of them."
    )

tab_upload, tab_camera = st.tabs(["Upload a photo", "Use camera"])
with tab_upload:
    uploaded = st.file_uploader("Choose a flower photo", type=["jpg", "jpeg", "png", "webp"])
with tab_camera:
    snapshot = st.camera_input("Take a photo of a flower")

source = uploaded or snapshot

if source is None:
    st.info("Upload a photo or use your camera to begin.")
else:
    img = ImageOps.exif_transpose(Image.open(source)).convert("RGB")
    probs = predict(model, img)
    best = int(np.argmax(probs))
    conf = float(probs[best])
    name = CLASS_NAMES[best]
    color, fact = INFO.get(name, ("#7C5CFF", ""))

    left, right = st.columns(2, gap="large")
    with left:
        st.image(img, use_container_width=True)
    with right:
        if conf >= CONFIDENCE_LIMIT:
            st.markdown(
                f'<p class="name" style="color:{color}">{name.capitalize()}</p>',
                unsafe_allow_html=True,
            )
            st.caption(f"Confidence: {conf * 100:.1f}%")
            st.success("Confident match")
            st.write(fact)
        else:
            st.markdown('<p class="name" style="color:#F5A524">Not sure</p>', unsafe_allow_html=True)
            st.caption(f"Best guess: {name.capitalize()} ({conf * 100:.1f}%)")
            st.warning("Try a clearer, closer photo of one flower.")

    st.subheader("All scores")
    bars = ""
    for i in np.argsort(-probs):
        n = CLASS_NAMES[i]
        pct = float(probs[i]) * 100
        c = INFO.get(n, ("#7C5CFF", ""))[0]
        bars += (
            f'<div class="row"><span class="lbl">{n.capitalize()}</span>'
            f'<div class="trough"><div class="fill" style="width:{pct:.1f}%;background:{c}"></div></div>'
            f'<span class="pct">{pct:.0f}%</span></div>'
        )
    st.markdown(bars, unsafe_allow_html=True)
