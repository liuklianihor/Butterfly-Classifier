"""Streamlit app: butterfly species recognition from a photo"""
import sys
from pathlib import Path

import streamlit as st
from PIL import Image

sys.path.append(str(Path(__file__).parent / "src"))
from predict import explain, load_checkpoint, predict  # noqa: E402

MODEL_PATH = Path("models/resnet18.pt")

st.set_page_config(page_title="Butterfly Classifier", page_icon="🦋")
st.title("🦋 Butterfly Recognition")
st.write("Upload a photo of a butterfly - the model will identify the species and show what it focused on.")

if not MODEL_PATH.exists():
    st.error("models/resnet18.pt not found. Run src/train.py first.")
    st.stop()

with st.sidebar:
    threshold = st.slider("Confidence threshold", 0.0, 1.0, 0.5, 0.05)
    show_cam = st.checkbox("Show Grad-CAM", value=True)


@st.cache_resource
def get_model():
    return load_checkpoint(MODEL_PATH)


model, classes = get_model()
file = st.file_uploader("Butterfly photo", type=["jpg", "jpeg", "png"])

if file:
    img = Image.open(file).convert("RGB")
    results = predict(model, classes, img, topk=3)
    name, conf = results[0]

    col1, col2 = st.columns(2)
    col1.image(img, caption="Your photo", width='stretch')
    if show_cam:
        col2.image(explain(model, img), caption="Where the model is looking (Grad-CAM)",
                   width='stretch')

    if conf < threshold:
        st.warning(f"Not confident (most likely: {name}, {conf:.0%}). Try a clearer photo.")
    else:
        st.success(f"This is **{name.title()}** ({conf:.0%})")

    st.subheader("Top-3 predictions")
    for n, p in results:
        st.progress(p, text=f"{n.title()} - {p:.1%}")