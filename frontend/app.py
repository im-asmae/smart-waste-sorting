import hashlib
import html
import os
from io import BytesIO

import requests
import streamlit as st
from PIL import Image

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000/predict")

st.set_page_config(
    page_title="Smart Waste Sorting",
    page_icon="♻️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:wght@600;800&family=Manrope:wght@400;500;700&display=swap');

:root { --ink:#0f271c; --leaf:#17734a; --lime:#c8f25a; --paper:#f2f5ef; --muted:#5d6f64; --line:#dbe4d8; }

.stApp { background: var(--paper); color: var(--ink); }
.stApp p, .stApp label, .stApp button { font-family: 'Manrope', sans-serif; }
header[data-testid="stHeader"] { background: transparent; }
.block-container { max-width: 1440px; padding: 3.5rem 2.5rem 1rem; }

.hero { background: var(--ink); border-radius: 28px; padding: 44px 52px; margin-bottom: 8px;
        position: relative; overflow: hidden; }
.hero::after { content: "♻"; position: absolute; right: 32px; top: 50%; transform: translateY(-50%) rotate(-12deg);
        font-size: 230px; line-height: 1; color: var(--lime); opacity: .9; }
.hero .title { font-family: 'Bricolage Grotesque', sans-serif; font-weight: 800; color: #fff;
        font-size: clamp(36px, 5vw, 60px); line-height: 1.02; max-width: 900px; letter-spacing: -.02em; }
.hero p { color: #c3d6ca; font-size: 17px; max-width: 520px; margin: 18px 0 0; }

.st-key-upload, .st-key-result { background: #fff; border: 1px solid var(--line); border-radius: 22px;
        padding: 28px; min-height: 460px; height: 100%; }
.panel-title { font-family: 'Bricolage Grotesque', sans-serif; font-size: 22px; font-weight: 600; margin-bottom: 6px; }

[data-testid="stFileUploaderDropzone"] { background: var(--paper); border: 2px dashed #a9c4ae; border-radius: 16px; padding: 28px; }
[data-testid="stImage"] img { border-radius: 16px; max-height: 340px; object-fit: contain; }

div.stButton > button { background: var(--leaf); color: #fff; border: 0; border-radius: 999px; padding: 13px 24px; font-weight: 700; }
div.stButton > button:hover { background: var(--ink); color: var(--lime); }
div.stButton > button:focus-visible { outline: 3px solid var(--lime); }
div.stButton > button p { color: inherit; font-weight: 700; }

.empty { border-radius: 16px; background: var(--paper); padding: 140px 24px; text-align: center; color: var(--muted); }
.verdict { background: var(--lime); border-radius: 18px; padding: 24px; }
.verdict .name { font-family: 'Bricolage Grotesque', sans-serif; font-size: 40px; font-weight: 800; line-height: 1.1; }
.score { display: flex; justify-content: space-between; margin: 20px 0 8px; font-weight: 700; }
.bar { height: 10px; background: var(--line); border-radius: 99px; overflow: hidden; }
.bar span { display: block; height: 100%; background: var(--leaf); }
.tip { margin-top: 20px; border-top: 1px solid var(--line); padding-top: 16px; }
.steps { display: grid; grid-template-columns: repeat(3, 1fr); gap: 16px; margin-top: 8px; }
.step { background: #e4eedf; border-radius: 18px; padding: 22px 24px; }
.step b { display: block; font-size: 17px; margin-bottom: 4px; }
.step span { color: var(--muted); font-size: 14px; }
.footer { text-align: center; color: var(--muted); font-size: 13px; margin-top: 40px; }

@media (max-width: 760px) { .steps { grid-template-columns: 1fr; } .hero { padding: 32px 24px; } .hero::after { display: none; } }
</style>
""", unsafe_allow_html=True)


def classify(file):
    """Envoie l'image à l'API et retourne (classe, confiance, consigne)."""
    response = requests.post(
        API_URL,
        files={"file": (file.name, file.getvalue(), file.type)},
        timeout=60,
    )
    response.raise_for_status()
    data = response.json()
    return data["predicted_class"], float(data["confidence"]), data["instruction"]


def show_result(label, confidence, instruction):
    confidence = max(0.0, min(confidence, 1.0))
    name = html.escape(str(label).replace("_", " ").title())
    st.markdown(
        f"""
<div class="verdict"><div>This item is</div><div class="name">{name}</div></div>
<div class="score"><span>Confidence</span><span>{confidence:.1%}</span></div>
<div class="bar"><span style="width:{confidence * 100:.1f}%"></span></div>
<div class="tip"><strong>How to recycle it</strong><p>{html.escape(str(instruction))}</p></div>
""",
        unsafe_allow_html=True,
    )
    if confidence < 0.6:
        st.warning("The model is not sure. Try a closer photo with a plain background.")


st.markdown("""
<div class="hero">
    <div class="title">Which bin does it go in?</div>
    <p>Upload a photo of your waste. Our AI identifies its category and tells you how to sort it.</p>
</div>
""", unsafe_allow_html=True)

left, right = st.columns(2, gap="medium")

with left, st.container(key="upload"):
    st.markdown('<div class="panel-title">Your photo</div>', unsafe_allow_html=True)
    uploaded = st.file_uploader(
        "Choose an image", type=["jpg", "jpeg", "png"], label_visibility="collapsed"
    )
    image = None
    file_id = None
    if uploaded is not None:
        try:
            image = Image.open(BytesIO(uploaded.getvalue())).convert("RGB")
            file_id = hashlib.md5(uploaded.getvalue()).hexdigest()
            st.image(image, width="stretch")
        except Exception:
            st.error("This image can't be read. Try another JPG or PNG file.")
    else:
        st.caption("Tip: photograph one object at a time, in good light.")

with right, st.container(key="result"):
    st.markdown('<div class="panel-title">Result</div>', unsafe_allow_html=True)

    if image is None:
        st.markdown(
            '<div class="empty">Your sorting advice will appear here.</div>',
            unsafe_allow_html=True,
        )
    else:
        if st.button("Classify waste", width="stretch"):
            with st.spinner("Analyzing your image..."):
                try:
                    result = classify(uploaded)
                    st.session_state.result = (file_id, result)
                    thumb = image.copy()
                    thumb.thumbnail((300, 300))
                    history = st.session_state.get("history", [])
                    history = [h for h in history if h[0] != file_id]
                    st.session_state.history = [(file_id, thumb, result)] + history[:5]
                except requests.exceptions.ConnectionError:
                    st.error("Can't reach the AI server. Check that the backend is running.")
                except requests.exceptions.Timeout:
                    st.error("The request timed out. Please try again.")
                except requests.exceptions.RequestException as e:
                    st.error(f"API error: {e}")
                except (KeyError, ValueError, TypeError):
                    st.error("The API returned an unexpected response.")

        saved = st.session_state.get("result")
        if saved and saved[0] == file_id:
            show_result(*saved[1])

history = st.session_state.get("history", [])
if history:
    st.markdown('<div class="panel-title">Recently sorted</div>', unsafe_allow_html=True)
    for col, (_, thumb, (label, confidence, _tip)) in zip(st.columns(6), history):
        col.image(thumb, width="stretch")
        col.caption(f"{str(label).replace('_', ' ').title()}, {confidence:.0%}")

st.markdown("""
<div class="steps">
    <div class="step"><b>1. Take a photo</b><span>One object, good light, plain background.</span></div>
    <div class="step"><b>2. Classify it</b><span>The model predicts the waste category.</span></div>
    <div class="step"><b>3. Sort it</b><span>Follow the advice and use the right bin.</span></div>
</div>
""", unsafe_allow_html=True)

st.markdown(
    '<div class="footer">Smart Waste Sorting, built with Streamlit, FastAPI and MobileNetV3</div>',
    unsafe_allow_html=True,
)