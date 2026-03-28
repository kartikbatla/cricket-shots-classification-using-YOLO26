"""
streamlit_app.py
----------------
Phase 4 — Live demo UI for cricket shot classification.
 
Run with:
  pip install streamlit ultralytics pillow
  streamlit run streamlit_app.py
"""
 
import os
from pathlib import Path
 
import streamlit as st
from PIL import Image
from ultralytics import YOLO
 
 
# ── Config ────────────────────────────────────────────────────────────────────
WEIGHTS_PATH = "C:\\Users\\batla\\Desktop\\coding\\cricket_classifier\\runs\\classify\\cricket_classifier_runs\\shot_classification\\weights\\best.pt"
IMG_SIZE = 224
CONF_THRESHOLD = 0.1
 
# Shot descriptions shown on prediction
SHOT_INFO = {
    "pull": {
        "desc": "Played to a short-pitched delivery on leg stump. "
                "Batsman rocks back and hits the ball in front of square on the leg side.",
        "difficulty": "Advanced",
        "color": "#E24B4A",
    },
    "drive": {
        "desc": "An elegant front-foot shot played to a full-length delivery. "
                "Bat comes through straight or slightly across the line.",
        "difficulty": "Fundamental",
        "color": "#1D9E75",
    },
    "flick": {
        "desc": "A wristy shot played to a full delivery on the leg stump. "
                "Uses the wrists to flick the ball to the leg side.",
        "difficulty": "Intermediate",
        "color": "#EF9F27",
    },
    "sweep": {
        "desc": "Played to a slow delivery. Batsman gets down on one knee "
                "and sweeps the ball to the leg side.",
        "difficulty": "Intermediate",
        "color": "#185FA5",
    },
}
 
 
# ── Page setup ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Cricket Shot Classifier",
    page_icon="🏏",
    layout="centered",
)
 
st.title("🏏 Cricket Shot Classifier")
st.markdown(
    "Upload a cricket batting image and the model will identify the shot type: "
    "**pull**, **drive**, **flick**, or **sweep**."
)
st.divider()
 
 
# ── Load model (cached so it only loads once) ─────────────────────────────────
@st.cache_resource
def load_model(weights: str):
    if not Path(weights).exists():
        st.error(
            f"Model weights not found at: `{weights}`\n\n"
            "Make sure you have trained the model and the path is correct."
        )
        st.stop()
    return YOLO(weights)
 
 
model = load_model(WEIGHTS_PATH)
 
 
# ── Upload section ────────────────────────────────────────────────────────────
uploaded_file = st.file_uploader(
    "Upload a cricket image",
    type=["jpg", "jpeg", "png", "webp"],
    help="Best results with clear images of a single batsman",
)
 
if uploaded_file:
    image = Image.open(uploaded_file).convert("RGB")
 
    col1, col2 = st.columns([1, 1], gap="large")
 
    with col1:
        st.subheader("Input image")
        st.image(image, use_container_width=True)
 
    # ── Run inference ─────────────────────────────────────────────────────────
    with st.spinner("Classifying shot..."):
        results = model.predict(
            source=image,
            imgsz=IMG_SIZE,
            verbose=False,
            conf=CONF_THRESHOLD,
        )
 
    with col2:
        st.subheader("Prediction")
 
        if not results or results[0].probs is None:
            st.warning("Could not classify this image. Try a clearer cricket image.")
        else:
            probs = results[0].probs
            names = results[0].names
 
            top1_idx = int(probs.top1)
            top1_name = names[top1_idx]
            top1_conf = float(probs.top1conf) * 100
 
            # ── Top prediction card ───────────────────────────────────────────
            info = SHOT_INFO.get(top1_name, {})
            card_color = info.get("color", "#534AB7")
 
            st.markdown(
                f"""
                <div style="
                    background: {card_color}18;
                    border-left: 4px solid {card_color};
                    border-radius: 8px;
                    padding: 16px 20px;
                    margin-bottom: 12px;
                ">
                    <div style="font-size:13px; color:{card_color}; font-weight:500;
                                text-transform:uppercase; letter-spacing:1px;">
                        Shot detected
                    </div>
                    <div style="font-size:32px; font-weight:600; margin: 4px 0;">
                        {top1_name.capitalize()} shot
                    </div>
                    <div style="font-size:14px; opacity:0.75;">
                        Confidence: <strong>{top1_conf:.1f}%</strong>
                        &nbsp;·&nbsp;
                        Difficulty: <strong>{info.get('difficulty', '—')}</strong>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
 
            if info.get("desc"):
                st.caption(info["desc"])
 
            # ── All class probabilities ───────────────────────────────────────
            st.markdown("**All class probabilities**")
 
            all_probs = probs.data.tolist()
            sorted_classes = sorted(
                enumerate(all_probs), key=lambda x: x[1], reverse=True
            )
 
            for idx, prob in sorted_classes:
                class_name = names[idx]
                pct = prob * 100
                bar_color = card_color if idx == top1_idx else "#888780"
                st.markdown(
                    f"""
                    <div style="margin-bottom:6px;">
                        <div style="display:flex; justify-content:space-between;
                                    font-size:13px; margin-bottom:2px;">
                            <span>{class_name.capitalize()}</span>
                            <span>{pct:.1f}%</span>
                        </div>
                        <div style="background:#e0e0e0; border-radius:4px; height:8px;">
                            <div style="width:{pct}%; background:{bar_color};
                                        border-radius:4px; height:8px;"></div>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
 
    st.divider()
 
    # ── About the shots ───────────────────────────────────────────────────────
    with st.expander("About the 4 cricket shots"):
        for shot, info in SHOT_INFO.items():
            st.markdown(
                f"**{shot.capitalize()} shot** — {info['desc']}"
            )
 
else:
    # ── Empty state ───────────────────────────────────────────────────────────
    st.info(
        "Upload a cricket image above to get started. "
        "Works best with images showing a clear batsman stance."
    )
 
    st.markdown("#### Supported shot types")
    cols = st.columns(4)
    shots = list(SHOT_INFO.items())
    for col, (shot, info) in zip(cols, shots):
        with col:
            st.markdown(
                f"""
                <div style="
                    background:{info['color']}15;
                    border:1px solid {info['color']}40;
                    border-radius:8px;
                    padding:12px;
                    text-align:center;
                ">
                    <div style="font-weight:500; font-size:14px;">
                        {shot.capitalize()}
                    </div>
                    <div style="font-size:11px; opacity:0.6; margin-top:4px;">
                        {info['difficulty']}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
 
    st.markdown("")
    st.markdown(
        "<div style='text-align:center; opacity:0.5; font-size:12px;'>"
        "Built with YOLO26 + Streamlit · Cricket Shot Classifier Project"
        "</div>",
        unsafe_allow_html=True,
    )
 
