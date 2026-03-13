import os
import sys
import cv2
import numpy as np
import streamlit as st
from PIL import Image
import plotly.graph_objects as go
from datetime import datetime
import io
import csv
import tempfile
import pandas as pd
import tensorflow as tf
from gtts import gTTS
import base64

# -------------------------------------------------
# Add project root to Python path
# -------------------------------------------------
PROJECT_ROOT = os.path.abspath(os.path.dirname(__file__))
sys.path.insert(0, PROJECT_ROOT)

# -------------------------------------------------
# Imports from project
# -------------------------------------------------
from labels import CLASS_LABELS
from cnn.predict_cnn import predict_cnn, USING_RESNET
from cnn.predict_gender import predict_gender
from classical_ml.predict_xgb import predict_xgb
from fusion.ensemble import fuse_predictions
from db.database import save_scan
from utils.pdf_generator import generate_pdf_report

# -------------------------------------------------
# App Configuration
# -------------------------------------------------
st.set_page_config(
    page_title="Fingerprint Blood Group Detection",
    page_icon="🩸",
    layout="centered",
    initial_sidebar_state="expanded",
)

CONFIDENCE_THRESHOLD = 0.5

# -------------------------------------------------
# Utility: Text-to-Speech (Voice Synthesis)
# -------------------------------------------------
def generate_voice_announcement(bg, gender):
    """Generates an HTML audio tag that autoplays the prediction using Google TTS."""
    try:
        text = f"Analysis complete. Blood Group {bg.replace('+', ' Positive').replace('-', ' Negative')}. Gender {gender}."
        tts = gTTS(text=text, lang='en', slow=False)
        
        # Save to bytes buffer
        fp = io.BytesIO()
        tts.write_to_fp(fp)
        fp.seek(0)
        
        b64 = base64.b64encode(fp.read()).decode()
        # Invisible autoplaying audio tag
        audio_html = f'<audio autoplay="true" style="display:none;"><source src="data:audio/mp3;base64,{b64}" type="audio/mp3"></audio>'
        return audio_html
    except Exception:
        return ""

# -------------------------------------------------
# Utility: Fingerprint Scan Quality Check (NFIQ Style)
# -------------------------------------------------
def evaluate_scan_quality(image_array):
    """
    Evaluates scan pressure, contrast, and blurriness using math algorithms.
    Returns (is_passed: bool, warning_message: str)
    """
    if len(image_array.shape) == 3:
        gray = cv2.cvtColor(image_array, cv2.COLOR_BGR2GRAY)
    else:
        gray = image_array

    # 1. Blurriness / Sharpness Check (Laplacian Variance)
    blur_score = cv2.Laplacian(gray, cv2.CV_64F).var()
    if blur_score < 70:  # Threshold for severe blur
        return False, f"Scan is too blurry (Score: {blur_score:.1f}). Please hold your finger perfectly still."

    # 2. Exposure / Pressure Check (Mean Intensity)
    mean_val = np.mean(gray)
    if mean_val > 220:
        return False, "Scan is completely white. Please press your finger fully on the scanner plate."
    if mean_val < 30:
        return False, "Scan is completely black or scanner is clouded. Please clean the sensor."

    return True, "Quality Optimal"

# -------------------------------------------------
# Blood Group Compatibility Data
# -------------------------------------------------
BLOOD_GROUP_INFO = {
    "A+": {
        "can_donate_to": ["A+", "AB+"],
        "can_receive_from": ["A+", "A-", "O+", "O-"],
        "population": "35.7%",
        "emoji": "🅰️➕",
        "rarity": "Common",
    },
    "A-": {
        "can_donate_to": ["A+", "A-", "AB+", "AB-"],
        "can_receive_from": ["A-", "O-"],
        "population": "6.3%",
        "emoji": "🅰️➖",
        "rarity": "Uncommon",
    },
    "B+": {
        "can_donate_to": ["B+", "AB+"],
        "can_receive_from": ["B+", "B-", "O+", "O-"],
        "population": "8.5%",
        "emoji": "🅱️➕",
        "rarity": "Uncommon",
    },
    "B-": {
        "can_donate_to": ["B+", "B-", "AB+", "AB-"],
        "can_receive_from": ["B-", "O-"],
        "population": "1.5%",
        "emoji": "🅱️➖",
        "rarity": "Rare",
    },
    "AB+": {
        "can_donate_to": ["AB+"],
        "can_receive_from": ["A+", "A-", "B+", "B-", "AB+", "AB-", "O+", "O-"],
        "population": "3.4%",
        "emoji": "🆎➕",
        "rarity": "Rare — Universal Recipient",
    },
    "AB-": {
        "can_donate_to": ["AB+", "AB-"],
        "can_receive_from": ["A-", "B-", "AB-", "O-"],
        "population": "0.6%",
        "emoji": "🆎➖",
        "rarity": "Very Rare",
    },
    "O+": {
        "can_donate_to": ["A+", "B+", "AB+", "O+"],
        "can_receive_from": ["O+", "O-"],
        "population": "37.4%",
        "emoji": "🅾️➕",
        "rarity": "Most Common",
    },
    "O-": {
        "can_donate_to": ["A+", "A-", "B+", "B-", "AB+", "AB-", "O+", "O-"],
        "can_receive_from": ["O-"],
        "population": "6.6%",
        "emoji": "🅾️➖",
        "rarity": "Uncommon — Universal Donor",
    },
}


def get_confidence_color(conf):
    """Return gradient colors based on confidence level."""
    if conf >= 0.80:
        return "#10b981", "#34d399", "rgba(16,185,129,.08)"  # green
    elif conf >= 0.50:
        return "#f59e0b", "#fbbf24", "rgba(245,158,11,.08)"  # yellow
    else:
        return "#ef4444", "#f87171", "rgba(239,68,68,.08)"  # red


def generate_gradcam(img_path, model, last_conv_layer_name=None):
    """Generate Grad-CAM heatmap for the given image, adapted for ResNet-50 or Custom CNN."""
    try:
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            return None
        
        if USING_RESNET:
            # ResNet requirement: 224x224, 3 Channels (RGB)
            img_resized = cv2.resize(img, (224, 224))
            img_rgb = np.stack((img_resized,)*3, axis=-1)
            img_input = img_rgb.astype("float32") / 255.0
            img_input = np.expand_dims(img_input, axis=0)
        else:
            # Custom CNN requirement: 128x128, 1 Channel (Grayscale)
            img_resized = cv2.resize(img, (128, 128))
            img_input = img_resized.astype("float32") / 255.0
            img_input = np.expand_dims(img_input, axis=-1)
            img_input = np.expand_dims(img_input, axis=0)

        # Find last conv layer if not provided
        if last_conv_layer_name is None:
            for layer in reversed(model.layers):
                if isinstance(layer, tf.keras.layers.Conv2D):
                    last_conv_layer_name = layer.name
                    break
        if last_conv_layer_name is None:
            return None

        grad_model = tf.keras.Model(
            inputs=model.input,
            outputs=[model.get_layer(last_conv_layer_name).output, model.output]
        )

        with tf.GradientTape() as tape:
            conv_outputs, predictions = grad_model(img_input)
            predicted_class = tf.argmax(predictions[0])
            loss = predictions[:, predicted_class]

        grads = tape.gradient(loss, conv_outputs)
        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
        conv_outputs = conv_outputs[0]
        heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
        heatmap = tf.squeeze(heatmap)
        heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-8)
        heatmap = heatmap.numpy()

        # Resize heatmap back to 224x224 and colorize
        heatmap = cv2.resize(heatmap, (224, 224))
        heatmap = np.uint8(255 * heatmap)
        heatmap_colored = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)

        # Overlay on original image (which has been resized to 224x224)
        original_bgr = cv2.cvtColor(img_resized, cv2.COLOR_GRAY2BGR)
        overlay = cv2.addWeighted(original_bgr, 0.6, heatmap_colored, 0.4, 0)
        return overlay
    except Exception as e:
        import traceback
        traceback.print_exc()
        return None

# -------------------------------------------------
# Scan Quality Checker
# -------------------------------------------------
def evaluate_scan_quality(img_gray):
    """
    Evaluate fingerprint image quality.
    Returns (is_good, message)
    """
    if img_gray is None or img_gray.size == 0:
        return False, "Empty image."

    # 1. Variance (Contrast/Sharpness) - low variance means blurred or blank
    variance = np.var(img_gray)
    if variance < 500:
        return False, "Image is too blurry or lacks ridge details. Press your finger firmer."

    # 2. Mean Intensity - checks if the image is entirely white (dry) or black (wet/smudged)
    mean_val = np.mean(img_gray)
    if mean_val < 30:
        return False, "Fingerprint is too dark or smudged. Try wiping your finger."
    if mean_val > 230:
        return False, "Fingerprint is too faint. Press down slightly harder."

    return True, "Good quality"

# -------------------------------------------------
# Advanced Ridge Enhancement (Gabor Filter)
# -------------------------------------------------
def enhance_fingerprint(img_gray):
    """Apply CLAHE, Adaptive Thresholding, and Gabor Filter for robust ridge extraction."""
    # 1. CLAHE
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(img_gray)

    # 2. Gabor Filter (basic orientation for ridges)
    # Using a typical frequency for fingerprints
    ksize = 15
    sigma = 3.0
    theta = np.pi / 4  # 45 degrees as a general enhancer, or compute local orientations for advanced
    lamda = 8.0
    gamma = 0.5
    phi = 0

    gabor_kernel = cv2.getGaborKernel((ksize, ksize), sigma, theta, lamda, gamma, phi, ktype=cv2.CV_32F)
    filtered_img = cv2.filter2D(enhanced, cv2.CV_8UC3, gabor_kernel)

    # 3. Blending back to preserve structure while boosting ridges
    blended = cv2.addWeighted(enhanced, 0.5, filtered_img, 0.5, 0)

    return blended

# -------------------------------------------------
# Session State
# -------------------------------------------------
if "history" not in st.session_state:
    st.session_state.history = []
if "dark_mode" not in st.session_state:
    st.session_state.dark_mode = True

# -------------------------------------------------
# Theme
# -------------------------------------------------
if st.session_state.dark_mode:
    t = {
        "bg": "#09090b",
        "glass": "rgba(255, 255, 255, 0.03)", "glass_b": "rgba(255, 255, 255, 0.08)",
        "glass_h": "rgba(255, 255, 255, 0.05)", "sb": "#000000",
        "sb_b": "rgba(255, 255, 255, 0.05)", "t1": "#f4f4f5", "t2": "#a1a1aa", "t3": "#71717a",
        "hover_b": "rgba(56, 189, 248, 0.4)",
    }
else:
    t = {
        "bg": "#fafafa",
        "glass": "rgba(255, 255, 255, 0.6)", "glass_b": "rgba(0, 0, 0, 0.08)",
        "glass_h": "rgba(255, 255, 255, 0.9)", "sb": "#f4f4f5",
        "sb_b": "rgba(0, 0, 0, 0.06)", "t1": "#18181b", "t2": "#52525b", "t3": "#a1a1aa",
        "hover_b": "rgba(2, 132, 199, 0.3)",
    }

# -------------------------------------------------
# Inject CSS
# -------------------------------------------------
st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700;800&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

/* ── Reset & Base ── */
*, *::before, *::after {{ box-sizing: border-box; }}
.stApp {{ background: {t["bg"]} !important; font-family: 'Plus Jakarta Sans', sans-serif !important; overflow-x: hidden; }}
.main .block-container {{ max-width: 850px !important; padding-top: 1.5rem !important; position: relative; z-index: 1; }}

/* ── Typography Override ── */
h1,h2,h3,h4,h5,h6, .hero-title, .badge {{ font-family: 'Outfit', sans-serif !important; color: {t["t1"]} !important; letter-spacing: -0.02em; }}
p,span,li,label,div {{ font-family: 'Plus Jakarta Sans', sans-serif !important; }}
#MainMenu, footer, header {{ visibility: hidden; }}

/* ── Premium Animated Abstract Background ── */
.premium-bg {{ position: fixed; inset: 0; pointer-events: none; z-index: 0; overflow: hidden; background: {t["bg"]}; }}
.premium-bg::before {{
    content: ''; position: absolute; inset: -50%;
    background-image: url("data:image/svg+xml,%3Csvg width='60' height='60' viewBox='0 0 60 60' xmlns='http://www.w3.org/2000/svg'%3E%3Cg fill='none' fill-rule='evenodd'%3E%3Cg fill='%239C92AC' fill-opacity='0.05'%3E%3Cpath d='M36 34v-4h-2v4h-4v2h4v4h2v-4h4v-2h-4zm0-30V0h-2v4h-4v2h4v4h2V6h4V4h-4zM6 34v-4H4v4H0v2h4v4h2v-4h4v-2H6zM6 4V0H4v4H0v2h4v4h2V6h4V4H6z'/%3E%3C/g%3E%3C/g%3E%3C/svg%3E");
    opacity: 0.8;
}}
.orb {{ position: absolute; border-radius: 50%; filter: blur(80px); opacity: 0.5; animation: drift 20s infinite alternate cubic-bezier(0.4, 0, 0.2, 1); }}
.orb-1 {{ width: 50vw; height: 50vw; background: rgba(14, 165, 233, 0.12); top: -20%; left: -10%; }}
.orb-2 {{ width: 45vw; height: 45vw; background: rgba(139, 92, 246, 0.12); bottom: -20%; right: -10%; animation-delay: -10s; }}
.orb-3 {{ width: 40vw; height: 40vw; background: rgba(56, 189, 248, 0.08); top: 30%; left: 40%; animation: drift 25s infinite alternate-reverse cubic-bezier(0.4, 0, 0.2, 1); }}

@keyframes drift {{
    0% {{ transform: translate(0, 0) scale(1); }}
    100% {{ transform: translate(8vw, 6vh) scale(1.1); }}
}}

/* ── Hero Section ── */
.hero {{ text-align: center; padding: 2.5rem 1rem 1.5rem; display:flex; flex-direction:column; align-items:center; justify-content:center; animation: fadeIn .8s cubic-bezier(0.16, 1, 0.3, 1); }}
@keyframes fadeIn {{ from {{ opacity: 0; transform: translateY(-15px); }} to {{ opacity: 1; transform: translateY(0); }} }}

.hero-icon {{
    position: relative; width: 85px; height: 85px; margin: 0 auto 1.5rem;
    display: flex; align-items: center; justify-content: center;
    background: linear-gradient(135deg, rgba(255,255,255,0.1), rgba(255,255,255,0)); border-radius: 20px;
    box-shadow: inset 0 1px 1px rgba(255, 255, 255, 0.1), 0 8px 32px rgba(0, 0, 0, 0.1);
    backdrop-filter: blur(10px); border: 1px solid rgba(255,255,255,0.05); transform: rotate(-5deg); transition: transform 0.4s ease;
}}
.hero-icon:hover {{ transform: rotate(0deg) scale(1.05); }}
.hero-icon .blood-drop {{ font-size: 2.4rem; filter: drop-shadow(0 4px 6px rgba(239, 68, 68, 0.2)); }}

.hero-title {{
    font-size: 2.4rem !important; font-weight: 800 !important;
    background: linear-gradient(to right, {t["t1"]}, #94a3b8);
    -webkit-background-clip: text; color: transparent !important;
    margin: 0 auto .4rem !important; text-align: center !important; letter-spacing: -0.02em; line-height: 1.2;
    width:100%;
}}
.hero-title span {{ color: #38bdf8; background: none; -webkit-text-fill-color: initial; }}

.hero-sub {{
    font-size: 1rem; color: {t["t2"]}; font-weight: 400; max-width: 550px; margin: 0 auto;
    line-height: 1.6; text-align: center !important; width:100%;
}}
.hero-sub strong {{ color: {t["t1"]}; font-weight: 600; }}

/* ── Container Cards ── */
.glass {{
    background: {t["glass"]}; backdrop-filter: blur(30px) saturate(120%); -webkit-backdrop-filter: blur(30px);
    border: 1px solid {t["glass_b"]}; border-radius: 16px; padding: 2rem;
    margin: 1rem 0; transition: all .3s cubic-bezier(0.16, 1, 0.3, 1);
    box-shadow: inset 0 1px 1px rgba(255, 255, 255, 0.03), 0 4px 24px -4px rgba(0,0,0,0.1);
}}
.glass:hover {{ background:{t["glass_h"]}; box-shadow: inset 0 1px 1px rgba(255, 255, 255, 0.05), 0 8px 32px -8px rgba(0,0,0,0.15); border-color: {t["hover_b"]}; }}
.glass h3 {{ margin-top:0 !important; font-size:1.15rem !important; font-weight:600 !important; letter-spacing: -0.01em; }}
.glass p {{ color: {t["t2"]}; font-size: 0.95rem; line-height: 1.6; }}

/* ── File Uploader ── */
[data-testid="stFileUploader"] {{ background:transparent !important; padding:.3rem 0 !important; }}
[data-testid="stFileUploader"] section {{
    border: 1px dashed {t["glass_b"]} !important; border-radius: 12px !important;
    background: rgba(255,255,255,0.01) !important; transition: all .3s ease !important;
    padding: 2rem 1rem !important;
}}
[data-testid="stFileUploader"] section:hover {{ border-color: rgba(56, 189, 248, 0.5) !important; background: rgba(56, 189, 248, 0.03) !important; }}
[data-testid="stFileUploader"] small {{ color:{t["t3"]} !important; }}
[data-testid="stFileUploader"] button {{ background: linear-gradient(135deg, #0284c7, #3b82f6) !important; color: white !important; border: none !important; border-radius: 8px !important; font-weight: 500 !important; padding: 0.4rem 1rem !important; }}
[data-testid="stFileUploader"] button:hover {{ transform: translateY(-1px) !important; box-shadow: 0 4px 12px rgba(59, 130, 246, 0.3) !important; }}

/* ── Analyze Button ── */
.stButton > button {{
    background: linear-gradient(135deg, #0ea5e9, #2563eb) !important; color: white !important; border: none !important;
    border-radius: 10px !important; padding: .8rem 2.5rem !important; font-size: 1.05rem !important;
    font-weight: 600 !important; font-family: 'Plus Jakarta Sans', sans-serif !important; cursor: pointer !important;
    transition: all .3s cubic-bezier(0.16, 1, 0.3, 1) !important; width: 100% !important; margin-top: 1rem !important;
    box-shadow: inset 0 1px 1px rgba(255,255,255,0.2), 0 4px 12px rgba(37, 99, 235, 0.2) !important;
}}
.stButton > button:hover {{ box-shadow: inset 0 1px 1px rgba(255,255,255,0.3), 0 8px 24px rgba(37, 99, 235, 0.3) !important; transform: translateY(-2px) !important; filter: brightness(1.1); }}
.stButton > button:active {{ transform: translateY(0) !important; box-shadow: 0 2px 4px rgba(37, 99, 235, 0.2) !important; }}

/* ── Scan Line ── */
.scan-wrap {{ position:relative; overflow:hidden; border-radius:8px; border:1px solid {t["glass_b"]}; }}
.scan-line {{
    position:absolute; top:0; left:0; width:100%; height:2px;
    background: #0ea5e9; opacity: 0.8;
    animation: scanMove 2s ease-in-out infinite;
}}
@keyframes scanMove {{ 0%{{ top:0; opacity:0; }} 10%{{ opacity:0.8; }} 90%{{ opacity:0.8; }} 100%{{ top:100%; opacity:0; }} }}

/* ── Result Card ── */
.result-card {{
    background: {t["glass"]}; backdrop-filter: blur(20px); -webkit-backdrop-filter: blur(20px);
    border: 1px solid rgba(14, 165, 233, 0.15); border-radius: 20px;
    padding: 3rem 1.5rem; margin: 2rem 0; text-align: center;
    box-shadow: 0 10px 40px -10px rgba(14, 165, 233, 0.1), inset 0 1px 1px rgba(255, 255, 255, 0.05);
    animation: fadeIn .6s cubic-bezier(0.16, 1, 0.3, 1);
}}

.badge {{
    display: inline-flex; align-items: center; justify-content: center; font-size: 3rem; font-weight: 800;
    color: transparent; background: linear-gradient(135deg, #38bdf8, #2563eb); -webkit-background-clip: text; background-clip: text;
    width: 100px; height: 100px; border-radius: 50%; margin: 0 auto 1.5rem;
    position: relative; z-index: 1; filter: drop-shadow(0 4px 12px rgba(56, 189, 248, 0.3));
}}
.badge::before {{
    content: ''; position: absolute; inset: 0; border-radius: 50%; z-index: -1;
    background: linear-gradient(135deg, rgba(56, 189, 248, 0.1), rgba(37, 99, 235, 0.1));
    border: 1px solid rgba(56, 189, 248, 0.2); backdrop-filter: blur(10px);
}}

.r-label {{ font-size: .75rem; color:{t["t3"]}; text-transform:uppercase; letter-spacing:.1em; margin-bottom: 0.3rem; }}
.conf-val {{ font-size: 1.1rem; font-weight: 600; color: {t["t1"]}; margin-top: 0.8rem; }}
.conf-bar {{ width: 100%; margin: 0.5rem 0; background: {t["glass_b"]}; border-radius: 10px; height: 6px; overflow: hidden; }}
.conf-fill {{ height: 100%; border-radius: 10px; background: #0ea5e9; transition: width 1s cubic-bezier(0.4, 0, 0.2, 1); }}

/* ── Warning / Info ── */
.warn {{ background: rgba(245, 158, 11, 0.03); border: 1px solid rgba(245, 158, 11, 0.2); border-radius: 12px; padding: 1.5rem; text-align: center; box-shadow: inset 0 1px 1px rgba(255,255,255,0.02); }}
.warn .w-icon {{ font-size: 2.2rem; margin-bottom: .5rem; color: #f59e0b; filter: drop-shadow(0 2px 4px rgba(245, 158, 11, 0.2)); }}
.warn .w-title {{ color: #f59e0b; font-weight: 600; font-size: 1.1rem; letter-spacing: -0.01em; }}
.warn .w-desc {{ color: {t["t2"]}; font-size: .9rem; margin-top: .4rem; line-height: 1.6; }}

/* ── Sidebar ── */
section[data-testid="stSidebar"] {{ background:{t["sb"]} !important; border-right:1px solid {t["sb_b"]} !important; }}
section[data-testid="stSidebar"] .stMarkdown p,
section[data-testid="stSidebar"] .stMarkdown li,
section[data-testid="stSidebar"] .stMarkdown span {{ color:{t["t2"]} !important; font-size:.9rem !important; }}
section[data-testid="stSidebar"] h1,section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3,section[data-testid="stSidebar"] h4,
section[data-testid="stSidebar"] h5 {{ color:{t["t1"]} !important; font-weight: 600 !important; font-family: 'Outfit', sans-serif !important; letter-spacing: -0.01em; }}

.s-div {{ height:1px; background:{t["glass_b"]}; margin:1rem 0; border:none; }}
.s-box {{ background: rgba(255,255,255,0.02); border: 1px solid {t["glass_b"]}; border-radius: 10px; padding: .8rem; margin: .5rem 0; }}
.s-box h4 {{ font-size: .85rem !important; margin: 0 0 .3rem !important; color: {t["t1"]} !important; }}
.s-box p {{ font-size: .8rem !important; margin: 0 !important; color: {t["t2"]} !important; }}
.step {{ display: inline-flex; align-items: center; justify-content: center; width: 18px; height: 18px; background: #0ea5e9; border-radius: 50%; font-size: .6rem; font-weight: 700; color: white; margin-right: 5px; }}

.badge-row {{ display:flex; flex-wrap:wrap; gap:6px; margin:.6rem 0; }}
.bg {{ display:inline-flex; align-items:center; justify-content:center; padding:4px 10px; border-radius:6px; font-size:.75rem; font-weight:600; color:{t["t1"]}; background:rgba(255,255,255,0.05); border:1px solid {t["glass_b"]}; cursor:default; }}
.bg:hover {{ background: rgba(14, 165, 233, 0.1); border-color: rgba(14, 165, 233, 0.4); }}

.tech-row {{ display:flex; flex-wrap:wrap; gap:5px; margin:.5rem 0; }}
.tech {{ padding:3px 8px; border-radius:4px; font-size:.7rem; font-weight:500; color:{t["t2"]}; background:transparent; border:1px solid {t["glass_b"]}; letter-spacing:0.02em; }}

/* ── Model Label ── */
.m-label {{ text-align:center; font-size:.82rem; font-weight:700; color:{t["t2"]}; text-transform:uppercase; letter-spacing:.1em; margin-bottom:.4rem; }}

/* ── History Table ── */
.h-table {{ width:100%; border-collapse:separate; border-spacing:0 5px; }}
.h-table th {{ color:{t["t3"]}; font-size:.72rem; text-transform:uppercase; letter-spacing:.1em; font-weight:600; padding:6px 10px; text-align:left; }}
.h-table td {{ color:{t["t1"]}; font-size:.82rem; padding:8px 10px; background:rgba(255,255,255,.02); }}
.h-table tr td:first-child {{ border-radius:8px 0 0 8px; }}
.h-table tr td:last-child {{ border-radius:0 8px 8px 0; }}

/* ── Image ── */
[data-testid="stImage"] {{ border-radius:12px !important; overflow:hidden !important; border: 1px solid {t["glass_b"]} !important; box-shadow: 0 4px 12px rgba(0,0,0,0.08) !important; }}

/* ── Tabs ── */
.stTabs [data-baseweb="tab-list"] {{ gap: 16px; border-bottom: 1px solid {t["glass_b"]}; padding-bottom: 4px; }}
.stTabs [data-baseweb="tab"] {{ border-radius: 6px; padding: 8px 16px; font-family: 'Outfit', sans-serif !important; font-weight: 500; font-size: .95rem; color: {t["t2"]}; transition: all 0.2s; }}
.stTabs [aria-selected="true"] {{ color: {t["t1"]} !important; border-bottom: 2px solid #0ea5e9 !important; background: rgba(14, 165, 233, 0.05) !important; font-weight: 600; }}
.stTabs [data-baseweb="tab"]:hover {{ background: {t["glass_b"]}; }}

/* ── Footer ── */
.ft {{ text-align:center; padding:2rem 0 1rem; margin-top:3rem; border-top:1px solid {t["glass_b"]}; }}
.ft p {{ color:{t["t3"]} !important; font-size:.75rem !important; }}

/* ── Blood Group Info Card ── */
.bg-info {{
    background:rgba(139,92,246,.04); border:1px solid rgba(139,92,246,.15); border-radius:16px;
    padding:1.5rem; margin:1rem 0; animation:reveal .8s cubic-bezier(.16,1,.3,1) .2s both;
}}
.bg-info h4 {{ color:{t["t1"]} !important; margin:0 0 .8rem !important; font-size:1rem !important; }}
.bg-info-grid {{ display:grid; grid-template-columns:1fr 1fr; gap:12px; }}
.bg-info-item {{ background:rgba(255,255,255,.03); border-radius:10px; padding:.8rem; }}
.bg-info-item .label {{ font-size:.72rem; color:{t["t3"]}; text-transform:uppercase; letter-spacing:.08em; font-weight:600; margin-bottom:.3rem; }}
.bg-info-item .value {{ font-size:.88rem; color:{t["t1"]}; font-weight:500; }}
.compat-tags {{ display:flex; flex-wrap:wrap; gap:4px; margin-top:.3rem; }}
.compat-tag {{ padding:2px 8px; border-radius:100px; font-size:.72rem; font-weight:600; color:white; background:linear-gradient(135deg,#8b5cf6,#ec4899); }}

/* ── Interactive Compatibility Chart ── */
.compat-matrix {{ margin-top: 1.5rem; background: rgba(0,0,0,0.2); border-radius: 12px; padding: 1rem; border: 1px solid rgba(255,255,255,0.05); }}
.compat-grid {{ display: grid; grid-template-columns: repeat(8, 1fr); gap: 6px; text-align: center; margin-top: .8rem; }}
.bg-cell {{ padding: .6rem .2rem; border-radius: 8px; font-weight: 700; font-size: .85rem; color: rgba(255,255,255,0.4); background: rgba(255,255,255,0.03); transition: all .3s; border: 1px solid transparent; }}
.bg-cell.d-yes {{ background: rgba(16, 185, 129, 0.15); color: #10b981; border-color: rgba(16, 185, 129, 0.3); box-shadow: 0 0 10px rgba(16, 185, 129, 0.1); transform: translateY(-1px); }}
.bg-cell.r-yes {{ background: rgba(59, 130, 246, 0.15); color: #3b82f6; border-color: rgba(59, 130, 246, 0.3); box-shadow: 0 0 10px rgba(59, 130, 246, 0.1); transform: translateY(-1px); }}
.bg-cell.d-no {{ filter: grayscale(1); opacity: 0.5; }}

/* ── Grad-CAM ── */
.gradcam-wrap {{ border-radius:14px; overflow:hidden; border:1px solid rgba(139,92,246,.2); }}
</style>
""", unsafe_allow_html=True)


# -------------------------------------------------
# Background Premium Texture & Animation
# -------------------------------------------------
st.markdown("""
<div class="premium-bg">
    <div class="orb orb-1"></div>
    <div class="orb orb-2"></div>
    <div class="orb orb-3"></div>
</div>
""", unsafe_allow_html=True)


# -------------------------------------------------
# Sidebar
# -------------------------------------------------
with st.sidebar:
    st.markdown("## 🩸 Project Info")

    # Theme toggle
    st.markdown('<div class="s-div"></div>', unsafe_allow_html=True)
    tog = st.toggle("🌙 Dark Mode" if st.session_state.dark_mode else "☀️ Light Mode", value=st.session_state.dark_mode)
    if tog != st.session_state.dark_mode:
        st.session_state.dark_mode = tog
        st.rerun()

    st.markdown('<div class="s-div"></div>', unsafe_allow_html=True)

    st.markdown("""
    <div class="s-box">
        <h4>📋 About</h4>
        <p>Deep learning system that predicts <strong>blood group</strong> from
        fingerprint patterns using <strong>CNN + XGBoost</strong> fusion.</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="s-box">
        <h4>⚙️ How It Works</h4>
        <p><span class="step">1</span> Upload a fingerprint</p>
        <p><span class="step">2</span> CNN extracts features</p>
        <p><span class="step">3</span> XGBoost classifies</p>
        <p><span class="step">4</span> Ensemble fusion</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="s-div"></div>', unsafe_allow_html=True)
    st.markdown("##### 🧬 Blood Groups")
    st.markdown("""
    <div class="badge-row">
        <span class="bg ap">A+</span><span class="bg an">A−</span>
        <span class="bg bp">B+</span><span class="bg bn">B−</span>
        <span class="bg abp">AB+</span><span class="bg abn">AB−</span>
        <span class="bg op">O+</span><span class="bg on">O−</span>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="s-div"></div>', unsafe_allow_html=True)
    st.markdown("##### 🛠️ Tech Stack")
    st.markdown("""
    <div class="tech-row">
        <span class="tech">TensorFlow</span><span class="tech">ResNet-50</span>
        <span class="tech">XGBoost</span><span class="tech">Transfer Learning</span>
        <span class="tech">Streamlit</span><span class="tech">Plotly</span>
    </div>
    """, unsafe_allow_html=True)


# -------------------------------------------------
# Hero — Professional UI
# -------------------------------------------------
st.markdown("""
<div class="hero">
    <div class="hero-icon">
        <span class="blood-drop">🩸</span>
    </div>
    <div class="hero-title">AI-Powered Fingerprint Based Blood Group, Gender prediction</div>
    <p class="hero-sub">
        Upload a <strong>fingerprint image</strong> and let our AI-powered
        <strong>ResNet-50 & XGBoost</strong> ensemble predict the blood group instantly.
    </p>
</div>
""", unsafe_allow_html=True)


# -------------------------------------------------
# Input Method — Tabs: Scanner / Upload / Batch / Collect
# -------------------------------------------------
scanner_tab, upload_tab, batch_tab, collect_tab, db_tab = st.tabs([
    "📷 Capture from Scanner", "📤 Upload Image", "📋 Batch Upload", "📸 Collect Training Data", "🗂️ Patient Database"
])

# ── Shared variable for feeding the prediction pipeline ──
captured_image = None  # Will hold a PIL Image from either tab
captured_name  = None  # Filename or label for history
batch_images   = []    # Will hold a list of (PIL Image, filename) tuples for batch processing
patient_name_input = None
patient_id_input = None

# ------ Scanner Tab ------
with scanner_tab:
    st.markdown("""
    <div class="glass">
        <h3>📷 SecuGen Hamster Pro 20</h3>
        <p style="margin:0.3rem 0 0;font-size:0.88rem;">Place your finger on the scanner and click <strong>Capture</strong>.</p>
    </div>
    """, unsafe_allow_html=True)

    scanner_ready = False
    try:
        from scanner.secugen_capture import SecuGenScanner, ScannerError
        scanner_available = True
    except ImportError:
        scanner_available = False

    if not scanner_available:
        st.markdown("""
        <div class="warn">
            <div class="w-icon">📦</div>
            <div class="w-title">Scanner SDK Not Found</div>
            <div class="w-desc">
                Install the SecuGen SDK to enable live capture:<br>
                <code>pip install pysgfplib</code><br>
                Or install the <a href="https://secugen.com/downloads/" target="_blank">FDx SDK Pro</a> and restart the app.
            </div>
        </div>
        """, unsafe_allow_html=True)
    else:
        # Patient Details Input
        st.markdown("#### Patient Information")
        c1, c2 = st.columns(2)
        with c1:
            scan_pat_name = st.text_input("Full Name", placeholder="e.g. John Doe", key="scan_pat_name")
        with c2:
            scan_pat_id = st.text_input("Patient ID", placeholder="e.g. PID-1042", key="scan_pat_id")
            
        # Try to init scanner on button click
        multi_scan_mode = st.toggle("🔁 Multi-Scan Mode (Higher Accuracy)", value=False, help="Captures 3 consecutive scans and averages the predictions to boost confidence.")
        
        if st.button("🔍  Capture Fingerprint", use_container_width=True, key="scan_btn"):
            if not scan_pat_name or not scan_pat_id:
                st.warning("⚠️ Please enter a Patient Name and ID before scanning.")
                st.stop()
                
            patient_name_input = scan_pat_name
            patient_id_input = scan_pat_id
            
            scanner = SecuGenScanner()
            try:
                with st.spinner("🔌 Connecting to scanner..."):
                    scanner.initialize()
                w, h = scanner.image_size
                st.success(f"✅ Scanner connected  —  {w}×{h} px sensor")

                if multi_scan_mode:
                    multi_imgs = []
                    import time
                    for i in range(3):
                        with st.spinner(f"📸 Capturing {i+1}/3... (place finger on sensor)"):
                            if i > 0: time.sleep(1.2) # Wait a moment
                            pil_img = scanner.capture()
                            
                            # Real-Time Quality Gate
                            is_good, msg = evaluate_scan_quality(np.array(pil_img))
                            if not is_good:
                                st.error(f"⚠️ Quality Reject (Scan {i+1}): {msg}")
                                st.stop()
                                
                            multi_imgs.append(pil_img)
                    st.session_state["scanner_images_multi"] = multi_imgs
                    st.session_state["scanner_name"]  = f"multi_scan_{datetime.now().strftime('%H%M%S')}.png"
                    if "scanner_image" in st.session_state: del st.session_state["scanner_image"]
                else:
                    with st.spinner("📸 Capturing fingerprint... (place finger on sensor)"):
                        pil_img = scanner.capture()
                        
                        # Real-Time Quality Gate
                        is_good, msg = evaluate_scan_quality(np.array(pil_img))
                        if not is_good:
                            st.warning(f"⚠️ **Fingerprint Rejected:** {msg}")
                            st.stop()
                            
                    st.session_state["scanner_image"] = pil_img
                    st.session_state["scanner_name"]  = f"scanner_{datetime.now().strftime('%H%M%S')}.png"
                    if "scanner_images_multi" in st.session_state: del st.session_state["scanner_images_multi"]

            except ScannerError as se:
                st.error(f"❌ {se}")
            except Exception as ex:
                st.error(f"❌ Unexpected error: {ex}")
            finally:
                scanner.close()

        # Show last captured image from scanner
        if "scanner_images_multi" in st.session_state:
            st.markdown('<div class="m-label">Captured Fingerprints (Multi-Scan)</div>', unsafe_allow_html=True)
            cols = st.columns(3)
            for idx, img in enumerate(st.session_state["scanner_images_multi"]):
                cols[idx].image(img, caption=f"Scan {idx+1}", use_container_width=True)
            captured_image = st.session_state["scanner_images_multi"][0]
            captured_name  = st.session_state["scanner_name"]
        elif "scanner_image" in st.session_state:
            captured_image = st.session_state["scanner_image"]
            captured_name  = st.session_state["scanner_name"]
            st.markdown('<div class="m-label">Captured Fingerprint</div>', unsafe_allow_html=True)
            st.image(captured_image, use_container_width=True)

# ------ Upload Tab ------
with upload_tab:
    st.markdown("""
    <div class="glass">
        <h3>📤 Upload Fingerprint</h3>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("#### Patient Information")
    c1, c2 = st.columns(2)
    with c1:
        up_pat_name = st.text_input("Full Name", placeholder="e.g. Jane Doe", key="up_pat_name")
    with c2:
        up_pat_id = st.text_input("Patient ID", placeholder="e.g. PID-2055", key="up_pat_id")

    uploaded_file = st.file_uploader(
        "Drag & drop or browse",
        type=["jpg", "jpeg", "png", "bmp"],
        label_visibility="collapsed",
    )
    if uploaded_file is not None:
        if not up_pat_name or not up_pat_id:
            st.warning("⚠️ Please enter a Patient Name and ID before analyzing.")
        else:
            captured_image = Image.open(uploaded_file)
            captured_name  = uploaded_file.name
            patient_name_input = up_pat_name
            patient_id_input = up_pat_id

# ------ Batch Upload Tab ------
with batch_tab:
    st.markdown("""
    <div class="glass">
        <h3>📋 Batch Prediction Mode</h3>
        <p style="margin:0.3rem 0 0;font-size:0.88rem;">Upload multiple fingerprints at once to process them in bulk.</p>
    </div>
    """, unsafe_allow_html=True)

    batch_files = st.file_uploader(
        "Upload multiple fingerprints",
        type=["jpg", "jpeg", "png", "bmp"],
        accept_multiple_files=True,
        label_visibility="collapsed"
    )
    if batch_files:
        st.info(f"📁 {len(batch_files)} images ready for batch analysis.")
        for bf in batch_files:
            batch_images.append((Image.open(bf), bf.name))

# ------ Collect Training Data Tab ------
with collect_tab:
    st.markdown("""
    <div class="glass">
        <h3>📸 Collect Training Data</h3>
        <p style="margin:0.3rem 0 0;font-size:0.88rem;">Capture fingerprints and save them into the dataset for retraining.</p>
    </div>
    """, unsafe_allow_html=True)

    DATASET_DIR = os.path.join(os.path.dirname(__file__), "dataset", "dataset_blood_group")
    from labels import CLASS_LABELS as BG_LABELS

    col_sel, col_count = st.columns([2, 1])
    with col_sel:
        blood_group = st.selectbox("🩸 Blood Group", BG_LABELS, index=7, key="collect_bg")
    bg_dir = os.path.join(DATASET_DIR, blood_group)
    os.makedirs(bg_dir, exist_ok=True)
    existing_count = len([f for f in os.listdir(bg_dir)
                          if f.lower().endswith(('.bmp', '.png', '.jpg', '.jpeg'))])
    with col_count:
        st.metric("Total in Class", len(os.listdir(bg_dir)) if os.path.exists(bg_dir) else 0)

    # 1. Provide a quick quality test component
    if st.button("📷 Capture & Test Quality", use_container_width=True):
        scanner = SecuGenScanner()
        try:
            with st.spinner("Connecting..."):
                scanner.initialize()
                img = scanner.capture()
            is_good, msg = evaluate_scan_quality(np.array(img))
            if is_good:
                st.success(f"✅ Quality looks excellent! ({msg})")
                st.image(img, width=200)
            else:
                st.error(f"❌ {msg}")
        except Exception as e:
            st.error(str(e))
        finally:
            scanner.close()

    if "collect_log" not in st.session_state:
        st.session_state["collect_log"] = []

    def _augment_save(img_gray, save_dir, base):
        """Save original + 4 augmented variants."""
        saved = []
        cv2.imwrite(os.path.join(save_dir, f"{base}.BMP"), img_gray)
        saved.append(base)
        rows, cols = img_gray.shape
        for angle, tag in [(5, "v1"), (-5, "v2")]:
            M = cv2.getRotationMatrix2D((cols/2, rows/2), angle, 1.0)
            rot = cv2.warpAffine(img_gray, M, (cols, rows), borderMode=cv2.BORDER_REFLECT)
            cv2.imwrite(os.path.join(save_dir, f"aug_{base}_{tag}.BMP"), rot)
            saved.append(f"aug_{base}_{tag}")
        zoom = cv2.resize(img_gray, None, fx=1.1, fy=1.1)
        cy, cx = zoom.shape[0]//2, zoom.shape[1]//2
        crop = zoom[cy-rows//2:cy-rows//2+rows, cx-cols//2:cx-cols//2+cols]
        if crop.shape == img_gray.shape:
            cv2.imwrite(os.path.join(save_dir, f"aug_{base}_v3.BMP"), crop)
            saved.append(f"aug_{base}_v3")
        bright = cv2.convertScaleAbs(img_gray, alpha=1.0, beta=15)
        cv2.imwrite(os.path.join(save_dir, f"aug_{base}_v4.BMP"), bright)
        saved.append(f"aug_{base}_v4")
        return saved

    if st.button("🔍 Capture & Save to Dataset", use_container_width=True, key="collect_btn"):
        try:
            from scanner.secugen_capture import SecuGenScanner, ScannerError
            with st.spinner("Connecting..."):
                sc = SecuGenScanner(); sc.initialize()
            with st.spinner("Place finger on scanner..."):
                pil = sc.capture(); sc.close()

            arr = np.array(pil)
            # Check quality
            is_good, msg = evaluate_scan_quality(arr)
            if not is_good:
                st.error(f"⚠️ Scan Quality Warning: {msg}")
                st.stop()
            
            enhanced = enhance_fingerprint(arr)
            _, mask = cv2.threshold(enhanced, 200, 255, cv2.THRESH_BINARY_INV)
            coords = cv2.findNonZero(mask)
            if coords is not None and len(coords) > 100:
                x, y, w, h = cv2.boundingRect(coords)
                pad = 10
                x, y = max(0, x-pad), max(0, y-pad)
                w = min(enhanced.shape[1]-x, w+2*pad)
                h = min(enhanced.shape[0]-y, h+2*pad)
                cropped = enhanced[y:y+h, x:x+w]
            else:
                cropped = enhanced
            resized = cv2.resize(cropped, (128, 128))

            st.image(resized, caption="Captured (128×128)", width=250)

            ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            saved = _augment_save(resized, bg_dir, f"scanner_{ts}")
            st.session_state["collect_log"].append(
                f"{datetime.now().strftime('%H:%M:%S')} — **{blood_group}** — {len(saved)} images"
            )
            st.success(f"✅ Saved {len(saved)} images to `{blood_group}/`")
            st.rerun()
        except Exception as ex:
            st.error(f"❌ {ex}")

    if st.session_state["collect_log"]:
        st.markdown("**Recent captures:**")
        for entry in reversed(st.session_state["collect_log"][-10:]):
            st.markdown(f"- {entry}")

# ------ Patient Database Tab ------
with db_tab:
    st.markdown("""
    <div class="glass">
        <h3>🗂️ Patient Database & History</h3>
        <p style="margin:0.3rem 0 0;font-size:0.88rem;">Search, filter, and review historical patient scans.</p>
    </div>
    """, unsafe_allow_html=True)
    
    from db.database import get_all_scans, get_stats
    
    st.markdown("#### 🔍 Search Database")
    colA, colB = st.columns([3, 1])
    with colA:
        search_query = st.text_input("Search by Patient Name or ID", placeholder="e.g. PID-1049 or Jane", key="db_search", label_visibility="collapsed")
    
    # Fetch data
    history_data = get_all_scans()
    
    if history_data:
        df = pd.DataFrame(history_data)
        
        # Filter dataframe
        if search_query:
            query = search_query.lower()
            mask = df['patient_name'].astype(str).str.lower().str.contains(query) | \
                   df['patient_id'].astype(str).str.lower().str.contains(query)
            df = df[mask]
            
        # Select and rename columns for display
        display_df = df[['timestamp', 'patient_id', 'patient_name', 'predicted_group', 'confidence', 'image_source']].copy()
        display_df.rename(columns={
            'timestamp': 'Date & Time',
            'patient_id': 'Patient ID',
            'patient_name': 'Patient Name',
            'predicted_group': 'Predicted Group',
            'confidence': 'AI Confidence',
            'image_source': 'Source'
        }, inplace=True)
        
        # Formatting
        display_df['Patient ID'] = display_df['Patient ID'].fillna('N/A')
        display_df['Patient Name'] = display_df['Patient Name'].fillna('N/A')
        
        st.markdown(f"**Found {len(display_df)} records:**")
        st.dataframe(display_df, use_container_width=True, hide_index=True)
        
        # Download button
        csv_db = display_df.to_csv(index=False).encode('utf-8')
        st.download_button(
            label="📥 Export Filtered Database as CSV",
            data=csv_db,
            file_name=f"patient_db_export_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            mime="text/csv",
            use_container_width=True
        )
    else:
        st.info("The patient database is currently empty. Run some scans to populate it!")


# -------------------------------------------------
# Prediction pipeline  (shared for scanner + upload)
# -------------------------------------------------
if captured_image is not None:
    image = captured_image
    temp_path = "temp_fingerprint.png"
    image.save(temp_path)

    # Preprocessing — scanner images need special handling
    raw_gray = cv2.imread(temp_path, cv2.IMREAD_GRAYSCALE)
    is_scanner_image = (raw_gray.shape == (400, 300))  # SecuGen HU20 captures at 300×400

    if is_scanner_image:
        # ── Scanner-specific preprocessing ──
        # 1. Crop to fingerprint region (remove empty margins)
        _, thresh_mask = cv2.threshold(raw_gray, 200, 255, cv2.THRESH_BINARY_INV)
        coords = cv2.findNonZero(thresh_mask)
        if coords is not None and len(coords) > 100:
            x, y, w, h = cv2.boundingRect(coords)
            # Add small padding
            pad = 10
            x, y = max(0, x - pad), max(0, y - pad)
            w, h = min(raw_gray.shape[1] - x, w + 2 * pad), min(raw_gray.shape[0] - y, h + 2 * pad)
            cropped = raw_gray[y:y+h, x:x+w]
        else:
            cropped = raw_gray

        # 2. Use CLAHE (adaptive) instead of global equalizeHist — avoids noise amplification
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(cropped)

        # 3. Light blur to smooth sensor noise
        preprocessed = cv2.GaussianBlur(enhanced, (3, 3), 0)

        # 4. Save the cleaned image for the prediction pipeline
        cv2.imwrite(temp_path, preprocessed)
    else:
        # ── Original preprocessing for uploaded images ──
        preprocessed = cv2.equalizeHist(raw_gray)
        preprocessed = cv2.GaussianBlur(preprocessed, (5, 5), 0)

    # ── Before / After ──
    st.markdown('<div class="glass"><h3>🖼️ Original vs Preprocessed</h3></div>', unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown('<div class="m-label">Original</div>', unsafe_allow_html=True)
        st.markdown('<div class="scan-wrap"><div class="scan-line"></div>', unsafe_allow_html=True)
        st.image(image, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)
    with c2:
        st.markdown('<div class="m-label">Preprocessed</div>', unsafe_allow_html=True)
        st.image(preprocessed, use_container_width=True)

    # Analyze button
    if st.button("🔬  Analyze & Identify Blood Group", use_container_width=True):
        with st.spinner("🧠 Running AI analysis..."):
            try:
                # Ensure patient info is loaded from session state if the page refreshed
                final_pat_name = patient_name_input
                final_pat_id = patient_id_input
                
                # Retrieve from session state if memory lost
                if final_pat_name is None and "scan_pat_name" in st.session_state and st.session_state["scan_pat_name"]:
                    final_pat_name = st.session_state["scan_pat_name"]
                if final_pat_id is None and "scan_pat_id" in st.session_state and st.session_state["scan_pat_id"]:
                    final_pat_id = st.session_state["scan_pat_id"]
                if final_pat_name is None and "up_pat_name" in st.session_state and st.session_state["up_pat_name"]:
                    final_pat_name = st.session_state["up_pat_name"]
                if final_pat_id is None and "up_pat_id" in st.session_state and st.session_state["up_pat_id"]:
                    final_pat_id = st.session_state["up_pat_id"]

                if "scanner_images_multi" in st.session_state and captured_name.startswith("multi_scan"):
                    st.info("🔄 Running ensemble analysis across 3 captured images...")
                    all_cnn_probs = []
                    all_xgb_probs = []
                    all_gender_probs = []
                    
                    for idx, img_multi in enumerate(st.session_state["scanner_images_multi"]):
                        mult_temp = f"temp_multi_{idx}.png"
                        img_multi.save(mult_temp)
                        
                        rg = cv2.imread(mult_temp, cv2.IMREAD_GRAYSCALE)
                        _, tm = cv2.threshold(rg, 200, 255, cv2.THRESH_BINARY_INV)
                        c_ds = cv2.findNonZero(tm)
                        if c_ds is not None and len(c_ds) > 100:
                            mx, my, mw, mh = cv2.boundingRect(c_ds)
                            mx, my = max(0, mx - 10), max(0, my - 10)
                            mw, mh = min(rg.shape[1] - mx, mw + 20), min(rg.shape[0] - my, mh + 20)
                            crp = rg[my:my+mh, mx:mx+mw]
                        else:
                            crp = rg
                            
                        cl = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
                        enb = cl.apply(crp)
                        prp = cv2.GaussianBlur(enb, (3, 3), 0)
                        cv2.imwrite(mult_temp, prp)
                        
                        all_cnn_probs.append(predict_cnn(mult_temp))
                        all_xgb_probs.append(predict_xgb(mult_temp))
                        
                        gp, gc = predict_gender(mult_temp)
                        pm = gc if gp == "Male" else (1.0 - gc)
                        all_gender_probs.append(pm)
                        
                        os.remove(mult_temp)
                    
                    cnn_probs = np.mean(all_cnn_probs, axis=0)
                    xgb_probs = np.mean(all_xgb_probs, axis=0)
                    
                    mean_male = np.mean(all_gender_probs)
                    if mean_male >= 0.5:
                        gender_pred, gender_conf = "Male", float(mean_male)
                    else:
                        gender_pred, gender_conf = "Female", float(1.0 - mean_male)
                else:
                    cnn_probs = predict_cnn(temp_path)
                    xgb_probs = predict_xgb(temp_path)
                    gender_pred, gender_conf = predict_gender(temp_path)
                    
                final_idx, confidence, fused_probs = fuse_predictions(cnn_probs, xgb_probs, w_cnn=0.6, w_xgb=0.4)

                # --- 1. Independent Gender Prediction Card ---
                gender_icon = "👨" if gender_pred == "Male" else "👩"
                if gender_pred == "Unknown": gender_icon = "👤"
                
                st.markdown(f"""
                <div class="result-card" style="border-color: rgba(255,255,255,0.1); margin-bottom: 20px; padding-bottom: 25px;">
                    <div class="r-label" style="margin-top:0px;">Predicted Gender</div>
                    <div class="badge" style="background:rgba(255,255,255,0.05); font-size:1.5rem; color:#e2e8f0; border:1px solid rgba(255,255,255,0.1); margin-bottom:0;">
                        {gender_icon} {gender_pred} <span style="font-size:1rem; opacity:0.7;">({gender_conf:.1%} conf)</span>
                    </div>
                </div>
                """, unsafe_allow_html=True)

                # --- 2. Blood Group Prediction Logic ---
                if confidence < CONFIDENCE_THRESHOLD:
                    st.markdown("""
                    <div class="warn">
                        <div class="w-icon">⚠️</div>
                        <div class="w-title">Prediction Uncertain</div>
                        <div class="w-desc">The model couldn't confidently identify the blood group.<br>Try a clearer fingerprint image.</div>
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    predicted = CLASS_LABELS[final_idx]

                    # Confetti on high confidence
                    if confidence > 0.9:
                        st.balloons()

                    # Play Voice Synthesis Announcement
                    audio_tag = generate_voice_announcement(predicted, gender_pred)
                    if audio_tag:
                        st.markdown(audio_tag, unsafe_allow_html=True)

                    # Confidence color coding
                    cc1, cc2, cc_bg = get_confidence_color(confidence)

                    # Result card with dynamic confidence color
                    st.markdown(f"""
                    <div class="result-card" style="border-color:{cc1}30;">
                        <div class="r-label">Predicted Blood Group</div>
                        <div class="badge">{predicted}</div>
                        <div class="conf-val" style="background:linear-gradient(135deg,{cc1},{cc2});-webkit-background-clip:text;background-clip:text; margin-top:20px;">Blood Group Confidence: {confidence:.1%}</div>
                        <div class="conf-bar"><div class="conf-fill" style="width:{confidence*100:.1f}%;background:linear-gradient(90deg,{cc1},{cc2});"></div></div>
                    </div>
                    """, unsafe_allow_html=True)
                    
                    # ── Blood Group Compatibility Info ──
                    bg_info = BLOOD_GROUP_INFO.get(predicted, {})
                    if bg_info:
                        donate_tags = ''.join(f'<span class="compat-tag">{g}</span>' for g in bg_info['can_donate_to'])
                        receive_tags = ''.join(f'<span class="compat-tag">{g}</span>' for g in bg_info['can_receive_from'])
                        
                        # Generate interactive compatibility grid
                        grid_html = ""
                        for g in CLASS_LABELS:
                            if g in bg_info['can_donate_to'] and g in bg_info['can_receive_from']:
                                _cls = "d-yes r-yes"
                                _title = "Can Donate & Receive"
                            elif g in bg_info['can_donate_to']:
                                _cls = "d-yes"
                                _title = "Can Donate To"
                            elif g in bg_info['can_receive_from']:
                                _cls = "r-yes"
                                _title = "Can Receive From"
                            else:
                                _cls = "d-no"
                                _title = "Incompatible"
                            grid_html += f'<div class="bg-cell {_cls}" title="{_title}">{g}</div>'

                        st.markdown(f"""
                        <div class="bg-info">
                            <h4>🧬 {predicted} — Blood Group Info</h4>
                            <div class="bg-info-grid">
                                <div class="bg-info-item">
                                    <div class="label">🏷️ Rarity</div>
                                    <div class="value">{bg_info['rarity']}</div>
                                </div>
                                <div class="bg-info-item">
                                    <div class="label">👥 Population</div>
                                    <div class="value">{bg_info['population']} of people</div>
                                </div>
                                <div class="bg-info-item">
                                    <div class="label">💉 Can Donate To</div>
                                    <div class="compat-tags">{donate_tags}</div>
                                </div>
                                <div class="bg-info-item">
                                    <div class="label">🩸 Can Receive From</div>
                                    <div class="compat-tags">{receive_tags}</div>
                                </div>
                            </div>
                            
                            <div class="compat-matrix">
                                <div class="label" style="font-size: .75rem; color: #94a3b8; text-transform: uppercase; letter-spacing: .08em; text-align: center; font-weight: 600;">Compatibility Matrix</div>
                                <div style="display: flex; justify-content: center; gap: 15px; margin-top: 8px; font-size: 0.75rem;">
                                    <span style="color: #10b981;">🟢 Donate</span>
                                    <span style="color: #3b82f6;">🔵 Receive</span>
                                    <span style="color: #0ea5e9;">🌐 Both</span>
                                    <span style="color: #64748b;">⚪ Incompatible</span>
                                </div>
                                <div class="compat-grid">
                                    {grid_html}
                                </div>
                            </div>
                        </div>
                        """, unsafe_allow_html=True)

                    # ── Save to Database ──
                    try:
                        cnn_label = CLASS_LABELS[int(np.argmax(cnn_probs))]
                        xgb_label = CLASS_LABELS[int(np.argmax(xgb_probs))]
                        save_scan(predicted, confidence, cnn_label, xgb_label, image_source="upload")
                    except Exception:
                        pass  # Silent fail — don't block the UI

                    # ── PDF Report Download ──
                    try:
                        pdf_bytes = generate_pdf_report(
                            predicted, confidence, BLOOD_GROUP_INFO,
                            cnn_pred=CLASS_LABELS[int(np.argmax(cnn_probs))],
                            xgb_pred=CLASS_LABELS[int(np.argmax(xgb_probs))],
                            patient_name=final_pat_name,
                            patient_id=final_pat_id
                        )
                        st.download_button(
                            label="📄 Download PDF Report",
                            data=pdf_bytes,
                            file_name=f"blood_group_report_{predicted}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf",
                            mime="application/pdf",
                            use_container_width=True,
                        )
                    except Exception:
                        pass

                # ── Confidence Gauge ──
                st.markdown('<div class="glass"><h3>🎯 Confidence Gauge</h3></div>', unsafe_allow_html=True)
                gauge = go.Figure(go.Indicator(
                    mode="gauge+number", value=confidence * 100,
                    number={"suffix": "%", "font": {"size": 34, "color": t["t1"], "family": "Inter"}},
                    gauge={
                        "axis": {"range": [0, 100], "tickfont": {"color": t["t3"], "size": 10}},
                        "bar": {"color": "#8b5cf6"},
                        "bgcolor": "rgba(255,255,255,0.03)", "borderwidth": 0,
                        "steps": [
                            {"range": [0, 50], "color": "rgba(239,68,68,0.12)"},
                            {"range": [50, 75], "color": "rgba(234,179,8,0.10)"},
                            {"range": [75, 100], "color": "rgba(16,185,129,0.10)"},
                        ],
                        "threshold": {"line": {"color": "#ef4444", "width": 3}, "thickness": 0.8, "value": 50},
                    },
                ))
                gauge.update_layout(paper_bgcolor="rgba(0,0,0,0)", font={"family": "Inter", "color": t["t2"]},
                                    margin=dict(l=30, r=30, t=35, b=10), height=210)
                st.plotly_chart(gauge, use_container_width=True)


                # ── CNN vs XGBoost comparison ──
                st.markdown('<div class="glass"><h3>🤖 Model Comparison — CNN vs XGBoost</h3></div>', unsafe_allow_html=True)

                cnn_idx = int(np.argmax(cnn_probs))
                xgb_idx = int(np.argmax(xgb_probs))

                col_cnn, col_xgb = st.columns(2)
                with col_cnn:
                    cnn_label_ui = "🧠 ResNet-50" if USING_RESNET else "🧠 Custom CNN"
                    st.markdown(f'<div class="m-label">{cnn_label_ui}</div>', unsafe_allow_html=True)
                    st.markdown(f"<p style='text-align:center;font-size:1.4rem;font-weight:800;color:#ec4899;'>{CLASS_LABELS[cnn_idx]} ({cnn_probs[cnn_idx]*100:.1f}%)</p>", unsafe_allow_html=True)
                    cfig = go.Figure(go.Bar(
                        x=CLASS_LABELS, y=[round(p*100,2) for p in cnn_probs],
                        marker=dict(color=["#ec4899" if i==cnn_idx else "rgba(236,72,153,.2)" for i in range(len(CLASS_LABELS))], cornerradius=4),
                        text=[f"{p*100:.0f}%" for p in cnn_probs], textposition="outside",
                        textfont=dict(color=t["t2"], size=9, family="Inter"),
                    ))
                    cfig.update_layout(plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                        font=dict(family="Inter",color=t["t2"]),
                        xaxis=dict(showgrid=False,tickfont=dict(size=9,color=t["t2"])),
                        yaxis=dict(showgrid=False,visible=False), margin=dict(l=5,r=5,t=10,b=25), height=200, bargap=.3)
                    st.plotly_chart(cfig, use_container_width=True)

                with col_xgb:
                    st.markdown('<div class="m-label">📊 XGBoost</div>', unsafe_allow_html=True)
                    st.markdown(f"<p style='text-align:center;font-size:1.4rem;font-weight:800;color:#3b82f6;'>{CLASS_LABELS[xgb_idx]} ({xgb_probs[xgb_idx]*100:.1f}%)</p>", unsafe_allow_html=True)
                    xfig = go.Figure(go.Bar(
                        x=CLASS_LABELS, y=[round(p*100,2) for p in xgb_probs],
                        marker=dict(color=["#3b82f6" if i==xgb_idx else "rgba(59,130,246,.2)" for i in range(len(CLASS_LABELS))], cornerradius=4),
                        text=[f"{p*100:.0f}%" for p in xgb_probs], textposition="outside",
                        textfont=dict(color=t["t2"], size=9, family="Inter"),
                    ))
                    xfig.update_layout(plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                        font=dict(family="Inter",color=t["t2"]),
                        xaxis=dict(showgrid=False,tickfont=dict(size=9,color=t["t2"])),
                        yaxis=dict(showgrid=False,visible=False), margin=dict(l=5,r=5,t=10,b=25), height=200, bargap=.3)
                    st.plotly_chart(xfig, use_container_width=True)


                # ── Fused Bar Chart ──
                st.markdown('<div class="glass"><h3>📊 Fused Probability Distribution</h3></div>', unsafe_allow_html=True)
                colors = ["#ef4444" if i==final_idx else "rgba(139,92,246,.45)" for i in range(len(CLASS_LABELS))]
                bfig = go.Figure(go.Bar(
                    x=CLASS_LABELS, y=[round(p*100,2) for p in fused_probs],
                    marker=dict(color=colors, cornerradius=6),
                    text=[f"{p*100:.1f}%" for p in fused_probs], textposition="outside",
                    textfont=dict(color=t["t2"], size=11, family="Inter"),
                ))
                bfig.update_layout(
                    plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                    font=dict(family="Inter",color=t["t2"]),
                    xaxis=dict(title="Blood Group", showgrid=False, tickfont=dict(size=12,color=t["t1"])),
                    yaxis=dict(title="Probability (%)", showgrid=True, gridcolor="rgba(255,255,255,.04)",
                               range=[0, max(p*100 for p in fused_probs)*1.25]),
                    margin=dict(l=40,r=20,t=15,b=45), height=320, bargap=.25)
                st.plotly_chart(bfig, use_container_width=True)


                # ── Radar Chart ──
                st.markdown('<div class="glass"><h3>🕸️ Radar Analysis</h3></div>', unsafe_allow_html=True)
                r_labels = CLASS_LABELS + [CLASS_LABELS[0]]
                rfig = go.Figure()
                rfig.add_trace(go.Scatterpolar(
                    r=[round(p*100,2) for p in fused_probs]+[round(fused_probs[0]*100,2)],
                    theta=r_labels, name="Fused", fill="toself", fillcolor="rgba(239,68,68,.1)",
                    line=dict(color="#ef4444", width=2)))
                rfig.add_trace(go.Scatterpolar(
                    r=[round(p*100,2) for p in cnn_probs]+[round(cnn_probs[0]*100,2)],
                    theta=r_labels, name="CNN", line=dict(color="#ec4899", width=1.5, dash="dot")))
                rfig.add_trace(go.Scatterpolar(
                    r=[round(p*100,2) for p in xgb_probs]+[round(xgb_probs[0]*100,2)],
                    theta=r_labels, name="XGBoost", line=dict(color="#3b82f6", width=1.5, dash="dot")))
                rfig.update_layout(
                    polar=dict(bgcolor="rgba(0,0,0,0)",
                               radialaxis=dict(visible=True, gridcolor="rgba(255,255,255,.06)", tickfont=dict(size=9,color=t["t3"])),
                               angularaxis=dict(tickfont=dict(size=11,color=t["t1"]), gridcolor="rgba(255,255,255,.06)")),
                    paper_bgcolor="rgba(0,0,0,0)", font=dict(family="Inter",color=t["t2"]),
                    legend=dict(font=dict(size=11)), margin=dict(l=50,r=50,t=25,b=25), height=360, showlegend=True)
                st.plotly_chart(rfig, use_container_width=True)


                # ── Grad-CAM Visualization ──
                st.markdown('<div class="glass"><h3>🔥 Grad-CAM — Where the Model Looks</h3></div>', unsafe_allow_html=True)
                try:
                    from cnn.predict_cnn import model as cnn_model
                    gradcam_img = generate_gradcam(temp_path, cnn_model)
                    if gradcam_img is not None:
                        gc1, gc2 = st.columns(2)
                        with gc1:
                            st.markdown('<div class="m-label">Original</div>', unsafe_allow_html=True)
                            orig_for_cam = cv2.imread(temp_path, cv2.IMREAD_GRAYSCALE)
                            orig_for_cam = cv2.resize(orig_for_cam, (128, 128))
                            st.image(orig_for_cam, use_container_width=True)
                        with gc2:
                            st.markdown('<div class="m-label">Grad-CAM Heatmap</div>', unsafe_allow_html=True)
                            gradcam_rgb = cv2.cvtColor(gradcam_img, cv2.COLOR_BGR2RGB)
                            st.image(gradcam_rgb, use_container_width=True)
                    else:
                        st.info("Grad-CAM visualization not available for this image.")
                except Exception:
                    st.info("Grad-CAM visualization not available.")


                # ── Save to history ──
                st.session_state.history.append({
                    "time": datetime.now().strftime("%H:%M:%S"),
                    "file": captured_name or "unknown",
                    "result": CLASS_LABELS[final_idx] if confidence >= CONFIDENCE_THRESHOLD else "Uncertain",
                    "confidence": f"{confidence:.1%}",
                    "gender": f"{gender_pred} ({gender_conf:.1%})",
                    "cnn": CLASS_LABELS[cnn_idx],
                    "xgb": CLASS_LABELS[xgb_idx],
                })

            except Exception as e:
                st.error("❌ An error occurred during prediction.")
                st.exception(e)
            finally:
                if os.path.exists(temp_path):
                    os.remove(temp_path)


# -------------------------------------------------
# Batch Prediction Pipeline
# -------------------------------------------------
if batch_images:
    st.markdown('<div class="glass"><h3>📋 Batch Analysis Results</h3></div>', unsafe_allow_html=True)
    
    batch_results = []
    
    # Create a progress bar
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    for i, (img, fname) in enumerate(batch_images):
        status_text.text(f"Analyzing {i+1} of {len(batch_images)}: {fname}...")
        
        temp_path = f"temp_batch_{i}.png"
        img.save(temp_path)
        
        try:
            # ── Preprocessing ──
            raw_gray = cv2.imread(temp_path, cv2.IMREAD_GRAYSCALE)
            preprocessed = cv2.equalizeHist(raw_gray)
            preprocessed = cv2.GaussianBlur(preprocessed, (5, 5), 0)
            cv2.imwrite(temp_path, preprocessed)
            
            # ── Prediction ──
            cnn_probs = predict_cnn(temp_path)
            xgb_probs = predict_xgb(temp_path)
            gender_pred, gender_conf = predict_gender(temp_path)
            final_idx, confidence, fused_probs = fuse_predictions(cnn_probs, xgb_probs, w_cnn=0.6, w_xgb=0.4)
            
            predicted = CLASS_LABELS[final_idx] if confidence >= CONFIDENCE_THRESHOLD else "Uncertain"
            cnn_pred = CLASS_LABELS[int(np.argmax(cnn_probs))]
            xgb_pred = CLASS_LABELS[int(np.argmax(xgb_probs))]
            
            # Auto-save batch results
            if predicted != "Uncertain":
                try:
                    save_scan(predicted, confidence, cnn_pred, xgb_pred, image_source="batch", patient_name="Batch Upload", patient_id="BATCH")
                except Exception:
                    pass
            
            batch_results.append({
                "Filename": fname,
                "Predicted Blood Group": predicted,
                "Gender": f"{gender_pred} ({gender_conf:.1%})",
                "Confidence": f"{confidence:.1%}",
                "ResNet-50": cnn_pred,
                "XGBoost": xgb_pred
            })
            
        except Exception as e:
            batch_results.append({
                "Filename": fname,
                "Predicted Blood Group": "Error",
                "Gender": "N/A",
                "Confidence": "N/A",
                "ResNet-50": "N/A",
                "XGBoost": "N/A"
            })
        finally:
            if os.path.exists(temp_path):
                os.remove(temp_path)
        
        progress_bar.progress((i + 1) / len(batch_images))
        
    status_text.empty()
    progress_bar.empty()
    
    # Display results in a dataframe
    df_results = pd.DataFrame(batch_results)
    st.dataframe(df_results, use_container_width=True, hide_index=True)
    
    # Download as CSV
    csv_data = df_results.to_csv(index=False).encode('utf-8')
    st.download_button(
        label="📥 Download Batch Results (CSV)",
        data=csv_data,
        file_name=f"batch_predictions_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
        mime="text/csv",
        use_container_width=True
    )



# -------------------------------------------------
# Session History
# -------------------------------------------------
if st.session_state.history:
    st.markdown('<div class="glass"><h3>🕐 Session History</h3></div>', unsafe_allow_html=True)
    rows = ""
    for entry in reversed(st.session_state.history):
        from db.database import get_all_scans
        # We fetch the DB history to show patient names
        db_history = get_all_scans()
        
        # We need to map the session state history to the DB history if possible,
        # but for simplicity since we just added patient_id, we will show the DB history in the dashboard tab instead,
        # and keep the session history simple, but let's add placeholders just in case.
        g_val = entry.get('gender', 'N/A')
        rh_val = entry.get('rh_factor', 'N/A')
        
    # We will let the historical data in Dashboard handle the advanced patient views.
    for entry in reversed(st.session_state.history):
        g_val = entry.get('gender', 'N/A')
        rh_val = entry.get('rh_factor', 'N/A')
        rows += f"<tr><td>{entry['time']}</td><td>{entry['file']}</td><td><strong>{entry['result']}</strong></td><td>{g_val}</td><td>{rh_val}</td><td>{entry['confidence']}</td><td>{entry['cnn']}</td><td>{entry['xgb']}</td></tr>"
    st.markdown(f"""
    <table class="h-table"><thead><tr>
        <th>Time</th><th>File</th><th>Blood Group</th><th>Gender</th><th>Rh Factor</th><th>Conf.</th><th>CNN</th><th>XGB</th>
    </tr></thead><tbody>{rows}</tbody></table>
    """, unsafe_allow_html=True)

    # ── CSV Export ──
    csv_buffer = io.StringIO()
    writer = csv.DictWriter(csv_buffer, fieldnames=["time", "file", "result", "gender", "rh_factor", "confidence", "cnn", "xgb"])
    writer.writeheader()
    writer.writerows(st.session_state.history)
    st.download_button(
        label="📥 Export Session Log as CSV",
        data=csv_buffer.getvalue(),
        file_name=f"session_predictions_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
        mime="text/csv",
        use_container_width=True,
    )


# -------------------------------------------------
# Footer
# -------------------------------------------------
st.markdown(f"""
<div class="ft">
    <p>Made with <span class="hearts">❤️</span> using TensorFlow, XGBoost & Streamlit</p>
    <p style="margin-top:0.3rem;font-size:0.7rem !important;">Fingerprint Blood Group Detection System • v2.0 • {datetime.now().year}</p>
</div>
""", unsafe_allow_html=True)
