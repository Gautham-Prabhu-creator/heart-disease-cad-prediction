from datetime import datetime
import html
import io
import json

import altair as alt
import joblib
import matplotlib
import pandas as pd
import streamlit as st

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import FancyBboxPatch

# -----------------------------------------------------------------------------
# 1. Page Configuration
# -----------------------------------------------------------------------------

st.set_page_config(
    page_title="CAD Prediction System",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# -----------------------------------------------------------------------------
# 2. Load Existing Trained Model & Dataset Schema (Preserved ML Pipeline)
# -----------------------------------------------------------------------------


@st.cache_resource
def load_model():
    return joblib.load("svm_model.pkl")


@st.cache_data
def load_feature_schema():
    df = pd.read_csv("datasets/heart.csv", na_values="?")
    X = df.drop(columns=["num", "id", "dataset"])
    return list(X.columns)


model = load_model()
FEATURE_COLUMNS = load_feature_schema()

# Offline evaluation accuracy value recorded from load_dataset.py
EVALUATION_BENCHMARKS = [
    {
        "Model": "Support Vector Machine (SVM)",
        "CompactLabel": "Support Vector Machine|(SVM)",
        "Accuracy": 85.87,
        "Color": "#061A33",
        "ColorTop": "#0F3460",
        "Role": "Best Performing Model",
    },
]

EDUCATIONAL_DISCLAIMER = (
    "This application is an educational machine-learning mini-project. "
    "Its predictions are intended for demonstration purposes only and do not "
    "constitute medical advice or a clinical diagnosis."
)

# -----------------------------------------------------------------------------
# 3. Reset Handling & Session State Initialization
# -----------------------------------------------------------------------------

if st.session_state.get("_do_reset", False):
    for col in FEATURE_COLUMNS:
        st.session_state[f"input_{col}"] = None
    st.session_state["field_errors"] = {}
    st.session_state["first_invalid"] = None
    st.session_state["prediction"] = None
    st.session_state["submitted_inputs"] = None
    st.session_state["prediction_timestamp"] = None
    st.session_state["just_predicted"] = False
    st.session_state["_do_reset"] = False

for _state_key, _default_val in [
    ("field_errors", {}),
    ("first_invalid", None),
    ("prediction", None),
    ("submitted_inputs", None),
    ("prediction_timestamp", None),
    ("just_predicted", False),
    ("scroll_nonce", 0),
]:
    if _state_key not in st.session_state:
        st.session_state[_state_key] = _default_val

# -----------------------------------------------------------------------------
# 4. Field Specifications & Clinical Grouping (All 13 Original Features)
# -----------------------------------------------------------------------------

FIELD_META = {
    "age": {
        "label": "Age",
        "short_label": "Age",
        "unit": "years",
        "group": "Personal Information",
        "type": "int",
        "placeholder": "e.g., 67",
        "description": "Valid range: 1 to 120 years",
    },
    "sex": {
        "label": "Biological Sex",
        "short_label": "Sex",
        "unit": "",
        "group": "Personal Information",
        "type": "select",
        "options": ["Male", "Female"],
        "labels": {"Male": "Male", "Female": "Female"},
        "placeholder": "Select sex",
        "description": "Patient biological sex",
    },
    "cp": {
        "label": "Chest Pain Type",
        "short_label": "Chest Pain",
        "unit": "",
        "group": "Clinical Measurements",
        "type": "select",
        "options": ["typical angina", "atypical angina", "non-anginal", "asymptomatic"],
        "labels": {
            "typical angina": "Typical Angina",
            "atypical angina": "Atypical Angina",
            "non-anginal": "Non-Anginal",
            "asymptomatic": "Asymptomatic",
        },
        "placeholder": "Select chest pain type",
        "description": "Chest pain classification (cp)",
    },
    "trestbps": {
        "label": "Resting Blood Pressure (mm Hg)",
        "short_label": "Resting BP",
        "unit": "mm Hg",
        "group": "Clinical Measurements",
        "type": "int",
        "placeholder": "e.g., 160",
        "description": "Systolic BP on admission (trestbps)",
    },
    "chol": {
        "label": "Serum Cholesterol (mg/dl)",
        "short_label": "Cholesterol",
        "unit": "mg/dl",
        "group": "Clinical Measurements",
        "type": "int",
        "placeholder": "e.g., 286",
        "description": "Total serum cholesterol (chol)",
    },
    "fbs": {
        "label": "Fasting Blood Sugar",
        "short_label": "Fasting BS",
        "unit": "",
        "group": "Clinical Measurements",
        "type": "select",
        "options": [True, False],
        "labels": {True: "True (> 120 mg/dl)", False: "False (<= 120 mg/dl)"},
        "placeholder": "Select fbs (> 120 mg/dl)",
        "description": "Fasting blood sugar > 120 mg/dl (fbs)",
    },
    "thalch": {
        "label": "Maximum Heart Rate Achieved",
        "short_label": "Max HR",
        "unit": "bpm",
        "group": "Clinical Measurements",
        "type": "int",
        "placeholder": "e.g., 108",
        "description": "Peak exercise heart rate (thalch)",
    },
    "restecg": {
        "label": "Resting ECG Results",
        "short_label": "Resting ECG",
        "unit": "",
        "group": "Heart Examination Results",
        "type": "select",
        "options": ["normal", "st-t abnormality", "lv hypertrophy"],
        "labels": {
            "normal": "Normal",
            "st-t abnormality": "ST-T Abnormality",
            "lv hypertrophy": "LV Hypertrophy",
        },
        "placeholder": "Select ECG result",
        "description": "Resting electrocardiogram (restecg)",
    },
    "exang": {
        "label": "Exercise-Induced Angina",
        "short_label": "Ex. Angina",
        "unit": "",
        "group": "Heart Examination Results",
        "type": "select",
        "options": [False, True],
        "labels": {False: "False (No)", True: "True (Yes)"},
        "placeholder": "Select angina status",
        "description": "Angina during exercise (exang)",
    },
    "oldpeak": {
        "label": "ST Depression (Oldpeak)",
        "short_label": "Oldpeak",
        "unit": "mm",
        "group": "Heart Examination Results",
        "type": "float",
        "placeholder": "e.g., 1.5",
        "description": "Exercise ST depression (oldpeak)",
    },
    "slope": {
        "label": "Peak Exercise ST Slope",
        "short_label": "ST Slope",
        "unit": "",
        "group": "Heart Examination Results",
        "type": "select",
        "options": ["upsloping", "flat", "downsloping"],
        "labels": {
            "upsloping": "Upsloping",
            "flat": "Flat",
            "downsloping": "Downsloping",
        },
        "placeholder": "Select ST slope",
        "description": "Peak exercise ST segment (slope)",
    },
    "ca": {
        "label": "Major Vessels Colored (CA)",
        "short_label": "Vessels (CA)",
        "unit": "vessels",
        "group": "Heart Examination Results",
        "type": "int",
        "placeholder": "0 to 3",
        "description": "Fluoroscopy vessels 0-3 (ca)",
    },
    "thal": {
        "label": "Thalassemia Stress Result",
        "short_label": "Thalassemia",
        "unit": "",
        "group": "Heart Examination Results",
        "type": "select",
        "options": ["normal", "fixed defect", "reversable defect"],
        "labels": {
            "normal": "Normal",
            "fixed defect": "Fixed Defect",
            "reversable defect": "Reversible Defect",
        },
        "placeholder": "Select thal result",
        "description": "Thallium stress test (thal)",
    },
}

VISUAL_FIELD_ORDER = [
    "age",
    "sex",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "thalch",
    "restecg",
    "exang",
    "oldpeak",
    "slope",
    "ca",
    "thal",
]

GROUP_FIELDS = [
    ("Personal Information", ["age", "sex"]),
    ("Clinical Measurements", ["cp", "trestbps", "chol", "fbs", "thalch"]),
    ("Heart Examination Results", ["restecg", "exang", "oldpeak", "slope", "ca", "thal"]),
]

# -----------------------------------------------------------------------------
# 5. Crisp Inline SVG Graphics & Icons (Zero Emojis)
# -----------------------------------------------------------------------------

ICON_NAV_HEART = (
    '<svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="#5EEAD4" '
    'stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
    '<path d="M19 14c1.49-1.46 3-3.21 3-5.5A5.5 5.5 0 0 0 16.5 3c-1.76 0-3 .5-4.5 2-1.5-1.5-2.74-2-4.5-2A5.5 5.5 0 0 0 2 8.5c0 2.3 1.5 4.05 3 5.5l7 7Z"/>'
    '<path d="M4.5 11.5h3.8l1.6-3.2 2.1 6.2 1.6-3h5.9"/>'
    '</svg>'
)

ICON_HERO_HEART_BADGE = (
    '<svg width="64" height="64" viewBox="0 0 64 64" fill="none" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">'
    '<defs>'
    '<filter id="heroHeartGlow" x="-25%" y="-25%" width="150%" height="150%">'
    '<feGaussianBlur stdDeviation="2.5" result="blur"/>'
    '<feMerge><feMergeNode in="blur"/><feMergeNode in="SourceGraphic"/></feMerge>'
    '</filter>'
    '</defs>'
    '<circle cx="32" cy="32" r="29" fill="rgba(20,184,166,0.10)" stroke="rgba(45,212,191,0.28)" stroke-width="1.2"/>'
    '<path d="M48.5 35.5C52.6 31.4 55.5 26.8 55.5 21.5C55.5 15.1 50.4 10 44 10C39.6 10 35.7 12.2 32 16C28.3 12.2 24.4 10 20 10C13.6 10 8.5 15.1 8.5 21.5C8.5 26.8 11.4 31.4 15.5 35.5L32 52L48.5 35.5Z" '
    'stroke="#2DD4BF" stroke-width="2.8" stroke-linejoin="round" fill="rgba(20,184,166,0.12)" filter="url(#heroHeartGlow)"/>'
    '<path d="M12.5 29.5H21.5L25 22.5L29.5 38.5L34.5 20L38.5 32.5L41.5 28H51.5" '
    'stroke="#5EEAD4" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round" filter="url(#heroHeartGlow)"/>'
    '</svg>'
)

ICON_HERO_ECG_HEART = (
    '<svg viewBox="0 0 500 185" fill="none" xmlns="http://www.w3.org/2000/svg" class="hero-svg" aria-hidden="true">'
    '<defs>'
    '<radialGradient id="heartAura" cx="50%" cy="50%" r="50%">'
    '<stop offset="0%" stop-color="#38BDF8" stop-opacity="0.48"/>'
    '<stop offset="48%" stop-color="#14B8A6" stop-opacity="0.22"/>'
    '<stop offset="100%" stop-color="#071B34" stop-opacity="0"/>'
    '</radialGradient>'
    '<linearGradient id="heartBodyGrad" x1="250" y1="22" x2="250" y2="162" gradientUnits="userSpaceOnUse">'
    '<stop offset="0%" stop-color="#7DD3FC" stop-opacity="0.72"/>'
    '<stop offset="52%" stop-color="#0EA5E9" stop-opacity="0.52"/>'
    '<stop offset="100%" stop-color="#0F766E" stop-opacity="0.65"/>'
    '</linearGradient>'
    '<linearGradient id="ecgWaveGrad" x1="0" y1="98" x2="500" y2="98" gradientUnits="userSpaceOnUse">'
    '<stop offset="0%" stop-color="#2DD4BF" stop-opacity="0.15"/>'
    '<stop offset="22%" stop-color="#2DD4BF" stop-opacity="0.95"/>'
    '<stop offset="50%" stop-color="#E0F2FE" stop-opacity="1"/>'
    '<stop offset="78%" stop-color="#38BDF8" stop-opacity="0.95"/>'
    '<stop offset="100%" stop-color="#38BDF8" stop-opacity="0.15"/>'
    '</linearGradient>'
    '<filter id="neonGlow" x="-20%" y="-20%" width="140%" height="140%">'
    '<feGaussianBlur stdDeviation="3.2" result="glow"/>'
    '<feMerge><feMergeNode in="glow"/><feMergeNode in="SourceGraphic"/></feMerge>'
    '</filter>'
    '</defs>'
    '<g opacity="0.16" stroke="#38BDF8" stroke-width="0.7">'
    '<line x1="20" y1="35" x2="480" y2="35"/><line x1="20" y1="65" x2="480" y2="65"/>'
    '<line x1="20" y1="95" x2="480" y2="95"/><line x1="20" y1="125" x2="480" y2="125"/>'
    '<line x1="20" y1="155" x2="480" y2="155"/>'
    '<line x1="80" y1="15" x2="80" y2="170"/><line x1="140" y1="15" x2="140" y2="170"/>'
    '<line x1="200" y1="15" x2="200" y2="170"/><line x1="260" y1="15" x2="260" y2="170"/>'
    '<line x1="320" y1="15" x2="320" y2="170"/><line x1="380" y1="15" x2="380" y2="170"/>'
    '<line x1="440" y1="15" x2="440" y2="170"/>'
    '</g>'
    '<circle cx="265" cy="92" r="88" fill="url(#heartAura)"/>'
    '<path d="M2 98H64L74 84L84 110L97 52L110 132L122 86L132 98H198" '
    'stroke="url(#ecgWaveGrad)" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round" filter="url(#neonGlow)"/>'
    '<path d="M324 98H370L382 76L393 118L407 44L420 132L433 84L444 98H498" '
    'stroke="url(#ecgWaveGrad)" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round" filter="url(#neonGlow)"/>'
    '<g filter="url(#neonGlow)">'
    '<path d="M250 48V24C250 18 254 14 260 14H268C274 14 278 18 278 24V50" '
    'fill="url(#heartBodyGrad)" stroke="#BAE6FD" stroke-width="2.2" stroke-linecap="round"/>'
    '<path d="M261 14V7M268 14V8M244 26L235 16M283 28L293 18" stroke="#7DD3FC" stroke-width="2.4" stroke-linecap="round"/>'
    '<path d="M236 56L222 36C219 32 222 26 227 28L244 42" fill="rgba(56,189,248,0.28)" stroke="#7DD3FC" stroke-width="2" stroke-linecap="round"/>'
    '<path d="M286 58L302 42C306 38 310 43 306 48L292 68" fill="rgba(56,189,248,0.28)" stroke="#5EEAD4" stroke-width="2" stroke-linecap="round"/>'
    '<path d="M262 162C242 158 214 134 212 97C210 70 227 50 248 48C257 47 264 52 267 55C272 50 282 47 293 52C312 61 322 84 316 112C310 141 285 165 262 162Z" '
    'fill="url(#heartBodyGrad)" stroke="#BAE6FD" stroke-width="2.4" stroke-linejoin="round"/>'
    '<path d="M264 62C258 84 260 112 272 146M262 84C246 92 234 106 228 124M264 96C279 102 293 114 301 130M234 72C244 76 250 84 252 94" '
    'stroke="#E0F2FE" stroke-width="1.6" stroke-linecap="round" opacity="0.8"/>'
    '</g>'
    '<path d="M196 98H228L237 83L246 114L257 60L268 122L277 88L285 98H326" '
    'stroke="#FFFFFF" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round" filter="url(#neonGlow)"/>'
    '<circle cx="257" cy="60" r="3.5" fill="#FFFFFF"/>'
    '<circle cx="97" cy="52" r="2.6" fill="#5EEAD4"/>'
    '<circle cx="407" cy="44" r="2.6" fill="#7DD3FC"/>'
    '<circle cx="176" cy="54" r="1.8" fill="#5EEAD4" opacity="0.7"/>'
    '<circle cx="352" cy="142" r="2" fill="#7DD3FC" opacity="0.65"/>'
    '<circle cx="344" cy="48" r="1.5" fill="#99F6E4" opacity="0.6"/>'
    '</svg>'
)

ICON_USER = (
    '<svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
    '<path d="M20 21v-2a4 4 0 0 0-4-4H8a4 4 0 0 0-4 4v2"/>'
    '<circle cx="12" cy="7" r="4"/>'
    '</svg>'
)

ICON_STETHOSCOPE = (
    '<svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
    '<path d="M4.8 2.3A.3.3 0 1 0 5 2H4a2 2 0 0 0-2 2v5a6 6 0 0 0 6 6v0a6 6 0 0 0 6-6V4a2 2 0 0 0-2-2h-1a.2.2 0 1 0 .3.3"/>'
    '<path d="M8 15v1a6 6 0 0 0 6 6v0a6 6 0 0 0 6-6v-4"/>'
    '<circle cx="20" cy="10" r="2"/>'
    '</svg>'
)

ICON_HEART_PULSE = (
    '<svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
    '<path d="M19 14c1.49-1.46 3-3.21 3-5.5A5.5 5.5 0 0 0 16.5 3c-1.76 0-3 .5-4.5 2-1.5-1.5-2.74-2-4.5-2A5.5 5.5 0 0 0 2 8.5c0 2.3 1.5 4.05 3 5.5l7 7Z"/>'
    '<path d="M3.22 12H9.5l1.5-3 2 6 1.5-3h6.28"/>'
    '</svg>'
)

ICON_REPORT = (
    '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
    '<line x1="18" y1="20" x2="18" y2="10"/>'
    '<line x1="12" y1="20" x2="12" y2="4"/>'
    '<line x1="6" y1="20" x2="6" y2="14"/>'
    '</svg>'
)

ICON_CHECK_BADGE = (
    '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
    '<polyline points="20 6 9 17 4 12"/>'
    '</svg>'
)

ICON_CHECK_CIRCLE_LG = (
    '<svg width="34" height="34" viewBox="0 0 24 24" fill="none" stroke="#FFFFFF" '
    'stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
    '<polyline points="20 6 9 17 4 12"/>'
    '</svg>'
)

ICON_ALERT_TRIANGLE_LG = (
    '<svg width="30" height="30" viewBox="0 0 24 24" fill="none" stroke="#FFFFFF" '
    'stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
    '<path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"/>'
    '<line x1="12" y1="9" x2="12" y2="13"/>'
    '<line x1="12" y1="17" x2="12.01" y2="17"/>'
    '</svg>'
)

ICON_SETTINGS = (
    '<svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
    '<circle cx="12" cy="12" r="3"/>'
    '<path d="M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 0 1-2.83 2.83l-.06-.06a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 0 1-4 0v-.09A1.65 1.65 0 0 0 9 19.4a1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 0 1-2.83-2.83l.06-.06a1.65 1.65 0 0 0 .33-1.82 1.65 1.65 0 0 0-1.51-1H3a2 2 0 0 1 0-4h.09A1.65 1.65 0 0 0 4.6 9a1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 0 1 2.83-2.83l.06.06a1.65 1.65 0 0 0 1.82.33H9a1.65 1.65 0 0 0 1-1.51V3a2 2 0 0 1 4 0v.09a1.65 1.65 0 0 0 1 1.51 1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 0 1 2.83 2.83l-.06.06a1.65 1.65 0 0 0-.33 1.82V9a1.65 1.65 0 0 0 1.51 1H21a2 2 0 0 1 0 4h-.09a1.65 1.65 0 0 0-1.51 1z"/>'
    '</svg>'
)

ICON_WORKFLOW = (
    '<svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
    '<rect x="3" y="3" width="6" height="6" rx="1"/>'
    '<rect x="15" y="3" width="6" height="6" rx="1"/>'
    '<rect x="9" y="15" width="6" height="6" rx="1"/>'
    '<path d="M6 9v3h12V9"/>'
    '<path d="M12 12v3"/>'
    '</svg>'
)

ICON_CALENDAR = (
    '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
    '<rect x="3" y="4" width="18" height="18" rx="2" ry="2"/>'
    '<line x1="16" y1="2" x2="16" y2="6"/><line x1="8" y1="2" x2="8" y2="6"/>'
    '<line x1="3" y1="10" x2="21" y2="10"/>'
    '</svg>'
)

ICON_DROPLET = (
    '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
    '<path d="M12 2.69l5.66 5.66a8 8 0 1 1-11.31 0z"/>'
    '</svg>'
)

ICON_ARROW = (
    '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="2.3" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
    '<line x1="5" y1="12" x2="19" y2="12"/><polyline points="12 5 19 12 12 19"/>'
    '</svg>'
)

ICON_INFO = (
    '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
    '<circle cx="12" cy="12" r="10"/><line x1="12" y1="16" x2="12" y2="12"/><line x1="12" y1="8" x2="12.01" y2="8"/>'
    '</svg>'
)

ICON_ERROR = (
    '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="2.3" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
    '<circle cx="12" cy="12" r="10"/><line x1="12" y1="8" x2="12" y2="12"/><line x1="12" y1="16" x2="12.01" y2="16"/>'
    '</svg>'
)

ICON_ECG_WATERMARK = (
    '<svg viewBox="0 0 1200 72" fill="none" xmlns="http://www.w3.org/2000/svg" class="ecg-watermark-svg" aria-hidden="true">'
    '<path d="M0 38H74L84 26L94 50L106 16L118 58L128 32L136 38H188'
    'M188 38C188 38 158 22 158 14C158 8 164 4 170 4C175 4 179 7 181 10C183 7 187 4 192 4C198 4 204 8 204 14C204 22 188 38 188 38Z'
    'M204 38H440L452 24L464 52L476 14L488 56L498 32L506 38H694L706 24L718 52L730 14L742 56L752 32L760 38H996'
    'M1012 38C1012 38 996 22 996 14C996 8 1002 4 1008 4C1013 4 1017 7 1019 10C1021 7 1025 4 1030 4C1036 4 1042 8 1042 14C1042 22 1012 38 1012 38Z'
    'M1042 38H1076L1086 24L1098 52L1110 14L1122 56L1132 32L1140 38H1200" '
    'stroke="#0D9488" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" opacity="0.20"/>'
    '</svg>'
)


def render_html(markup: str) -> None:
    """Strip indentation and blank lines so CommonMark never renders HTML as code."""
    compact = "\n".join(line.strip() for line in markup.splitlines() if line.strip())
    st.markdown(compact, unsafe_allow_html=True)


def format_submitted_value(col_name: str, raw_val) -> str:
    """Format an actual submitted value cleanly for display and PDF reporting."""
    if raw_val is None:
        return "Not Provided"
    meta = FIELD_META[col_name]
    if meta["type"] == "select":
        return str(meta["labels"].get(raw_val, raw_val))
    if meta["type"] == "int":
        base = str(int(raw_val))
    else:
        base = f"{float(raw_val):.1f}"
    unit = meta["unit"]
    if unit in {"mm Hg", "mg/dl", "bpm", "mm", "years"}:
        return f"{base} {unit}"
    return base


# -----------------------------------------------------------------------------
# 6. Healthcare Dashboard CSS (Matches Reference Layout + White Inputs)
# -----------------------------------------------------------------------------

APP_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Plus+Jakarta+Sans:wght@600;700;800&display=swap');

:root {
    --navy-950: #061A33;
    --navy-900: #0B2545;
    --navy-800: #13315C;
    --teal-700: #0F766E;
    --teal-600: #0D9488;
    --teal-500: #14B8A6;
    --teal-50:  #F0FDFA;
    --slate-900: #0F172A;
    --slate-700: #334155;
    --slate-600: #475569;
    --slate-500: #64748B;
    --slate-300: #CBD5E1;
    --slate-200: #E2E8F0;
    --slate-100: #F1F5F9;
    --bg-canvas: #EEF4F8;
    --card-bg: #FFFFFF;
    --error-red: #DC2626;
    --error-bg: #FEF2F2;
    --error-border: #FCA5A5;
    --background-color: #EEF4F8 !important;
    --secondary-background-color: #FFFFFF !important;
    --text-color: #0B2545 !important;
    --primary-color: #0D9488 !important;
}

html {
    scroll-behavior: smooth;
}

:root, html, body,
.stApp,
[data-testid="stAppViewContainer"],
[data-testid="stApp"],
[data-testid="stMain"] {
    color-scheme: light !important;
    background-color: var(--bg-canvas) !important;
    color: var(--slate-900) !important;
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif !important;
}

[data-testid="stHeader"] {
    background: transparent !important;
}

#MainMenu, footer, [data-testid="stDecoration"] {
    display: none !important;
}

[data-testid="stMainBlockContainer"],
.block-container {
    max-width: 1260px !important;
    width: 100% !important;
    margin-left: auto !important;
    margin-right: auto !important;
    padding-top: 0.75rem !important;
    padding-bottom: 2.5rem !important;
    padding-left: 1.5rem !important;
    padding-right: 1.5rem !important;
}

.section-anchor {
    scroll-margin-top: 24px;
}

/* Integrated Navy-Teal Header & Hero Container */
.hero-shell {
    background: #061830;
    background-image:
        radial-gradient(circle at 74% 52%, rgba(20, 184, 166, 0.34) 0%, rgba(14, 116, 144, 0.14) 30%, rgba(6, 24, 48, 0) 56%),
        radial-gradient(circle at 12% 72%, rgba(13, 148, 136, 0.22) 0%, rgba(6, 24, 48, 0) 44%),
        linear-gradient(125deg, #061830 0%, #082442 58%, #0A344D 100%);
    border-radius: 20px;
    overflow: hidden;
    box-shadow: 0 14px 36px rgba(7, 27, 52, 0.18);
    border: 1px solid rgba(255, 255, 255, 0.08);
    margin-bottom: -1.15rem;
    padding-bottom: 1.45rem;
}

/* Top Navbar Inside Hero Shell */
.hero-topbar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 0.9rem;
    padding: 0.82rem 1.75rem;
    border-bottom: 1px solid rgba(255, 255, 255, 0.09);
    background: rgba(5, 17, 34, 0.52);
}

.topbar-left {
    display: flex;
    align-items: center;
    flex-wrap: wrap;
    gap: 1.5rem;
}

.brand-link {
    display: inline-flex;
    align-items: center;
    gap: 0.6rem;
    color: #FFFFFF !important;
    font-family: 'Plus Jakarta Sans', 'Inter', sans-serif;
    font-size: 1.06rem;
    font-weight: 700;
    text-decoration: none !important;
    letter-spacing: -0.01em;
}

.nav-pills {
    display: flex;
    align-items: center;
    flex-wrap: wrap;
    gap: 0.45rem;
}

.nav-pill-active {
    background: linear-gradient(180deg, #149A93 0%, #0D7A7D 100%);
    color: #FFFFFF !important;
    font-size: 0.82rem;
    font-weight: 600;
    padding: 0.38rem 1rem;
    border-radius: 999px;
    text-decoration: none !important;
    box-shadow: 0 2px 10px rgba(20, 184, 166, 0.28);
}

.nav-pill-link {
    display: inline-flex;
    align-items: center;
    gap: 0.35rem;
    color: #CBD5E1 !important;
    font-size: 0.82rem;
    font-weight: 500;
    padding: 0.38rem 0.82rem;
    border-radius: 999px;
    text-decoration: none !important;
    transition: background-color 0.16s ease, color 0.16s ease;
}

.nav-pill-link:hover {
    background: rgba(255, 255, 255, 0.1);
    color: #FFFFFF !important;
}

.nav-info-dot {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 26px;
    height: 26px;
    border-radius: 50%;
    color: #CBD5E1 !important;
    text-decoration: none !important;
    transition: background-color 0.16s ease, color 0.16s ease;
}

.nav-info-dot:hover {
    background: rgba(255, 255, 255, 0.12);
    color: #FFFFFF !important;
}

.topbar-right {
    display: flex;
    align-items: center;
    gap: 0.55rem;
}

.tech-badge {
    display: inline-flex;
    align-items: center;
    gap: 0.45rem;
    padding: 0.34rem 0.9rem;
    border-radius: 999px;
    background: rgba(255, 255, 255, 0.08);
    border: 1px solid rgba(153, 246, 228, 0.28);
    color: #E2E8F0;
    font-size: 0.78rem;
    font-weight: 600;
}

.tech-badge svg {
    color: #2DD4BF;
}

/* Hero Main Two-Column Banner */
.hero-body {
    display: grid;
    grid-template-columns: minmax(0, 1.28fr) minmax(300px, 1.02fr);
    align-items: center;
    gap: 1.25rem;
    padding: 1.4rem 2rem 1.05rem 2rem;
}

.hero-left {
    display: flex;
    align-items: center;
    gap: 1.25rem;
    min-width: 0;
}

.hero-icon-col {
    flex: 0 0 auto;
    display: flex;
    align-items: center;
    justify-content: center;
}

.hero-text-col {
    min-width: 0;
}

.hero-heading {
    font-family: 'Plus Jakarta Sans', 'Inter', sans-serif !important;
    font-size: clamp(1.42rem, 2.25vw, 1.9rem) !important;
    font-weight: 800 !important;
    line-height: 1.2 !important;
    color: #FFFFFF !important;
    margin: 0 0 0.5rem 0 !important;
    white-space: normal !important;
    word-break: normal !important;
}

.hero-heading-light {
    font-weight: 400;
    color: #E2E8F0;
}

.hero-intro {
    font-size: 0.89rem;
    line-height: 1.5;
    color: #CBD5E1;
    margin: 0;
    max-width: 560px;
}

.hero-right {
    display: flex;
    align-items: center;
    justify-content: flex-end;
}

.hero-svg {
    width: 100%;
    max-width: 470px;
    height: auto;
    display: block;
}

/* Main White Patient Input Card Container */
[class*="st-key-patient_card"] {
    background: #FFFFFF !important;
    border: 1px solid #DDE6EE !important;
    border-radius: 18px !important;
    padding: 1.35rem 1.5rem 2.15rem 1.5rem !important;
    box-shadow: 0 10px 30px rgba(11, 37, 69, 0.08) !important;
    position: relative;
    z-index: 2;
    margin-bottom: 0 !important;
}

/* 3-Column Equal-Width Responsive CSS Grid for Patient Clinical Assessment */
[data-testid="stVerticalBlock"][class*="st-key-assessment_grid"] {
    display: grid !important;
    grid-template-columns: repeat(3, minmax(0, 1fr)) !important;
    gap: 1.15rem !important;
    align-items: stretch !important;
    width: 100% !important;
    box-sizing: border-box !important;
}

[class*="st-key-section_personal"],
[class*="st-key-section_clinical"],
[class*="st-key-section_heart"] {
    background: #F8FAFC !important;
    border: 1px solid #E2E8F0 !important;
    border-radius: 14px !important;
    padding: 1.05rem 1.1rem 1.15rem 1.1rem !important;
    width: 100% !important;
    min-width: 0 !important;
    height: 100% !important;
    box-sizing: border-box !important;
    box-shadow: 0 2px 8px rgba(11, 37, 69, 0.03) !important;
    transition: border-color 0.16s ease, box-shadow 0.16s ease;
}

[class*="st-key-section_personal"]:hover,
[class*="st-key-section_clinical"]:hover,
[class*="st-key-section_heart"]:hover {
    border-color: #CBD5E1 !important;
    box-shadow: 0 4px 14px rgba(11, 37, 69, 0.06) !important;
}

[class*="st-key-section_personal"] [data-testid="stVerticalBlock"],
[class*="st-key-section_clinical"] [data-testid="stVerticalBlock"],
[class*="st-key-section_heart"] [data-testid="stVerticalBlock"] {
    gap: 0.4rem !important;
    width: 100% !important;
    min-width: 0 !important;
}

[class*="st-key-assessment_grid"] [data-testid="stElementContainer"],
[class*="st-key-assessment_grid"] [data-testid="stNumberInput"],
[class*="st-key-assessment_grid"] [data-testid="stSelectbox"] {
    width: 100% !important;
    max-width: 100% !important;
    min-width: 0 !important;
}

[class*="st-key-form_actions_row"] {
    position: relative;
    z-index: 6;
    margin-top: -1.45rem !important;
    margin-bottom: 1.05rem !important;
}

/* Column Group Headings Inside Input Cards */
.col-group-head {
    display: flex;
    align-items: center;
    gap: 0.55rem;
    min-height: 40px;
    padding-bottom: 0.6rem;
    margin: 0 0 0.35rem 0;
    border-bottom: 1px solid #E2E8F0;
    min-width: 0;
}

.col-group-icon {
    width: 30px;
    height: 30px;
    border-radius: 8px;
    background: #E6F7F5;
    color: #0D9488;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    flex: 0 0 auto;
}

.col-group-title {
    font-family: 'Plus Jakarta Sans', 'Inter', sans-serif;
    font-size: clamp(0.86rem, 1.05vw, 0.96rem);
    font-weight: 700;
    color: #0B2545;
    margin: 0;
    line-height: 1.25;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}

/* Field Labels & Descriptions (Positive, Uniform Vertical Rhythm) */
.field-meta {
    display: flex;
    flex-direction: column;
    gap: 0.12rem;
    margin-top: 0.25rem;
    margin-bottom: 0.15rem;
    min-width: 0;
}

.field-label-text {
    display: block;
    font-size: 0.82rem;
    font-weight: 600;
    color: #1E293B;
    line-height: 1.3;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}

.field-req {
    color: #DC2626;
    font-weight: 700;
    margin-left: 2px;
}

.field-hint {
    display: block;
    font-size: 0.72rem;
    color: #64748B;
    line-height: 1.3;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}

/* ============================================================================
   WHITE INPUT CONTROLS (Zero Black Boxes / Bars in Any Browser Mode)
   ============================================================================ */

[data-testid="stNumberInput"],
[data-testid="stNumberInput"] > div,
[data-testid="stSelectbox"],
[data-testid="stSelectbox"] > div,
[data-testid="stForm"],
[data-testid="stForm"] > div {
    background-color: transparent !important;
}

[data-testid="stNumberInput"] [data-testid="stNumberInputContainer"],
[data-testid="stNumberInput"] [data-baseweb="input"],
[data-testid="stNumberInput"] [data-baseweb="base-input"] {
    background-color: #FFFFFF !important;
    background: #FFFFFF !important;
    border: 1.5px solid #CBD5E1 !important;
    border-radius: 9px !important;
    min-height: 40px !important;
    height: 40px !important;
    color: #0B2545 !important;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03) !important;
}

[data-testid="stNumberInput"] [data-testid="stNumberInputContainer"]:focus-within,
[data-testid="stNumberInput"] [data-baseweb="input"]:focus-within {
    border-color: #0D9488 !important;
    box-shadow: 0 0 0 3px rgba(13, 148, 136, 0.15) !important;
}

[data-testid="stNumberInput"] [data-testid="stNumberInputContainer"] > div {
    background-color: transparent !important;
}

[data-testid="stNumberInput"] [data-testid="stNumberInputField"],
[data-testid="stNumberInput"] input,
[data-testid="stNumberInput"] input[type="number"] {
    color-scheme: light !important;
    background-color: #FFFFFF !important;
    background: #FFFFFF !important;
    color: #0B2545 !important;
    -webkit-text-fill-color: #0B2545 !important;
    caret-color: #0B2545 !important;
    font-size: 0.89rem !important;
    font-weight: 500 !important;
    opacity: 1 !important;
}

[data-testid="stNumberInput"] input::placeholder {
    color: #64748B !important;
    -webkit-text-fill-color: #64748B !important;
    opacity: 1 !important;
}

[data-testid="stNumberInputClearButton"] {
    background-color: #FFFFFF !important;
    color: #64748B !important;
}

[data-testid="stNumberInputClearButton"] svg {
    color: inherit !important;
    fill: currentColor !important;
}

[data-testid="stNumberInputStepDown"],
[data-testid="stNumberInputStepUp"] {
    background-color: #F8FAFC !important;
    color: #0B2545 !important;
    border-left: 1px solid #E2E8F0 !important;
}

[data-testid="stNumberInputStepDown"] svg,
[data-testid="stNumberInputStepUp"] svg {
    color: #0B2545 !important;
    fill: #0B2545 !important;
}

[data-testid="stNumberInputStepDown"]:hover:enabled,
[data-testid="stNumberInputStepUp"]:hover:enabled {
    background-color: #0D9488 !important;
    color: #FFFFFF !important;
}

[data-testid="stNumberInputStepDown"]:hover:enabled svg,
[data-testid="stNumberInputStepUp"]:hover:enabled svg {
    color: #FFFFFF !important;
    fill: #FFFFFF !important;
}

[data-testid="stNumberInputStepDown"]:disabled,
[data-testid="stNumberInputStepUp"]:disabled {
    background-color: #F8FAFC !important;
    color: #94A3B8 !important;
}

[data-testid="stNumberInputStepDown"]:disabled svg,
[data-testid="stNumberInputStepUp"]:disabled svg {
    color: #94A3B8 !important;
    fill: #94A3B8 !important;
}

/* Selectboxes */
[data-testid="stSelectbox"] [role="group"],
[data-testid="stSelectbox"] .react-aria-Group,
[data-testid="stSelectbox"] [data-baseweb="select"] > div {
    background-color: #FFFFFF !important;
    background: #FFFFFF !important;
    border: 1.5px solid #CBD5E1 !important;
    border-radius: 9px !important;
    color: #0B2545 !important;
    min-height: 40px !important;
    height: 40px !important;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03) !important;
}

[data-testid="stSelectbox"] [role="group"] > div,
[data-testid="stSelectbox"] [data-baseweb="select"] > div > div {
    background-color: transparent !important;
    color: #0B2545 !important;
}

[data-testid="stSelectbox"] [role="group"][data-focus-within],
[data-testid="stSelectbox"] [role="group"]:focus-within,
[data-testid="stSelectbox"] .react-aria-Group:focus-within,
[data-testid="stSelectbox"] [data-baseweb="select"] > div:focus-within {
    border-color: #0D9488 !important;
    background-color: #FFFFFF !important;
    box-shadow: 0 0 0 3px rgba(13, 148, 136, 0.15) !important;
}

[data-testid="stSelectbox"] input,
[data-testid="stSelectbox"] .react-aria-Input,
[data-testid="stSelectbox"] [data-baseweb="select"] input,
[data-testid="stSelectbox"] [data-baseweb="select"] span,
[data-testid="stSelectbox"] [data-baseweb="select"] div {
    color-scheme: light !important;
    background-color: transparent !important;
    color: #0B2545 !important;
    -webkit-text-fill-color: #0B2545 !important;
    caret-color: #0B2545 !important;
    font-size: 0.89rem !important;
    font-weight: 500 !important;
    opacity: 1 !important;
}

[data-testid="stSelectbox"] input::placeholder,
[data-testid="stSelectbox"] .react-aria-Input::placeholder {
    color: #64748B !important;
    -webkit-text-fill-color: #64748B !important;
    opacity: 1 !important;
}

[data-testid="stSelectbox"] button,
[data-testid="stSelectbox"] button[aria-label="Open"],
[data-testid="stSelectbox"] button[aria-label="Clear value"] {
    background-color: transparent !important;
    color: #334155 !important;
}

[data-testid="stSelectbox"] svg {
    color: #334155 !important;
    fill: #334155 !important;
}

/* Dropdown Popover */
[data-testid="stSelectboxVirtualDropdown"],
[data-baseweb="popover"],
[data-baseweb="popover"] > div,
[data-baseweb="menu"],
ul[role="listbox"] {
    background-color: #FFFFFF !important;
    color: #0B2545 !important;
    border-radius: 10px !important;
}

[data-testid="stSelectboxVirtualDropdown"],
[data-baseweb="popover"] > div {
    border: 1px solid #CBD5E1 !important;
    box-shadow: 0 12px 30px rgba(11, 37, 69, 0.16) !important;
}

[data-testid="stSelectboxVirtualDropdown"] [role="listbox"],
[data-testid="stSelectboxVirtualDropdown"] [role="option"],
li[role="option"] {
    background-color: #FFFFFF !important;
    color: #0B2545 !important;
    font-size: 0.89rem !important;
}

[data-testid="stSelectboxVirtualDropdown"] [role="option"] * {
    color: inherit !important;
}

[data-testid="stSelectboxVirtualDropdown"] [role="option"][data-hovered] [data-item-hl],
[data-testid="stSelectboxVirtualDropdown"] [role="option"][data-focused] [data-item-hl],
[data-testid="stSelectboxVirtualDropdown"] [role="option"][aria-selected="true"] [data-item-hl],
li[role="option"]:hover,
li[role="option"][aria-selected="true"] {
    background-color: #CCFBF1 !important;
    color: #0F766E !important;
    font-weight: 600 !important;
}

/* Validation Messages */
.field-error-msg {
    display: flex;
    align-items: center;
    gap: 0.4rem;
    margin-top: 0.15rem;
    margin-bottom: 0.25rem;
    padding: 0.36rem 0.6rem;
    background-color: #FEF2F2;
    border: 1px solid #FCA5A5;
    border-left: 3px solid #DC2626;
    border-radius: 7px;
    color: #DC2626;
    font-size: 0.76rem;
    font-weight: 500;
}

.validation-summary {
    background: #FEF2F2;
    border: 1px solid #FCA5A5;
    border-left: 4px solid #DC2626;
    border-radius: 10px;
    padding: 0.72rem 1rem;
    color: #991B1B;
    font-size: 0.85rem;
    font-weight: 500;
    margin-bottom: 0.8rem;
    display: flex;
    align-items: center;
    gap: 0.6rem;
}

/* Predict & Reset Buttons */
button[kind="primaryFormSubmit"],
[data-testid="stBaseButton-primaryFormSubmit"] {
    background: linear-gradient(180deg, #159A94 0%, #0C6F75 100%) !important;
    color: #FFFFFF !important;
    border: 1px solid #0C6F75 !important;
    border-radius: 10px !important;
    min-height: 44px !important;
    font-weight: 600 !important;
    font-size: 0.94rem !important;
    box-shadow: 0 8px 20px rgba(13, 148, 136, 0.30) !important;
}

button[kind="primaryFormSubmit"]:hover,
[data-testid="stBaseButton-primaryFormSubmit"]:hover {
    background: linear-gradient(180deg, #0D9488 0%, #09595E 100%) !important;
}

button[kind="secondaryFormSubmit"],
[data-testid="stBaseButton-secondaryFormSubmit"] {
    background: #FFFFFF !important;
    color: #0B2545 !important;
    border: 1.5px solid #CBD5E1 !important;
    border-radius: 10px !important;
    min-height: 44px !important;
    font-weight: 600 !important;
    font-size: 0.92rem !important;
    box-shadow: 0 4px 12px rgba(15, 23, 42, 0.08) !important;
}

button[kind="secondaryFormSubmit"]:hover,
[data-testid="stBaseButton-secondaryFormSubmit"]:hover {
    background: #F8FAFC !important;
    border-color: #0B2545 !important;
}

/* Download PDF Button */
[class*="st-key-pdf_download_row"] {
    position: relative;
    z-index: 6;
    margin-top: -1.45rem !important;
    margin-bottom: 0.9rem !important;
}

[data-testid="stDownloadButton"] button {
    background: linear-gradient(180deg, #138B8A 0%, #0B5E68 100%) !important;
    color: #FFFFFF !important;
    border: 1px solid #0B5E68 !important;
    border-radius: 10px !important;
    min-height: 44px !important;
    font-weight: 600 !important;
    font-size: 0.92rem !important;
    box-shadow: 0 8px 20px rgba(11, 94, 104, 0.28) !important;
}

[data-testid="stDownloadButton"] button:hover {
    background: #0B2545 !important;
    border-color: #0B2545 !important;
    color: #FFFFFF !important;
}

/* Prediction Report Shell */
[class*="st-key-report_shell"] {
    background: #FFFFFF !important;
    border: 1px solid #DDE6EE !important;
    border-radius: 18px !important;
    padding: 0 !important;
    overflow: hidden !important;
    box-shadow: 0 10px 30px rgba(11, 37, 69, 0.08) !important;
    margin-top: 0.45rem !important;
    margin-bottom: 0 !important;
    position: relative;
    z-index: 2;
}

[class*="st-key-report_body"] {
    padding: 1.15rem 1.35rem 2.15rem 1.35rem !important;
}

[class*="st-key-bento_chart_card"] {
    background: #F8FAFC !important;
    border: 1px solid #E2E8F0 !important;
    border-radius: 14px !important;
    padding: 0.95rem 1.1rem 1.05rem 1.1rem !important;
    height: 100% !important;
    display: flex !important;
    flex-direction: column !important;
    justify-content: space-between !important;
}

.svm-compare-split {
    display: grid;
    grid-template-columns: minmax(0, 0.9fr) minmax(0, 1.1fr);
    align-items: center;
    gap: 1.25rem;
    background: #FFFFFF;
    border: 1px solid #DDE7EE;
    border-radius: 12px;
    padding: 1.25rem 1.05rem;
    margin-top: 0.25rem;
    min-height: 150px;
    box-sizing: border-box;
}

.svm-compare-left {
    min-width: 0;
    display: flex;
    flex-direction: column;
    align-items: flex-start;
    justify-content: center;
    gap: 0.36rem;
}

.svm-best-badge {
    display: inline-flex;
    align-items: center;
    background: #E6F7F5;
    color: #0F766E;
    border: 1px solid #99F6E4;
    border-radius: 999px;
    padding: 0.2rem 0.62rem;
    font-size: 0.67rem;
    font-weight: 700;
    letter-spacing: 0.02em;
    text-transform: uppercase;
    line-height: 1.2;
}

.svm-model-name {
    font-family: 'Plus Jakarta Sans', 'Inter', sans-serif;
    font-size: 0.92rem;
    font-weight: 700;
    color: #0B2545;
    line-height: 1.3;
}

.svm-accuracy-value {
    font-family: 'Plus Jakarta Sans', 'Inter', sans-serif;
    font-size: 1.85rem;
    font-weight: 800;
    color: #0B2545;
    line-height: 1.05;
    margin-top: 0.15rem;
    white-space: nowrap;
}

.svm-compare-right {
    min-width: 0;
    width: 100%;
    display: flex;
    align-items: center;
    justify-content: flex-start;
}

.svm-bar-block {
    width: 100%;
    background: #E2E8F0;
    border: 1px solid #CBD5E1;
    border-radius: 8px;
    overflow: hidden;
    box-sizing: border-box;
}

.svm-bar-track {
    width: 100%;
    height: 64px;
    background: transparent;
}

.svm-bar-fill {
    width: 85.87%;
    height: 100%;
    background: linear-gradient(90deg, #061A33 0%, #0D9488 100%);
    border-radius: 7px 0 0 7px;
}

.svm-compare-split--wide {
    min-height: 136px;
    padding: 1.35rem 1.55rem;
    grid-template-columns: minmax(0, 0.9fr) minmax(0, 1.25fr);
    gap: 1.75rem;
}

.svm-compare-split--wide .svm-bar-track {
    height: 58px;
}

.svm-highlight-card {
    background: #FFFFFF;
    border: 1px solid #CBE7E4;
    border-left: 4px solid #0D9488;
    border-radius: 11px;
    padding: 0.6rem 0.8rem;
    margin-bottom: 0.45rem;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 0.65rem;
}

.svm-highlight-meta {
    min-width: 0;
}

.report-header-bar {
    background: #0E6E73;
    background-image: linear-gradient(90deg, #0B3E52 0%, #0E6E73 60%, #148F8B 100%);
    padding: 0.85rem 1.45rem;
    display: flex;
    align-items: center;
    justify-content: space-between;
    color: #FFFFFF;
}

.report-header-left {
    display: flex;
    align-items: center;
    gap: 0.6rem;
    font-family: 'Plus Jakarta Sans', 'Inter', sans-serif;
    font-size: 1.04rem;
    font-weight: 700;
}

.status-pill-completed {
    display: inline-flex;
    align-items: center;
    gap: 0.38rem;
    background: #22C55E;
    color: #FFFFFF;
    font-size: 0.79rem;
    font-weight: 700;
    padding: 0.28rem 0.78rem;
    border-radius: 999px;
}

.status-pill-pending {
    display: inline-flex;
    align-items: center;
    gap: 0.38rem;
    background: rgba(255, 255, 255, 0.16);
    color: #E2E8F0;
    font-size: 0.79rem;
    font-weight: 600;
    padding: 0.28rem 0.78rem;
    border-radius: 999px;
}

.report-bento-pad {
    padding: 1.1rem 1.35rem 0.2rem 1.35rem;
}

/* Bento Cards inside Prediction Report */
.outcome-box {
    border-radius: 14px;
    padding: 1.15rem 1.15rem;
    display: flex;
    flex-direction: column;
    justify-content: center;
    height: 100%;
    min-height: 148px;
}

.outcome-box--negative {
    background: #E8F8EE;
    border: 1.5px solid #A7F3D0;
}

.outcome-box--positive {
    background: #FEF2F2;
    border: 1.5px solid #FCA5A5;
}

.outcome-top-row {
    display: flex;
    align-items: center;
    gap: 0.85rem;
    margin-bottom: 0.45rem;
}

.outcome-circle {
    width: 52px;
    height: 52px;
    border-radius: 50%;
    display: flex;
    align-items: center;
    justify-content: center;
    flex: 0 0 auto;
}

.outcome-circle--negative {
    background: #10B981;
}

.outcome-circle--positive {
    background: #DC2626;
}

.outcome-title {
    font-family: 'Plus Jakarta Sans', 'Inter', sans-serif;
    font-size: clamp(1.55rem, 2.2vw, 1.95rem);
    font-weight: 800;
    line-height: 1.1;
    margin: 0;
}

.outcome-title--negative {
    color: #064E3B;
}

.outcome-title--positive {
    color: #991B1B;
}

.outcome-sub {
    font-size: 0.88rem;
    font-weight: 600;
    margin: 0.25rem 0 0 0;
}

.outcome-sub--negative {
    color: #065F46;
}

.outcome-sub--positive {
    color: #7F1D1D;
}

.subpanel-box {
    background: #F8FAFC;
    border: 1px solid #E2E8F0;
    border-radius: 14px;
    padding: 0.95rem 1.05rem;
    height: 100%;
    min-height: 148px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
}

.subpanel-box--compact {
    min-height: 138px;
}

.subpanel-head {
    display: flex;
    align-items: center;
    gap: 0.45rem;
    font-family: 'Plus Jakarta Sans', 'Inter', sans-serif;
    font-size: 0.92rem;
    font-weight: 700;
    color: #0B2545;
    margin-bottom: 0.65rem;
}

.subpanel-head svg {
    color: #0D9488;
}

/* 3 Highlighted Patient Chips */
.mini-chips-row {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 0.5rem;
    margin-bottom: 0.45rem;
}

.mini-chip {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 10px;
    padding: 0.52rem 0.55rem;
    display: flex;
    align-items: center;
    gap: 0.4rem;
    min-width: 0;
}

.mini-chip-icon {
    color: #0D9488;
    flex: 0 0 auto;
    display: flex;
}

.mini-chip-label {
    font-size: 0.7rem;
    color: #64748B;
    line-height: 1.2;
}

.mini-chip-val {
    font-size: 0.83rem;
    font-weight: 700;
    color: #0B2545;
    line-height: 1.25;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}

.more-attr-note {
    text-align: center;
    font-size: 0.75rem;
    font-weight: 600;
    color: #0F766E;
    margin-top: 0.15rem;
}

/* Model Info Rows */
.kv-row {
    display: flex;
    justify-content: space-between;
    gap: 0.75rem;
    padding: 0.28rem 0;
    font-size: 0.82rem;
    border-bottom: 1px dashed #E2E8F0;
}

.kv-row:last-child {
    border-bottom: none;
}

.kv-key {
    color: #475569;
    font-weight: 600;
}

.kv-val {
    color: #0B2545;
    font-weight: 700;
    text-align: right;
}

/* Machine Learning Model Overview */
.model-overview-grid {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    column-gap: 0.75rem;
    row-gap: 0;
}

.model-detail {
    display: grid;
    grid-template-columns: 28px minmax(0, 1fr);
    align-items: start;
    gap: 0.55rem;
    min-width: 0;
    padding: 0.38rem 0;
}

.model-detail:nth-child(odd) {
    border-right: 1px solid #E2E8F0;
    padding-right: 0.75rem;
}

.model-detail:nth-child(even) {
    padding-left: 0.15rem;
}

.model-detail:nth-child(-n+2) {
    border-bottom: 1px solid #E2E8F0;
    padding-bottom: 0.48rem;
}

.model-detail:nth-child(n+3) {
    padding-top: 0.48rem;
}

.model-detail-icon {
    width: 28px;
    height: 28px;
    border-radius: 8px;
    background: #E6F7F5;
    color: #0D9488;
    display: inline-flex;
    align-items: center;
    justify-content: center;
}

.model-detail-icon svg {
    width: 14px;
    height: 14px;
}

.model-detail-copy {
    min-width: 0;
}

.model-detail-label {
    display: block;
    color: #64748B;
    font-size: 0.68rem;
    font-weight: 700;
    line-height: 1.2;
    margin-bottom: 0.18rem;
}

.model-detail-value {
    display: block;
    color: #0B2545;
    font-size: 0.76rem;
    font-weight: 700;
    line-height: 1.32;
}

/* All 13 Attributes Summary Grid & Expander */
[data-testid="stExpander"] {
    background: #F8FAFC !important;
    border: 1px solid #E2E8F0 !important;
    border-radius: 12px !important;
    margin-top: 0.75rem !important;
}

[data-testid="stExpander"] summary {
    color: #0F766E !important;
    font-size: 0.82rem !important;
    font-weight: 600 !important;
}

[data-testid="stExpander"] summary svg {
    color: #0F766E !important;
    fill: #0F766E !important;
}

.all-attrs-grid {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 0.85rem;
    padding: 0.25rem 0 0.15rem 0;
}

.attr-group-box {
    background: #F8FAFC;
    border: 1px solid #E2E8F0;
    border-radius: 12px;
    padding: 0.8rem 0.95rem;
}

.attr-group-title {
    font-size: 0.83rem;
    font-weight: 700;
    color: #0F766E;
    margin: 0 0 0.45rem 0;
    padding-bottom: 0.35rem;
    border-bottom: 1px solid #E2E8F0;
}

.attr-line {
    display: flex;
    justify-content: space-between;
    gap: 0.5rem;
    font-size: 0.79rem;
    padding: 0.24rem 0;
    border-bottom: 1px dashed #E2E8F0;
}

.attr-line:last-child {
    border-bottom: none;
}

.attr-k {
    color: #475569;
}

.attr-v {
    color: #0B2545;
    font-weight: 700;
    text-align: right;
}

/* Secondary Section Cards (Model Performance & About) */
[class*="st-key-info_card"] {
    background: #FFFFFF !important;
    border: 1px solid #DDE6EE !important;
    border-radius: 16px !important;
    padding: 1.2rem 1.45rem !important;
    box-shadow: 0 4px 16px rgba(11, 37, 69, 0.05) !important;
    margin-top: 0.85rem !important;
}

.footer-watermark-wrap {
    position: relative;
    margin: 0.55rem 0 0.35rem 0;
    display: flex;
    align-items: center;
    justify-content: center;
}

.ecg-watermark-svg {
    position: absolute;
    left: 0;
    right: 0;
    width: 100%;
    height: 60px;
    pointer-events: none;
    z-index: 0;
}

.footer-disclaimer {
    position: relative;
    z-index: 1;
    background: rgba(248, 250, 252, 0.96);
    border: 1px solid #DCE6EE;
    border-radius: 999px;
    padding: 0.6rem 1.3rem;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    gap: 0.55rem;
    color: #334155;
    font-size: 0.83rem;
    font-weight: 500;
    max-width: 920px;
    text-align: center;
    box-shadow: 0 3px 12px rgba(11, 37, 69, 0.04);
}

.footer-disclaimer svg {
    color: #0D9488;
    flex: 0 0 auto;
}

.about-grid {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 0.9rem;
    margin-top: 0.55rem;
}

.about-card {
    background: #F8FAFC;
    border: 1px solid #E2E8F0;
    border-radius: 12px;
    padding: 0.9rem 1rem;
}

.about-title {
    font-size: 0.88rem;
    font-weight: 700;
    color: #0B2545;
    margin: 0 0 0.35rem 0;
}

.about-text {
    font-size: 0.8rem;
    color: #475569;
    line-height: 1.48;
    margin: 0;
}

/* Responsive Breakpoints */
@media (max-width: 1024px) {
    [data-testid="stVerticalBlock"][class*="st-key-assessment_grid"] {
        grid-template-columns: repeat(2, minmax(0, 1fr)) !important;
        gap: 1rem !important;
    }
    .hero-body {
        grid-template-columns: 1fr;
    }
    .hero-right {
        justify-content: flex-start;
    }
    .all-attrs-grid,
    .about-grid {
        grid-template-columns: 1fr;
    }
}

@media (max-width: 680px) {
    [data-testid="stVerticalBlock"][class*="st-key-assessment_grid"] {
        grid-template-columns: 1fr !important;
        gap: 0.9rem !important;
    }
}

@media (max-width: 768px) {
    [data-testid="stMainBlockContainer"],
    .block-container {
        padding-left: 0.85rem !important;
        padding-right: 0.85rem !important;
    }
    .hero-shell {
        margin-bottom: 0.75rem;
        padding-bottom: 0.75rem;
    }
    .hero-topbar,
    .hero-body {
        padding-left: 1rem;
        padding-right: 1rem;
    }
    .hero-left {
        flex-direction: column;
        align-items: flex-start;
    }
    .mini-chips-row {
        grid-template-columns: 1fr;
    }
    .model-overview-grid {
        grid-template-columns: 1fr;
    }
    .model-detail:nth-child(odd) {
        border-right: none;
        padding-right: 0;
    }
    .model-detail:nth-child(even) {
        padding-left: 0;
    }
    .model-detail:nth-child(-n+2) {
        border-bottom: none;
        padding-bottom: 0.38rem;
    }
    .model-detail:nth-child(n+3) {
        padding-top: 0.38rem;
    }
    .model-detail:not(:last-child) {
        border-bottom: 1px solid #E2E8F0;
    }
    .footer-disclaimer {
        border-radius: 12px;
        text-align: left;
    }
    .svm-compare-split {
        grid-template-columns: minmax(0, 1fr) minmax(0, 0.9fr);
        gap: 0.75rem;
        padding: 0.95rem 0.85rem;
        min-height: auto;
    }
    .svm-accuracy-value {
        font-size: 1.5rem;
    }
    .svm-bar-track,
    .svm-compare-split--wide .svm-bar-track {
        height: 42px;
    }
}
</style>
"""

render_html(APP_CSS)

# -----------------------------------------------------------------------------
# 7. Helper Functions (Inputs, Accuracy Chart, Vector PDF Generator)
# -----------------------------------------------------------------------------


def render_field_input(col_name: str, input_store: dict) -> None:
    meta = FIELD_META[col_name]
    label_html = html.escape(meta["label"])
    desc_html = html.escape(meta["description"])

    render_html(
        f"""
        <div id="field-anchor-{col_name}" class="field-meta" title="{desc_html}">
            <span class="field-label-text">{label_html}<span class="field-req">*</span></span>
            <span class="field-hint">{desc_html}</span>
        </div>
        """
    )

    if meta["type"] == "select":
        label_map = meta["labels"]
        input_store[col_name] = st.selectbox(
            meta["label"],
            options=meta["options"],
            index=None,
            format_func=lambda val, m=label_map: m.get(val, str(val)),
            placeholder=meta["placeholder"],
            key=f"input_{col_name}",
            label_visibility="collapsed",
        )
    elif meta["type"] == "int":
        input_store[col_name] = st.number_input(
            meta["label"],
            value=None,
            placeholder=meta["placeholder"],
            step=1,
            key=f"input_{col_name}",
            label_visibility="collapsed",
        )
    else:
        input_store[col_name] = st.number_input(
            meta["label"],
            value=None,
            placeholder=meta["placeholder"],
            step=0.1,
            format="%.1f",
            key=f"input_{col_name}",
            label_visibility="collapsed",
        )

    if col_name in st.session_state["field_errors"]:
        err_msg = html.escape(st.session_state["field_errors"][col_name])
        render_html(
            f"""
            <div class="field-error-msg">
                {ICON_ERROR}
                <span>{err_msg}</span>
            </div>
            """
        )


def build_accuracy_chart(compact: bool = False) -> alt.Chart:
    """Build light-themed Altair bar chart displaying only the best-performing SVM model."""
    perf_df = pd.DataFrame(EVALUATION_BENCHMARKS)
    perf_df["Label"] = perf_df["Accuracy"].map(lambda v: f"{v:.2f}%")
    perf_df["Display"] = (
        perf_df["CompactLabel"]
        if compact
        else perf_df["Model"]
    )
    sort_order = perf_df["Display"].tolist()

    x_axis_kwargs = dict(
        title=None,
        labelAngle=0,
        labelColor="#0B2545",
        labelFontSize=11 if compact else 12,
        labelFontWeight="bold",
        tickColor="#CBD5E1",
        domainColor="#CBD5E1",
        labelPadding=6,
    )
    if compact:
        x_axis_kwargs["labelExpr"] = "split(datum.label, '|')"
    x_axis = alt.Axis(**x_axis_kwargs)

    bars = (
        alt.Chart(perf_df)
        .mark_bar(cornerRadiusTopLeft=8, cornerRadiusTopRight=8, size=64 if compact else 80)
        .encode(
            x=alt.X(
                "Display:N",
                sort=sort_order,
                axis=x_axis,
            ),
            y=alt.Y(
                "Accuracy:Q",
                scale=alt.Scale(domain=[0, 102]),
                axis=None
                if compact
                else alt.Axis(
                    title="Accuracy (%)",
                    titleColor="#334155",
                    titleFontSize=12,
                    labelColor="#475569",
                    gridColor="#E2E8F0",
                    domainColor="#CBD5E1",
                ),
            ),
            color=alt.Color("Color:N", scale=None, legend=None),
            tooltip=[
                alt.Tooltip("Model:N", title="Algorithm"),
                alt.Tooltip("Accuracy:Q", title="Accuracy (%)", format=".2f"),
                alt.Tooltip("Role:N", title="Status"),
            ],
        )
    )

    labels = bars.mark_text(
        align="center",
        baseline="bottom",
        dy=-6,
        fontSize=13 if compact else 14,
        fontWeight="bold",
        color="#0B2545",
    ).encode(text="Label:N")

    return (
        (bars + labels)
        .properties(height=168 if compact else 240)
        .configure(background="#F8FAFC" if compact else "#FFFFFF")
        .configure_view(stroke=None, fill="#F8FAFC" if compact else "#FFFFFF")
    )


def generate_pdf_report(
    prediction_val: int,
    submitted_inputs: dict,
    generated_at: str,
) -> bytes:
    """Generate a clean vector PDF clinical demonstration report using matplotlib."""
    buf = io.BytesIO()

    with PdfPages(buf) as pdf:
        fig = plt.figure(figsize=(8.27, 11.69), dpi=150)
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")
        fig.patch.set_facecolor("#FFFFFF")

        header_box = FancyBboxPatch(
            (0.05, 0.875),
            0.90,
            0.09,
            boxstyle="round,pad=0.008,rounding_size=0.015",
            facecolor="#0B2545",
            edgecolor="none",
        )
        ax.add_patch(header_box)
        ax.text(
            0.075,
            0.935,
            "CAD Prediction System",
            color="#FFFFFF",
            fontsize=18,
            fontweight="bold",
            va="center",
        )
        ax.text(
            0.075,
            0.903,
            "Coronary Artery Disease Prediction Using Machine Learning",
            color="#5EEAD4",
            fontsize=10.5,
            fontweight="bold",
            va="center",
        )
        ax.text(
            0.925,
            0.935,
            f"Generated: {generated_at}",
            color="#CBD5E1",
            fontsize=8.5,
            ha="right",
            va="center",
        )
        ax.text(
            0.925,
            0.903,
            "Educational Demonstration Report",
            color="#99F6E4",
            fontsize=8.5,
            ha="right",
            va="center",
        )

        is_cad = prediction_val == 1
        outcome_bg = "#FEF2F2" if is_cad else "#ECFDF5"
        outcome_edge = "#FCA5A5" if is_cad else "#6EE7B7"
        outcome_fg = "#991B1B" if is_cad else "#065F46"
        outcome_label = "1 - CAD" if is_cad else "0 - No CAD"
        outcome_desc = (
            "Elevated likelihood of Coronary Artery Disease detected by SVM."
            if is_cad
            else "Low likelihood of Coronary Artery Disease."
        )

        res_box = FancyBboxPatch(
            (0.05, 0.765),
            0.90,
            0.088,
            boxstyle="round,pad=0.006,rounding_size=0.012",
            facecolor=outcome_bg,
            edgecolor=outcome_edge,
            linewidth=1.5,
        )
        ax.add_patch(res_box)
        ax.text(
            0.075,
            0.832,
            "PREDICTION RESULT",
            color=outcome_fg,
            fontsize=8.5,
            fontweight="bold",
            va="center",
        )
        ax.text(
            0.075,
            0.802,
            outcome_label,
            color=outcome_fg,
            fontsize=17,
            fontweight="bold",
            va="center",
        )
        ax.text(
            0.075,
            0.777,
            outcome_desc,
            color=outcome_fg,
            fontsize=9.2,
            va="center",
        )

        info_box = FancyBboxPatch(
            (0.05, 0.675),
            0.90,
            0.07,
            boxstyle="round,pad=0.004,rounding_size=0.01",
            facecolor="#F8FAFC",
            edgecolor="#CBD5E1",
            linewidth=1.0,
        )
        ax.add_patch(info_box)
        ax.text(
            0.07,
            0.728,
            "MODEL INFORMATION",
            color="#0B2545",
            fontsize=9,
            fontweight="bold",
            va="center",
        )
        ax.text(
            0.07,
            0.704,
            "Algorithm: Support Vector Machine (SVM)   |   Input Features: 13",
            color="#334155",
            fontsize=8.8,
            va="center",
        )
        ax.text(
            0.07,
            0.685,
            "Classification: Binary Classification   |   Output Classes: 0 - No CAD, 1 - CAD",
            color="#334155",
            fontsize=8.8,
            va="center",
        )

        ax.text(
            0.05,
            0.642,
            "SUBMITTED PATIENT CLINICAL ATTRIBUTES (13 FEATURES)",
            color="#0B2545",
            fontsize=10,
            fontweight="bold",
            va="center",
        )

        y_pos = 0.615
        row_h = 0.032

        for group_name, cols in GROUP_FIELDS:
            grp_bar = FancyBboxPatch(
                (0.05, y_pos - 0.011),
                0.90,
                0.025,
                boxstyle="round,pad=0.002,rounding_size=0.005",
                facecolor="#E6F4F1",
                edgecolor="#99F6E4",
                linewidth=0.8,
            )
            ax.add_patch(grp_bar)
            ax.text(
                0.065,
                y_pos + 0.001,
                group_name.upper(),
                color="#0F766E",
                fontsize=8.5,
                fontweight="bold",
                va="center",
            )
            y_pos -= 0.028

            for idx, col in enumerate(cols):
                row_bg = "#FFFFFF" if idx % 2 == 0 else "#F8FAFC"
                row_rect = FancyBboxPatch(
                    (0.05, y_pos - 0.012),
                    0.90,
                    0.026,
                    boxstyle="square,pad=0",
                    facecolor=row_bg,
                    edgecolor="#E2E8F0",
                    linewidth=0.6,
                )
                ax.add_patch(row_rect)
                ax.text(
                    0.068,
                    y_pos,
                    FIELD_META[col]["label"],
                    color="#334155",
                    fontsize=8.8,
                    va="center",
                )
                ax.text(
                    0.932,
                    y_pos,
                    format_submitted_value(col, submitted_inputs.get(col)),
                    color="#0B2545",
                    fontsize=8.8,
                    fontweight="bold",
                    ha="right",
                    va="center",
                )
                y_pos -= row_h

            y_pos -= 0.01

        disc_box = FancyBboxPatch(
            (0.05, 0.045),
            0.90,
            0.065,
            boxstyle="round,pad=0.005,rounding_size=0.01",
            facecolor="#F8FAFC",
            edgecolor="#0D9488",
            linewidth=1.1,
        )
        ax.add_patch(disc_box)
        ax.text(
            0.07,
            0.090,
            "EDUCATIONAL DISCLAIMER",
            color="#0B2545",
            fontsize=8.5,
            fontweight="bold",
            va="center",
        )
        ax.text(
            0.07,
            0.064,
            "This application is an educational machine-learning mini-project. Its predictions are\n"
            "intended for demonstration purposes only and do not constitute medical advice or a clinical diagnosis.",
            color="#475569",
            fontsize=8.2,
            va="center",
        )

        pdf.savefig(fig, facecolor="#FFFFFF")
        plt.close(fig)

    return buf.getvalue()


# -----------------------------------------------------------------------------
# 8. Integrated Top Navbar & Dark-Navy / Teal ECG Hero Banner
# -----------------------------------------------------------------------------

render_html(
    f"""
    <div id="nav-home" class="section-anchor"></div>
    <div class="hero-shell">
        <div class="hero-topbar">
            <div class="topbar-left">
                <a href="#nav-home" class="brand-link">
                    {ICON_NAV_HEART}
                    <span>CAD Prediction System</span>
                </a>
                <nav class="nav-pills" aria-label="Dashboard Navigation">
                    <a href="#nav-assessment" class="nav-pill-active">Predict</a>
                    <a href="#nav-performance" class="nav-pill-link">Model Performance</a>
                    <a href="#nav-about" class="nav-pill-link">About</a>
                    <a href="#nav-disclaimer" class="nav-info-dot" title="Educational Disclaimer">{ICON_INFO}</a>
                </nav>
            </div>
            <div class="topbar-right">
                <span class="tech-badge">{ICON_HEART_PULSE}<span>ML Health Tech</span></span>
            </div>
        </div>
        <div class="hero-body">
            <div class="hero-left">
                <div class="hero-icon-col">{ICON_HERO_HEART_BADGE}</div>
                <div class="hero-text-col">
                    <h1 class="hero-heading">
                        Coronary Artery Disease <span class="hero-heading-light">Prediction</span><br/>
                        <span class="hero-heading-light">Using Machine Learning</span>
                    </h1>
                    <p class="hero-intro">
                        Enter patient details below to assess the likelihood of Coronary Artery Disease (CAD)
                        using our trained Support Vector Machine model.
                    </p>
                </div>
            </div>
            <div class="hero-right">
                {ICON_HERO_ECG_HEART}
            </div>
        </div>
    </div>
    """
)

# -----------------------------------------------------------------------------
# 9. Patient Clinical Assessment Card (3-Column Equal CSS Grid + Action Buttons)
# -----------------------------------------------------------------------------

render_html('<div id="nav-assessment" class="section-anchor"></div>')

if st.session_state["field_errors"]:
    error_count = len(st.session_state["field_errors"])
    render_html(
        f"""
        <div class="validation-summary">
            {ICON_ERROR}
            <span>Please complete or correct {error_count} highlighted {"field" if error_count == 1 else "fields"} below before predicting.</span>
        </div>
        """
    )

input_data = {}

with st.form("prediction_form", border=False):
    with st.container(border=True, key="patient_card"):
        with st.container(border=False, key="assessment_grid"):
            # Section 1: Personal Information (2 features)
            with st.container(border=True, key="section_personal"):
                render_html(
                    f"""
                    <div class="col-group-head">
                        <span class="col-group-icon">{ICON_USER}</span>
                        <h3 class="col-group-title">Personal Information</h3>
                    </div>
                    """
                )
                render_field_input("age", input_data)
                render_field_input("sex", input_data)

            # Section 2: Clinical Measurements (5 features)
            with st.container(border=True, key="section_clinical"):
                render_html(
                    f"""
                    <div class="col-group-head">
                        <span class="col-group-icon">{ICON_STETHOSCOPE}</span>
                        <h3 class="col-group-title">Clinical Measurements</h3>
                    </div>
                    """
                )
                render_field_input("cp", input_data)
                render_field_input("trestbps", input_data)
                render_field_input("chol", input_data)
                render_field_input("fbs", input_data)
                render_field_input("thalch", input_data)

            # Section 3: Heart Examination Results (6 features)
            with st.container(border=True, key="section_heart"):
                render_html(
                    f"""
                    <div class="col-group-head">
                        <span class="col-group-icon">{ICON_HEART_PULSE}</span>
                        <h3 class="col-group-title">Heart Examination Results</h3>
                    </div>
                    """
                )
                render_field_input("restecg", input_data)
                render_field_input("exang", input_data)
                render_field_input("oldpeak", input_data)
                render_field_input("slope", input_data)
                render_field_input("ca", input_data)
                render_field_input("thal", input_data)

    # Centered Predict & Reset / Clear Buttons (straddling bottom edge of card)
    with st.container(key="form_actions_row"):
        _, btn_col1, btn_col2, _ = st.columns([1.35, 1.05, 1.05, 1.35], gap="medium")
        with btn_col1:
            predict_clicked = st.form_submit_button(
                "Predict",
                type="primary",
                icon=":material/bar_chart:",
                width="stretch",
            )
        with btn_col2:
            reset_clicked = st.form_submit_button(
                "Reset / Clear",
                type="secondary",
                icon=":material/refresh:",
                width="stretch",
            )

# -----------------------------------------------------------------------------
# 10. Validation, Model Inference & Reset Logic (Preserved Functionality)
# -----------------------------------------------------------------------------

if reset_clicked:
    st.session_state["_do_reset"] = True
    st.rerun()

if predict_clicked:
    errors = {}

    for col in VISUAL_FIELD_ORDER:
        if input_data.get(col) is None:
            errors[col] = "This field is required."

    age_val = input_data.get("age")
    if age_val is not None and (age_val < 1 or age_val > 120):
        errors["age"] = "Please enter an appropriate age between 1 and 120."

    if errors:
        st.session_state["field_errors"] = errors
        st.session_state["prediction"] = None
        st.session_state["submitted_inputs"] = None
        st.session_state["prediction_timestamp"] = None
        st.session_state["just_predicted"] = False
        st.session_state["first_invalid"] = next(
            col for col in VISUAL_FIELD_ORDER if col in errors
        )
        st.session_state["scroll_nonce"] += 1
        st.rerun()
    else:
        st.session_state["field_errors"] = {}
        st.session_state["first_invalid"] = None

        ordered_payload = {col: input_data[col] for col in FEATURE_COLUMNS}
        input_df = pd.DataFrame([ordered_payload], columns=FEATURE_COLUMNS)

        prediction = model.predict(input_df)[0]
        st.session_state["prediction"] = int(prediction)
        st.session_state["submitted_inputs"] = ordered_payload
        st.session_state["prediction_timestamp"] = datetime.now().strftime(
            "%Y-%m-%d %H:%M:%S"
        )
        st.session_state["just_predicted"] = True
        st.session_state["scroll_nonce"] += 1
        st.rerun()

# -----------------------------------------------------------------------------
# 11. Auto-Scroll to First Invalid Field
# -----------------------------------------------------------------------------

if st.session_state["first_invalid"] is not None:
    target_col = st.session_state["first_invalid"]
    nonce = st.session_state["scroll_nonce"]
    st.session_state["first_invalid"] = None

    st.iframe(
        f"""
        <!-- scroll-invalid-{nonce} -->
        <script>
        (function() {{
            const targetId = {json.dumps(f"field-anchor-{target_col}")};
            setTimeout(function() {{
                const doc = window.parent.document;
                const el = doc.getElementById(targetId);
                if (el) {{
                    el.scrollIntoView({{ behavior: "smooth", block: "center" }});
                }}
            }}, 80);
        }})();
        </script>
        """,
        height=1,
    )

# -----------------------------------------------------------------------------
# 12. Prediction Report Bento Dashboard (Matches Reference Layout)
# -----------------------------------------------------------------------------

render_html('<div id="nav-results" class="section-anchor"></div>')

has_result = (
    st.session_state["prediction"] is not None
    and st.session_state["submitted_inputs"] is not None
)

with st.container(border=True, key="report_shell"):
    status_badge = (
        f'<span class="status-pill-completed">{ICON_CHECK_BADGE}<span>Completed</span></span>'
        if has_result
        else '<span class="status-pill-pending">Awaiting Assessment</span>'
    )
    render_html(
        f"""
        <div class="report-header-bar">
            <div class="report-header-left">{ICON_REPORT}<span>Prediction Report</span></div>
            {status_badge}
        </div>
        """
    )

    if has_result:
        pred_val = st.session_state["prediction"]
        submitted = st.session_state["submitted_inputs"]
        gen_time = st.session_state["prediction_timestamp"] or datetime.now().strftime(
            "%Y-%m-%d %H:%M:%S"
        )

        if pred_val == 0:
            box_mod = "outcome-box--negative"
            circ_mod = "outcome-circle--negative"
            title_mod = "outcome-title--negative"
            sub_mod = "outcome-sub--negative"
            icon_lg = ICON_CHECK_CIRCLE_LG
            result_label = "0 - No CAD"
            result_sub = "Low likelihood of Coronary Artery Disease"
        else:
            box_mod = "outcome-box--positive"
            circ_mod = "outcome-circle--positive"
            title_mod = "outcome-title--positive"
            sub_mod = "outcome-sub--positive"
            icon_lg = ICON_ALERT_TRIANGLE_LG
            result_label = "1 - CAD"
            result_sub = "Elevated likelihood of Coronary Artery Disease"

        with st.container(key="report_body"):
            # Reference Bento Grid: Left 2x2 Cards | Right Side-by-Side Model Accuracy Section
            left_bento, right_bento = st.columns([1.85, 1.15], gap="medium")

            with left_bento:
                bento_outcome, bento_summary = st.columns(
                    [0.92, 1.03], gap="medium"
                )

                with bento_outcome:
                    render_html(
                        f"""
                        <div class="outcome-box {box_mod}">
                            <div class="outcome-top-row">
                                <div class="outcome-circle {circ_mod}">{icon_lg}</div>
                                <div class="outcome-title {title_mod}">{result_label}</div>
                            </div>
                            <p class="outcome-sub {sub_mod}">{result_sub}</p>
                        </div>
                        """
                    )

                with bento_summary:
                    age_disp = html.escape(format_submitted_value("age", submitted.get("age")))
                    sex_disp = html.escape(format_submitted_value("sex", submitted.get("sex")))
                    chol_disp = html.escape(
                        format_submitted_value("chol", submitted.get("chol"))
                    )
                    render_html(
                        f"""
                        <div class="subpanel-box">
                            <div class="subpanel-head">{ICON_USER}<span>Patient Input Summary</span></div>
                            <div class="mini-chips-row">
                                <div class="mini-chip">
                                    <span class="mini-chip-icon">{ICON_CALENDAR}</span>
                                    <div style="min-width: 0;">
                                        <div class="mini-chip-label">Age</div>
                                        <div class="mini-chip-val">{age_disp}</div>
                                    </div>
                                </div>
                                <div class="mini-chip">
                                    <span class="mini-chip-icon">{ICON_USER}</span>
                                    <div style="min-width: 0;">
                                        <div class="mini-chip-label">Sex</div>
                                        <div class="mini-chip-val">{sex_disp}</div>
                                    </div>
                                </div>
                                <div class="mini-chip">
                                    <span class="mini-chip-icon">{ICON_DROPLET}</span>
                                    <div style="min-width: 0;">
                                        <div class="mini-chip-label">Cholesterol</div>
                                        <div class="mini-chip-val">{chol_disp}</div>
                                    </div>
                                </div>
                            </div>
                            <div class="more-attr-note">+ 10 more attributes below</div>
                        </div>
                        """
                    )

                render_html('<div style="height: 0.65rem;"></div>')

                bento_info, bento_workflow = st.columns(
                    [0.92, 1.03], gap="medium"
                )

                with bento_info:
                    render_html(
                        f"""
                        <div class="subpanel-box subpanel-box--compact">
                            <div class="subpanel-head">{ICON_SETTINGS}<span>Model Information</span></div>
                            <div>
                                <div class="kv-row"><span class="kv-key">Model Used</span><span class="kv-val">Support Vector Machine (SVM)</span></div>
                                <div class="kv-row"><span class="kv-key">Input Features</span><span class="kv-val">13</span></div>
                                <div class="kv-row"><span class="kv-key">Classification</span><span class="kv-val">Binary (0 - No CAD, 1 - CAD)</span></div>
                            </div>
                        </div>
                        """
                    )

                with bento_workflow:
                    render_html(
                        f"""
                        <div class="subpanel-box subpanel-box--compact">
                            <div class="subpanel-head">{ICON_WORKFLOW}<span>Machine Learning Model Overview</span></div>
                            <div class="model-overview-grid">
                                <div class="model-detail">
                                    <span class="model-detail-icon">{ICON_SETTINGS}</span>
                                    <span class="model-detail-copy">
                                        <span class="model-detail-label">Selected Algorithm</span>
                                        <span class="model-detail-value">Support Vector Machine (SVM)</span>
                                    </span>
                                </div>
                                <div class="model-detail">
                                    <span class="model-detail-icon">{ICON_HEART_PULSE}</span>
                                    <span class="model-detail-copy">
                                        <span class="model-detail-label">Function</span>
                                        <span class="model-detail-value">Analyses patient input features to predict CAD.</span>
                                    </span>
                                </div>
                                <div class="model-detail">
                                    <span class="model-detail-icon">{ICON_CHECK_BADGE}</span>
                                    <span class="model-detail-copy">
                                        <span class="model-detail-label">Classification</span>
                                        <span class="model-detail-value">No CAD / CAD</span>
                                    </span>
                                </div>
                                <div class="model-detail">
                                    <span class="model-detail-icon">{ICON_REPORT}</span>
                                    <span class="model-detail-copy">
                                        <span class="model-detail-label">Model Selection</span>
                                        <span class="model-detail-value">Highest test accuracy among four evaluated algorithms.</span>
                                    </span>
                                </div>
                            </div>
                        </div>
                        """
                    )

            with right_bento:
                with st.container(key="bento_chart_card"):
                    render_html(
                        f"""
                        <div class="subpanel-head" style="margin-bottom: 0.35rem;">{ICON_REPORT}<span>Model Accuracy</span></div>
                        <div class="svm-compare-split">
                            <div class="svm-compare-left">
                                <span class="svm-best-badge">Best Performing Model</span>
                                <div class="svm-model-name">Support Vector Machine (SVM)</div>
                                <div class="svm-accuracy-value">85.87%</div>
                            </div>
                            <div class="svm-compare-right">
                                <div class="svm-bar-block" role="img" title="Support Vector Machine (SVM): 85.87%" aria-label="Support Vector Machine (SVM) test accuracy 85.87%">
                                    <div class="svm-bar-track">
                                        <div class="svm-bar-fill"></div>
                                    </div>
                                </div>
                            </div>
                        </div>
                        """
                    )

            # All 13 Submitted Attributes Breakdown (Expandable to preserve clean Bento proportions)
            group_cards = []
            for grp_name, cols in GROUP_FIELDS:
                lines = "".join(
                    f'<div class="attr-line">'
                    f'<span class="attr-k">{html.escape(FIELD_META[c]["label"])}</span>'
                    f'<span class="attr-v">{html.escape(format_submitted_value(c, submitted.get(c)))}</span>'
                    f"</div>"
                    for c in cols
                )
                group_cards.append(
                    f'<div class="attr-group-box">'
                    f'<h4 class="attr-group-title">{html.escape(grp_name)}</h4>'
                    f"{lines}"
                    f"</div>"
                )
            with st.expander("View All 13 Submitted Clinical Attributes (+ 10 more)", expanded=False):
                render_html(f'<div class="all-attrs-grid">{"".join(group_cards)}</div>')

        if st.session_state.get("just_predicted", False):
            nonce = st.session_state["scroll_nonce"]
            st.session_state["just_predicted"] = False
            st.iframe(
                f"""
                <!-- scroll-result-{nonce} -->
                <script>
                (function() {{
                    setTimeout(function() {{
                        const doc = window.parent.document;
                        const res = doc.getElementById("nav-results");
                        if (res) {{
                            res.scrollIntoView({{ behavior: "smooth", block: "start" }});
                        }}
                    }}, 100);
                }})();
                </script>
                """,
                height=1,
            )
    else:
        with st.container(key="report_body"):
            render_html(
                """
                <div style="padding: 0.5rem 0.5rem 0 0.5rem; text-align: center;">
                    <p style="margin: 0 0 0.25rem 0; font-size: 0.98rem; font-weight: 700; color: #0B2545;">
                        Ready for Clinical Evaluation
                    </p>
                    <p style="margin: 0; font-size: 0.86rem; color: #475569;">
                        Complete all 13 mandatory fields above and click <strong>Predict</strong> to generate the
                        classification result, 13-attribute patient summary, workflow view, and downloadable PDF report.
                    </p>
                </div>
                """
            )

if has_result:
    pdf_bytes = generate_pdf_report(pred_val, submitted, gen_time)
    file_stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    with st.container(key="pdf_download_row"):
        _, dl_mid, _ = st.columns([1.3, 1.4, 1.3])
        with dl_mid:
            st.download_button(
                label="Download Detailed PDF Report",
                data=pdf_bytes,
                file_name=f"CAD_Prediction_Report_{file_stamp}.pdf",
                mime="application/pdf",
                icon=":material/download:",
                width="stretch",
            )

# -----------------------------------------------------------------------------
# 13. Educational Disclaimer Footer Strip (with Subtle ECG Watermark)
# -----------------------------------------------------------------------------

render_html(
    f"""
    <div id="nav-disclaimer" class="section-anchor"></div>
    <div class="footer-watermark-wrap">
        {ICON_ECG_WATERMARK}
        <div class="footer-disclaimer">
            {ICON_INFO}
            <span>{html.escape(EDUCATIONAL_DISCLAIMER)}</span>
        </div>
    </div>
    """
)

# -----------------------------------------------------------------------------
# 14. Model Performance & About Sections (Linked from Top Navigation)
# -----------------------------------------------------------------------------

render_html('<div id="nav-performance" class="section-anchor"></div>')
with st.container(border=True, key="info_card_performance"):
    render_html(
        f"""
        <div class="col-group-head">
            <span class="col-group-icon">{ICON_REPORT}</span>
            <h3 class="col-group-title">Model Performance — Offline Training Evaluation</h3>
        </div>
        <p style="font-size: 0.84rem; color: #475569; margin: 0 0 0.85rem 0;">
            Pre-recorded 80/20 stratified test-split evaluation from <code>load_dataset.py</code>
            (historical evaluation benchmark, not a live performance metric). Support Vector Machine (SVM)
            is saved as <code>svm_model.pkl</code>.
        </p>
        <div class="svm-compare-split svm-compare-split--wide">
            <div class="svm-compare-left">
                <span class="svm-best-badge">Best Performing Model</span>
                <div class="svm-model-name">Support Vector Machine (SVM)</div>
                <div class="svm-accuracy-value">85.87%</div>
            </div>
            <div class="svm-compare-right">
                <div class="svm-bar-block" role="img" title="Support Vector Machine (SVM): 85.87%" aria-label="Support Vector Machine (SVM) test accuracy 85.87%">
                    <div class="svm-bar-track">
                        <div class="svm-bar-fill"></div>
                    </div>
                </div>
            </div>
        </div>
        """
    )

render_html('<div id="nav-about" class="section-anchor"></div>')
with st.container(border=True, key="info_card_about"):
    render_html(
        f"""
        <div class="col-group-head">
            <span class="col-group-icon">{ICON_INFO}</span>
            <h3 class="col-group-title">About Project</h3>
        </div>
        <div class="about-grid">
            <div class="about-card">
                <h4 class="about-title">Dataset &amp; Features</h4>
                <p class="about-text">
                    Uses <code>datasets/heart.csv</code> with 13 preserved clinical features across Personal Information,
                    Clinical Measurements, and Heart Examination Results for binary CAD classification.
                </p>
            </div>
            <div class="about-card">
                <h4 class="about-title">SVM Pipeline</h4>
                <p class="about-text">
                    Loads <code>svm_model.pkl</code> directly: median numerical imputation, most-frequent categorical
                    imputation, one-hot encoding, <code>StandardScaler(with_mean=False)</code>, and RBF-kernel <code>SVC</code>.
                </p>
            </div>
            <div class="about-card">
                <h4 class="about-title">Educational Scope</h4>
                <p class="about-text">{html.escape(EDUCATIONAL_DISCLAIMER)}</p>
            </div>
        </div>
        """
    )
