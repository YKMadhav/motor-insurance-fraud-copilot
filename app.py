import google.generativeai as genai
from dotenv import load_dotenv

import os
from pathlib import Path

# Load Gemini API
load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
gemini_model = None

if GEMINI_API_KEY:
    genai.configure(api_key=GEMINI_API_KEY)
    gemini_model = genai.GenerativeModel("gemini-2.5-flash")

import joblib
import numpy as np
import streamlit as st


BASE_DIR = Path(__file__).resolve().parent

# ── 1. Page Configuration ────────────────────────────────────────────────────
st.set_page_config(
    page_title="Motor Insurance AI Copilot",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── 2. CSS Injection (Refactored for Enterprise UI/UX) ────────────────────────
_CSS = """
    /* Core Resets & Fonts */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    * { box-sizing: border-box; margin: 0; padding: 0; }

    html, body, .stApp {
        background-color: #EEF2F7 !important;
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
        color: #111827 !important;
    }
    
    #MainMenu, footer, header { visibility: hidden !important; display: none !important; }

    /* Hide Streamlit's hover toolbar/source overlay for HTML blocks. */
    [data-testid="stElementToolbar"],
    [data-testid="stElementToolbarButton"],
    .stElementToolbar {
        display: none !important;
        visibility: hidden !important;
        pointer-events: none !important;
    }
    
    .block-container { 
        padding: 0 !important; 
        max-width: 1400px !important; 
        margin: 0 auto !important;
    }

    /* Header */
    .enterprise-header {
        background-color: #020817;
        padding: 16px 32px;
        display: flex;
        align-items: center;
        justify-content: space-between;
        border-bottom: 1px solid #CBD5E1;
        margin-bottom: 24px;
        color: #FFFFFF;
    }
    .header-title-container {
        display: flex;
        align-items: center;
        gap: 12px;
    }
    .header-logo-box {
        width: 32px; height: 32px;
        background:linear-gradient(135deg,#3B82F6,#06B6D4);
        border-radius:10px;
        display: flex; align-items: center; justify-content: center;
        font-weight: 700; font-size: 16px;
    }
    .header-title {
        font-size: 1.25rem; font-weight: 700; line-height: 1.2;
    }
    .header-subtitle {
        font-size: 0.75rem; color: #9CA3AF; margin-top: 2px;
        font-weight: 400; letter-spacing: 0.02em;
    }
    .system-badge {
        border: 1px solid #22C55E;
        color: #22C55E;
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 0.7rem;
        font-weight: 600;
        letter-spacing: 0.05em;
        text-transform: uppercase;
        display: flex;
        align-items: center;
        gap: 6px;
    }
    .system-badge.demo {
        border-color: #EA580C;
        color: #EA580C;
    }
    .badge-dot {
        width: 6px; height: 6px;
        background-color: #22C55E;
        border-radius: 50%;
    }
    .system-badge.demo .badge-dot {
        background-color: #EA580C;
    }

    /* Section Typography */
    .section-title {
        font-size: 0.85rem;
        font-weight: 700;
        letter-spacing: 0.05em;
        text-transform: uppercase;
        color: #111827;
        margin-bottom: 16px;
        display: flex;
        align-items: center;
        gap: 8px;
    }

    /* Forms & Inputs Dropdown Bug Fixes */
    div[data-testid="stForm"] { border: none !important; background: transparent !important; padding: 0 !important; }
    
    .stSelectbox label, .stNumberInput label {
        font-size: 0.8rem !important;
        font-weight: 600 !important;
        color: #111827 !important;
        margin-bottom: 4px !important;
    }
    
    /* Input Container Styling */
    .stSelectbox > div > div,
    .stNumberInput > div > div,
    div[data-baseweb="select"],
    div[data-baseweb="input"] {
        border: 1px solid #CBD5E1 !important;
        border-radius: 6px !important;
        background-color: #FFFFFF !important;
        min-height: 40px !important;
    }
    
    /* Text inside inputs */
    div[data-baseweb="select"] *,
    div[data-baseweb="input"] *,
    ul[role="listbox"] *,
    li[role="option"] * {
        color: #111827 !important;
    }
    ul[role="listbox"],
    li[role="option"] {
        background-color: #FFFFFF !important;
    }
    li[role="option"]:hover,
    li[aria-selected="true"] {
        background-color: #EFF6FF !important;
    }
    input[type="number"],
    .stNumberInput input {
        background-color: #FFFFFF !important;
        color: #111827 !important;
        font-size: 0.875rem !important;
    }
    .stNumberInput button {
        background-color: #F8FAFC !important;
        border: 1px solid #CBD5E1 !important;
        color: #111827 !important;
    }
    .stNumberInput button svg {
        fill: #111827 !important;
        color: #111827 !important;
    }

    /* Keep all normal Streamlit buttons readable in every state. */
    .stButton > button,
    button[kind="secondary"],
    button[data-testid="baseButton-secondary"] {
        background-color: #FFFFFF !important;
        color: #111827 !important;
        border: 1px solid #CBD5E1 !important;
        border-radius: 6px !important;
        font-weight: 600 !important;
    }
    .stButton > button:hover,
    button[kind="secondary"]:hover,
    button[data-testid="baseButton-secondary"]:hover {
        background-color: #EFF6FF !important;
        color: #2563EB !important;
        border-color: #2563EB !important;
    }

    /* Primary Buttons */
    div[data-testid="stFormSubmitButton"] > button,
    button.primary-action {
        background-color: #2563EB !important;
        color: #FFFFFF !important;
        border: none !important;
        border-radius: 6px !important;
        font-weight: 600 !important;
        font-size: 0.875rem !important;
        height: 44px !important;
        width: 100% !important;
        transition: background-color 0.2s ease !important;
    }
    div[data-testid="stFormSubmitButton"] > button:hover,
    button.primary-action:hover {
        background-color: #2563EB !important;
    }

    /* Secondary Buttons (Reports) */
    .report-btn > button {
        background-color: #FFFFFF !important;
        color: #2563EB !important;
        border: 1px solid #2563EB !important;
        border-radius: 6px !important;
        font-weight: 600 !important;
        font-size: 0.875rem !important;
        height: 44px !important;
        transition: all 0.2s ease !important;
    }
    .report-btn > button:hover {
        background-color: #F4F7FB !important;
        border-color: #2563EB !important;
        color: #2563EB !important;
    }

    /* Layout Containers */
    .panel-container {
        background: #FFFFFF;
        border: 1px solid #CBD5E1;
        border-radius: 8px;
        padding: 24px;
        margin-bottom: 24px;
    }

    /* Metric Cards */
    .metric-grid {
        display: grid;
        grid-template-columns: repeat(3, 1fr);
        gap: 16px;
        margin-bottom: 16px;
    }
    .metric-card {
        background: #FFFFFF;
        border: 1px solid #CBD5E1;
        border-radius: 8px;
        padding: 16px;
        min-width: 0;
    }
    .metric-label {
        font-size: 0.7rem;
        font-weight: 600;
        letter-spacing: 0.05em;
        text-transform: uppercase;
        color: #64748B;
        margin-bottom: 8px;
    }
    .metric-value {
        font-size: 1.5rem;
        font-weight: 700;
        color: #111827;
        line-height: 1.2;
        overflow-wrap: anywhere;
    }
    .metric-value.safe { color: #22C55E; }
    .metric-value.warn { color: #F59E0B; }
    .metric-value.danger { color: #EF4444; }
    .metric-value.pending { color: #9CA3AF; font-size: 1.25rem; }
    .metric-sub {
        font-size: 0.75rem;
        color: #64748B;
        margin-top: 4px;
        overflow-wrap: anywhere;
    }

    /* Dark Fraud Card */
    .fraud-card-dark {
        background-color: #111827;
        border-radius: 8px;
        padding: 24px;
        margin-bottom: 16px;
        color: #FFFFFF;
    }
    .fraud-card-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-bottom: 16px;
    }
    .fraud-card-title {
        font-size: 0.75rem;
        font-weight: 600;
        letter-spacing: 0.05em;
        text-transform: uppercase;
        color: #9CA3AF;
    }
    .fraud-badge {
        padding: 4px 12px;
        border-radius: 4px;
        font-size: 0.75rem;
        font-weight: 600;
        text-transform: uppercase;
    }
    .fraud-badge.safe { background-color: rgba(22, 163, 74, 0.2); color: #4ADE80; }
    .fraud-badge.warn { background-color: rgba(234, 88, 12, 0.2); color: #FDBA74; }
    .fraud-badge.danger { background-color: rgba(220, 38, 38, 0.2); color: #F87171; }
    .fraud-score-display {
        display: flex;
        align-items: baseline;
        gap: 8px;
    }
    .fraud-score-val {
        font-size: 3.5rem;
        font-weight: 700;
        line-height: 1;
    }
    .fraud-score-max {
        font-size: 1.25rem;
        color: #64748B;
        font-weight: 500;
    }
    .fraud-bar-container {
        height: 6px;
        background-color: #334155;
        border-radius: 3px;
        margin-top: 24px;
        position: relative;
    }
    .fraud-bar-fill {
        height: 100%;
        border-radius: 3px;
        background:linear-gradient(
        90deg,
        #22C55E 0%,
        #84CC16 25%,
        #EAB308 50%,
        #F97316 75%,
        #EF4444 100%
        );
        position: absolute;
        left: 0;
        top: 0;
    }
    .fraud-bar-indicator {
        position: absolute;
        width: 4px;
        height: 14px;
        background-color: #FFFFFF;
        top: -4px;
        border-radius: 2px;
        transform: translateX(-50%);
    }

    /* Chatbot Styling (ChatGPT Style) */
    .chat-container {
        background: #FFFFFF;
        border: 1px solid #CBD5E1;
        border-radius: 8px;
        display: flex;
        flex-direction: column;
        min-height: 280px;
    }
    .chat-header {
        padding: 16px 24px;
        border-bottom: 1px solid #CBD5E1;
        display: flex;
        justify-content: space-between;
        align-items: center;
        background-color: #F1F5F9;
        border-top-left-radius: 8px;
        border-top-right-radius: 8px;
    }
    .chat-header-title {
        font-weight: 600;
        color: #111827;
        font-size: 0.9rem;
    }
    
    /* Streamlit Chat Message Overrides */
    div[data-testid="stChatMessage"] {
        padding: 16px 24px !important;
        background-color: transparent !important;
        border-bottom: 1px solid #F1F5F9;
        gap: 16px !important;
    }
    div[data-testid="stChatMessage"]:nth-child(even) {
        background-color: #F8FAFC !important; /* Assistant background */
    }
    div[data-testid="stChatMessage"] {
        color: #111827 !important;
    }
    div[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"],
    div[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] * {
        color: #111827 !important;
        font-size: 0.9rem !important;
        line-height: 1.6 !important;
    }
    
    /* Chat Input Bar */
    div[data-testid="stChatInput"] {
        padding: 0 !important;
    }
    div[data-testid="stChatInput"] > div {
        border: 1px solid #CBD5E1 !important;
        border-radius: 8px !important;
        background-color: #FFFFFF !important;
    }
    div[data-testid="stChatInput"] textarea {
        background-color: #FFFFFF !important;
        color: #111827 !important;
        font-size: 0.9rem !important;
    }
    div[data-testid="stChatInput"] textarea::placeholder {
        color: #64748B !important;
        opacity: 1 !important;
    }
    div[data-testid="stChatInput"] button {
        background-color: #2563EB !important;
        color: #FFFFFF !important;
        border: none !important;
    }
    div[data-testid="stChatInput"] button svg {
        color: #FFFFFF !important;
        fill: #FFFFFF !important;
    }

    /* Hide Streamlit components margins */
    [data-testid="column"] { padding: 0 !important; }
    div[data-testid="stHorizontalBlock"] {
        align-items: stretch;
    }

    @media (max-width: 900px) {
        .enterprise-header {
            padding: 14px 18px;
            align-items: flex-start;
            gap: 12px;
            flex-direction: column;
        }
        .metric-grid {
            grid-template-columns: repeat(2, minmax(0, 1fr));
        }
    }

    @media (max-width: 640px) {
        .metric-grid {
            grid-template-columns: 1fr;
        }
        .panel-container,
        .fraud-card-dark,
        .metric-card {
            padding: 16px;
        }
    }
    
    /* Custom spacing classes */
    .spacer-16 { height: 16px; }
    .spacer-24 { height: 24px; }
"""

st.markdown(
    f"<style>{_CSS}</style>",
    unsafe_allow_html=True
)

# ── 3. Model + Schema Loading ────────────────────────────────────────────────
@st.cache_resource
def load_all_models():
    """
    Load all model artifacts.

    Returns:
    structured_features,
    label_encoders,
    scaler,
    iso_forest
    """

    paths = {
        "features": BASE_DIR / "models" / "feature_columns.pkl",
        "encoders": BASE_DIR / "models" / "label_encoders.pkl",
        "scaler": BASE_DIR / "models" / "scaler.pkl",
        "model": BASE_DIR / "models" / "isolation_forest.pkl",
        "normalization": BASE_DIR / "models" / "normalization.pkl",
    }

    # ------------------------------------------------------------------
    # Mock schema (used only if model files are missing)
    # ------------------------------------------------------------------
    mock_features = [
        {"name": "age", "type": "numeric", "default": 35},
        {"name": "policy_state", "type": "categorical"},
        {"name": "policy_deductible", "type": "numeric", "default": 500},
        {"name": "umbrella_limit", "type": "numeric", "default": 0},
        {"name": "insured_sex", "type": "categorical"},
        {"name": "insured_education_level", "type": "categorical"},
        {"name": "insured_occupation", "type": "categorical"},
        {"name": "incident_type", "type": "categorical"},
        {"name": "collision_type", "type": "categorical"},
        {"name": "incident_severity", "type": "categorical"},
        {"name": "authorities_contacted", "type": "categorical"},
        {"name": "number_of_vehicles_involved", "type": "numeric", "default": 1},
        {"name": "bodily_injuries", "type": "numeric", "default": 0},
        {"name": "witnesses", "type": "numeric", "default": 0},
        {"name": "vehicle_age", "type": "numeric", "default": 5},
    ]

    mock_encoders = {
        "policy_state": ["OH", "NY", "IL"],
        "insured_sex": ["MALE", "FEMALE"],
        "insured_education_level": [
            "MD",
            "PhD",
            "Associate",
            "Masters",
            "High School",
            "College",
            "JD",
        ],
        "insured_occupation": [
            "crafts",
            "armed-forces",
            "exec-managerial",
            "prof-specialty",
            "tech-support",
            "sales",
        ],
        "incident_type": [
            "Single Vehicle Collision",
            "Vehicle Theft",
            "Multi-vehicle Collision",
            "Parked Car",
        ],
        "collision_type": [
            "Side Collision",
            "Rear Collision",
            "Front Collision",
            "NA",
        ],
        "incident_severity": [
            "Major Damage",
            "Minor Damage",
            "Total Loss",
            "Trivial Damage",
        ],
        "authorities_contacted": [
            "Police",
            "Fire",
            "Ambulance",
            "Other",
            "None",
        ],
    }

    # ------------------------------------------------------------------
    # Check whether model files exist
    # ------------------------------------------------------------------
    if not all(os.path.exists(p) for p in paths.values()):
        st.warning("Model files not found. Running in Demo Mode.")
        return mock_features, mock_encoders, None, None, {}, {}

    # ------------------------------------------------------------------
    # Load trained models
    # ------------------------------------------------------------------
    try:

        feature_cols = joblib.load(paths["features"])
        label_encoders = joblib.load(paths["encoders"])
        scaler = joblib.load(paths["scaler"])
        iso_forest = joblib.load(paths["model"])
        normalization = joblib.load(paths["normalization"])

        print("\n" + "=" * 60)
        print("MODEL STATUS")
        print("=" * 60)
        print("Feature Columns :", type(feature_cols))
        print("Label Encoders  :", type(label_encoders))
        print("Scaler          :", type(scaler))
        print("IsolationForest :", type(iso_forest))
        print("=" * 60)

        structured_features = []

        for col in feature_cols:

            if col in label_encoders:

                structured_features.append(
                    {
                        "name": col,
                        "type": "categorical",
                    }
                )

            else:

                structured_features.append(
                    {
                        "name": col,
                        "type": "numeric",
                        "default": 0,
                    }
                )

        encoder_options = {
            column: list(encoder.classes_)
            for column, encoder in label_encoders.items()
        }

        print("All model assets loaded successfully.")

        return (
            structured_features,
            encoder_options,
            scaler,
            iso_forest,
            label_encoders,
            normalization,
        )

    except Exception as e:

        import traceback

        traceback.print_exc()

        st.error(f"Model loading failed:\n{e}")

        return mock_features, mock_encoders, None, None, {}, {}


# ------------------------------------------------------------------
# Load everything once
# ------------------------------------------------------------------
features, encoders, scaler, iso_model, raw_encoders, normalization = load_all_models()

models_live = (
    scaler is not None and
    iso_model is not None
)

def default_for_feature(feature, encoders):
    name = feature["name"]
    if feature["type"] == "categorical":
        options = encoders.get(name, [])
        default_value = options[0] if options else "N/A"
    else:
        default_value = feature.get("default", 0)

    return default_value

# ── 4. Inference Pipeline ────────────────────────────────────────────────────
def run_inference(
    form_inputs,
    features,
    raw_encoders,
    scaler,
    iso_model,
    normalization,
):
    """
    Preprocess inputs → scale → IsolationForest anomaly score → derived metrics.
    Returns a dict with all output values.

    NOTE: `raw_encoders` must be the dict of fitted LabelEncoder objects
    (loaded from models/label_encoders.pkl), NOT the UI-facing
    `encoder_options` dict of class-name lists used to populate the
    dropdowns. Calling .transform() on the latter is what previously
    caused every categorical feature to silently fall back to 0.
    """
    # Build raw feature vector in the correct column order
    row = []
    for feat in features:
        name = feat["name"]
        val  = form_inputs[name]

        if feat["type"] == "categorical":
            # Encode using the SAME fitted LabelEncoder used in training
            encoder = raw_encoders.get(name)
            if encoder is None:
                st.warning(f"No fitted encoder found for '{name}'; defaulting to 0.")
                encoded = 0
            else:
                try:
                    encoded = encoder.transform([val])[0]
                except ValueError:
                    # val isn't one of the classes the encoder was fitted on
                    st.warning(
                        f"Value '{val}' for '{name}' was not seen during training; "
                        f"defaulting to 0."
                    )
                    encoded = 0
            row.append(encoded)
        else:
            row.append(float(val))

    import pandas as pd

    feature_names = [f["name"] for f in features]

    X = pd.DataFrame([row], columns=feature_names)

    # Scale
    print("\n")
    print("=" * 70)
    print("INPUT TO MODEL")
    print("=" * 70)
    print(X)
    print("=" * 70)

    X_scaled = scaler.transform(X)

    print("\n")
    print("=" * 70)
    print("SCALED VALUES")
    print("=" * 70)
    print(X_scaled)
    print("=" * 70)
    
    # IsolationForest: score_samples returns negative anomaly scores
    # More negative = more anomalous (fraudulent)
    # Normalise to a 0-100 fraud risk index (higher = more suspicious)
    # score_samples range is roughly [-1, 0.2]; map to [0, 100]

    decision = iso_model.decision_function(X_scaled)[0]

    MIN_SCORE = normalization["min"]
    MAX_SCORE = normalization["max"]

    # Normalize to 0-1
    normal_score = (decision - MIN_SCORE) / (MAX_SCORE - MIN_SCORE)
    normal_score = np.clip(normal_score, 0, 1)

    # Convert to fraud score
    fraud_score = int((1 - normal_score) * 100)

    print("=" * 70)
    print("Decision :", decision)
    print("Normal   :", normal_score)
    print("Fraud    :", fraud_score)
    print("=" * 70)

    # Risk category (Emojis removed for enterprise UI)
    if fraud_score >= 70:
        risk_cat = "HIGH RISK"
        risk_color = "danger"
        alert_title = "High Fraud Probability Detected"
        alert_body  = "This claim exhibits strong anomaly signals. Recommend manual review before processing."
    elif fraud_score >= 40:
        risk_cat = "MEDIUM RISK"
        risk_color = "warn"
        alert_title = "Elevated Risk - Proceed with Caution"
        alert_body  = "Some anomalous patterns detected. Secondary verification recommended."
    else:
        risk_cat = "LOW RISK"
        risk_color = "safe"
        alert_title = "Claim Appears Legitimate"
        alert_body  = "No significant anomaly signals. Standard processing workflow recommended."

    # Derived financial estimates (heuristic formulas)
    severity_map  = {"Major Damage": 1.5, "Total Loss": 2.2, "Minor Damage": 0.7, "Trivial Damage": 0.3}
    sev_val       = form_inputs.get("incident_severity", "Minor Damage")
    sev_mult      = severity_map.get(sev_val, 1.0)
    vehicles      = float(form_inputs.get("number_of_vehicles_involved", 1))
    injuries      = float(form_inputs.get("bodily_injuries", 0))
    deductible    = float(form_inputs.get("policy_deductible", 500))
    age           = float(form_inputs.get("age", 35))

    base_claim      = 8000 * sev_mult + 3000 * injuries + 1500 * (vehicles - 1)
    estimated_claim = max(0, base_claim - deductible)

    # Premium: base + age factor + risk factor
    base_premium  = 1200
    age_factor    = max(0, (age - 25) * 15)
    risk_factor   = fraud_score * 18
    recommended_premium = int(base_premium + age_factor + risk_factor)

    # Coverage allowance (reduce for high fraud risk)
    coverage_pct = max(30, 100 - fraud_score)

    # Recommendation text
    if fraud_score >= 70:
        reco = "Escalate to SIU"
        reco_desc = f"DECLINE or ESCALATE: Anomaly score of {fraud_score}/100 exceeds the high-risk threshold. Refer to Special Investigations Unit."
    elif fraud_score >= 40:
        reco = "Manual Review"
        reco_desc = f"REVIEW REQUIRED: Moderate anomaly score ({fraud_score}/100). Recommend requesting additional documentation. Payout capped at {coverage_pct}%."
    else:
        reco = "Approve Claim"
        reco_desc = f"APPROVE with standard terms: Low anomaly score ({fraud_score}/100). Claim value of ${estimated_claim:,.0f} is within expected range."

    return {
        "fraud_score":         fraud_score,
        "risk_cat":            risk_cat,
        "risk_color":          risk_color,
        "alert_title":         alert_title,
        "alert_body":          alert_body,
        "estimated_claim":     estimated_claim,
        "recommended_premium": recommended_premium,
        "coverage_pct":        coverage_pct,
        "reco":                reco,
        "reco_desc":           reco_desc
    }


# ── 5. Session state ─────────────────────────────────────────────────────────
if "results" not in st.session_state:
    st.session_state.results = None


# ── 6. Header ────────────────────────────────────────────────────────────────
st.markdown(
    f"""
    <div class="enterprise-header">
        <div class="header-title-container">
            <div class="header-logo-box">M</div>
            <div>
                <div class="header-title">Motor Insurance AI Copilot</div>
                <div class="header-subtitle">Fraud Detection • Risk Assessment • Premium Optimization</div>
            </div>
        </div>
        <div>
            <span class="system-badge {'live' if models_live else 'demo'}">
                <span class="badge-dot"></span>
                {"Live System" if models_live else "Demo Mode"}
            </span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ── 7. Main Two-Column Layout ────────────────────────────────────────────────
# Left: Input Form (35%) | Right: Results (65%)
col_form, col_results = st.columns([1, 1.8], gap="large")

# =========================================================================
# LEFT COLUMN — Claim Entry Form
# =========================================================================
with col_form:
    st.markdown('<div class="section-title">Model Input Details</div>', unsafe_allow_html=True)
    st.markdown('<div class="panel-container" style="padding: 20px;">', unsafe_allow_html=True)

    form_inputs = {}

    with st.form("insurance_input_form"):
        # Group features into pairs for a 2-column layout
        pairs = [features[i:i+2] for i in range(0, len(features), 2)]
        
        for pair in pairs:
            c1, c2 = st.columns(2)
            
            # First item in pair
            item1 = pair[0]
            field_name1 = item1["name"]
            clean_label1 = field_name1.replace("_", " ").title()
            with c1:
                if item1["type"] == "categorical":
                    options1 = encoders.get(field_name1, ["N/A"])
                    form_inputs[field_name1] = st.selectbox(clean_label1, options=options1)
                else:
                    form_inputs[field_name1] = st.number_input(clean_label1, value=int(default_for_feature(item1, encoders)), step=1)
            
            # Second item in pair (if exists)
            if len(pair) > 1:
                item2 = pair[1]
                field_name2 = item2["name"]
                clean_label2 = field_name2.replace("_", " ").title()
                with c2:
                    if item2["type"] == "categorical":
                        options2 = encoders.get(field_name2, ["N/A"])
                        form_inputs[field_name2] = st.selectbox(clean_label2, options=options2)
                    else:
                        form_inputs[field_name2] = st.number_input(clean_label2, value=int(default_for_feature(item2, encoders)), step=1)
            else:
                with c2:
                    st.empty() # Empty placeholder to maintain grid

        st.markdown('<div class="spacer-16"></div>', unsafe_allow_html=True)
        submit_btn = st.form_submit_button("Run Full Analysis", use_container_width=True)

    st.markdown("</div>", unsafe_allow_html=True) # End panel

    # Logic execution
    if submit_btn:
        if models_live:
            with st.spinner("Running AI analysis..."):
                st.session_state.results = run_inference(
                    form_inputs,
                    features,
                    raw_encoders,
                    scaler,
                    iso_model,
                    normalization
                )
        else:
            # Demo Mode
            import random
            demo_score = random.randint(10, 90)
            st.session_state.results = {
                "fraud_score":         demo_score,
                "risk_cat":            "MEDIUM RISK" if demo_score >= 40 else "LOW RISK",
                "risk_color":          "warn" if demo_score >= 40 else "safe",
                "alert_title":         "Demo Mode Active",
                "alert_body":          "Place pkl models to enable live inference.",
                "estimated_claim":     round(demo_score * 120 + 2400, -2),
                "recommended_premium": round(demo_score * 18 + 1200, -1),
                "coverage_pct":        max(30, 100 - demo_score),
                "reco":                "Manual Review" if demo_score >= 40 else "Approve Claim",
                "reco_desc":           "Demo mode generated profile. Load real models for accurate processing."
            }

# =========================================================================
# RIGHT COLUMN — Results & Chatbot
# =========================================================================
with col_results:
    st.markdown('<div class="section-title">Analysis Results</div>', unsafe_allow_html=True)
    
    r = st.session_state.results

    # Variables for Display
    if r:
        gauge_pct   = r["fraud_score"]
        score_label = str(r["fraud_score"])
        risk_label  = r["risk_cat"]
        badge_cls   = r["risk_color"]
        desc        = r["alert_body"]
    else:
        gauge_pct   = 0
        score_label = "--"
        risk_label  = "Pending"
        badge_cls   = "safe"
        desc        = "Complete the form and run analysis to calculate the risk index."

    badge_html = f'<span class="fraud-badge {badge_cls}">{risk_label}</span>' if r else ""

    # Dark Fraud Card
    st.markdown(
        f"""
        <div class="fraud-card-dark">
            <div class="fraud-card-header">
                <span class="fraud-card-title">Fraud Risk Index</span>
                {badge_html}
            </div>
            <div class="fraud-score-display">
                <span class="fraud-score-val">{score_label}</span>
                <span class="fraud-score-max">/ 100</span>
            </div>
            <div class="fraud-bar-container">
                <div class="fraud-bar-fill" style="width: 100%;"></div>
                <div class="fraud-bar-indicator" style="left: {gauge_pct}%;"></div>
            </div>
            <div style="font-size: 0.75rem; color: #9CA3AF; margin-top: 12px; display: flex; justify-content: space-between;">
                <span>0 (Low)</span>
                <span>50 (Medium)</span>
                <span>100 (High)</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    # Metric Cards Grid (3x2)
    risk_val    = r["risk_cat"] if r else "--"
    claim_val   = f"${r['estimated_claim']:,.0f}" if r else "--"
    premium_val = f"${r['recommended_premium']:,}" if r else "--"
    cov_val     = f"{r['coverage_pct']}%" if r else "--"
    reco_val    = r["reco"] if r else "--"
    reco_sub    = r["reco_desc"] if r else "Awaiting analysis"
    risk_cls    = r["risk_color"] if r else "pending"

    st.markdown(
        f"""
        <div class="metric-grid">
            <div class="metric-card">
                <div class="metric-label">Risk Category</div>
                <div class="metric-value {risk_cls}">{risk_val}</div>
                <div class="metric-sub">Computed from anomaly model</div>
            </div>
            <div class="metric-card">
                <div class="metric-label">Recommended Premium</div>
                <div class="metric-value {'pending' if not r else ''}">{premium_val}</div>
                <div class="metric-sub">Annual, risk-adjusted</div>
            </div>
            <div class="metric-card">
                <div class="metric-label">Estimated Claim Value</div>
                <div class="metric-value {'pending' if not r else ''}">{claim_val}</div>
                <div class="metric-sub">Model projected payout</div>
            </div>
            <div class="metric-card">
                <div class="metric-label">Coverage Allowance</div>
                <div class="metric-value {'pending' if not r else ''}">{cov_val}</div>
                <div class="metric-sub">Of declared claim</div>
            </div>
            <div class="metric-card">
                <div class="metric-label">System Status</div>
                <div class="metric-value {'safe' if models_live else 'warn'}" style="font-size: 1.1rem; margin-top: 6px;">
                    {"Live System" if models_live else "Demo Mode Active"}
                </div>
                <div class="metric-sub">{"Models successfully loaded" if models_live else "Backend models not found"}</div>
            </div>
            <div class="metric-card">
                <div class="metric-label">Recommendation</div>
                <div class="metric-value" style="font-size: 1.25rem;">{reco_val}</div>
                <div class="metric-sub">{reco_sub[:30]}...</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown('<div class="spacer-24"></div>', unsafe_allow_html=True)

    # ── Chatbot Section ──────────────────────────────────────────────────────
    st.markdown('<div class="section-title">AI Insurance Copilot</div>', unsafe_allow_html=True)
    
    # Initialize Chat Session
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    # Chat Header with Clear Button
    col_chat_head, col_chat_clear = st.columns([4, 1])
    with col_chat_head:
        st.write("") # Alignment spacing
    with col_chat_clear:
        if st.button("Clear Chat", use_container_width=True):
            st.session_state.chat_history = []
            st.rerun()
            
    st.markdown('<div class="chat-container">', unsafe_allow_html=True)
    st.markdown(
        """
        <div class="chat-header">
            <span class="chat-header-title">Conversation Context</span>
            <span style="color:#64748B; font-size:0.75rem;">Powered by Gemini</span>
        </div>
        """,
        unsafe_allow_html=True
    )

    # Render History
    for role, message in st.session_state.chat_history:
        with st.chat_message(role):
            st.markdown(message)

    # Input Box
    user_question = st.chat_input("Ask a question about this analysis...")

    if user_question:
        st.session_state.chat_history.append(("user", user_question))
        with st.chat_message("user"):
            st.markdown(user_question)

        if st.session_state.results:
            res = st.session_state.results
            context = f"""
            Motor Insurance Analysis Context:
            - Fraud Score: {res['fraud_score']} / 100
            - Risk Category: {res['risk_cat']}
            - Estimated Claim: ${res['estimated_claim']}
            - Recommended Premium: ${res['recommended_premium']}
            - Coverage Allowance: {res['coverage_pct']}%
            - Recommendation: {res['reco']}
            - Details: {res['reco_desc']}

            The underwriting employee asks:
            "{user_question}"

            Act as an expert AI Insurance Copilot. Answer professionally, use proper markdown formatting, and explain the reasoning clearly based on the provided metrics. Do not use emojis.
            """
        else:
            context = f"""
            The user asked: "{user_question}"
            Politely inform them that they need to run the insurance analysis form on the left first before you can provide specific insights. Do not use emojis.
            """

        if gemini_model is None:
            answer = (
                "The AI copilot is unavailable because `GEMINI_API_KEY` is not configured. "
                "You can still run the fraud-risk analysis and generate a report."
            )
        else:
            try:
                response = gemini_model.generate_content(context)
                answer = response.text
            except Exception:
                answer = (
                    "The AI copilot could not answer right now. Check the Gemini API key "
                    "and network connection, then try again."
                )
        
        st.session_state.chat_history.append(("assistant", answer))
        with st.chat_message("assistant"):
            st.markdown(answer)

    st.markdown('</div>', unsafe_allow_html=True) # End chat container
    
    st.markdown('<div class="spacer-24"></div>', unsafe_allow_html=True)

    # ── Report Actions ───────────────────────────────────────────────────────
    col_btn1, col_btn2 = st.columns(2)

    with col_btn1:

        if st.button("Generate Report", use_container_width=True):

            if st.session_state.results is None:

                st.warning("Run an analysis first.")

            else:

                r = st.session_state.results

                report = f"""
    # MOTOR INSURANCE FRAUD REPORT

    Fraud Score : {r['fraud_score']}/100

    Risk Category : {r['risk_cat']}

    Recommendation : {r['reco']}

    Estimated Claim : ${r['estimated_claim']:,.0f}

    Recommended Premium : ${r['recommended_premium']:,.0f}

    Coverage Allowed : {r['coverage_pct']}%

    ----------------------------------------------------

    {r['reco_desc']}
    """

                st.session_state.report = report

                st.success("Report Generated Successfully.")

                st.markdown(report)
    
    with col_btn2:

        if "report" in st.session_state:

            st.download_button(

                "Download Report",

                data=st.session_state.report,

                file_name="Motor_Insurance_Report.txt",

                mime="text/plain",

                use_container_width=True

            )

        else:

            st.button(
                "Download PDF",
                disabled=True,
                use_container_width=True
            )
