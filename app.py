from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import altair as alt
import joblib
import numpy as np
import pandas as pd
import sklearn
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
MODEL_PATH = MODELS_DIR / "monthly_charges_pipeline.joblib"
METADATA_PATH = MODELS_DIR / "model_metadata.json"
PREDICTIONS_PATH = MODELS_DIR / "test_predictions.csv"

FEATURE_ORDER = [
    "tenure",
    "PhoneService",
    "StreamingTV",
    "InternetService",
    "PaperlessBilling",
]
BINARY_FEATURES = FEATURE_ORDER[1:]

FEATURE_LABELS = {
    "tenure": "Lama Berlangganan",
    "PhoneService": "Layanan Telepon",
    "StreamingTV": "Streaming TV",
    "InternetService": "Layanan Internet",
    "PaperlessBilling": "Tagihan Digital (Paperless)",
}

PRESETS: dict[str, dict[str, Any]] = {
    "Paket Hemat": {
        "desc": "Telepon saja, 6 bulan",
        "tenure": 6,
        "phone": True,
        "internet": False,
        "streaming": False,
        "paperless": False,
    },
    "Internet Standar": {
        "desc": "Telepon + Internet, 24 bulan",
        "tenure": 24,
        "phone": True,
        "internet": True,
        "streaming": False,
        "paperless": True,
    },
    "Paket Lengkap": {
        "desc": "Semua layanan aktif, 48 bulan",
        "tenure": 48,
        "phone": True,
        "internet": True,
        "streaming": True,
        "paperless": True,
    },
}

st.set_page_config(
    page_title="Telco Charge — Estimasi Biaya Bulanan",
    page_icon="💠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# -----------------------------------------------------------------------------
# Visual System: Soft Blue 2026 (Airy Glass, Calm Contrast, High Readability)
# -----------------------------------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Plus+Jakarta+Sans:wght@500;600;700;800&display=swap');

    :root {
        --ink: #0f2942;
        --ink-2: #334e68;
        --muted: #5c748d;
        --blue-50: #f4f8ff;
        --blue-100: #e7f1ff;
        --blue-200: #cfe3ff;
        --blue-300: #9dc5ff;
        --blue-500: #3b82f6;
        --blue-600: #2563eb;
        --blue-700: #1d4ed8;
        --line: rgba(186, 214, 247, 0.85);
        --glass: rgba(255, 255, 255, 0.82);
        --shadow-soft: 0 12px 32px -14px rgba(37, 99, 235, 0.14);
        --shadow-card: 0 6px 20px -10px rgba(15, 41, 66, 0.08);
    }

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
        color: var(--ink);
    }

    .stApp {
        background:
            radial-gradient(circle at 8% 4%, rgba(147, 197, 253, 0.28), transparent 34%),
            radial-gradient(circle at 92% 10%, rgba(191, 219, 254, 0.34), transparent 36%),
            radial-gradient(circle at 50% 100%, rgba(219, 234, 254, 0.28), transparent 40%),
            var(--blue-50);
    }

    [data-testid="stHeader"] {
        background: rgba(244, 248, 255, 0.78);
        backdrop-filter: blur(12px);
    }

    .block-container {
        max-width: 1320px;
        padding-top: 1.8rem;
        padding-bottom: 3rem;
    }

    /* Sidebar */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, rgba(235, 244, 255, 0.94) 0%, rgba(244, 248, 255, 0.96) 100%);
        border-right: 1px solid var(--line);
    }
    section[data-testid="stSidebar"] .block-container {
        padding-top: 1.4rem;
    }

    .brand-box {
        display: flex;
        align-items: center;
        gap: 12px;
        padding: 4px 2px 20px 2px;
    }
    .brand-icon {
        width: 40px;
        height: 40px;
        display: grid;
        place-items: center;
        border-radius: 12px;
        background: linear-gradient(135deg, #3b82f6 0%, #60a5fa 100%);
        color: #ffffff;
        font: 800 14px 'Plus Jakarta Sans', sans-serif;
        letter-spacing: -0.02em;
        box-shadow: 0 8px 18px -6px rgba(59, 130, 246, 0.45);
    }
    .brand-name {
        color: var(--ink);
        font: 800 16px 'Plus Jakarta Sans', sans-serif;
        letter-spacing: -0.02em;
        line-height: 1.15;
    }
    .brand-sub {
        color: var(--muted);
        font-size: 12px;
        font-weight: 500;
        margin-top: 2px;
    }
    .side-section {
        color: #627d98;
        font: 700 11px 'Plus Jakarta Sans', sans-serif;
        letter-spacing: 0.12em;
        text-transform: uppercase;
        margin: 8px 0 10px 2px;
    }
    .side-status {
        display: flex;
        align-items: center;
        gap: 10px;
        color: var(--ink-2);
        font-size: 13px;
        font-weight: 500;
        padding: 11px 13px;
        border: 1px solid var(--line);
        border-radius: 12px;
        background: rgba(255, 255, 255, 0.78);
        box-shadow: var(--shadow-card);
    }
    .status-dot {
        width: 8px;
        height: 8px;
        border-radius: 50%;
        background: #10b981;
        box-shadow: 0 0 0 4px rgba(16, 185, 129, 0.16);
        flex-shrink: 0;
    }

    /* Typography */
    h1, h2, h3, h4 {
        font-family: 'Plus Jakarta Sans', sans-serif !important;
        color: var(--ink) !important;
        letter-spacing: -0.025em;
    }
    p, li, label {
        color: var(--ink-2);
        font-size: 14px;
    }

    .page-kicker {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        background: rgba(59, 130, 246, 0.10);
        color: var(--blue-600);
        border: 1px solid rgba(59, 130, 246, 0.22);
        border-radius: 999px;
        padding: 4px 12px;
        font: 700 12px 'Plus Jakarta Sans', sans-serif;
        letter-spacing: 0.04em;
        margin-bottom: 10px;
    }
    .page-title {
        color: var(--ink);
        font: 800 32px 'Plus Jakarta Sans', sans-serif;
        letter-spacing: -0.035em;
        line-height: 1.12;
        margin: 0 0 8px 0;
    }
    .page-subtitle {
        color: var(--muted);
        font-size: 15px;
        line-height: 1.55;
        margin-bottom: 20px;
        max-width: 720px;
    }
    .section-label {
        color: var(--blue-600);
        font: 700 12px 'Plus Jakarta Sans', sans-serif;
        letter-spacing: 0.10em;
        text-transform: uppercase;
        margin: 24px 0 12px 0;
    }

    /* Soft Blue 2026 Hero */
    .hero-card {
        position: relative;
        overflow: hidden;
        border-radius: 20px;
        padding: 30px 32px;
        margin: 6px 0 20px 0;
        background: linear-gradient(135deg, #ffffff 0%, #eaf3ff 52%, #dcebff 100%);
        border: 1px solid rgba(157, 197, 255, 0.72);
        box-shadow: var(--shadow-soft);
        display: grid;
        grid-template-columns: 1.45fr 0.75fr;
        gap: 24px;
        align-items: center;
    }
    .hero-card::after {
        content: '';
        position: absolute;
        width: 280px;
        height: 280px;
        border-radius: 50%;
        right: -60px;
        top: -120px;
        background: radial-gradient(circle, rgba(59, 130, 246, 0.16) 0%, transparent 70%);
        pointer-events: none;
    }
    .hero-badge {
        display: inline-block;
        color: var(--blue-700);
        background: rgba(255, 255, 255, 0.85);
        border: 1px solid rgba(147, 197, 253, 0.8);
        border-radius: 999px;
        padding: 4px 12px;
        font: 700 12px 'Plus Jakarta Sans', sans-serif;
        margin-bottom: 12px;
    }
    .hero-title {
        color: var(--ink);
        font: 800 28px 'Plus Jakarta Sans', sans-serif;
        letter-spacing: -0.03em;
        line-height: 1.18;
        margin: 0 0 10px 0;
    }
    .hero-copy {
        color: var(--ink-2);
        font-size: 14.5px;
        line-height: 1.6;
        margin: 0;
        max-width: 580px;
    }
    .hero-stat-box {
        background: rgba(255, 255, 255, 0.86);
        backdrop-filter: blur(10px);
        border: 1px solid rgba(186, 214, 247, 0.9);
        border-radius: 16px;
        padding: 20px 22px;
        box-shadow: var(--shadow-card);
        position: relative;
        z-index: 1;
    }
    .hero-stat-label {
        color: var(--muted);
        font: 600 12px 'Plus Jakarta Sans', sans-serif;
        text-transform: uppercase;
        letter-spacing: 0.06em;
    }
    .hero-stat-value {
        color: var(--blue-600);
        font: 800 32px 'Plus Jakarta Sans', sans-serif;
        letter-spacing: -0.03em;
        font-variant-numeric: tabular-nums;
        margin: 4px 0 4px 0;
    }
    .hero-stat-note {
        color: var(--muted);
        font-size: 12.5px;
        line-height: 1.45;
    }

    /* Metric Bento Strip */
    .metric-grid {
        display: grid;
        grid-template-columns: repeat(3, 1fr);
        gap: 14px;
    }
    .metric-card {
        background: var(--glass);
        backdrop-filter: blur(12px);
        border: 1px solid var(--line);
        border-radius: 16px;
        padding: 18px 20px;
        box-shadow: var(--shadow-card);
    }
    .metric-name {
        color: var(--muted);
        font: 700 12px 'Plus Jakarta Sans', sans-serif;
        letter-spacing: 0.05em;
        text-transform: uppercase;
    }
    .metric-number {
        color: var(--ink);
        font: 800 28px 'Plus Jakarta Sans', sans-serif;
        letter-spacing: -0.03em;
        font-variant-numeric: tabular-nums;
        margin: 6px 0 4px 0;
    }
    .metric-hint {
        color: var(--muted);
        font-size: 12.5px;
        line-height: 1.4;
    }

    /* Data Summary Rail */
    .data-rail {
        display: grid;
        grid-template-columns: repeat(4, 1fr);
        gap: 12px;
    }
    .rail-item {
        background: rgba(255, 255, 255, 0.72);
        border: 1px solid var(--line);
        border-radius: 14px;
        padding: 14px 18px;
    }
    .rail-label {
        color: var(--muted);
        font-size: 12px;
        font-weight: 600;
    }
    .rail-value {
        color: var(--ink);
        font: 700 20px 'Plus Jakarta Sans', sans-serif;
        font-variant-numeric: tabular-nums;
        margin-top: 4px;
    }

    /* Glass Panels & Step Cards */
    .glass-panel {
        background: var(--glass);
        backdrop-filter: blur(12px);
        border: 1px solid var(--line);
        border-radius: 16px;
        padding: 18px 20px;
        box-shadow: var(--shadow-card);
        height: 100%;
    }
    .step-row {
        display: flex;
        align-items: center;
        gap: 10px;
        margin-bottom: 8px;
    }
    .step-badge {
        display: grid;
        place-items: center;
        width: 28px;
        height: 28px;
        border-radius: 9px;
        background: var(--blue-100);
        color: var(--blue-600);
        font: 800 12px 'Plus Jakarta Sans', sans-serif;
        flex-shrink: 0;
    }
    .step-title {
        color: var(--ink);
        font: 700 15px 'Plus Jakarta Sans', sans-serif;
    }
    .step-desc {
        color: var(--muted);
        font-size: 13.5px;
        line-height: 1.5;
        margin-left: 38px;
    }

    /* Luminous Soft-Blue Result Panel */
    .result-card {
        position: relative;
        overflow: hidden;
        border-radius: 20px;
        padding: 24px 26px;
        background: linear-gradient(135deg, #2563eb 0%, #3b82f6 55%, #60a5fa 100%);
        color: #ffffff;
        box-shadow: 0 18px 36px -14px rgba(37, 99, 235, 0.42);
        border: 1px solid rgba(191, 219, 254, 0.45);
    }
    .result-card::after {
        content: '';
        position: absolute;
        width: 220px;
        height: 220px;
        border-radius: 50%;
        right: -55px;
        top: -85px;
        background: radial-gradient(circle, rgba(255, 255, 255, 0.24) 0%, transparent 70%);
        pointer-events: none;
    }
    .result-kicker {
        color: rgba(239, 246, 255, 0.92);
        font: 700 12px 'Plus Jakarta Sans', sans-serif;
        letter-spacing: 0.10em;
        text-transform: uppercase;
    }
    .result-value-row {
        display: flex;
        align-items: baseline;
        gap: 8px;
        margin: 8px 0 6px 0;
    }
    .result-number {
        color: #ffffff;
        font: 800 40px 'Plus Jakarta Sans', sans-serif;
        letter-spacing: -0.04em;
        font-variant-numeric: tabular-nums;
        line-height: 1.05;
    }
    .result-unit {
        color: rgba(239, 246, 255, 0.9);
        font: 600 15px 'Inter', sans-serif;
    }
    .result-caption {
        color: rgba(239, 246, 255, 0.9);
        font-size: 13px;
        line-height: 1.5;
        margin-bottom: 14px;
    }
    .pill-wrap {
        display: flex;
        flex-wrap: wrap;
        gap: 7px;
    }
    .info-pill {
        display: inline-flex;
        align-items: center;
        padding: 4px 10px;
        border-radius: 999px;
        font-size: 12px;
        font-weight: 600;
        background: rgba(255, 255, 255, 0.18);
        border: 1px solid rgba(255, 255, 255, 0.28);
        color: #ffffff;
        backdrop-filter: blur(6px);
    }
    .info-pill-off {
        background: rgba(15, 41, 66, 0.16);
        border: 1px solid rgba(255, 255, 255, 0.16);
        color: rgba(239, 246, 255, 0.8);
    }

    /* Domain & Validation Notice Banners */
    .notice-amber {
        margin-top: 12px;
        padding: 13px 15px;
        border-radius: 14px;
        background: #fffbeb;
        border: 1px solid #fcd34d;
        color: #78350f;
        font-size: 13px;
        line-height: 1.5;
    }
    .notice-red {
        padding: 18px 20px;
        border-radius: 16px;
        background: #fef2f2;
        border: 1px solid #fca5a5;
        color: #991b1b;
        font-size: 13.5px;
        line-height: 1.55;
        box-shadow: var(--shadow-card);
    }
    .notice-blue {
        margin-top: 12px;
        padding: 12px 15px;
        border-radius: 14px;
        background: rgba(239, 246, 255, 0.9);
        border: 1px solid var(--blue-200);
        color: var(--ink-2);
        font-size: 13px;
        line-height: 1.5;
    }

    /* Streamlit Native Widget Polish */
    div.stButton > button {
        border-radius: 11px;
        font-family: 'Plus Jakarta Sans', sans-serif;
        font-weight: 600;
        font-size: 14px;
        min-height: 42px;
        transition: all 0.16s ease;
    }
    div.stButton > button[kind="primary"] {
        background: linear-gradient(135deg, #2563eb 0%, #3b82f6 100%);
        border: 1px solid #2563eb;
        color: #ffffff;
        box-shadow: 0 6px 16px -6px rgba(37, 99, 235, 0.48);
    }
    div.stButton > button[kind="primary"]:hover {
        background: linear-gradient(135deg, #1d4ed8 0%, #2563eb 100%);
        border-color: #1d4ed8;
        transform: translateY(-1px);
    }
    div.stButton > button[kind="secondary"] {
        background: rgba(255, 255, 255, 0.86);
        border: 1px solid var(--line);
        color: var(--ink);
    }
    div.stButton > button[kind="secondary"]:hover {
        background: var(--blue-100);
        border-color: var(--blue-300);
        color: var(--blue-700);
    }

    [data-testid="stVerticalBlockBorderWrapper"] {
        background: var(--glass);
        border-color: var(--line) !important;
        border-radius: 16px !important;
    }
    [data-testid="stDataFrame"] {
        border: 1px solid var(--line);
        border-radius: 12px;
        overflow: hidden;
    }
    [data-testid="stExpander"] {
        border: 1px solid var(--line);
        border-radius: 14px;
        background: rgba(255, 255, 255, 0.72);
    }

    .footer {
        color: var(--muted);
        font: 600 12px 'Plus Jakarta Sans', sans-serif;
        text-align: right;
        padding-top: 28px;
    }

    @media (max-width: 860px) {
        .hero-card {
            grid-template-columns: 1fr;
            padding: 22px 20px;
        }
        .metric-grid {
            grid-template-columns: 1fr;
        }
        .data-rail {
            grid-template-columns: repeat(2, 1fr);
        }
        .page-title {
            font-size: 26px;
        }
        .result-number {
            font-size: 34px;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# -----------------------------------------------------------------------------
# Data & Model Loading
# -----------------------------------------------------------------------------
@st.cache_resource(show_spinner="Memuat pipeline model...")
def load_model(model_path: str, modified_time: float):
    del modified_time
    return joblib.load(model_path)


@st.cache_data(show_spinner=False)
def load_json(path_string: str, modified_time: float) -> dict:
    del modified_time
    with open(path_string, "r", encoding="utf-8") as file:
        return json.load(file)


@st.cache_data(show_spinner=False)
def load_test_predictions(path_string: str, modified_time: float) -> pd.DataFrame:
    del modified_time
    return pd.read_csv(path_string)


def fmt(value: float, decimals: int = 2) -> str:
    return f"{float(value):,.{decimals}f}"


def fmt_usd(value: float, decimals: int = 2) -> str:
    sign = "-" if value < 0 else ""
    return f"{sign}${abs(float(value)):,.{decimals}f}"


def extract_linear_params(pipeline: Any) -> dict[str, Any] | None:
    """Extract scaler and regression coefficients cleanly for explainability."""
    try:
        preprocessor = pipeline.named_steps["preprocessing"]
        regressor = pipeline.named_steps["regressor"]
        scaler = preprocessor.named_transformers_["scale_numeric"]
        coefs = np.asarray(regressor.coef_, dtype=float)
        if len(coefs) != len(FEATURE_ORDER):
            return None
        return {
            "intercept": float(regressor.intercept_),
            "coefs": dict(zip(FEATURE_ORDER, coefs.tolist())),
            "tenure_mean": float(scaler.mean_[0]),
            "tenure_scale": float(scaler.scale_[0]),
        }
    except Exception:
        return None


def validate_tenure(raw_tenure: Any) -> int:
    """Validate manual or slider tenure input strictly within 0-72 integer months."""
    if raw_tenure is None or (isinstance(raw_tenure, str) and not raw_tenure.strip()):
        raise ValueError("Lama berlangganan (tenure) tidak boleh kosong.")
    if isinstance(raw_tenure, bool):
        raise ValueError("Lama berlangganan (tenure) harus berupa angka bulat.")
    if isinstance(raw_tenure, float):
        if not raw_tenure.is_integer():
            raise ValueError("Lama berlangganan (tenure) harus berupa bilangan bulat (tanpa desimal).")
        value = int(raw_tenure)
    else:
        try:
            value = int(raw_tenure)
        except (TypeError, ValueError) as exc:
            raise ValueError("Lama berlangganan (tenure) harus berupa angka bulat yang valid.") from exc

    if not 0 <= value <= 72:
        raise ValueError(
            f"Nilai tenure ({value} bulan) di luar rentang valid. Masukkan angka antara 0 sampai 72 bulan."
        )
    return value


def predict_profile(
    pipeline: Any,
    tenure: Any,
    phone: bool,
    streaming: bool,
    internet: bool,
    paperless: bool,
) -> dict[str, Any]:
    """Validate inputs, predict MonthlyCharges, and attach domain guardrails."""
    valid_tenure = validate_tenure(tenure)

    effective_streaming = bool(streaming) if bool(internet) else False
    row = {
        "tenure": valid_tenure,
        "PhoneService": int(bool(phone)),
        "StreamingTV": int(effective_streaming),
        "InternetService": int(bool(internet)),
        "PaperlessBilling": int(bool(paperless)),
    }
    input_df = pd.DataFrame([row], columns=FEATURE_ORDER)
    raw_value = float(pipeline.predict(input_df)[0])
    if pd.isna(raw_value):
        raise ValueError("Model menghasilkan nilai yang tidak valid.")

    no_core_service = (row["PhoneService"] == 0) and (row["InternetService"] == 0)
    clamped_value = max(0.0, raw_value)

    warning_msg: str | None = None
    if raw_value < 0:
        warning_msg = (
            f"Kombinasi tanpa Layanan Telepon dan tanpa Layanan Internet berada di luar data latih "
            f"(biaya aktual terendah di data uji $18.80/bulan), sehingga regresi linier mengekstrapolasi "
            f"angka mentah <b>{fmt_usd(raw_value)}</b>. Estimasi praktis dibatasi ke <b>$0.00/bulan</b>."
        )
    elif no_core_service:
        warning_msg = (
            "Profil tanpa Layanan Telepon maupun Layanan Internet jarang/tidak muncul pada dataset "
            "pelanggan aktif, sehingga hasil estimasi merupakan ekstrapolasi model."
        )

    return {
        "raw_value": raw_value,
        "display_value": clamped_value,
        "was_clamped": raw_value < 0,
        "warning_msg": warning_msg,
        "row": row,
    }


def build_contribution_df(params: dict[str, Any], row: dict[str, int]) -> pd.DataFrame:
    """Compute per-feature dollar contribution for the selected customer profile."""
    tenure_scaled = (row["tenure"] - params["tenure_mean"]) / params["tenure_scale"]
    coefs = params["coefs"]
    items = [
        ("Layanan Internet", coefs["InternetService"] * row["InternetService"]),
        ("Layanan Telepon", coefs["PhoneService"] * row["PhoneService"]),
        ("Streaming TV", coefs["StreamingTV"] * row["StreamingTV"]),
        ("Tagihan Digital", coefs["PaperlessBilling"] * row["PaperlessBilling"]),
        ("Efek Lama Berlangganan", coefs["tenure"] * tenure_scaled),
    ]
    df = pd.DataFrame(items, columns=["Faktor", "Kontribusi"])
    df["Label"] = df["Kontribusi"].apply(lambda v: f"{'+' if v >= 0 else '-'}${abs(v):.2f}")
    df["Arah"] = df["Kontribusi"].apply(lambda v: "Positif" if v >= 0 else "Negatif")
    return df.sort_values("Kontribusi", ascending=False)


# -----------------------------------------------------------------------------
# Startup Checks & Session State
# -----------------------------------------------------------------------------
def check_artifacts() -> None:
    missing = [p for p in (MODEL_PATH, METADATA_PATH) if not p.is_file()]
    if missing:
        st.error("File model belum lengkap di folder `models/`.")
        for path in missing:
            st.code(str(path.relative_to(BASE_DIR)))
        st.stop()


check_artifacts()
try:
    model = load_model(str(MODEL_PATH), MODEL_PATH.stat().st_mtime)
    metadata = load_json(str(METADATA_PATH), METADATA_PATH.stat().st_mtime)
except Exception as exc:
    st.error("Model gagal dimuat. Periksa file Joblib dan versi library.")
    st.exception(exc)
    st.stop()

predictions_df: pd.DataFrame | None = None
if PREDICTIONS_PATH.is_file():
    try:
        predictions_df = load_test_predictions(
            str(PREDICTIONS_PATH), PREDICTIONS_PATH.stat().st_mtime
        )
    except Exception:
        predictions_df = None

metric_values = metadata.get("metrics", {})
baseline_values = metadata.get("baseline_mean_predictor_metrics", {})
split_info = metadata.get("split", {})
versions = metadata.get("versions", {})
features = metadata.get("features", FEATURE_ORDER)
if list(features) != FEATURE_ORDER:
    st.error("Fitur pada metadata tidak sesuai dengan input aplikasi.")
    st.stop()

linear_params = extract_linear_params(model)
trained_sklearn = versions.get("scikit_learn")
version_mismatch = bool(trained_sklearn and trained_sklearn != sklearn.__version__)
train_rows = int(split_info.get("train_rows", 0))
test_rows = int(split_info.get("test_rows", 0))
total_rows = train_rows + test_rows

st.session_state.setdefault("active_page", "Overview")
st.session_state.setdefault("inp_tenure_manual", False)
st.session_state.setdefault("inp_tenure_slider", 24)
st.session_state.setdefault("inp_tenure_number", 24)
st.session_state.setdefault("inp_phone", True)
st.session_state.setdefault("inp_internet", True)
st.session_state.setdefault("inp_streaming", False)
st.session_state.setdefault("inp_paperless", True)
st.session_state.setdefault("history", [])


def set_page(page_name: str) -> None:
    st.session_state["active_page"] = page_name


def sync_internet_dependency() -> None:
    if not st.session_state.get("inp_internet", False):
        st.session_state["inp_streaming"] = False


def sync_tenure_mode() -> None:
    """Keep slider and manual number input in sync safely when toggling modes."""
    if st.session_state.get("inp_tenure_manual", False):
        st.session_state["inp_tenure_number"] = int(st.session_state.get("inp_tenure_slider", 24))
    else:
        raw_num = st.session_state.get("inp_tenure_number", 24)
        if raw_num is None:
            st.session_state["inp_tenure_slider"] = 24
        else:
            st.session_state["inp_tenure_slider"] = max(0, min(72, int(raw_num)))


def apply_preset(preset_name: str) -> None:
    preset = PRESETS[preset_name]
    st.session_state["inp_tenure_slider"] = preset["tenure"]
    st.session_state["inp_tenure_number"] = preset["tenure"]
    st.session_state["inp_phone"] = preset["phone"]
    st.session_state["inp_internet"] = preset["internet"]
    st.session_state["inp_streaming"] = preset["streaming"]
    st.session_state["inp_paperless"] = preset["paperless"]


# -----------------------------------------------------------------------------
# Shared UI Helpers
# -----------------------------------------------------------------------------
def render_heading(kicker: str, title: str, subtitle: str) -> None:
    st.markdown(
        f"<div class='page-kicker'>{kicker}</div>"
        f"<div class='page-title'>{title}</div>"
        f"<div class='page-subtitle'>{subtitle}</div>",
        unsafe_allow_html=True,
    )


def render_section(label: str) -> None:
    st.markdown(f"<div class='section-label'>{label}</div>", unsafe_allow_html=True)


def render_metric_strip(metrics: dict[str, float]) -> None:
    cards = [
        ("MAE", fmt_usd(metrics.get("MAE", 0), 2), "Rata-rata selisih prediksi dari aktual · makin kecil makin baik"),
        ("RMSE", fmt_usd(metrics.get("RMSE", 0), 2), "Memberi penalti lebih besar pada kesalahan prediksi ekstrem"),
        ("Skor R²", f"{float(metrics.get('R2', 0)) * 100:.2f}%", "Proporsi variasi biaya bulanan yang dijelaskan model"),
    ]
    html = "".join(
        f"<div class='metric-card'><div class='metric-name'>{name}</div>"
        f"<div class='metric-number'>{val}</div><div class='metric-hint'>{hint}</div></div>"
        for name, val, hint in cards
    )
    st.markdown(f"<div class='metric-grid'>{html}</div>", unsafe_allow_html=True)


# -----------------------------------------------------------------------------
# Sidebar Navigation (Clean Pill Buttons, Synced with CTA)
# -----------------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        "<div class='brand-box'>"
        "<div class='brand-icon'>TC</div>"
        "<div><div class='brand-name'>Telco Charge</div>"
        "<div class='brand-sub'>Estimasi Biaya Bulanan</div></div>"
        "</div>",
        unsafe_allow_html=True,
    )
    st.markdown("<div class='side-section'>Navigasi</div>", unsafe_allow_html=True)

    nav_items = [
        ("Overview", "Ringkasan"),
        ("Prediksi", "Prediksi Biaya"),
        ("Model", "Analisis Model"),
    ]
    for key, label in nav_items:
        is_active = st.session_state["active_page"] == key
        st.button(
            label,
            key=f"nav_{key}",
            type="primary" if is_active else "secondary",
            width="stretch",
            on_click=set_page,
            args=(key,),
        )

    st.markdown("<div style='height:18px'></div>", unsafe_allow_html=True)
    st.markdown(
        "<div class='side-status'><span class='status-dot'></span> Model Regresi Siap</div>",
        unsafe_allow_html=True,
    )
    st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)
    st.caption(f"{metadata.get('algorithm', 'Linear Regression')} · {len(features)} fitur")
    if version_mismatch:
        st.warning(
            f"Versi scikit-learn berbeda: training {trained_sklearn}, runtime {sklearn.__version__}."
        )
    st.markdown("<div style='height:16px'></div>", unsafe_allow_html=True)
    st.caption("Praktikum 10.6 · Regresi")


page = st.session_state["active_page"]

# -----------------------------------------------------------------------------
# PAGE 1: OVERVIEW
# -----------------------------------------------------------------------------
if page == "Overview":
    render_heading(
        "01 · Ringkasan",
        "Proyeksi Biaya Bulanan Pelanggan",
        "Perkirakan MonthlyCharges secara instan dan transparan berdasarkan lama berlangganan serta kombinasi layanan aktif.",
    )

    r2_pct = float(metric_values.get("R2", 0)) * 100
    base_mae = float(baseline_values.get("MAE", 0))
    model_mae = float(metric_values.get("MAE", 0))
    mae_improve = (1 - model_mae / base_mae) * 100 if base_mae > 0 else 0.0

    st.markdown(
        "<div class='hero-card'>"
        "<div>"
        "<div class='hero-badge'>Linear Regression · Dataset Telco</div>"
        "<div class='hero-title'>Estimasi biaya yang jelas, cepat, dan mudah dipahami.</div>"
        "<p class='hero-copy'>Atur profil layanan pelanggan untuk melihat estimasi tagihan bulanan "
        "beserta rincian kontribusi setiap layanan terhadap total biaya.</p>"
        "</div>"
        "<div class='hero-stat-box'>"
        "<div class='hero-stat-label'>Akurasi Penjelasan (R²)</div>"
        f"<div class='hero-stat-value'>{r2_pct:.2f}%</div>"
        f"<div class='hero-stat-note'>MAE {mae_improve:.1f}% lebih rendah dibanding baseline rata-rata pada {test_rows:,} data uji.</div>"
        "</div>"
        "</div>",
        unsafe_allow_html=True,
    )

    cta1, cta2, _ = st.columns([1.15, 1.0, 2.2])
    with cta1:
        st.button(
            "Mulai Prediksi Sekarang →",
            type="primary",
            width="stretch",
            on_click=set_page,
            args=("Prediksi",),
        )
    with cta2:
        st.button(
            "Lihat Analisis Model",
            type="secondary",
            width="stretch",
            on_click=set_page,
            args=("Model",),
        )

    render_section("Kinerja Model pada Data Uji")
    render_metric_strip(metric_values)

    render_section("Ringkasan Dataset")
    st.markdown(
        "<div class='data-rail'>"
        f"<div class='rail-item'><div class='rail-label'>Total Data</div><div class='rail-value'>{total_rows:,}</div></div>"
        f"<div class='rail-item'><div class='rail-label'>Data Latih (80%)</div><div class='rail-value'>{train_rows:,}</div></div>"
        f"<div class='rail-item'><div class='rail-label'>Data Uji (20%)</div><div class='rail-value'>{test_rows:,}</div></div>"
        f"<div class='rail-item'><div class='rail-label'>Fitur Prediktor</div><div class='rail-value'>{len(features)} fitur</div></div>"
        "</div>",
        unsafe_allow_html=True,
    )

    render_section("Cara Kerja Aplikasi")
    c1, c2, c3 = st.columns(3, gap="medium")
    steps = [
        (c1, "01", "Atur Profil Layanan", "Pilih skenario cepat atau sesuaikan lama berlangganan dan 4 layanan utama."),
        (c2, "02", "Proses Pipeline Otomatis", "Tenure distandardisasi lalu diproses oleh model Linear Regression terlatih."),
        (c3, "03", "Hasil & Faktor Penentu", "Lihat estimasi biaya bulanan dalam USD beserta kontribusi tiap layanan."),
    ]
    for col, num, title, desc in steps:
        with col:
            st.markdown(
                f"<div class='glass-panel'>"
                f"<div class='step-row'><span class='step-badge'>{num}</span>"
                f"<span class='step-title'>{title}</span></div>"
                f"<div class='step-desc'>{desc}</div>"
                f"</div>",
                unsafe_allow_html=True,
            )


# -----------------------------------------------------------------------------
# PAGE 2: PREDIKSI (Live-Reactive, Dual Tenure Mode, Domain-Safe, Explainable)
# -----------------------------------------------------------------------------
elif page == "Prediksi":
    render_heading(
        "02 · Prediksi Biaya",
        "Simulasi Profil Pelanggan",
        "Ubah lama berlangganan atau aktifkan layanan di sebelah kiri — estimasi dan rincian faktor biaya diperbarui otomatis.",
    )

    render_section("Skenario Cepat (Preset)")
    pcols = st.columns(len(PRESETS), gap="small")
    for col, (name, cfg) in zip(pcols, PRESETS.items()):
        with col:
            st.button(
                f"{name} · {cfg['desc']}",
                key=f"preset_{name}",
                type="secondary",
                width="stretch",
                on_click=apply_preset,
                args=(name,),
            )

    st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)
    left, right = st.columns([1.02, 0.98], gap="large")

    with left:
        with st.container(border=True):
            st.markdown("#### Profil & Layanan Pelanggan")
            st.caption("Semua input mengikuti rentang dan encoding data training (`Tidak = 0`, `Ya = 1`).")

            manual_mode = st.toggle(
                "Input angka manual untuk Lama Berlangganan",
                key="inp_tenure_manual",
                on_change=sync_tenure_mode,
                help="Aktifkan untuk mengetik angka bebas (termasuk uji validasi seperti -1 atau 73).",
            )

            if manual_mode:
                tenure_input: Any = st.number_input(
                    "Lama Berlangganan (`tenure`, bulan)",
                    step=1,
                    key="inp_tenure_number",
                    help="Rentang valid 0–72 bulan. Nilai di luar rentang akan ditolak otomatis.",
                )
            else:
                tenure_input = st.slider(
                    "Lama Berlangganan (`tenure`)",
                    min_value=0,
                    max_value=72,
                    step=1,
                    format="%d bulan",
                    key="inp_tenure_slider",
                    help="Rentang 0–72 bulan sesuai data pelanggan pada dataset Telco.",
                )

            st.divider()
            st.markdown("**Pilihan Layanan Aktif**")
            t1, t2 = st.columns(2)
            with t1:
                phone = st.toggle(
                    "Layanan Telepon",
                    key="inp_phone",
                    help="Kolom dataset: PhoneService",
                )
                internet = st.toggle(
                    "Layanan Internet",
                    key="inp_internet",
                    on_change=sync_internet_dependency,
                    help="Kolom dataset: InternetService",
                )
            with t2:
                streaming_disabled = not bool(st.session_state["inp_internet"])
                streaming = st.toggle(
                    "Streaming TV",
                    key="inp_streaming",
                    disabled=streaming_disabled,
                    help="Kolom dataset: StreamingTV (memerlukan Layanan Internet aktif)",
                )
                if streaming_disabled:
                    st.caption("Streaming TV dinonaktifkan karena Layanan Internet tidak aktif.")

                paperless = st.toggle(
                    "Tagihan Digital (Paperless)",
                    key="inp_paperless",
                    help="Kolom dataset: PaperlessBilling",
                )

            # Validate & predict before rendering Save button so invalid inputs disable saving
            result: dict[str, Any] | None = None
            prediction_error: str | None = None
            try:
                result = predict_profile(
                    model,
                    tenure=tenure_input,
                    phone=bool(phone),
                    streaming=bool(streaming),
                    internet=bool(internet),
                    paperless=bool(paperless),
                )
            except ValueError as exc:
                prediction_error = str(exc)
            except Exception as exc:
                prediction_error = f"Terjadi kesalahan saat menghitung prediksi: {exc}"

            st.markdown("<div style='height:6px'></div>", unsafe_allow_html=True)
            save_clicked = st.button(
                "Simpan Skenario ke Perbandingan",
                type="primary",
                width="stretch",
                disabled=prediction_error is not None,
            )

    if save_clicked and result is not None:
        entry = {
            "Tenure (bln)": int(result["row"]["tenure"]),
            "Telepon": "Ya" if phone else "Tidak",
            "Internet": "Ya" if internet else "Tidak",
            "Streaming TV": "Ya" if (streaming and internet) else "Tidak",
            "Paperless": "Ya" if paperless else "Tidak",
            "Estimasi ($/bln)": round(result["display_value"], 2),
        }
        st.session_state["history"] = [entry] + st.session_state["history"][:5]

    with right:
        if prediction_error is not None or result is None:
            st.markdown(
                "<div class='notice-red'>"
                "<b>Input Ditolak — Validasi Gagal</b><br>"
                f"{prediction_error}<br><br>"
                "Silakan masukkan angka bulat antara <b>0 hingga 72 bulan</b> (atau matikan mode input manual untuk kembali memakai slider)."
                "</div>",
                unsafe_allow_html=True,
            )
        else:
            valid_tenure = int(result["row"]["tenure"])
            pills_data = [
                (f"Tenure: {valid_tenure} bln", True),
                (f"Telepon: {'Ya' if phone else 'Tidak'}", bool(phone)),
                (f"Internet: {'Ya' if internet else 'Tidak'}", bool(internet)),
                (f"Streaming TV: {'Ya' if (streaming and internet) else 'Tidak'}", bool(streaming and internet)),
                (f"Paperless: {'Ya' if paperless else 'Tidak'}", bool(paperless)),
            ]
            pills_html = "".join(
                f"<span class='info-pill {'' if active else 'info-pill-off'}'>{text}</span>"
                for text, active in pills_data
            )

            st.markdown(
                "<div class='result-card'>"
                "<div class='result-kicker'>Estimasi Biaya Bulanan (MonthlyCharges)</div>"
                "<div class='result-value-row'>"
                f"<span class='result-number'>{fmt_usd(result['display_value'])}</span>"
                "<span class='result-unit'>/ bulan</span>"
                "</div>"
                "<div class='result-caption'>Dihitung secara real-time dari model Linear Regression terlatih (satuan USD).</div>"
                f"<div class='pill-wrap'>{pills_html}</div>"
                "</div>",
                unsafe_allow_html=True,
            )

            if result["warning_msg"]:
                st.markdown(
                    f"<div class='notice-amber'><b>Catatan Validasi Domain:</b> {result['warning_msg']}</div>",
                    unsafe_allow_html=True,
                )
            else:
                mae_val = float(metric_values.get("MAE", 0))
                low_est = max(0.0, result["display_value"] - mae_val)
                high_est = result["display_value"] + mae_val
                st.markdown(
                    f"<div class='notice-blue'><b>Rentang Referensi (±MAE {fmt_usd(mae_val)}):</b> "
                    f"sekitar <b>{fmt_usd(low_est)} – {fmt_usd(high_est)} / bulan</b>. "
                    "MAE adalah rata-rata selisih pada data uji, bukan batas pasti untuk satu pelanggan.</div>",
                    unsafe_allow_html=True,
                )

            if linear_params is not None:
                st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)
                with st.container(border=True):
                    st.markdown("**Kontribusi Faktor pada Profil Ini**")
                    contrib_df = build_contribution_df(linear_params, result["row"])
                    contrib_chart = (
                        alt.Chart(contrib_df)
                        .mark_bar(cornerRadiusEnd=6, size=20)
                        .encode(
                            x=alt.X("Kontribusi:Q", title="Pengaruh terhadap Biaya ($)"),
                            y=alt.Y("Faktor:N", sort="-x", title=None),
                            color=alt.condition(
                                alt.datum.Kontribusi >= 0,
                                alt.value("#3b82f6"),
                                alt.value("#93c5fd"),
                            ),
                            tooltip=[
                                alt.Tooltip("Faktor:N", title="Faktor"),
                                alt.Tooltip("Label:N", title="Kontribusi"),
                            ],
                        )
                        .properties(height=185)
                        .configure_view(strokeWidth=0)
                        .configure_axis(
                            labelFont="Inter",
                            labelFontSize=12,
                            titleFont="Inter",
                            titleFontSize=12,
                            labelColor="#334e68",
                            titleColor="#5c748d",
                            gridColor="#e7f1ff",
                        )
                    )
                    st.altair_chart(contrib_chart, width="stretch")

    # Saved Scenario Comparison Table
    if st.session_state["history"]:
        render_section("Perbandingan Skenario Tersimpan")
        hist_df = pd.DataFrame(st.session_state["history"])
        st.dataframe(
            hist_df.style.format({"Estimasi ($/bln)": "${:.2f}"}),
            hide_index=True,
            width="stretch",
        )
        if st.button("Hapus Riwayat Perbandingan", type="secondary"):
            st.session_state["history"] = []
            st.rerun()


# -----------------------------------------------------------------------------
# PAGE 3: ANALISIS MODEL
# -----------------------------------------------------------------------------
else:
    render_heading(
        "03 · Analisis Model",
        "Evaluasi & Interpretasi Model",
        "Tinjau akurasi pada data uji, perbandingan terhadap baseline, serta besar pengaruh masing-masing fitur.",
    )

    render_metric_strip(metric_values)
    r2_val = float(metric_values.get("R2", 0)) * 100
    st.markdown(
        f"<div class='notice-blue'>Model menjelaskan sekitar <b>{r2_val:.2f}%</b> variasi biaya bulanan pada "
        f"<b>{test_rows:,}</b> data uji, dengan rata-rata selisih prediksi <b>{fmt_usd(metric_values.get('MAE', 0))}</b>.</div>",
        unsafe_allow_html=True,
    )

    render_section("Visualisasi Evaluasi & Koefisien")
    vis_left, vis_right = st.columns([1.15, 0.85], gap="large")

    with vis_left:
        with st.container(border=True):
            st.markdown("**Aktual vs Prediksi (Data Uji)**")
            st.caption("Garis putus-putus menunjukkan prediksi sempurna (y = x).")
            if predictions_df is not None and {
                "actual_MonthlyCharges",
                "predicted_MonthlyCharges",
            }.issubset(predictions_df.columns):
                plot_df = predictions_df[
                    ["actual_MonthlyCharges", "predicted_MonthlyCharges"]
                ].copy()
                if len(plot_df) > 600:
                    plot_df = plot_df.sample(600, random_state=42)
                min_v = float(min(plot_df["actual_MonthlyCharges"].min(), plot_df["predicted_MonthlyCharges"].min()))
                max_v = float(max(plot_df["actual_MonthlyCharges"].max(), plot_df["predicted_MonthlyCharges"].max()))
                diag_df = pd.DataFrame({"x": [min_v, max_v], "y": [min_v, max_v]})

                points = (
                    alt.Chart(plot_df)
                    .mark_circle(size=46, opacity=0.58, color="#3b82f6")
                    .encode(
                        x=alt.X("actual_MonthlyCharges:Q", title="Biaya Aktual ($)"),
                        y=alt.Y("predicted_MonthlyCharges:Q", title="Biaya Prediksi ($)"),
                        tooltip=[
                            alt.Tooltip("actual_MonthlyCharges:Q", title="Aktual ($)", format="$.2f"),
                            alt.Tooltip("predicted_MonthlyCharges:Q", title="Prediksi ($)", format="$.2f"),
                        ],
                    )
                )
                diagonal = (
                    alt.Chart(diag_df)
                    .mark_line(strokeDash=[6, 4], color="#1d4ed8", strokeWidth=1.8)
                    .encode(x="x:Q", y="y:Q")
                )
                scatter = (
                    (points + diagonal)
                    .properties(height=300)
                    .configure_view(strokeWidth=0)
                    .configure_axis(
                        labelFont="Inter",
                        labelFontSize=12,
                        titleFont="Inter",
                        titleFontSize=12,
                        labelColor="#334e68",
                        titleColor="#5c748d",
                        gridColor="#e7f1ff",
                    )
                )
                st.altair_chart(scatter, width="stretch")
            else:
                st.info("File `test_predictions.csv` belum tersedia di folder `models/`.")

    with vis_right:
        with st.container(border=True):
            st.markdown("**Pengaruh Fitur (Koefisien Regresi)**")
            st.caption("Tambahan estimasi biaya ($) saat fitur bernilai Ya (+1 SD untuk tenure).")
            if linear_params is not None:
                coef_df = pd.DataFrame(
                    [
                        {"Fitur": FEATURE_LABELS[k], "Koefisien": v}
                        for k, v in linear_params["coefs"].items()
                    ]
                ).sort_values("Koefisien", ascending=False)

                coef_chart = (
                    alt.Chart(coef_df)
                    .mark_bar(cornerRadiusEnd=6, size=24, color="#3b82f6")
                    .encode(
                        x=alt.X("Koefisien:Q", title="Pengaruh Biaya ($)"),
                        y=alt.Y("Fitur:N", sort="-x", title=None),
                        tooltip=[
                            alt.Tooltip("Fitur:N", title="Fitur"),
                            alt.Tooltip("Koefisien:Q", title="Koefisien", format="+.2f"),
                        ],
                    )
                    .properties(height=300)
                    .configure_view(strokeWidth=0)
                    .configure_axis(
                        labelFont="Inter",
                        labelFontSize=12,
                        titleFont="Inter",
                        titleFontSize=12,
                        labelColor="#334e68",
                        titleColor="#5c748d",
                        gridColor="#e7f1ff",
                    )
                )
                st.altair_chart(coef_chart, width="stretch")
            else:
                st.info("Koefisien regresi tidak tersedia untuk jenis pipeline ini.")

    if baseline_values:
        render_section("Perbandingan Model vs Baseline")
        compare = pd.DataFrame(
            [
                {
                    "Model": metadata.get("algorithm", "Linear Regression"),
                    "MAE ($)": metric_values.get("MAE"),
                    "RMSE ($)": metric_values.get("RMSE"),
                    "R²": metric_values.get("R2"),
                },
                {
                    "Model": "Baseline Rata-rata",
                    "MAE ($)": baseline_values.get("MAE"),
                    "RMSE ($)": baseline_values.get("RMSE"),
                    "R²": baseline_values.get("R2"),
                },
            ]
        )
        st.dataframe(
            compare.style.format({"MAE ($)": "${:.2f}", "RMSE ($)": "${:.2f}", "R²": "{:.4f}"}),
            width="stretch",
            hide_index=True,
        )

    if predictions_df is not None and "absolute_error" in predictions_df.columns:
        with st.expander("Sampel Hasil Pengujian (10 Data Pertama)"):
            cols = [
                c
                for c in ["actual_MonthlyCharges", "predicted_MonthlyCharges", "absolute_error"]
                if c in predictions_df.columns
            ]
            sample = predictions_df[cols].head(10).rename(
                columns={
                    "actual_MonthlyCharges": "Aktual ($)",
                    "predicted_MonthlyCharges": "Prediksi ($)",
                    "absolute_error": "Error Absolut ($)",
                }
            )
            st.dataframe(
                sample.style.format("${:.2f}"),
                width="stretch",
                hide_index=True,
            )

    with st.expander("Kamus Fitur & Encoding"):
        descriptions = pd.DataFrame(
            [
                ("tenure", "Lama berlangganan", "Numerik (0–72 bulan, distandardisasi)"),
                ("PhoneService", "Layanan telepon", "Biner (Tidak = 0 · Ya = 1)"),
                ("StreamingTV", "Layanan Streaming TV", "Biner (Tidak = 0 · Ya = 1, butuh Internet)"),
                ("InternetService", "Layanan internet", "Biner (Tidak = 0 · Ya = 1)"),
                ("PaperlessBilling", "Tagihan tanpa kertas", "Biner (Tidak = 0 · Ya = 1)"),
            ],
            columns=["Kolom Dataset", "Label Aplikasi", "Format & Aturan"],
        )
        st.dataframe(descriptions, width="stretch", hide_index=True)

    with st.expander("Konfigurasi Training & Versi Library"):
        d_left, d_right = st.columns(2)
        with d_left:
            st.markdown("**Konfigurasi Pipeline**")
            st.write(f"Algoritma: **{metadata.get('algorithm', 'Linear Regression')}**")
            st.write(f"Target: **{metadata.get('target', 'MonthlyCharges')}**")
            st.write(f"Dataset: **{metadata.get('dataset', 'Telco')}**")
            st.write(f"Data latih / uji: **{train_rows:,} / {test_rows:,}**")
            st.write(f"Random state: **{split_info.get('random_state', 42)}**")
        with d_right:
            st.markdown("**Versi Environment Training**")
            for library, version in versions.items():
                st.write(f"{library}: `{version}`")
        if version_mismatch:
            st.warning(
                f"Versi scikit-learn berbeda: training {trained_sklearn}, runtime {sklearn.__version__}."
            )

st.markdown("<div class='footer'>Telco Charge · Nauval</div>", unsafe_allow_html=True)
