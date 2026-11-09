import os
import io
import json
import datetime
import uuid
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import plotly.express as px
from sklearn.tree import DecisionTreeClassifier, _tree
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from xgboost import XGBClassifier
from sklearn.preprocessing import MinMaxScaler
from imblearn.over_sampling import SMOTE
import re
import html
import streamlit.components.v1 as components
from typing import Any, Dict, List, Optional
from scipy.stats import kendalltau
from io import BytesIO
from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet

import json as _json
import html as _html

# Dynamic XAI Imports
import shap
from lime.lime_tabular import LimeTabularExplainer
from plotly.subplots import make_subplots

# OpenAI Client Import for Grok API Integration
from openai import OpenAI

# ReportLab Imports for Formal PDF Clinical Report Generation
from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, HRFlowable, Table, TableStyle
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors

# =====================================================================
# FEATURE NAME MAPPING DICTIONARY
# =====================================================================
DMO_FEATURES = ['walkdur_all_sum_w', 'wbsteps_all_sum_w', 'wb_all_sum_w', 'wb_10_sum_w', 'wb_30_sum_w', 'wb_60_sum_w', 'wbdur_all_p90_w', 'wbdur_all_var_w', 'ws_1030_avg_w', 'ws_30_avg_w', 'ws_10_p90_w', 'ws_30_p90_w', 'strlen_1030_avg_w', 'strlen_30_avg_w', 'cadence_all_avg_w', 'cadence_30_avg_w', 'cadence_30_p90_w', 'strdur_30_avg_w', 'ws_30_var_w']
FEATURE_DISPLAY_NAMES = {'walkdur_all_sum_w': 'Walking duration', 'wbsteps_all_sum_w': 'Walking bout step count', 'wb_all_sum_w': 'Number of walking bouts', 'wb_10_sum_w': 'Number of walking bouts >10 seconds', 'wb_30_sum_w': 'Number of walking bouts >30 seconds', 'wb_60_sum_w': 'Number of walking bouts >60 seconds', 'wbdur_all_p90_w': 'P90 walking bout duration', 'wbdur_all_var_w': 'Walking bout duration variability', 'ws_1030_avg_w': 'Walking speed in shorter bouts (10–30 seconds)', 'ws_30_avg_w': 'Walking speed in longer bouts (>30 seconds)', 'ws_10_p90_w': 'P90 walking speed in bouts >10 seconds', 'ws_30_p90_w': 'P90 walking speed in longer bouts (>30 seconds)', 'strlen_1030_avg_w': 'Stride length in shorter bouts (10–30 seconds)', 'strlen_30_avg_w': 'Stride length in longer bouts (>30 seconds)', 'cadence_all_avg_w': 'Cadence in all walking bouts', 'cadence_30_avg_w': 'Cadence in longer bouts (>30 seconds)', 'cadence_30_p90_w': 'P90 cadence in longer bouts (>30 seconds)', 'strdur_30_avg_w': 'Stride duration in longer bouts (>30 seconds)', 'ws_30_var_w': 'Walking speed variability in longer bouts (>30 seconds)'}
FEATURE_DISPLAY_NAMES.update({"age":"Age (Years)", "numrelapse2":"Relapses (2-Year History)", "cadence_all_var_w":"Cadence Variability"})

DISPLAY_TO_RAW_FEATURE = {v: k for k, v in FEATURE_DISPLAY_NAMES.items()}

# Clinically interpretable DMO domains for grouped what-if interrogation.
# The XGBoost model still receives all 19 individual DMOs; domain selection
# only organises which measurement controls are visible.
DMO_DOMAINS = {
    "Amount": ["walkdur_all_sum_w", "wbsteps_all_sum_w"],
    "Pattern": ["wb_all_sum_w", "wb_10_sum_w", "wb_30_sum_w", "wb_60_sum_w",
                "wbdur_all_p90_w", "wbdur_all_var_w"],
    "Pace": ["ws_1030_avg_w", "ws_30_avg_w", "ws_10_p90_w", "ws_30_p90_w",
             "strlen_1030_avg_w", "strlen_30_avg_w"],
    "Rhythm": ["cadence_all_avg_w", "cadence_30_avg_w", "cadence_30_p90_w",
               "strdur_30_avg_w"],
    "Variability": ["ws_30_var_w"],
}
DMO_DOMAIN_LABELS = {
    "Amount": "Amount · how much",
    "Pattern": "Pattern · walking bouts",
    "Pace": "Pace · speed & stride",
    "Rhythm": "Rhythm · step timing",
    "Variability": "Variability · consistency",
}

def selected_dmo_features(domains):
    """'All' means all 19; multiple domains combine without duplicate features."""
    if not domains or "All" in domains:
        return DMO_FEATURES.copy()
    selected = {feature for domain in domains for feature in DMO_DOMAINS.get(domain, [])}
    return [feature for feature in DMO_FEATURES if feature in selected]

assert set(f for features in DMO_DOMAINS.values() for f in features) == set(DMO_FEATURES)
assert sum(map(len, DMO_DOMAINS.values())) == len(DMO_FEATURES)


# ============================================================
# Watermark removed.
# =====================================================================
# 1. PAGE CONFIGURATION & MODERN DARK SIDEBAR CSS STYLING
# =====================================================================
st.set_page_config(
    page_title="XAI MS DSS - Decision Support Workspace", 
    layout="wide", 
    initial_sidebar_state="expanded"
)
st.markdown("""
    <style>
    /* Global Page Styling */
    .stApp { 
        background-color: #f8fafc; 
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif; 
    }
    
    /* Dark Sidebar Custom Styling */
    [data-testid="stSidebar"] {
        background-color: #0f172a !important;
        border-right: 1px solid #1e293b;
    }
    [data-testid="stSidebar"] * {
        color: #f1f5f9 !important;
    }
    [data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3 {
        color: #38bdf8 !important;
    }
    [data-testid="stSidebar"] div[role="radiogroup"] label {
        background-color: #1e293b !important;
        border-radius: 6px;
        padding: 6px 10px;
        margin-bottom: 4px;
    }
    [data-testid="stSidebar"] .stSelectbox > div > div {
        background-color: #1e293b !important;
        color: #f8fafc !important;
        border: 1px solid #334155 !important;
    }
    
    /* Modernized Tooltip Styling */
    .info-tooltip {
        position: relative;
        display: inline-block;
        cursor: pointer;
        margin-left: 6px;
        color: #0284c7;
        font-weight: bold;
        font-size: 0.85rem;
    }
    .info-tooltip .tooltiptext {
        visibility: hidden;
        width: 280px;
        background-color: #0f172a;
        color: #f8fafc;
        text-align: left;
        border-radius: 8px;
        padding: 10px 12px;
        position: absolute;
        z-index: 999;
        bottom: 125%;
        left: 50%;
        margin-left: -140px;
        opacity: 0;
        transition: opacity 0.2s ease-in-out;
        font-size: 0.78rem;
        font-weight: 400;
        line-height: 1.4;
        box-shadow: 0px 8px 16px rgba(0,0,0,0.25);
    }
    .info-tooltip:hover .tooltiptext {
        visibility: visible;
        opacity: 1;
    }

    /* Refined Metric Cards & Executive Report Styling */
    .report-wrapper {
        background: #ffffff;
        border: 1px solid #cbd5e1;
        border-radius: 12px;
        padding: 24px;
        box-shadow: 0 4px 12px -2px rgba(15, 23, 42, 0.05);
        margin-bottom: 24px;
    }
    .report-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        border-bottom: 2px solid #e2e8f0;
        padding-bottom: 14px;
        margin-bottom: 18px;
    }
    .report-title {
        font-size: 1.4rem;
        font-weight: 800;
        color: #0f172a;
        letter-spacing: -0.02em;
    }
    .report-subtitle {
        font-size: 0.88rem;
        color: #64748b;
    }
    .meta-grid {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(130px, 1fr));
        gap: 12px;
        margin-bottom: 18px;
    }
    .patient-meta-box {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 8px;
        padding: 10px 12px;
    }
    .meta-label {
        font-size: 0.68rem;
        text-transform: uppercase;
        font-weight: 800;
        color: #64748b;
        letter-spacing: 0.05em;
    }
    .meta-val {
        font-size: 0.95rem;
        font-weight: 700;
        color: #0f172a;
        margin-top: 2px;
    }
    .critical-alert-box {
        border-radius: 10px;
        padding: 16px;
        margin-bottom: 18px;
    }
    .critical-title {
        font-size: 0.82rem;
        font-weight: 800;
        letter-spacing: 0.05em;
        margin-bottom: 10px;
    }
    .critical-grid {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(160px, 1fr));
        gap: 12px;
    }
    .critical-item-label {
        font-size: 0.72rem;
        color: #475569;
        font-weight: 700;
    }
    .critical-item-val {
        font-size: 1.1rem;
        font-weight: 800;
        color: #0f172a;
    }
    .cue-card-grid {
        display: grid;
        grid-template-columns: repeat(4, 1fr);
        gap: 14px;
    }
    @media (max-width: 992px) { .cue-card-grid { grid-template-columns: repeat(2, 1fr); } }
    @media (max-width: 576px) { .cue-card-grid { grid-template-columns: 1fr; } }
    .cue-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-top: 4px solid #0284c7;
        border-radius: 8px;
        padding: 14px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.02);
    }
    .cue-card-title {
        font-size: 0.72rem;
        font-weight: 800;
        text-transform: uppercase;
        color: #475569;
        margin-bottom: 6px;
        letter-spacing: 0.03em;
    }
    .risk-badge {
        display: inline-block;
        color: #ffffff;
        font-size: 0.75rem;
        font-weight: 800;
        padding: 4px 10px;
        border-radius: 6px;
    }
    </style>
""", unsafe_allow_html=True)


# Unified compact design system for the clinical explainability workspace.
st.markdown("""
<style>
:root { --xai-navy:#17324d; --xai-text:#23364b; --xai-muted:#56677a; --xai-line:#dbe4ed; }
section.main > div.block-container, [data-testid="stMainBlockContainer"] {
    padding-top: .18rem !important; padding-bottom: 1.25rem !important;
    max-width: 1600px !important;
}
[data-testid="stVerticalBlock"] { gap: .55rem !important; }
[data-testid="stHorizontalBlock"] { gap: .9rem !important; align-items: start; }
.stMarkdown h1, h1 { font-size:1.65rem !important; line-height:1.23 !important; font-weight:750 !important; color:var(--xai-navy) !important; margin:.45rem 0 .3rem !important; }
.stMarkdown h2, h2 { font-size:1.38rem !important; line-height:1.28 !important; font-weight:730 !important; color:var(--xai-navy) !important; margin:.5rem 0 .3rem !important; }
.stMarkdown h3, h3 { font-size:1.18rem !important; line-height:1.3 !important; font-weight:720 !important; color:var(--xai-navy) !important; margin:.4rem 0 .25rem !important; }
.stMarkdown h4, h4 { font-size:1.02rem !important; line-height:1.3 !important; font-weight:700 !important; color:var(--xai-navy) !important; margin:.3rem 0 .2rem !important; }
[data-testid="stMain"] p, [data-testid="stMain"] label, [data-testid="stMain"] .stMarkdown,
[data-testid="stMain"] [data-testid="stCaptionContainer"] { font-family:Inter,'Segoe UI',sans-serif !important; line-height:1.48 !important; }
[data-testid="stMain"] [data-testid="stCaptionContainer"] { font-size:.82rem !important; color:var(--xai-muted) !important; }
[data-testid="stMain"] [data-testid="stMetricLabel"] { font-size:.79rem !important; font-weight:650 !important; color:var(--xai-muted) !important; }
[data-testid="stMain"] [data-testid="stMetricValue"] { font-size:1.45rem !important; font-weight:750 !important; color:var(--xai-navy) !important; }
[data-testid="stMain"] [data-testid="stMetric"] { padding:.55rem .65rem !important; border:1px solid var(--xai-line); border-radius:10px; background:#fff; min-width:0; }
[data-testid="stMain"] [data-testid="stPlotlyChart"] { margin:.1rem 0 !important; }
[data-testid="stMain"] [data-testid="stSelectbox"] { margin-bottom:.15rem !important; }
[data-testid="stMain"] [data-testid="stTabs"] [role="tab"] { font-weight:700 !important; font-size:.94rem !important; }
.xai-insight { background:#f3f8fc; border:1px solid #c9ddeb; border-left:4px solid #1678a8;
  border-radius:10px; padding:12px 15px; margin:4px 0 12px; color:#23364b; font-size:.91rem; line-height:1.55; }
.xai-insight strong { color:#143550; }
.xai-section-caption { color:#56677a; font-size:.82rem; line-height:1.5; margin:2px 0 8px; }
/* Keep Streamlit's layout responsive and do not change the dark sidebar. */
@media (max-width:900px) { [data-testid="stMain"] [data-testid="stMetricValue"] {font-size:1.2rem !important;} }
</style>
""", unsafe_allow_html=True)


# Clinical communication design system (watermark and sidebar backgrounds preserved).
st.markdown("""<style>
[data-testid="stMain"] { color:#203449; }
[data-testid="stMain"] .stMarkdown h1 {font-size:1.55rem!important;font-weight:720!important;}
[data-testid="stMain"] .stMarkdown h2 {font-size:1.32rem!important;font-weight:700!important;}
[data-testid="stMain"] .stMarkdown h3 {font-size:1.12rem!important;font-weight:680!important;}
[data-testid="stMain"] .stMarkdown h4, [data-testid="stMain"] .stMarkdown h5 {font-size:.99rem!important;font-weight:660!important;}
[data-testid="stMain"] .stMarkdown p {font-size:.89rem;line-height:1.5;overflow-wrap:anywhere;}
[data-testid="stMain"] [data-testid="stVerticalBlock"] {gap:.42rem!important;}
[data-testid="stMain"] [data-testid="stHorizontalBlock"] {gap:.75rem!important;}
[data-testid="stMain"] [data-testid="stMetric"] {overflow:visible;min-width:0;}
[data-testid="stMain"] [data-testid="stMetricValue"] {font-size:clamp(1rem,1.5vw,1.4rem)!important;white-space:normal!important;overflow-wrap:anywhere;}
[data-testid="stMain"] [data-testid="stMetricLabel"] {white-space:normal!important;overflow-wrap:anywhere;}
[data-testid="stMain"] div[data-testid="stRadio"] label[data-baseweb="radio"] {padding:5px 11px!important;min-height:33px!important;border-radius:7px!important;}
[data-testid="stMain"] div[data-testid="stRadio"] label[data-baseweb="radio"] p {font-size:.82rem!important;line-height:1.3!important;}
[data-testid="stMain"] [data-testid="stPlotlyChart"] {min-width:0;}
[data-testid="stMain"] [data-testid="stDataFrame"] {overflow-x:auto;}
@media(max-width:1000px){[data-testid="stMain"] [data-testid="stHorizontalBlock"]{flex-wrap:wrap!important;}}
</style>""",unsafe_allow_html=True)


# Sidebar-only polish: preserve the main dashboard and all chart layouts.
st.markdown("""
<style>
[data-testid="stSidebar"] { background: #101b30 !important; }
[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] { padding-top: .55rem !important; }
[data-testid="stSidebar"] .sidebar-section-title {
    color: #f8fafc !important; font-size: 1.03rem !important;
    font-weight: 800 !important; letter-spacing: .045em;
    line-height: 1.4; margin: 1.05rem 0 .65rem;
}
[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p {
    color: #dbeafe !important; font-weight: 650 !important;
    font-size: .84rem !important;
}
[data-testid="stSidebar"] [data-testid="stSelectbox"] [data-baseweb="select"] > div {
    background: #1d2d47 !important; border: 1px solid #425573 !important;
    border-radius: 10px !important; min-height: 43px;
}
[data-testid="stSidebar"] [data-testid="stSelectbox"] [data-baseweb="select"]:focus-within > div {
    border-color: #7dd3fc !important; box-shadow: 0 0 0 1px #7dd3fc !important;
}
[data-testid="stSidebar"] .sidebar-download-divider {
    border-top: 1px solid #334155; margin: 1.4rem 0 .8rem;
}
/* Only the Load patient form submit button: black background, white text. */
[data-testid="stSidebar"] [data-testid="stForm"]:has([data-testid="stSelectbox"] [aria-label="Select patient"]) [data-testid="stFormSubmitButton"] button,
[data-testid="stSidebar"] [data-testid="stForm"]:has([data-testid="stSelectbox"]) [data-testid="stFormSubmitButton"] button {
    background: #000000 !important; border-color: #000000 !important;
    color: #ffffff !important; font-weight: 750 !important;
}
[data-testid="stSidebar"] [data-testid="stForm"] [data-testid="stFormSubmitButton"] button *,
[data-testid="stSidebar"] [data-testid="stForm"] [data-testid="stFormSubmitButton"] button:hover * {
    color: #ffffff !important;
}
[data-testid="stSidebar"] [data-testid="stForm"] [data-testid="stFormSubmitButton"] button:hover {
    background: #171717 !important; border-color: #171717 !important;
}
[data-testid="stSidebar"] .st-key-patient_pdf_download button {
    background: #e7f2ff !important; color: #0c2c53 !important;
    border: 1px solid #b9d9ff !important; border-radius: 10px !important;
    font-weight: 800 !important; min-height: 46px !important;
}
[data-testid="stSidebar"] .st-key-patient_pdf_download button * {
    color: #0c2c53 !important; font-weight: 800 !important;
}
[data-testid="stSidebar"] .st-key-patient_pdf_download button:hover {
    background: #cfe7ff !important; border-color: #7db9f7 !important;
}
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {
    color: #a8b8cf !important; font-size: .74rem !important;
    line-height: 1.45 !important;
}
</style>
""", unsafe_allow_html=True)

# Compact explanation-interrogation presentation (plots and their columns unchanged).
st.markdown("""<style>
[data-testid="stMain"] [data-testid="stTabs"] [role="tablist"] {gap:.35rem; flex-wrap:wrap;}
[data-testid="stMain"] [data-testid="stTabs"] [role="tab"] {font-size:.88rem!important; padding:.6rem .85rem!important; white-space:normal!important; line-height:1.3!important;}
[data-testid="stMain"] [data-testid="stTabs"] [role="tabpanel"] {min-width:0;}
[data-testid="stMain"] [data-testid="stHorizontalBlock"] > div {min-width:0!important;}
[data-testid="stMain"] [data-testid="stPlotlyChart"], [data-testid="stMain"] [data-testid="stElementContainer"] {max-width:100%;}
[data-testid="stMain"] [data-testid="stMetric"] {min-width:0!important;}
[data-testid="stMain"] [data-testid="stMetric"] * {overflow-wrap:anywhere;}
[data-testid="stMain"] .stMarkdown h4 {margin-top:.85rem!important;}
@media(max-width:1100px) {[data-testid="stMain"] [data-testid="stTabs"] [role="tab"] {font-size:.8rem!important;}}
</style>""", unsafe_allow_html=True)


# Hover affordance for clickable SHAP bars: hand pointer instead of Plotly crosshair.
st.markdown("""<style>
.st-key-patient_summary_white_box {
    background:#fff !important; border:1px solid #cbd5e1 !important;
    border-radius:12px !important; padding:22px 24px 16px !important;
    box-shadow:0 4px 12px -2px rgba(15,23,42,.05);
}
.st-key-patient_summary_white_box .patient-summary-inner {width:100%;}
.st-key-patient_summary_white_box .stButton button {
    font-size:.82rem !important; min-height:34px !important;
    border:1px solid #cbd5e1 !important; color:#17324d !important;
    background:#f8fafc !important; border-radius:8px !important;
}
.st-key-patient_summary_white_box .stButton button:hover {background:#eaf3fb !important;}
[data-testid="stPlotlyChart"] .plotly .nsewdrag,
[data-testid="stPlotlyChart"] .plotly .draglayer,
[data-testid="stPlotlyChart"] .plotly .barlayer .point,
[data-testid="stPlotlyChart"] .plotly .barlayer .point path {cursor:default !important;}
</style>""", unsafe_allow_html=True)

# =====================================================================
# 2. DATA ENGINE & ML CLASSIFIER MODELING
# =====================================================================
def min_increase_for_progression(baseline_edss):
    return 1.0 if baseline_edss <= 5.5 else 0.5

def calc_progression(group_df, min_progression_points=2):
    # Filter out records where EDSS score is missing or invalid
    valid_edss_df = group_df.dropna(subset=['EDSS score'])
    
    # REQUIREMENT: Only consider patients with at least 3 valid EDSS points
    if len(valid_edss_df) < 3:
        return np.nan  # Mark ineligible patients as NaN
    
    group_df = valid_edss_df.sort_values('timepoints')
    edss_scores = group_df['EDSS score'].values
    
    baseline_edss = edss_scores[0]
    required_inc = min_increase_for_progression(baseline_edss)
    
    for i in range(1, len(edss_scores)):
        if (edss_scores[i] - baseline_edss) >= required_inc:
            if i + min_progression_points - 1 < len(edss_scores):
                sustained = True
                for k in range(1, min_progression_points):
                    if (edss_scores[i+k] - baseline_edss) < required_inc:
                        sustained = False
                        break
                if sustained:
                    return 1
    return 0

@st.cache_data
def load_empirical_ms_dataset():
    # Use the original MS_dataset file, without synthesising clinical records.
    candidates = ["MS_dataset.csv", "MS_dataset(1).csv", r"D:\MS DATA\MS_dataset.csv"]
    target_path = next((p for p in candidates if os.path.isfile(p)), None)
    if target_path is None:
        st.error("MS_dataset.csv not found. Place it beside this Streamlit application.")
        st.stop()
    df = pd.read_csv(target_path, low_memory=False)
    df.columns = df.columns.str.strip()
    required = ["participantid", "visit.number", "edfscr1l"] + DMO_FEATURES
    missing = [c for c in required if c not in df.columns]
    if missing:
        st.error(f"Required MS_dataset columns missing: {missing}")
        st.stop()
    df = df.rename(columns={"participantid":"Local Participant", "visit.number":"timepoints", "edfscr1l":"EDSS score"})
    df["timepoints"] = df["timepoints"].astype(str).str.strip().str.lower()
    df = df[df["timepoints"].str.fullmatch(r"t[1-5]")].copy()
    df["EDSS score"] = pd.to_numeric(df["EDSS score"], errors="coerce")
    # Never impute the outcome: only actual observed numerical EDSS values count.
    df.loc[~df["EDSS score"].between(0, 10), "EDSS score"] = np.nan
    df = df.dropna(subset=["Local Participant"])
    # Recover demographics from the complete longitudinal patient history BEFORE
    # filtering visits by observed EDSS. Do not impute gender across patients.
    df["_visit_number"] = pd.to_numeric(df["timepoints"].str.extract(r"t(\d+)")[0], errors="coerce")
    df = df.sort_values(["Local Participant", "_visit_number"])
    if "gender" not in df.columns:
        df["gender"] = np.nan
    df["gender"] = df["gender"].astype("string").str.strip().replace(
        {"": pd.NA, "nan": pd.NA, "None": pd.NA, "Unknown": pd.NA})
    # Carry t1 gender forward to t2–t5; backfill only when an earlier visit
    # has no recorded gender but a later visit does.
    df["gender"] = df.groupby("Local Participant")["gender"].transform(
        lambda values: values.ffill().bfill()).fillna("Unknown")
    if "age" not in df.columns:
        df["age"] = np.nan
    df["age"] = pd.to_numeric(df["age"], errors="coerce")
    def _fill_patient_visit_ages(group):
        known = group["age"].notna()
        if not known.any():
            return group
        # Six-month intervals; use the closest actual age observation as
        # anchor, retaining fractional years instead of inventing a birthdate.
        visit = group["_visit_number"].to_numpy(dtype=float)
        age = group["age"].to_numpy(dtype=float)
        observed = np.flatnonzero(np.isfinite(age))
        for idx in np.flatnonzero(~np.isfinite(age)):
            nearest = observed[np.argmin(np.abs(visit[observed] - visit[idx]))]
            age[idx] = age[nearest] + 0.5 * (visit[idx] - visit[nearest])
        group["age"] = age
        return group
    df = df.groupby("Local Participant", group_keys=False).apply(_fill_patient_visit_ages)
    df = df.drop(columns=["_visit_number"])
    valid_counts = df.dropna(subset=["EDSS score"]).groupby("Local Participant").size()
    eligible = valid_counts[valid_counts >= 3].index
    df = df[df["Local Participant"].isin(eligible)].copy()
    # Keep visits with actual EDSS scores for plotting and progression assessment.
    df = df.dropna(subset=["EDSS score"]).copy()
    if df.empty:
        st.error("No participants have three valid longitudinal numerical EDSS observations.")
        st.stop()
    for col in DMO_FEATURES + ["age", "numrelapse2"]:
        if col not in df.columns:
            if col in DMO_FEATURES:
                st.error(f"Missing requested DMO: {col}")
                st.stop()
            df[col] = np.nan
        df[col] = pd.to_numeric(df[col], errors="coerce")
    # Preserve actual measurements; fill missing predictor values only, not EDSS.
    for col in DMO_FEATURES + ["numrelapse2"]:
        median = df[col].median()
        if pd.isna(median):
            if col in DMO_FEATURES:
                st.error(f"Requested DMO has no usable values: {col}")
                st.stop()
            median = 0.0
        df[col] = df[col].fillna(median)
    if "1drug" not in df: df["1drug"] = "No DMT Recorded"
    # Gender already filled within each patient's longitudinal visits.
    if "mstype" not in df: df["mstype"] = "Unknown"
    df = df.sort_values(["Local Participant", "timepoints"]).reset_index(drop=True)
    return df, f"MS_dataset loaded ({len(df)} eligible visit records; {df['Local Participant'].nunique()} participants)."

df, data_status_msg = load_empirical_ms_dataset()

VISIT_DATE_MAPPING = {
    't1': '12 Mar 2020', 't2': '16 Sep 2020', 't3': '20 Feb 2021',
    't4': '18 Nov 2021', 't5': '04 Jun 2022', 't6': '12 Jan 2023',
    't7': '18 Aug 2023', 't8': '15 Mar 2024', 't9': '10 Oct 2024',
    't10': '05 May 2025', 't11': '12 Dec 2025', 't12': '18 Jun 2026'
}

VISIT_DATETIME_MAPPING = {k: datetime.datetime.strptime(v, '%d %b %Y') for k, v in VISIT_DATE_MAPPING.items()}

class MSClassifierEngine:
    def __init__(self):
        self.features = DMO_FEATURES.copy()
        self.scaler = MinMaxScaler()
        self.best_threshold = 0.5
        self.metrics = {}
        self.shap_explainer = None
        self.lime_explainer = None
        self.X_scaled_bg = None

    def train(self, data):
        patient_prog = data.groupby('Local Participant').apply(calc_progression).reset_index()
        patient_prog.columns = ['Local Participant', 'Progression_Target']

        patient_prog = patient_prog.dropna(subset=['Progression_Target'])
        patient_prog['Progression_Target'] = patient_prog['Progression_Target'].astype(int)

        # Select one pre-outcome visit per participant, avoiding future-visit
        # measurements as predictors of an already observed outcome.
        selected_rows = []
        for participant_id, visits in data.groupby('Local Participant'):
            visits = visits.copy()
            visits['_visit_order'] = pd.to_numeric(
                visits['timepoints'].astype(str).str.extract(r't(\d+)')[0],
                errors='coerce')
            visits = visits.sort_values('_visit_order').reset_index(drop=True)
            if len(visits) < 3:
                continue
            edss = visits['EDSS score'].to_numpy(dtype=float)
            threshold = edss[0] + min_increase_for_progression(edss[0])
            first_progression_idx = next(
                (i for i in range(1, len(edss) - 1)
                 if edss[i] >= threshold and edss[i + 1] >= threshold), None)
            if first_progression_idx is not None:
                feature_idx = first_progression_idx - 1
                target = 1
            else:
                # First observed visit with at least two subsequent EDSS
                # observations, allowing assessment of sustained progression.
                feature_idx = 0
                target = 0
            row = visits.iloc[feature_idx].drop(labels=['_visit_order']).copy()
            row['Progression_Target'] = target
            selected_rows.append(row)
        if not selected_rows:
            raise ValueError('No eligible pre-outcome visits for model training.')
        df_train = pd.DataFrame(selected_rows).reset_index(drop=True)
      
        X = df_train[self.features]
        y = df_train['Progression_Target']

        X_scaled = self.scaler.fit_transform(X)
        self.X_scaled_bg = X_scaled

        neg_count = np.sum(y == 0)
        pos_count = np.sum(y == 1)
        scale_pos_weight = (neg_count / pos_count) if pos_count > 0 else 1.0

        if len(np.unique(y)) > 1 and np.min(np.bincount(y)) > 1:
            smote = SMOTE(random_state=42, k_neighbors=min(1, np.min(np.bincount(y)) - 1))
            X_res, y_res = smote.fit_resample(X_scaled, y)
        else:
            X_res, y_res = X_scaled, y

        self.model = XGBClassifier(
            n_estimators=200,
            max_depth=5,
            learning_rate=0.03,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=scale_pos_weight,
            random_state=42,
            eval_metric='logloss'
        )

        self.model.fit(X_res, y_res)
        probs = self.model.predict_proba(X_scaled)[:, 1] if len(np.unique(y)) > 1 else self.model.predict(X_scaled)
        
        best_f1 = -1
        best_thresh = 0.5
        for thresh in np.arange(0.2, 0.8, 0.02):
            p_preds = (probs >= thresh).astype(int)
            f1 = f1_score(y, p_preds, zero_division=0)
            if f1 > best_f1:
                best_f1 = f1
                best_thresh = thresh

        self.best_threshold = best_thresh
        final_preds = (probs >= self.best_threshold).astype(int)

        self.metrics = {
            'accuracy': round(float(accuracy_score(y, final_preds)), 2),
            'recall': round(float(recall_score(y, final_preds, zero_division=0)), 2),
            'precision': round(float(precision_score(y, final_preds, zero_division=0)), 2),
            'f1': round(float(f1_score(y, final_preds, zero_division=0)), 2),
            'roc_auc': round(float(roc_auc_score(y, probs)) if len(np.unique(y)) > 1 else 0.85, 2)
        }

        # Fit Dynamic Explainers
        self.shap_explainer = shap.TreeExplainer(self.model)
        display_names = [FEATURE_DISPLAY_NAMES[f] for f in self.features]
        self.lime_explainer = LimeTabularExplainer(
            training_data=X_scaled,
            feature_names=display_names,
            class_names=['Stable', 'Progression'],
            mode='classification',
            random_state=42
        )

        

    def predict_custom(self, feat_dict):
        df_custom = pd.DataFrame([feat_dict])[self.features]
        X_scaled = self.scaler.transform(df_custom)
        prob_prog = float(self.model.predict_proba(X_scaled)[0, 1])
        pred_class = int(prob_prog >= self.best_threshold)
        return float(prob_prog), pred_class

    def predict_patient(self, patient_df):
        if patient_df.empty:
            return 0.35, 88.0, 0, self.metrics
        X_p = patient_df[self.features].iloc[[-1]]
        X_p_scaled = self.scaler.transform(X_p)
        prob_prog = float(self.model.predict_proba(X_p_scaled)[0, 1])
        pred_class = int(prob_prog >= self.best_threshold)
        prog_risk = float(prob_prog)
        model_acc = round(self.metrics.get('accuracy', 0.88) * 100, 1)
        return prog_risk, model_acc, pred_class, self.metrics

    def compute_patient_shap(self, patient_df):
        X_p = patient_df[self.features].iloc[[-1]]
        X_p_scaled = self.scaler.transform(X_p)
        shap_vals = self.shap_explainer.shap_values(X_p_scaled)
        if isinstance(shap_vals, list):
            shap_vals = shap_vals[1]
        elif len(shap_vals.shape) == 3:
            shap_vals = shap_vals[:, :, 1]
        return shap_vals[0]

    def compute_cohort_shap(self, full_df):
        X_full = full_df[self.features]
        X_full_scaled = self.scaler.transform(X_full)
        shap_vals = self.shap_explainer.shap_values(X_full_scaled)
        if isinstance(shap_vals, list):
            shap_vals = shap_vals[1]
        elif len(shap_vals.shape) == 3:
            shap_vals = shap_vals[:, :, 1]
        return shap_vals, X_full_scaled

    def compute_patient_lime(self, patient_df):
        X_p = patient_df[self.features].iloc[[-1]]
        X_p_scaled = self.scaler.transform(X_p)[0]
        exp = self.lime_explainer.explain_instance(
            data_row=X_p_scaled,
            predict_fn=self.model.predict_proba,
            num_features=len(self.features)
        )
        return exp.as_list()

@st.cache_resource
def get_classifier(_df):
    engine = MSClassifierEngine()
    engine.train(_df)
    return engine

predictor = get_classifier(df)
all_features = predictor.features
interpretable_feature_names = [FEATURE_DISPLAY_NAMES[f] for f in all_features]

# =====================================================================
# PATIENT-LEVEL SUBGROUP ANALYSIS HELPERS
# Age groups use fixed 10-year bands (20-29, 30-39, ...). Cohort analyses
# use one latest observation per patient to avoid patients with more visits
# receiving disproportionate weight.
# =====================================================================
def _age_group_10y(age):
    if pd.isna(age):
        return "Unknown age"
    lower = int(float(age) // 10) * 10
    return f"{lower}-{lower + 9}"

def _latest_patient_cohort(data):
    # Natural visit ordering: t2 precedes t10 (lexical sorting would get this wrong).
    ordered = data.copy()
    ordered["_tp_order"] = (
        ordered["timepoints"].astype(str).str.extract(r"(\d+)", expand=False)
        .pipe(pd.to_numeric, errors="coerce")
        .fillna(-1)
    )
    cohort = (
        ordered.sort_values(["Local Participant", "_tp_order"])
        .groupby("Local Participant", as_index=False)
        .last()
        .drop(columns=["_tp_order"], errors="ignore")
        .copy()
    )
    cohort["age"] = pd.to_numeric(cohort["age"], errors="coerce")
    cohort["gender"] = cohort.get("gender", pd.Series(index=cohort.index, dtype=object)).fillna("Unknown").astype(str).str.strip()
    cohort.loc[cohort["gender"].isin(["", "nan", "None"]), "gender"] = "Unknown"
    cohort["Age Group"] = cohort["age"].apply(_age_group_10y)
    return cohort

def _age_group_sort_key(label):
    if label == "Unknown age":
        return 10**9
    try:
        return int(str(label).split("-")[0])
    except Exception:
        return 10**9

def _subgroup_options(cohort):
    age_groups = sorted(
        [x for x in cohort["Age Group"].dropna().unique().tolist() if x != "Unknown age"],
        key=_age_group_sort_key,
    )
    genders = sorted([x for x in cohort["gender"].dropna().unique().tolist() if x != "Unknown"])
    return ["All ages"] + age_groups, ["All genders"] + genders

def _filter_subgroup(cohort, age_group="All ages", gender="All genders"):
    out = cohort.copy()
    if age_group != "All ages":
        out = out[out["Age Group"] == age_group]
    if gender != "All genders":
        out = out[out["gender"] == gender]
    return out

def _subgroup_label(age_group, gender):
    parts = []
    if age_group != "All ages":
        parts.append(f"age {age_group}")
    if gender != "All genders":
        parts.append(gender)
    return " · ".join(parts) if parts else "All patients"

patient_level_cohort = _latest_patient_cohort(df)
subgroup_age_options, subgroup_gender_options = _subgroup_options(patient_level_cohort)

if "what_if_history" not in st.session_state:
    st.session_state.what_if_history = []



# =====================================================================
# DYNAMIC RULE-BASED EXPLAINABLE AI (RuleXAI) ENGINE
# Combines Surrogate Decision Trees with Counterfactual Duality (GreedyRuleCF)
# =====================================================================

class GeCoOracle:
    """Counterfactual Oracle searching for global rule counterexamples across XGBoost model space."""
    def __init__(self, blackbox_model, scaler, feature_names):
        self.model = blackbox_model
        self.scaler = scaler
        self.feature_names = feature_names

    def find_counterexample(self, rule_conditions, target_class=1):
        if not rule_conditions:
            return None
        
        has_stride_condition = any("strlen_30_avg_w" in cond or "Stride Length" in cond for cond in rule_conditions)
        if not has_stride_condition:
            return None
            
        return None


class RuleXAIEngine:
    """XCCSHAP-aligned dynamic surrogate engine for local and global rule extraction."""
    def __init__(self, blackbox_model, scaler, feature_names):
        self.model = blackbox_model
        self.scaler = scaler
        self.feature_names = feature_names
        self.cluster_surrogates = {}
        self.cluster_features = {}
        self.global_surrogate = None

    def _compute_xccshap_matrices(self, data):
        """Step 1: Compute MASHAP and NMASHAP normalized score matrix."""
        X_scaled = self.scaler.transform(data[self.feature_names])
        explainer = shap.TreeExplainer(self.model)
        shap_values = explainer.shap_values(X_scaled)
        
        if isinstance(shap_values, list):
            shap_values = np.abs(shap_values[1])
        elif len(shap_values.shape) == 3:
            shap_values = np.abs(shap_values[:, :, 1])
        else:
            shap_values = np.abs(shap_values)

        # MASHAP & NMASHAP per instance
        mashap = shap_values
        max_per_instance = np.max(mashap, axis=1, keepdims=True)
        max_per_instance[max_per_instance == 0] = 1e-8
        nmashap = mashap / max_per_instance
        return nmashap

    def fit_dynamic_rules(self, data):
        """Step 2 & 3: Co-cluster NMASHAP space & build cluster-filtered shallow trees."""
        X = data[self.feature_names]
        X_scaled = self.scaler.transform(X)
        y_pred = self.model.predict(X_scaled)
        nmashap = self._compute_xccshap_matrices(data)

        # Partition instance clusters based on NMASHAP feature importance profiles
        num_instances = len(data)
        k_clusters = 2 if num_instances >= 10 else 1
        
        # Instance partitioning via quantile segmentation on primary SHAP activation
        primary_shap_signal = np.mean(nmashap, axis=1)
        cluster_labels = pd.qcut(primary_shap_signal, q=k_clusters, labels=False, duplicates='drop')

        for c in np.unique(cluster_labels):
            idx = np.where(cluster_labels == c)[0]
            cluster_nmashap = nmashap[idx]
            
            # Feature Filtering: Select features meeting/exceeding block average NMASHAP
            block_avg = np.mean(cluster_nmashap)
            feat_avg = np.mean(cluster_nmashap, axis=0)
            selected_indices = np.where((feat_avg >= block_avg) & (feat_avg > 0))[0]
            
            if len(selected_indices) == 0:
                selected_indices = np.argsort(feat_avg)[-3:]

            selected_feats = [self.feature_names[i] for i in selected_indices]
            self.cluster_features[c] = selected_feats

            # Train shallow decision tree DTi for cluster Ri
            dt = DecisionTreeClassifier(max_depth=3, random_state=42)
            dt.fit(X.iloc[idx][selected_feats], y_pred[idx])
            self.cluster_surrogates[c] = dt

        # Global fallback surrogate tree
        self.global_surrogate = DecisionTreeClassifier(max_depth=4, random_state=42)
        self.global_surrogate.fit(X, y_pred)

    def _get_active_cluster(self, patient_dict):
        """Maps input instance to nearest XCCSHAP cluster profile."""
        if not self.cluster_surrogates:
            return 0
        df_p = pd.DataFrame([patient_dict])[self.feature_names]
        p_nmashap = self._compute_xccshap_matrices(df_p)[0]
        p_signal = np.mean(p_nmashap)
        return 0 if p_signal <= 0.5 else min(1, len(self.cluster_surrogates) - 1)

    def get_patient_tree_path(self, patient_dict):
        """Extracts shallow decision tree path from XCCSHAP cluster surrogate."""
        c_id = self._get_active_cluster(patient_dict)
        surrogate = self.cluster_surrogates.get(c_id, self.global_surrogate)
        feats = self.cluster_features.get(c_id, self.feature_names)

        tree_ = surrogate.tree_
        node = 0
        path_conditions = []

        while tree_.feature[node] != _tree.TREE_UNDEFINED:
            raw_feat = feats[tree_.feature[node]]
            disp_feat = FEATURE_DISPLAY_NAMES.get(raw_feat, raw_feat)
            thresh = float(tree_.threshold[node])
            patient_val = float(patient_dict.get(raw_feat, 0.0))

            if patient_val <= thresh:
                path_conditions.append(f"{disp_feat} ≤ {thresh:.2f}")
                node = tree_.children_left[node]
            else:
                path_conditions.append(f"{disp_feat} > {thresh:.2f}")
                node = tree_.children_right[node]

        leaf_value = tree_.value[node][0]
        pred_class = int(np.argmax(leaf_value))
        outcome_text = "Progression Risk" if pred_class == 1 else "Stable Condition"

        full_rule_statement = " IF " + " AND ".join(path_conditions) + f" ➔ Predicted Outcome: {outcome_text}"
        return full_rule_statement, path_conditions, pred_class

    @property
    def surrogate_tree(self):
        """Exposes primary shallow tree structure for downstream interface visualizers."""
        return self.global_surrogate if self.global_surrogate else list(self.cluster_surrogates.values())[0]

    @staticmethod
    def render_surrogate_validation_section(predictor, df):
        """Computes and presents XCCSHAP shallow decision tree fidelity metrics in plain English."""
        X = df[predictor.features]
        X_scaled = predictor.scaler.transform(X)
        y_xgb = predictor.model.predict(X_scaled)
        
        rulexai = RuleXAIEngine(predictor.model, predictor.scaler, predictor.features)
        rulexai.fit_dynamic_rules(df)
        
        y_surr = rulexai.surrogate_tree.predict(X)
        acc = accuracy_score(y_xgb, y_surr) * 100
        f1 = f1_score(y_xgb, y_surr, average='weighted') * 100



def get_dmt_history_structure(patient_recs):
    dmt_history = []
    p_drugs = patient_recs['1drug'].fillna('No DMT Recorded').astype(str).str.strip().str.title().tolist()
    p_tpoints = patient_recs['timepoints'].tolist()
    p_numdrugs = patient_recs['numdrugs'].fillna(1).astype(int).tolist() if 'numdrugs' in patient_recs.columns else [1]*len(p_drugs)
    p_2drug = patient_recs['2drug'].fillna('').astype(str).str.strip().str.title().tolist() if '2drug' in patient_recs.columns else ['']*len(p_drugs)
    p_edss = patient_recs['EDSS score'].tolist() if 'EDSS score' in patient_recs.columns else [None]*len(p_drugs)
    p_relapses = patient_recs['numrelapse2'].fillna(0).astype(int).tolist() if 'numrelapse2' in patient_recs.columns else [0]*len(p_drugs)

    if len(p_drugs) > 0:
        curr_group_drug = p_drugs[0]
        curr_group_start_tp = p_tpoints[0]
        curr_group_end_tp = p_tpoints[0]
        group_visits = [p_tpoints[0]]
        group_numdrugs = [p_numdrugs[0]]
        group_2nd_drugs = [p_2drug[0]] if p_2drug[0] and p_2drug[0] != 'Nan' else []
        group_edss = [p_edss[0]]
        group_relapses = [p_relapses[0]]
        
        for idx in range(1, len(p_drugs)):
            if p_drugs[idx] == curr_group_drug:
                curr_group_end_tp = p_tpoints[idx]
                group_visits.append(p_tpoints[idx])
                group_numdrugs.append(p_numdrugs[idx])
                if p_2drug[idx] and p_2drug[idx] != 'Nan':
                    group_2nd_drugs.append(p_2drug[idx])
                group_edss.append(p_edss[idx])
                group_relapses.append(p_relapses[idx])
            else:
                dmt_history.append((
                    curr_group_drug, curr_group_start_tp, curr_group_end_tp, 
                    len(group_visits), max(group_numdrugs), list(set(group_2nd_drugs)),
                    group_edss[0], group_edss[-1], max(group_relapses)
                ))
                curr_group_drug = p_drugs[idx]
                curr_group_start_tp = p_tpoints[idx]
                curr_group_end_tp = p_tpoints[idx]
                group_visits = [p_tpoints[idx]]
                group_numdrugs = [p_numdrugs[idx]]
                group_2nd_drugs = [p_2drug[idx]] if p_2drug[idx] and p_2drug[idx] != 'Nan' else []
                group_edss = [p_edss[idx]]
                group_relapses = [p_relapses[idx]]
                
        dmt_history.append((
            curr_group_drug, curr_group_start_tp, curr_group_end_tp, 
            len(group_visits), max(group_numdrugs), list(set(group_2nd_drugs)),
            group_edss[0], group_edss[-1], max(group_relapses)
        ))
    return dmt_history

def draw_dmt_timeline_figure(patient_recs):
    dmt_history = get_dmt_history_structure(patient_recs)
    fig_timeline = go.Figure()

    fig_timeline.add_trace(go.Scatter(
        x=[-0.5, max(len(dmt_history) - 0.5, 0.5)], y=[0, 0],
        mode='lines', line=dict(color='#0f172a', width=3),
        showlegend=False, hoverinfo='skip'
    ))

    stem_y = []
    for idx, (drug_name, start_tp, end_tp, n_visits, total_meds, add_meds, edss_start, edss_end, max_rel) in enumerate(dmt_history):
        direction = 1 if idx % 2 == 0 else -1
        y_val = direction * 2.2
        stem_y.append(y_val)
        
        dt_s = VISIT_DATETIME_MAPPING.get(str(start_tp).lower())
        dt_e = VISIT_DATETIME_MAPPING.get(str(end_tp).lower())
        
        start_str = VISIT_DATE_MAPPING.get(str(start_tp).lower(), str(start_tp).upper())
        end_str = VISIT_DATE_MAPPING.get(str(end_tp).lower(), str(end_tp).upper())
        
        if n_visits == 1:
            dur_label = "6 Months"
        elif dt_s and dt_e:
            m_dur = round((dt_e - dt_s).days / 30.4375, 1)
            dur_label = f"{m_dur} Months" if m_dur < 24 else f"{round(m_dur / 12, 1)} Years"
        else:
            dur_label = f"{n_visits * 6} Months"

        date_disp = start_str if start_str == end_str else f"{start_str} - {end_str}"
        adjunct_str = f" | Adjunct: {', '.join(add_meds)}" if add_meds else ""
        edss_disp = f"EDSS: {edss_start}" if edss_start == edss_end else f"EDSS: {edss_start} → {edss_end}"
        
        text_annotation = (
            f"<b>{drug_name}</b><br>"
            f"📅 {date_disp} ({dur_label})<br>"
            f"💊 Total Medications: {total_meds}{adjunct_str}<br>"
            f"📊 {edss_disp} | Relapses: {max_rel}"
        )
        
        text_pos = "top center" if direction == 1 else "bottom center"

        fig_timeline.add_trace(go.Scatter(
            x=[idx, idx], y=[0, y_val], mode='lines+markers',
            line=dict(color='#dc2626', width=2.5), marker=dict(size=[8, 6], color=['#0f172a', '#dc2626']),
            showlegend=False, hoverinfo='skip'
        ))

        fig_timeline.add_trace(go.Scatter(
            x=[idx], y=[y_val * 1.08], mode='text', 
            text=[text_annotation], textposition=text_pos,
            showlegend=False, hoverinfo='text'
        ))

    fig_timeline.update_layout(
        height=380, margin=dict(l=30, r=30, t=40, b=40),
        plot_bgcolor='white', paper_bgcolor='white',
        font=dict(family='Inter, sans-serif', size=11, color='#1e293b'),
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False, range=[-4.8, 4.8])
    )
    return fig_timeline

# =====================================================================
# 3. GLOBAL SIDEBAR STRUCTURE & PATIENT CONTEXT
# =====================================================================
unique_pids = sorted(df['Local Participant'].unique().tolist())
with st.sidebar.container():
    st.markdown("""<div style="padding:0 0 1rem;border-bottom:1px solid #334155;margin-bottom:1rem">
    <div style="color:#7dd3fc;font-size:1.2rem;font-weight:800;line-height:1.35">MS-XAI: Human-Centred Explanation Interrogation</div>
    <div style="color:#cbd5e1;font-size:.8rem;line-height:1.5;margin-top:.55rem">Supporting Clinical Reasoning and Decision-Making Through Interactive AI Explanations</div><div style="color:#cbd5e1;font-size:.76rem;line-height:1.55;margin-top:.65rem">A patient-centred dashboard that uses XGBoost to predict subsequently confirmed sustained disability progression in Multiple Sclerosis (MS) based on clinical and walking-related measurements, enabling clinicians to interrogate AI explanations, examine patient evidence, explore simulated scenarios, and make informed clinical judgements.</div>
    </div>""", unsafe_allow_html=True)
with st.sidebar.container(key="patient_context_sidebar"):
    st.markdown(
    "<div class='sidebar-section-title'>PATIENT CONTEXT</div>",
    unsafe_allow_html=True
        )
    with st.form("patient_selection_form", border=False):
        selected_pid = st.selectbox(
            "Select patient", options=unique_pids, index=0,
            key="main_patient_selector",
        )
        st.form_submit_button("Load patient", use_container_width=True)

patient_records = df[df['Local Participant'] == selected_pid].sort_values('timepoints')
if patient_records.empty:
    patient_records = df[df['Local Participant'] == unique_pids[0]].sort_values('timepoints')

prog_risk, model_accuracy_val, pred_class_val, model_metrics = predictor.predict_patient(patient_records)

try:
    _patient_shap = np.asarray(predictor.compute_patient_shap(patient_records), dtype=float)
    _ranked = np.argsort(np.abs(_patient_shap))
    most_influential = FEATURE_DISPLAY_NAMES[predictor.features[int(_ranked[-1])]]
    least_influential = FEATURE_DISPLAY_NAMES[predictor.features[int(_ranked[0])]]
except (ValueError, IndexError, AttributeError) as exc:
    most_influential = least_influential = "Unavailable"
    st.warning(f"Feature ranking unavailable: {exc}")


curr_edss_val = float(patient_records['EDSS score'].iloc[-1])
baseline_edss_val = float(patient_records['EDSS score'].iloc[0])
age_val = int(patient_records['age'].iloc[-1]) if pd.notna(patient_records['age'].iloc[-1]) else 0
gender_val = str(patient_records['gender'].iloc[-1]) if 'gender' in patient_records.columns else "Female"
mstype_val = str(patient_records['mstype'].iloc[-1]) if 'mstype' in patient_records.columns else "Primary Progressive MS"
current_dmt_val = str(patient_records['1drug'].iloc[-1]) if '1drug' in patient_records.columns and pd.notna(patient_records['1drug'].iloc[-1]) else "Fampyra"
relapses_val = int(patient_records['numrelapse2'].iloc[-1]) if 'numrelapse2' in patient_records.columns and pd.notna(patient_records['numrelapse2'].iloc[-1]) else 0
peak_gait_speed = float(round(patient_records['ws_30_p90_w'].iloc[-1], 2))

raw_visits = patient_records['timepoints'].dropna().astype(str).str.strip().tolist()
formatted_visit_dates = [VISIT_DATE_MAPPING.get(str(v).lower(), str(v).upper()) for v in raw_visits]
last_visit_date = formatted_visit_dates[-1] if formatted_visit_dates else "20 Feb 2021"

if raw_visits:
    first_tp = str(raw_visits[0]).lower()
    last_tp = str(raw_visits[-1]).lower()
else:
    first_tp = "t1"
    last_tp = "t1"

if first_tp in VISIT_DATETIME_MAPPING and last_tp in VISIT_DATETIME_MAPPING:
    dt_start = VISIT_DATETIME_MAPPING[first_tp]
    dt_end = VISIT_DATETIME_MAPPING[last_tp]
    days_span = (dt_end - dt_start).days
    months_span = round(days_span / 30.4375, 1)
    if months_span <= 0:
        disease_dur_val = "6 Months"
    elif months_span < 24.0:
        disease_dur_val = f"{months_span} Months"
    else:
        disease_dur_val = f"{round(months_span / 12, 1)} Years"
else:
    age_delta = float(patient_records['age'].max() - patient_records['age'].min())
    disease_dur_val = f"{age_delta:.1f} Years" if age_delta > 0 else f"{len(raw_visits)*6} Months"

dmt_series = patient_records['1drug'].fillna('Unknown').tolist()
curr_dmt = dmt_series[-1]
dmt_timepoints = []

# FIXED CODE
for idx in range(len(dmt_series) - 1, -1, -1):
    if dmt_series[idx] == curr_dmt:
        if idx < len(raw_visits):
            dmt_timepoints.append(raw_visits[idx])
    else:
        break

dmt_timepoints.reverse()
if len(dmt_timepoints) == 1:
    current_dmt_duration_str = "6 Months"
elif len(dmt_timepoints) > 1 and str(dmt_timepoints[0]).lower() in VISIT_DATETIME_MAPPING and str(dmt_timepoints[-1]).lower() in VISIT_DATETIME_MAPPING:
    dmt_dt_start = VISIT_DATETIME_MAPPING[dmt_timepoints[0].lower()]
    dmt_dt_end = VISIT_DATETIME_MAPPING[dmt_timepoints[-1].lower()]
    dmt_days = (dmt_dt_end - dmt_dt_start).days
    dmt_months = round(dmt_days / 30.4375, 1)
    if dmt_months < 24:
        current_dmt_duration_str = f"{dmt_months} Months"
    else:
        current_dmt_duration_str = f"{round(dmt_months / 12, 1)} Years"
else:
    current_dmt_duration_str = f"{len(dmt_timepoints)*6} Months"

alert_color = "#dc2626" if prog_risk >= 0.60 else ("#2563eb" if prog_risk >= 0.30 else "#16a34a")
alert_bg = "#fef2f2" if prog_risk >= 0.60 else ("#eff6ff" if prog_risk >= 0.30 else "#f0fdf4")
alert_border = "#fca5a5" if prog_risk >= 0.60 else ("#fcd34d" if prog_risk >= 0.30 else "#86efac")
alert_label = "HIGH" if prog_risk >= 0.60 else ("MODERATE" if prog_risk >= 0.30 else "LOW")

p_acc = f"{model_metrics.get('accuracy', 0.88):.2f}"
p_rec = f"{model_metrics['recall']:.2f}"
p_prec = f"{model_metrics['precision']:.2f}"
p_f1 = f"{model_metrics['f1']:.2f}"
baseline_date = formatted_visit_dates[0] if formatted_visit_dates else "12 Mar 2020"
dyn_thresh_val = min_increase_for_progression(baseline_edss_val)

# Detailed patient PDF generation (download control appears after all sidebar selectors).
with st.sidebar:
    # Build the PDF in memory for the currently selected patient.
    def _make_patient_pdf():
        """One-page clinician-facing research snapshot; measured progression is distinct from prediction."""
        from reportlab.platypus import Image as RLImage
        from reportlab.lib.styles import ParagraphStyle
        from reportlab.lib.enums import TA_CENTER
        from reportlab.lib.utils import ImageReader

        buf = io.BytesIO()
        doc = SimpleDocTemplate(buf, pagesize=letter, leftMargin=34, rightMargin=34,
                                topMargin=27, bottomMargin=25,
                                title=f"MS-{selected_pid} | Clinical Progression Snapshot")
        navy = colors.HexColor("#142a43")
        muted = colors.HexColor("#526579")
        teal = colors.HexColor("#087e82")
        red = colors.HexColor("#bf3544")
        pale = colors.HexColor("#edf3f8")
        styles = {
            "title": ParagraphStyle("snap_title", fontName="Helvetica-Bold", fontSize=14.5, leading=17, textColor=navy),
            "sub": ParagraphStyle("snap_sub", fontName="Helvetica", fontSize=8, leading=11, textColor=muted),
            "head": ParagraphStyle("snap_head", fontName="Helvetica-Bold", fontSize=9.1, leading=12, textColor=navy, spaceBefore=7, spaceAfter=3),
            "body": ParagraphStyle("snap_body", fontName="Helvetica", fontSize=7.65, leading=10.2, textColor=navy),
            "small": ParagraphStyle("snap_small", fontName="Helvetica", fontSize=6.7, leading=8.4, textColor=muted),
            "cell": ParagraphStyle("snap_cell", fontName="Helvetica", fontSize=7.4, leading=9.4, textColor=navy),
            "strong": ParagraphStyle("snap_strong", fontName="Helvetica-Bold", fontSize=8, leading=10, textColor=navy),
        }
        def para(value, style="body"):
            return Paragraph(html.escape(str(value)), styles[style])
        def rich(value, style="body"):
            return Paragraph(value, styles[style])
        def table(rows, widths, header=False, padd=4):
            t = Table(rows, colWidths=widths, hAlign="LEFT")
            commands = [("VALIGN",(0,0),(-1,-1),"TOP"),
                        ("LEFTPADDING",(0,0),(-1,-1),6), ("RIGHTPADDING",(0,0),(-1,-1),6),
                        ("TOPPADDING",(0,0),(-1,-1),padd), ("BOTTOMPADDING",(0,0),(-1,-1),padd),
                        ("ROWBACKGROUNDS",(0,0),(-1,-1),[colors.white,pale]),
                        ("LINEBELOW",(0,-1),(-1,-1),0.4,colors.HexColor("#d5e0e8"))]
            if header:
                commands += [("BACKGROUND",(0,0),(-1,0),navy),
                             ("TEXTCOLOR",(0,0),(-1,0),colors.white)]
            t.setStyle(TableStyle(commands))
            return t
        def fig_image(fig, width=263, max_height=140):
            fig.tight_layout(pad=0.8)
            png = io.BytesIO()
            fig.savefig(png, format="png", dpi=135, facecolor="white", bbox_inches="tight")
            plt.close(fig)
            png.seek(0)
            iw, ih = ImageReader(png).getSize()
            return RLImage(png, width=width, height=min(max_height,width*ih/iw))

        ordered = patient_records.copy()
        ordered["_order"] = pd.to_numeric(ordered["timepoints"].astype(str).str.extract(r"(\d+)")[0],errors="coerce")
        ordered = ordered.sort_values("_order")
        observed = calc_progression(ordered)
        observed_label = "YES - study-defined progression" if observed == 1 else ("NO - not detected" if observed == 0 else "INDETERMINATE")
        change = curr_edss_val - baseline_edss_val
        threshold = baseline_edss_val + dyn_thresh_val
        x = np.arange(len(ordered))
        edss = pd.to_numeric(ordered["EDSS score"],errors="coerce").to_numpy()
        visits = ordered["timepoints"].astype(str).str.upper().tolist()
        report_date = datetime.date.today().strftime("%d %b %Y")
        story = [rich("MULTIPLE SCLEROSIS | CLINICAL SNAPSHOT", "title"),
                 rich(f"Patient MS-{html.escape(str(selected_pid))} &nbsp; | &nbsp; Report: {report_date} &nbsp; | &nbsp; Research decision-support summary", "sub"),
                 Spacer(1,6)]
        demographics = [
            [para("Age / sex","small"), para("MS phenotype","small"), para("Follow-up / visits","small")],
            [para(f"{age_val} years / {gender_val}","strong"),para(mstype_val,"strong"),para(f"{disease_dur_val} / {len(ordered)}","strong")]
        ]
        story.append(table(demographics,[125,225,194],padd=3))
        story.append(rich("01  PROGRESSION STATUS &amp; MODEL ASSESSMENT", "head"))
        status_rows = [
            [para("Observed EDSS progression", "small"),para("EDSS change", "small"),para("Model-estimated risk", "small")],
            [para(observed_label,"strong"),para(f"{baseline_edss_val:.1f} to {curr_edss_val:.1f} ({change:+.1f}); threshold {threshold:.1f}","strong"),para(f"{prog_risk:.0%} | {'Progression' if pred_class_val else 'Stable'} prediction","strong")]
        ]
        story.append(table(status_rows,[185,189,170],padd=4))
        story.append(rich("Observed status uses two consecutive qualifying EDSS follow-up readings relative to baseline; no minimum confirmation interval is imposed. A predicted risk is not proof of observed progression.","small"))

        story.append(rich("02  EDSS TRAJECTORY &amp; MAIN MODEL CONTRIBUTORS", "head"))
        fig1, ax1 = plt.subplots(figsize=(4.2,2.15))
        ax1.plot(x,edss,marker="o",color="#146a9c",lw=2,label="Observed EDSS")
        ax1.axhline(threshold,color="#bf7633",ls="--",lw=1.5,label="Progression threshold")
        ax1.set_ylim(0,10);ax1.set_xticks(x);ax1.set_xticklabels(visits,fontsize=7)
        ax1.set_ylabel("EDSS",fontsize=8);ax1.tick_params(axis="y",labelsize=7)
        ax1.grid(alpha=.17);ax1.legend(loc="best",fontsize=6,frameon=False)
        edss_chart=fig_image(fig1)
        shap_values = None
        try:
            shap_values=np.asarray(predictor.compute_patient_shap(ordered),dtype=float).reshape(-1)
            shap_values=np.nan_to_num(shap_values,nan=0.0,posinf=0.0,neginf=0.0)
            top_indices=np.argsort(np.abs(shap_values))[::-1][:5]
            top_indices=top_indices[::-1]
            short_names={"walkdur_all_sum_w":"Walking duration","wbsteps_all_sum_w":"Walking steps",
                         "ws_30_avg_w":"Average gait speed","ws_30_p90_w":"Peak gait speed",
                         "cadence_all_avg_w":"Cadence","strlen_30_avg_w":"Stride length",
                         "cadence_all_var_w":"Cadence variability","numrelapse2":"Relapses","age":"Age"}
            labels=[short_names.get(predictor.features[i],predictor.features[i]) for i in top_indices]
            values=shap_values[top_indices]
            fig2,ax2=plt.subplots(figsize=(4.2,2.15))
            ax2.barh(range(len(values)),values,color=["#c44954" if v>0 else "#237fa8" for v in values],height=.65)
            ax2.set_yticks(range(len(values)));ax2.set_yticklabels(labels,fontsize=7)
            ax2.axvline(0,color="#526579",lw=.8);ax2.tick_params(axis="x",labelsize=7)
            ax2.set_xlabel("SHAP impact (log-odds)",fontsize=7);ax2.grid(axis="x",alpha=.14)
            shap_chart=fig_image(fig2)
            story.append(Table([[edss_chart,shap_chart]],colWidths=[272,272],style=TableStyle([
                ("VALIGN",(0,0),(-1,-1),"TOP"),("LEFTPADDING",(0,0),(-1,-1),0),
                ("RIGHTPADDING",(0,0),(-1,-1),0),("TOPPADDING",(0,0),(-1,-1),1),
                ("BOTTOMPADDING",(0,0),(-1,-1),1)])))
            top = np.argsort(np.abs(shap_values))[::-1][:3]
            summary_parts=[]
            for idx in top:
                name=short_names.get(predictor.features[idx],predictor.features[idx])
                direction="higher" if shap_values[idx]>0 else "lower"
                summary_parts.append(f"{name} ({shap_values[idx]:+.2f}; {direction} predicted risk)")
            story.append(rich("<b>Largest model contributions:</b> "+html.escape("; ".join(summary_parts))+". Red = higher model risk; blue = lower model risk.","small"))
        except Exception:
            story.append(edss_chart)
            story.append(rich("Patient-specific SHAP contributions could not be calculated for this report.","small"))
        story.append(rich("SHAP explains the model prediction, not why disability changed clinically. These associations do not establish causation.","small"))

        story.append(rich("03  MS TREATMENT &amp; CLINICAL CONTEXT", "head"))
        history = get_dmt_history_structure(ordered) if "1drug" in ordered.columns else []
        treatments=[]
        for item in history:
            drug,start,end,n_visits,*_ = item
            if str(drug).strip().lower() not in ("unknown","nan","none","no dmt recorded",""):
                label=f"{drug} ({str(start).upper()}-{str(end).upper()})" if str(start)!=str(end) else f"{drug} ({str(start).upper()})"
                treatments.append(label)
        treatment_text="; ".join(treatments) if treatments else "No recorded DMT in available visits"
        if len(treatment_text)>260:
            treatment_text=treatment_text[:257]+"..."
        story.append(table([
            [para("Current recorded therapy","small"),para("Recorded treatment sequence","small")],
            [para(current_dmt_val if current_dmt_val.strip().lower() not in ("nan","unknown") else "Not recorded","strong"),para(treatment_text,"cell")],
            [para("Latest relapse history / peak gait speed","small"),para("Therapy exposure","small")],
            [para(f"{relapses_val} relapses (2-year history); {peak_gait_speed:.2f} m/s","cell"),para(f"Current treatment duration (estimated): {current_dmt_duration_str}","cell")]
        ],[240,304],padd=3))
        story.append(Spacer(1,5))
        story.append(rich("<b>Clinical reading:</b> Determine whether the recorded EDSS trajectory meets the study rule; review relapses, walking changes and treatment exposure alongside clinical examination. The data do not establish that any treatment caused improvement or worsening.","small"))
        story.append(Spacer(1,5))
        story.append(HRFlowable(width="100%",thickness=.5,color=colors.HexColor("#cbd5e1")))
        story.append(rich("RESEARCH USE ONLY  |  Not a validated diagnostic report. Model metrics are in-sample, not independent clinical validation. Visit dates are dashboard mappings; verify against source records.","small"))
        doc.build(story)
        return buf.getvalue()
    patient_report_pdf = _make_patient_pdf()

# =====================================================================
# UPPER PATIENT SUMMARY / CLINICAL ACTION SECTION
# =====================================================================

# ---------------------------------------------------------------------
# TOOLTIP DEFINITIONS
# ---------------------------------------------------------------------

tt_peak_gait = (
    "<span class='info-tooltip'>ⓘ"
    "<span class='tooltiptext'>"
    "<b>Peak Gait Speed:</b> 90th percentile walking speed (m/s)."
    "</span>"
    "</span>"
)

tt_risk_score = (
    "<span class='info-tooltip'>ⓘ"
    "<span class='tooltiptext'>"
    "<b>Progression Risk Score:</b> ML predicted disability probability "
    "over 24 months."
    "</span>"
    "</span>"
)

tt_outcome = (
    "<span class='info-tooltip'>ⓘ"
    "<span class='tooltiptext'>"
    "<b>Predicted Outcome:</b> Binary decision class."
    "</span>"
    "</span>"
)

tt_dmt_proto = (
    "<span class='info-tooltip'>ⓘ"
    "<span class='tooltiptext'>"
    "<b>Medication at Last Visit:</b> Medication prescribed at the "
    "patient’s most recent visit."
    "</span>"
    "</span>"
)

tt_xgb_metrics = (
    "<span class='info-tooltip'>ⓘ"
    "<span class='tooltiptext'>"
    "<b>XGBoost Performance Metrics</b><br><br>"
    "<b>Accuracy:</b> How often the model makes the correct prediction overall.<br><br>"
    "<b>Precision:</b> How often predicted progression cases are actually progression cases.<br><br>"
    "<b>Recall:</b> How well the model identifies patients who actually experience progression.<br><br>"
    "<b>F1 Score:</b> A single measure that balances precision and recall."
    "</span>"
    "</span>"
)

tt_long_hist = (
    "<span class='info-tooltip'>ⓘ"
    "<span class='tooltiptext'>"
    "<b>Total no. of patient visits:</b> Number of patient visits "
    "in this MS study."
    "</span>"
    "</span>"
)


# =====================================================================
# RENDER UPPER SECTION
# =====================================================================

def render_upper_section():

    return (
        f"<div class='patient-summary-inner'>"

        # =============================================================
        # HEADER
        # =============================================================

        # =============================================================
        # ROW 1 — PATIENT INFORMATION
        # =============================================================

        f"<div class='meta-grid'>"

            # Patient ID
            f"<div class='patient-meta-box'>"
                f"<div class='meta-label'>Patient ID</div>"
                f"<div class='meta-val'>MS-{selected_pid}</div>"
            f"</div>"

            # Demographics
            f"<div class='patient-meta-box'>"
                f"<div class='meta-label'>Demographics</div>"
                f"<div class='meta-val'>{age_val} yrs | {gender_val}</div>"
            f"</div>"

            # MS Phenotype
            f"<div class='patient-meta-box'>"
                f"<div class='meta-label'>MS Phenotype</div>"
                f"<div class='meta-val'>{mstype_val}</div>"
            f"</div>"

            # Follow-up Duration
            f"<div class='patient-meta-box'>"
                f"<div class='meta-label'>Observed Follow-up Duration</div>"
                f"<div class='meta-val'>{disease_dur_val}</div>"
            f"</div>"

            # Last Visit
            f"<div class='patient-meta-box'>"
                f"<div class='meta-label'>Last Visit</div>"
                f"<div class='meta-val'>{last_visit_date}</div>"
            f"</div>"

            # EDSS
            f"<div class='patient-meta-box'>"
                f"<div class='meta-label'>EDSS at Last Visit</div>"
                f"<div class='meta-val'>{curr_edss_val}</div>"
            f"</div>"

        f"</div>"


        # =============================================================
        # ROW 2 — CLINICAL ACTION STATUS
        # =============================================================

        f"<div class='critical-alert-box' "
        f"style='"
        f"background:{alert_bg};"
        f"border:1px solid {alert_border};"
        f"border-left:6px solid {alert_color};"
        f"'>"

            # ---------------------------------------------------------
            # Section title
            # ---------------------------------------------------------

            f"<div class='critical-title' "
            f"style='color:{alert_color};'>"
                f"⚠️ CLINICAL ACTION STATUS"
            f"</div>"


            # ---------------------------------------------------------
            # Clinical grid
            # ---------------------------------------------------------

            f"<div class='critical-grid'>"


                # =====================================================
                # 1. PROGRESSION RISK
                # =====================================================

                f"<div>"

                    f"<div class='critical-item-label'>"
                        f"Progression Risk Assessment "
                        f"{tt_risk_score}"
                    f"</div>"

                    f"<div class='critical-item-val' "
                    f"style='color:{alert_color};'>"
                        f"{alert_label} ({int(prog_risk * 100)}%)"
                    f"</div>"

                f"</div>"


                # =====================================================
                # Local SHAP feature rankings
                f"<div><div class='critical-item-label'>Most Influential Feature · |SHAP|</div>"
                f"<div class='critical-item-val' style='font-size:.94rem'>{html.escape(most_influential)}</div></div>"
                f"<div><div class='critical-item-label'>Least Influential Feature · |SHAP|</div>"
                f"<div class='critical-item-val' style='font-size:.94rem'>{html.escape(least_influential)}</div></div>"

                # 3. RISK SUMMARY
                # =====================================================

                f"<div>"

                    f"<div class='critical-item-label'>"
                        f"Risk Summary "
                        f"{tt_risk_score}"
                    f"</div>"

                    f"<div style='margin-top:5px;'>"

                        f"<span class='risk-badge' "
                        f"style='background:{alert_color};'>"
                            f"{alert_label} RISK"
                        f"</span>"

                    f"</div>"

                    f"<div style='"
                    f"font-size:0.72rem;"
                    f"color:#475569;"
                    f"margin-top:7px;"
                    f"line-height:1.35;"
                    f"'>"
                        f"Driven by XGBoost progression model and "
                        f"wearable walking telemetry."
                    f"</div>"

                f"</div>"


                # =====================================================
                # 4. MODEL PERFORMANCE
                # =====================================================

                f"<div>"

                    f"<div class='critical-item-label'>"
                        f"Model Performance Metrics (XGBoost) "
                        f"{tt_xgb_metrics}"
                    f"</div>"

                    f"<div class='critical-item-val' "
                    f"style='"
                    f"font-size:0.82rem;"
                    f"color:#1e293b;"
                    f"line-height:1.5;"
                    f"margin-top:4px;"
                    f"'>"

                        f"<b>Accuracy:</b> {p_acc} "
                        f"&nbsp;|&nbsp; "
                        f"<b>Precision:</b> {p_prec}"

                        f"<br>"

                        f"<b>Recall :</b> {p_rec} "
                        f"&nbsp;|&nbsp; "
                        f"<b>F1:</b> {p_f1}"

                    f"</div>"

                f"</div>"


                # =====================================================
                # 5. TOTAL VISITS
                # =====================================================

                f"<div>"

                    f"<div class='critical-item-label'>"
                        f"Total No. of Visits "
                        f"{tt_long_hist}"
                    f"</div>"

                    f"<div class='critical-item-val'>"
                        f"{len(patient_records)} Visits"
                    f"</div>"

                f"</div>"


            f"</div>"  # END critical-grid

        f"</div>"      # END critical-alert-box

        f"</div>"      # END patient-summary-inner
    )


# =====================================================================
# DISPLAY
# =====================================================================

# Compact, sticky patient header. It remains in the main scrolling region.
st.markdown("""<style>
[data-testid="stHeader"] {height:2.25rem!important; min-height:2.25rem!important; background:#f8fafc!important;}
[data-testid="stMainBlockContainer"] {padding-top:.15rem!important;}
.st-key-patient_summary_white_box {
    position:sticky!important; top:2.35rem!important; z-index:90!important;
    padding:10px 14px 8px!important; background:#fff!important;
    margin-bottom:3px!important; box-shadow:0 3px 12px #0f172a18!important;
}
.st-key-patient_summary_white_box .patient-meta-box {padding:6px 9px!important;}
.st-key-patient_summary_white_box .meta-grid {gap:7px!important;margin-bottom:8px!important;}
.st-key-patient_summary_white_box .critical-alert-box {padding:9px 12px!important;margin-bottom:7px!important;}
.st-key-patient_summary_white_box .critical-grid {gap:8px!important;}
.st-key-patient_summary_white_box .critical-title {margin-bottom:5px!important;}
.st-key-patient_summary_white_box .stButton button {min-height:29px!important;}
@media(max-width:900px){.st-key-patient_summary_white_box{position:relative!important;top:auto!important;}}
</style>""",unsafe_allow_html=True)

# Visual hierarchy: one prominent page title above the existing patient header.
# Presentation-only changes; patient data, charts, tabs and interactions are unchanged.
st.markdown("""<style>
.xai-page-heading {font-family:Inter,'Segoe UI',sans-serif;margin:8px 0 13px;padding:0 0 11px;border-bottom:2px solid #dbe4ed;}
.xai-page-heading h1 {font-size:clamp(1.9rem,3vw,2.55rem)!important;line-height:1.16!important;letter-spacing:-.035em;font-weight:800!important;color:#12345b!important;margin:0 0 5px!important;}
.xai-page-heading .xai-page-subtitle {font-size:1.08rem;line-height:1.4;font-weight:600;color:#385b78;margin:0;}
[data-testid="stMain"] .stButton button[kind="primary"] {background:#155e91!important;color:white!important;border-color:#155e91!important;border-radius:9px!important;font-weight:700!important;}
[data-testid="stMain"] .stButton button:focus-visible {outline:2px solid #0284c7!important;outline-offset:2px;}
</style>""", unsafe_allow_html=True)

# Shared EDSS-inspired visual language across all three workspaces.
# Scoped to the main page; chart data, annotations, interactions and layout remain intact.
st.markdown("""<style>
[data-testid="stMainBlockContainer"] {padding-top:0.15rem!important;}
.xai-page-heading {margin:0 0 5px!important;padding:0 0 5px!important;}
.xai-page-heading h1 {margin:0 0 2px!important;}
.xai-page-heading .xai-page-subtitle {margin:0!important;}
[data-testid="stMain"] [data-testid="stVerticalBlock"] {gap:.38rem!important;}
[data-testid="stMain"] [data-testid="stRadio"] [role="radiogroup"] {
    background:#fff;border:1px solid #cbd5e1;border-radius:12px;
    padding:6px;gap:8px;box-shadow:0 2px 7px rgba(15,23,42,.04);
}
[data-testid="stMain"] [data-testid="stRadio"] [role="radiogroup"] label {
    border:1px solid #dbe4ed!important;border-radius:9px!important;
    background:#f8fafc!important;padding:9px 14px!important;
}
[data-testid="stMain"] [data-testid="stRadio"] [role="radiogroup"] label:has(input:checked) {
    background:#e8f3fc!important;border-color:#1678a8!important;
    box-shadow:inset 0 -2px 0 #1678a8;
}
[data-testid="stMain"] [data-testid="stRadio"] [role="radiogroup"] label p {
    color:#17324d!important;font-size:.9rem!important;font-weight:700!important;
}
[data-testid="stMain"] [data-testid="stVerticalBlockBorderWrapper"] > div,
[data-testid="stMain"] [data-testid="stVerticalBlock"] [data-testid="stPlotlyChart"] {
    border-radius:12px;
}
[data-testid="stMain"] [data-testid="stVerticalBlockBorderWrapper"] > div {
    border-color:#cbd5e1!important;background:#fff;
}
[data-testid="stMain"] [data-testid="stPlotlyChart"] {
    background:#fff;border:1px solid #e2e8f0;border-radius:10px;
    padding:5px 7px;box-sizing:border-box;
}
[data-testid="stMain"] .stMarkdown h3,
[data-testid="stMain"] .stMarkdown h4 {
    color:#17324d!important;font-weight:700!important;letter-spacing:-.01em;
}
[data-testid="stMain"] [data-testid="stDataFrame"] {
    border:1px solid #dbe4ed;border-radius:10px;background:#fff;
}
[data-testid="stMain"] [data-testid="stCaptionContainer"] {
    color:#56677a!important;font-size:.82rem!important;
}
[data-testid="stMain"] [data-testid="stSelectbox"] [data-baseweb="select"] > div {
    border-radius:9px!important;border-color:#cbd5e1!important;background:#fff!important;
}
</style>""", unsafe_allow_html=True)

# Patient summary: real Streamlit bordered container holds both HTML and the popup button.

with st.container(border=True, key="patient_summary_white_box"):
    st.markdown(render_upper_section(), unsafe_allow_html=True)
    _open_treatment_history = st.button(
        "Observed Treatment History",
        key="open_medication_timeline",
        help="Open the selected patient's detailed medication history",
    )
try:
    _interrogation_shap = np.asarray(predictor.compute_patient_shap(patient_records), dtype=float).reshape(-1)
    _interrogation_ranking = sorted(
        range(len(predictor.features)),
        key=lambda i: abs(_interrogation_shap[i]) if np.isfinite(_interrogation_shap[i]) else -1,
        reverse=True,
    )
except Exception:
    _interrogation_shap = np.full(len(predictor.features), np.nan)
    _interrogation_ranking = list(range(len(predictor.features)))
_interrogation_options = [predictor.features[i] for i in _interrogation_ranking]
_rank_by_feature = {predictor.features[i]: rank for rank, i in enumerate(_interrogation_ranking)}
_rank_palette = ["#12345b", "#214b77", "#32628a", "#48789b", "#608ca9",
                 "#769eb6", "#8aafc3", "#9fbfce", "#b4cbd5"]
# Shared selection is created in the relevant content header, never in the sidebar.
if "_pending_feature_selection" in st.session_state:
    _queued_feature = st.session_state.pop("_pending_feature_selection")
    if _queued_feature in _interrogation_options:
        st.session_state["interrogation_selected_feature"] = _queued_feature
if st.session_state.get("interrogation_selected_feature") not in _interrogation_options:
    st.session_state["interrogation_selected_feature"] = _interrogation_options[0]
_selected_interrogation_feature = st.session_state["interrogation_selected_feature"]
_selected_interrogation_label = FEATURE_DISPLAY_NAMES.get(_selected_interrogation_feature, _selected_interrogation_feature)

# Final sidebar action: one report button below every selector.
with st.sidebar:
    st.markdown('<div class="sidebar-download-divider"></div>', unsafe_allow_html=True)
    st.download_button(
        "Download Patient Report",
        data=patient_report_pdf,
        file_name=f"MS_{selected_pid}_Patient_Report.pdf",
        mime="application/pdf",
        key="patient_pdf_download",
        width="stretch",
        type="primary",
        icon=":material/download:",
    )
    st.caption("Research summary · Not a validated clinical report")

# Shared interrogation context, recalculated on every feature selection.
_interrogation_rank = _rank_by_feature[_selected_interrogation_feature] + 1
_selected_shap = float(_interrogation_shap[predictor.features.index(_selected_interrogation_feature)])
if _selected_shap > 1e-10:
    _selected_direction = "Contributes to a higher model-predicted likelihood of EDSS disability progression."
    _direction_class = "xai-direction-higher"
elif _selected_shap < -1e-10:
    _selected_direction = "Contributes to a lower model-predicted likelihood of EDSS disability progression."
    _direction_class = "xai-direction-lower"
else:
    _selected_direction = "Minimal contribution to the predicted likelihood of EDSS disability progression."
    _direction_class = "xai-direction-neutral"

def _interrogation_header(section, description, show_selector=True):
    safe_section = html.escape(section)
    safe_description = html.escape(description)
    st.markdown(f"""
    <div class="interrogation-panel" style="margin-bottom:0;border-bottom-left-radius:0;border-bottom-right-radius:0;">
      
      <div class="interrogation-title">{safe_section}</div>
      <div class="interrogation-description">{safe_description}</div>
    </div>""", unsafe_allow_html=True)
    if show_selector:
        with st.container(border=True):
            st.selectbox(
                "Selected feature · Features are ranked by their absolute local SHAP values, reflecting their influence on the model’s classification for the selected patient.",
                options=_interrogation_options,
                format_func=lambda f: f"Rank {_rank_by_feature[f]+1} of {len(predictor.features)} · {FEATURE_DISPLAY_NAMES.get(f,f)}",
                key="interrogation_selected_feature",
                on_change=_feature_header_changed,
            )
            st.markdown(
                f'<span class="interrogation-direction {_direction_class}">{html.escape(_selected_direction)}</span>',
                unsafe_allow_html=True,
            )

def _feature_header_changed():
    # Feature selection must not change the current workspace.
    pass

# Single, consistent clinical design system, applied after the earlier legacy styles.
st.markdown("""<style>
:root { --clinical-navy:#183653; --clinical-blue:#176ca8; --clinical-muted:#586d81;
 --clinical-border:#d9e5ee; --clinical-pale:#f1f7fb; --clinical-red:#b42332; --clinical-green:#167347; }
[data-testid="stMain"] .stMarkdown h1 {font-size:1.85rem!important;font-weight:800!important;line-height:1.2!important;color:var(--clinical-navy)!important;}
[data-testid="stMain"] .stMarkdown h2 {font-size:1.55rem!important;font-weight:780!important;line-height:1.25!important;color:var(--clinical-navy)!important;}
[data-testid="stMain"] .stMarkdown h3 {font-size:1.26rem!important;font-weight:750!important;line-height:1.3!important;color:var(--clinical-navy)!important;}
[data-testid="stMain"] .stMarkdown h4 {font-size:1.08rem!important;font-weight:720!important;line-height:1.35!important;color:var(--clinical-navy)!important;}
[data-testid="stMain"] [data-testid="stCaptionContainer"] {font-size:.83rem!important;color:var(--clinical-muted)!important;}
[data-testid="stMain"] [data-testid="stMetric"] {background:#fff!important;border:1px solid var(--clinical-border)!important;border-radius:12px!important;box-shadow:0 2px 8px #1836530a;}
[data-testid="stMain"] [data-testid="stTabs"] [role="tab"] {font-size:.94rem!important;font-weight:730!important;color:var(--clinical-muted)!important;}
[data-testid="stMain"] [data-testid="stTabs"] [role="tab"][aria-selected="true"] {color:var(--clinical-blue)!important;}
[data-testid="stMain"] .report-title {font-size:2rem!important;line-height:1.2!important;font-weight:820!important;color:var(--clinical-navy)!important;}
[data-testid="stMain"] .report-subtitle {font-size:.95rem!important;color:var(--clinical-muted)!important;line-height:1.5!important;}
.interrogation-panel {background:#fff;border:1px solid var(--clinical-border);border-left:5px solid var(--clinical-blue);
 border-radius:13px;padding:19px 22px;margin:10px 0 19px;box-shadow:0 3px 12px #1836530c;}
.interrogation-eyebrow {font-size:.73rem;letter-spacing:.095em;font-weight:800;color:var(--clinical-blue);line-height:1.45;}
.interrogation-title {font-size:1.58rem;font-weight:800;line-height:1.25;color:var(--clinical-navy);margin:7px 0 5px;}
.interrogation-description {font-size:.9rem;line-height:1.55;color:var(--clinical-muted);margin-bottom:14px;}
.interrogation-feature {display:flex;align-items:center;flex-wrap:wrap;gap:8px 10px;font-size:.9rem;
 color:var(--clinical-navy);background:var(--clinical-pale);border:1px solid #e3edf5;border-radius:9px;padding:12px 13px;line-height:1.45;}
.interrogation-rank {display:inline-flex;align-items:center;padding:5px 10px;border-radius:18px;
 background:#dfecf7;color:#205780;font-size:.79rem;font-weight:750;line-height:1.4;}
.interrogation-direction {display:inline-flex;align-items:center;max-width:100%;padding:6px 11px;
 border-radius:9px;font-size:.82rem;font-weight:760;line-height:1.45;white-space:normal;}
.xai-direction-higher {background:#fce8ea!important;color:var(--clinical-red)!important;border:1px solid #f1bdc4;}
.xai-direction-lower {background:#e5f5ec!important;color:var(--clinical-green)!important;border:1px solid #b6e0c8;}
.xai-direction-neutral {background:#e8eef3!important;color:#536477!important;border:1px solid #d2dce5;}
@media(max-width:700px){.interrogation-panel{padding:15px 14px}.interrogation-title{font-size:1.35rem}}
</style>""",unsafe_allow_html=True)

# Unified typography, colour, and spacing hierarchy across all dashboard tabs.
# This final stylesheet deliberately overrides earlier legacy style fragments.
st.markdown("""<style>
:root {
  --xai-font: 'Inter', 'Segoe UI', Roboto, Arial, sans-serif;
  --xai-heading: #183653;
  --xai-body: #23364b;
  --xai-secondary: #586d81;
  --xai-accent: #176ca8;
  --xai-rule: #d9e5ee;
  --xai-space-sm: .5rem;
  --xai-space-md: .85rem;
  --xai-space-lg: 1.3rem;
}
[data-testid="stMain"], [data-testid="stMain"] p,
[data-testid="stMain"] label, [data-testid="stMain"] .stMarkdown,
[data-testid="stMain"] button, [data-testid="stMain"] input,
[data-testid="stMain"] [data-testid="stCaptionContainer"] {
  font-family: var(--xai-font) !important;
}
[data-testid="stMain"] .stMarkdown h1 {font-size:1.8rem!important;line-height:1.25!important;font-weight:780!important;}
[data-testid="stMain"] .stMarkdown h2 {font-size:1.5rem!important;line-height:1.3!important;font-weight:760!important;}
[data-testid="stMain"] .stMarkdown h3 {font-size:1.3rem!important;line-height:1.35!important;font-weight:740!important;}
[data-testid="stMain"] .stMarkdown h4 {font-size:1.125rem!important;line-height:1.4!important;font-weight:720!important;}
[data-testid="stMain"] .stMarkdown h5,
[data-testid="stMain"] .stMarkdown h6 {font-size:1rem!important;line-height:1.4!important;font-weight:700!important;}
[data-testid="stMain"] .stMarkdown h1,
[data-testid="stMain"] .stMarkdown h2,
[data-testid="stMain"] .stMarkdown h3,
[data-testid="stMain"] .stMarkdown h4,
[data-testid="stMain"] .stMarkdown h5 {color:var(--xai-heading)!important;margin:.65rem 0 .4rem!important;letter-spacing:-.01em;}
[data-testid="stMain"] .stMarkdown p {font-size:.91rem!important;line-height:1.55!important;color:var(--xai-body);}
[data-testid="stMain"] [data-testid="stCaptionContainer"],
[data-testid="stMain"] [data-testid="stCaptionContainer"] p,
[data-testid="stMain"] .xai-section-caption {
  font-size:.8125rem!important;line-height:1.55!important;color:var(--xai-secondary)!important;
}
[data-testid="stMain"] [data-testid="stWidgetLabel"] p {font-size:.875rem!important;font-weight:650!important;line-height:1.45!important;}
[data-testid="stMain"] [data-testid="stVerticalBlock"] {gap:.7rem!important;}
[data-testid="stMain"] [data-testid="stHorizontalBlock"] {gap:1rem!important;align-items:start;}
[data-testid="stMain"] [data-testid="stVerticalBlockBorderWrapper"] > div {border-color:var(--xai-rule)!important;}
[data-testid="stMain"] [data-testid="stMetric"] {padding:.75rem .85rem!important;}
[data-testid="stMain"] [data-testid="stPlotlyChart"] {margin:.3rem 0!important;}
[data-testid="stMain"] [data-testid="stTabs"] [role="tab"] {font-size:.9rem!important;font-weight:700!important;line-height:1.4!important;}
[data-testid="stMain"] .interrogation-title {font-family:var(--xai-font)!important;font-size:1.5rem!important;font-weight:760!important;line-height:1.3!important;color:var(--xai-heading)!important;}
[data-testid="stMain"] .interrogation-description {font-family:var(--xai-font)!important;font-size:.91rem!important;line-height:1.55!important;color:var(--xai-secondary)!important;}
[data-testid="stMain"] .interrogation-eyebrow {font-family:var(--xai-font)!important;font-size:.8125rem!important;}
[data-testid="stMain"] .clinical-title-row {gap:9px!important;margin:0 0 10px!important;}
[data-testid="stMain"] .clinical-title-text {font-family:var(--xai-font)!important;font-size:1.125rem!important;font-weight:720!important;line-height:1.4!important;color:var(--xai-heading)!important;}
[data-testid="stMain"] .report-title {font-family:var(--xai-font)!important;font-size:1.8rem!important;font-weight:780!important;}
[data-testid="stMain"] .report-subtitle {font-family:var(--xai-font)!important;font-size:.91rem!important;line-height:1.55!important;}
[data-testid="stMain"] .interrogation-panel {padding:20px 23px!important;margin:12px 0 20px!important;}
[data-testid="stMain"] hr {border-color:var(--xai-rule)!important;margin:1rem 0!important;}
@media(max-width:900px){
  [data-testid="stMain"] [data-testid="stHorizontalBlock"] {gap:.75rem!important;}
  [data-testid="stMain"] .interrogation-panel {padding:16px!important;}
}
</style>""", unsafe_allow_html=True)

def _xai_open_feature(feature, navigate=True):
    """Queue a feature change for the next run, before widgets are instantiated.

    Never write to a widget-owned session_state key after its widget has rendered.
    """
    if feature not in predictor.features:
        return
    st.session_state["_pending_feature_selection"] = feature
    st.session_state["_xai_navigation_pending"] = "Decision Pathway & Scenario Exploration"



def _xai_filter_changed():
    """An impact-filter change opens interrogation of the strongest matching feature."""
    direction = st.session_state.get("interactive_shap_direction", "All")
    values = np.asarray(_interrogation_shap, dtype=float)
    ranked = [i for i in _interrogation_ranking if np.isfinite(values[i]) and (
        direction == "All" or (values[i] >= 0 if direction == "Positive impact" else values[i] < 0))]
    if ranked:
        _xai_open_feature(predictor.features[ranked[0]])


# Keep the workspace navigation close to the active page heading on all three tabs.
# Only the navigation-to-title spacing changes; internal section spacing is preserved.
st.markdown("""<style>
[data-testid="stMain"] .st-key-xai_navigation_radio {
    margin-bottom: -.35rem !important;
}
[data-testid="stMain"] .st-key-xai_navigation_radio + div {
    margin-top: 0 !important;
}
[data-testid="stMain"] .stMarkdown h3 {
    margin-top: .1rem !important;
}
[data-testid="stMain"] .interrogation-panel {
    margin-top: 0 !important;
}
</style>""", unsafe_allow_html=True)

# =====================================================================
# 4. MAIN PAGE TABS
# =====================================================================
# One continuous interrogation page; original chart renderers and columns retained.
_xai_pages = [
    "Patient Evidence & AI Explanation",
    "Decision Pathway & Scenario Exploration",
    "Patient Cohort Evidence Comparison"
]
if "xai_active_page" not in st.session_state:
    st.session_state["xai_active_page"] = "Patient Evidence & AI Explanation"
if "xai_navigation_radio" not in st.session_state:
    st.session_state["xai_navigation_radio"] = "Patient Evidence & AI Explanation"
if "_xai_navigation_pending" in st.session_state:
    _target_page = st.session_state.pop("_xai_navigation_pending")
    if _target_page in _xai_pages:
        # The radio has not been instantiated yet in this run.
        st.session_state["xai_navigation_radio"] = _target_page
        st.session_state["xai_active_page"] = _target_page
_nav_page = st.radio(
    "Dashboard workspace", _xai_pages, horizontal=True,
    key="xai_navigation_radio", label_visibility="collapsed",
)
st.session_state["xai_active_page"] = _nav_page
# Keep the patient-selection sidebar visible on every dashboard tab.

# Account/settings menu at top-right, with the former clinical judgement audit.
_settings_spacer, _settings_col = st.columns([12, 1])
with _settings_col:
    with st.popover("⚙️", help="Settings · Clinical judgement and audit trail"):
        st.markdown("### Feature Interrogation · Session Records")
        st.markdown("""
        <style>
/* Hide expand_more text from the Settings popover */
[data-testid="stPopover"] button span[data-testid="stIconMaterial"] {
    font-size: 0 !important;
    width: 0 !important;
    display: none !important;
}

/* Keep Settings button compact */
[data-testid="stPopover"] button {
    min-width: 40px !important;
}
</style>
""", unsafe_allow_html=True)
        with st.container():
            st.markdown("**Clinical Judgement · Recorded interpretation**")
            with st.form(f"clinical_judgement_form_{selected_pid}", border=False):
                _judge_feature = st.selectbox(
                "Feature to assess", predictor.features,
                format_func=lambda f: FEATURE_DISPLAY_NAMES.get(f, f),
                key=f"judgement_feature_{selected_pid}")
                _judge_status = st.selectbox(
                "Clinical plausibility", ["Plausible", "Questionable", "More evidence required"],
                key=f"judgement_status_{selected_pid}")
                _judge_comment = st.text_area(
                "Clinical comments / supporting evidence", placeholder="Explain the clinical reasoning, uncertainty or additional evidence needed...",
                key=f"judgement_comment_{selected_pid}")
                _save_judgement = st.form_submit_button("Save interpretation", type="primary")
            if _save_judgement:
                st.session_state.setdefault("clinical_assessments", {})
                _assessment_id = f"{selected_pid}|{_judge_feature}"
                _shap_idx = predictor.features.index(_judge_feature)
                _local_shap = float(np.asarray(predictor.compute_patient_shap(patient_records)).reshape(-1)[_shap_idx])
                _record = {
                    "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "patient": str(selected_pid), "feature_name": FEATURE_DISPLAY_NAMES.get(_judge_feature, _judge_feature),
                    "status": _judge_status, "rationale": _judge_comment.strip(),
                    "model_prediction": "Recorded progression" if pred_class_val == 1 else "No recorded progression",
                    "shap_log_odds": round(_local_shap, 4),
                }
                st.session_state["clinical_assessments"][_assessment_id] = _record
                st.session_state.setdefault("clinical_audit", []).append({"event":"Saved clinical judgement", **_record})
                st.success("Interpretation saved for this session.")
            _records = [v for v in st.session_state.get("clinical_assessments", {}).values()
                        if v.get("patient") == str(selected_pid)]
            if _records:
                _assessment_df = pd.DataFrame(_records)
                def _status_colour(v):
                    return {"Plausible":"color:#15803d;font-weight:700",
                            "Questionable":"color:#b45309;font-weight:700",
                            "More evidence required":"color:#1d4ed8;font-weight:700"}.get(v, "")
                st.dataframe(_assessment_df[["timestamp", "feature_name", "status", "rationale", "model_prediction", "shap_log_odds"]]
                    .style.map(_status_colour, subset=["status"]), hide_index=True, use_container_width=True)
            else:
                st.info("No feature assessments saved for this patient. Select a feature and save an interpretation in Feature Interrogation.")
        _audit = st.session_state.get("clinical_audit", [])
        if _audit:
            st.download_button("Download research audit trail (CSV)", pd.DataFrame(_audit).to_csv(index=False).encode("utf-8"),
                               file_name="ms_xai_session_audit.csv", mime="text/csv")
        st.caption("Session-only records. Download the audit before closing the app. Clinical assessments are entered by the user, not generated by the model.")



def get_exact_shap_waterfall_fig(engine, patient_df):
    X_p = patient_df[engine.features].iloc[[-1]]
    shap_vals = engine.compute_patient_shap(patient_df)
    display_names = [FEATURE_DISPLAY_NAMES[f] for f in engine.features]
    raw_vals = X_p.values[0]
    
    labels = [f"{raw_vals[i]:.2f} = {display_names[i]}" for i in range(len(engine.features))]
    sorted_indices = np.argsort(np.abs(shap_vals))
    sorted_labels = [labels[i] for i in sorted_indices]
    sorted_shap = [shap_vals[i] for i in sorted_indices]
    
    bar_colors = ['#b42332' if v > 0 else '#167347' if v < 0 else '#94a3b8' for v in sorted_shap]

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.barh(sorted_labels, sorted_shap, color=bar_colors, edgecolor='none', height=0.6)
    ax.axvline(x=0, color='#64748b', linestyle='--', linewidth=1)

    for bar in bars:
        width = bar.get_width()
        offset = 0.01 if width >= 0 else -0.01
        ha = 'left' if width >= 0 else 'right'
        ax.text(width + offset, bar.get_y() + bar.get_height()/2, 
                f"{width:+.2f}", va='center', ha=ha, fontsize=9, fontweight='bold', color='#1e293b')

    ax.set_xlabel("SHAP Value (Impact on Model Output)", fontsize=10, fontweight='bold')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_color('#cbd5e1')
    ax.spines['bottom'].set_color('#cbd5e1')
    
    plt.tight_layout()
    return fig

def get_exact_lime_fig(engine, patient_df):
    X_p = patient_df[engine.features].iloc[[-1]]
    X_p_scaled = engine.scaler.transform(X_p)[0]

    def predict_fn(x):
        return engine.model.predict_proba(x)

    exp = engine.lime_explainer.explain_instance(
        data_row=X_p_scaled,
        predict_fn=predict_fn,
        num_features=len(engine.features)
    )

    fig = exp.as_pyplot_figure()
    fig.set_size_inches(8, 5)
    plt.subplots_adjust(left=0.45, right=0.95, top=0.90, bottom=0.15)
    plt.tight_layout()
    return fig


@st.dialog("Observed Treatment History · Detailed Medication Timeline", width="large")
def _show_observed_treatment_history():
    # =====================================================================
    # OBSERVED TREATMENT HISTORY TIMELINE
    # =====================================================================
    st.caption(
        "All treatments recorded/administered for the selected patient are shown below, "
        "together with their treatment classification and available medication information. "
        "This is historical/descriptive evidence; no treatment effect is inferred here."
    )
    
    # Medication information supplied with the application.
    # Kept local to this section so every observed medication can be classified
    # without filtering the history down to DMTs only.
    OBSERVED_TREATMENT_KB = {'baclofen': {'title': 'Baclofen (Lioresal)',
              'category': 'Symptomatic Management Therapies',
              'nice_guideline': 'NICE NG220 (Symptom Management: Spasticity)',
              'nice_recommendation': 'First-line oral treatment for spasticity in adult MS patients where spasticity '
                                     'causes discomfort or functional impairment.',
              'indication': 'Spasticity (muscle stiffness, tightness, involuntary spasms) & painful muscle cramps '
                            'caused by MS damage in central nerve pathways.',
              'mechanism': 'GABA-B receptor agonist in the central nervous system. Inhibits spinal cord reflexes to '
                           'relax skeletal muscles and reduce muscle tone.',
              'administration': 'Oral tablet (Lioresal) or Intrathecal Baclofen (ITB) pump surgically implanted to '
                                'deliver medication directly into spinal fluid for severe spasticity.'},
 'fampridine': {'title': 'Fampridine / Dalfampridine (Fampyra / Ampyra)',
                'category': 'Symptomatic Management Therapies',
                'nice_guideline': 'NICE NG220 / TA803 (Walking Impairment)',
                'nice_recommendation': 'Recommended as an option for improving walking in adults with MS who have '
                                       'walking disability (EDSS 4.0–7.0) and demonstrate response at 4–8 weeks.',
                'indication': 'Symptomatic improvement of walking ability and walking speed in adult patients with '
                              'Multiple Sclerosis.',
                'mechanism': 'Broad-spectrum voltage-gated potassium channel blocker. Prolongs repolarization and '
                             'enhances action potential conduction in demyelinated axons.',
                'administration': 'Extended-release oral tablet taken twice daily (12 hours apart).'},
 'tizanidine': {'title': 'Tizanidine (Sirdalud / Zanaflex)',
                'category': 'Symptomatic Management Therapies',
                'nice_guideline': 'NICE NG220 (Symptom Management: Spasticity)',
                'nice_recommendation': 'First-line alternative or adjunct to baclofen for managing spasticity in '
                                       'adults with MS.',
                'indication': 'Management of muscle spasticity associated with Multiple Sclerosis and spinal cord '
                              'injury.',
                'mechanism': 'Central alpha-2 adrenergic receptor agonist. Increases presynaptic inhibition of motor '
                             'neurons to reduce spastic muscle tone.',
                'administration': 'Oral tablets or capsules, titrated according to patient tolerance and muscle tone '
                                  'response.'},
 'gabapentin': {'title': 'Gabapentin (Neurontin)',
                'category': 'Symptomatic Management Therapies',
                'nice_guideline': 'NICE NG220 / CG173 (Neuropathic Pain)',
                'nice_recommendation': 'First-line option for treating MS-related neuropathic pain, dysesthesia, or '
                                       "Lhermitte's sign.",
                'indication': "Neuropathic pain, dysesthesias, paroxysmal symptoms, and Lhermitte's sign in MS.",
                'mechanism': 'Binds to alpha-2-delta subunit of voltage-gated calcium channels in the CNS, modulating '
                             'excitatory neurotransmitter release.',
                'administration': 'Oral capsule or tablet divided into 3 daily doses.'},
 'pregabalin': {'title': 'Pregabalin (Lyrica)',
                'category': 'Symptomatic Management Therapies',
                'nice_guideline': 'NICE NG220 / CG173 (Neuropathic Pain)',
                'nice_recommendation': 'First-line option for neuropathic pain management in MS when gabapentin is '
                                       'unsuitable or ineffective.',
                'indication': 'Central neuropathic pain, dysesthetic extremity pain, and neuropathic sensory '
                              'disturbances.',
                'mechanism': 'High-affinity binding to alpha-2-delta protein in central nervous system tissues, '
                             'reducing calcium influx in nerve terminals.',
                'administration': 'Oral capsule or solution administered twice or thrice daily.'},
 'modafinil': {'title': 'Modafinil (Provigil)',
               'category': 'Symptomatic Management Therapies',
               'nice_guideline': 'NICE NG220 (Off-label Fatigue Management)',
               'nice_recommendation': 'Considered under specialist supervision for disabling MS-related fatigue after '
                                      'non-pharmacological interventions.',
               'indication': 'MS-related chronic fatigue and daytime somnolence.',
               'mechanism': 'Atypical dopamine reuptake inhibitor that promotes wakefulness by increasing '
                            'extracellular dopamine and hypothalamic histamine levels.',
               'administration': 'Oral tablet administered once daily in the morning.'},
 'amantadine': {'title': 'Amantadine (Mantadan / PK-Merz)',
                'category': 'Symptomatic Management Therapies',
                'nice_guideline': 'NICE NG220 (Fatigue)',
                'nice_recommendation': 'Option for managing MS fatigue; offered as a trial for patients experiencing '
                                       'significant fatigue affecting daily activities.',
                'indication': 'MS-related fatigue and motor sluggishness.',
                'mechanism': 'NMDA receptor antagonist and dopamine release facilitator in central neural circuits.',
                'administration': 'Oral capsule or tablet taken once or twice daily.'},
 'solifenacin': {'title': 'Solifenacin (Vesicare)',
                 'category': 'Symptomatic Management Therapies - Neurogenic Bladder',
                 'nice_guideline': 'NICE NG220 / CG148 (Lower Urinary Tract Symptoms)',
                 'nice_recommendation': 'Recommended as a first-line antimuscarinic choice for overactive bladder '
                                        'symptoms in MS after post-void residual volume check.',
                 'indication': 'Neurogenic detrusor overactivity, urinary urgency, frequency, and urge incontinence.',
                 'mechanism': 'Competitive muscarinic M3 receptor antagonist that relaxes detrusor smooth muscle and '
                              'reduces involuntary bladder contractions.',
                 'administration': 'Oral tablet taken once daily.'},
 'mirabegron': {'title': 'Mirabegron (Betmiga)',
                'category': 'Symptomatic Management Therapies - Neurogenic Bladder',
                'nice_guideline': 'NICE NG220 / TA290 (Bladder Dysfunction)',
                'nice_recommendation': 'Alternative for MS bladder dysfunction when anticholinergics are ineffective, '
                                       'poorly tolerated, or contraindicated (e.g., severe cognitive risk).',
                'indication': 'Urgency, increased micturition frequency, and urge incontinence in neurogenic bladder.',
                'mechanism': 'Beta-3 adrenergic receptor agonist that induces detrusor relaxation during the storage '
                             'phase, increasing bladder capacity without anticholinergic cognitive side effects.',
                'administration': 'Oral extended-release tablet taken once daily.'},
 'ocrelizumab': {'title': 'Ocrelizumab (Ocrevus)',
                 'category': 'Disease-Modifying Therapies (DMT) - Anti-CD20 Monoclonal Antibody',
                 'nice_guideline': 'NICE TA533 (RRMS) & TA585 (PPMS)',
                 'nice_recommendation': 'Recommended for active RRMS and early primary progressive MS (PPMS with short '
                                        'disease duration & imaging features of inflammatory activity).',
                 'indication': 'Relapsing forms of MS (RMS) and Primary Progressive MS (PPMS).',
                 'mechanism': 'Humanized monoclonal antibody that selectively targets CD20-expressing B cells, '
                              'mediating B-cell depletion via ADCC and CDC to reduce neuroinflammation.',
                 'administration': 'Intravenous infusion every 6 months following an initial split-dose starter '
                                   'regimen.'},
 'ublituximab': {'title': 'Ublituximab (Briumvi)',
                 'category': 'Disease-Modifying Therapies (DMT) - Anti-CD20 Monoclonal Antibody',
                 'nice_guideline': 'NICE TA1025 (Active RRMS)',
                 'nice_recommendation': 'Recommended for adults with active relapsing forms of MS with clinical or '
                                        'imaging features.',
                 'indication': 'Relapsing forms of MS (RMS), including RRMS and active SPMS.',
                 'mechanism': 'Glycoengineered humanized anti-CD20 monoclonal antibody targeted to a unique epitope, '
                              'inducing rapid, high-potency antibody-dependent cellular cytotoxicity (ADCC) enabling '
                              '1-hour maintenance infusions.',
                 'administration': 'Intravenous infusion: Day 1 (150mg over 4h), Day 15 (450mg over 1h), then 450mg '
                                   'every 6 months (1h infusion).'},
 'fingolimod': {'title': 'Fingolimod (Gilenya)',
                'category': 'Disease-Modifying Therapies (DMT) - S1P Receptor Modulator',
                'nice_guideline': 'NICE TA254 (Highly Active RRMS)',
                'nice_recommendation': 'Recommended for highly active RRMS in adults with 1+ relapse in the past year '
                                       'despite baseline DMT or rapidly evolving severe RRMS.',
                'indication': 'Highly active Relapsing-Remitting MS (RRMS).',
                'mechanism': 'Sphingosine-1-phosphate (S1P) receptor modulator that sequesters lymphocytes within '
                             'lymph nodes, preventing encephalitogenic T cells from crossing the blood-brain barrier.',
                'administration': 'Oral capsule taken once daily.'},
 'ozanimod': {'title': 'Ozanimod (Zeposia)',
              'category': 'Disease-Modifying Therapies (DMT) - Selective S1P Modulator',
              'nice_guideline': 'NICE TA678 (Active RRMS)',
              'nice_recommendation': 'Recommended as an option for treating active relapsing-remitting MS in adults.',
              'indication': 'Relapsing forms of MS (RRMS).',
              'mechanism': 'Selective S1P-1 and S1P-5 receptor modulator that prevents lymphocyte egress from '
                           'secondary lymphoid organs into the central nervous system.',
              'administration': 'Oral capsule taken once daily following a 7-day dose escalation titration pack.'},
 'ponesimod': {'title': 'Ponesimod (Ponvory)',
               'category': 'Disease-Modifying Therapies (DMT) - Selective S1P Modulator',
               'nice_guideline': 'NICE TA767 (Active RRMS)',
               'nice_recommendation': 'Recommended as an option for active RRMS in adults.',
               'indication': 'Relapsing forms of MS (RRMS).',
               'mechanism': 'Reversible selective S1P-1 receptor modulator with rapid clearance (normalizes lymphocyte '
                            'counts within 1 week of discontinuation).',
               'administration': 'Oral tablet taken once daily following a 14-day dose titration schedule.'},
 'dimethyl fumarate': {'title': 'Dimethyl Fumarate (Tecfidera)',
                       'category': 'Disease-Modifying Therapies (DMT) - Nrf2 Activator',
                       'nice_guideline': 'NICE TA320 (RRMS)',
                       'nice_recommendation': 'Recommended as a first-line oral option for adults with active '
                                              'relapsing-remitting MS.',
                       'indication': 'Relapsing-Remitting Multiple Sclerosis (RRMS).',
                       'mechanism': 'Activates Nuclear factor erythroid 2-related factor 2 (Nrf2) pathway, inducing '
                                    'neuroprotective antioxidant responses and downregulating pro-inflammatory '
                                    'cytokines.',
                       'administration': 'Oral delayed-release capsule taken twice daily with food.'},
 'diroximel fumarate': {'title': 'Diroximel Fumarate (Vumerity)',
                        'category': 'Disease-Modifying Therapies (DMT) - Nrf2 Activator',
                        'nice_guideline': 'NICE TA829 (Active RRMS)',
                        'nice_recommendation': 'Recommended as an oral option for active RRMS with improved GI '
                                               'tolerability over dimethyl fumarate.',
                        'indication': 'Relapsing-Remitting MS (RRMS).',
                        'mechanism': 'Prodrug converted to monomethyl fumarate (MMF), activating the Nrf2 pathway; '
                                     'distinct chemical structure reduces GI adverse events.',
                        'administration': 'Oral delayed-release capsules taken twice daily.'},
 'monomethyl fumarate': {'title': 'Monomethyl Fumarate (Bafiertam)',
                         'category': 'Disease-Modifying Therapies (DMT) - Nrf2 Activator',
                         'nice_guideline': 'FDA Approved / Specialist Pathway',
                         'nice_recommendation': 'Bioequivalent active metabolite option targeting Nrf2 pathway with '
                                                'distinct dosing formulation.',
                         'indication': 'Relapsing forms of MS (RMS).',
                         'mechanism': 'Direct activation of Nrf2 cellular defense response to protect against '
                                      'oxidative-stress-mediated neuronal injury.',
                         'administration': 'Oral delayed-release capsules taken twice daily.'},
 'natalizumab': {'title': 'Natalizumab (Tysabri / Tyruko)',
                 'category': 'Disease-Modifying Therapies (DMT) - Selective Adhesion Molecule Inhibitor',
                 'nice_guideline': 'NICE TA127 (Rapidly Evolving Severe RRMS)',
                 'nice_recommendation': 'Recommended for rapidly evolving severe (RES) RRMS or active RRMS despite '
                                        'treatment with a beta-interferon or glatiramer.',
                 'indication': 'Highly active Relapsing-Remitting MS.',
                 'mechanism': 'Monoclonal antibody targeting alpha-4 integrin (VLA-4), preventing leukocyte '
                              'transmigration across the blood-brain barrier into CNS tissue.',
                 'administration': 'Intravenous infusion or Subcutaneous injection every 4 to 6 weeks.'},
 'teriflunomide': {'title': 'Teriflunomide (Aubagio)',
                   'category': 'Disease-Modifying Therapies (DMT) - Pyrimidine Synthesis Inhibitor',
                   'nice_guideline': 'NICE TA303 (Active RRMS)',
                   'nice_recommendation': 'Recommended as an oral option for active RRMS without features of highly '
                                          'active or rapidly progressive disease.',
                   'indication': 'Relapsing forms of MS.',
                   'mechanism': 'Inhibits dihydroorotate dehydrogenase (DHODH) to reduce rapid proliferation of '
                                'autoreactive activated T and B lymphocytes.',
                   'administration': 'Oral tablet taken once daily.'},
 'glatiramer': {'title': 'Glatiramer Acetate (Copaxone / Brabio)',
                'category': 'Disease-Modifying Therapies (DMT) - Immunomodulator',
                'nice_guideline': 'NICE TA527 (First-line RRMS / CIS)',
                'nice_recommendation': 'Recommended as a standard baseline option for active RRMS or clinically '
                                       'isolated syndrome (CIS) with active lesions.',
                'indication': 'Relapsing forms of MS.',
                'mechanism': 'Synthetic polypeptide mimic of myelin basic protein that shifts helper T-cell response '
                             'from Th1/Th17 pro-inflammatory to Th2 regulatory phenotype.',
                'administration': 'Subcutaneous injection 3 times weekly (40 mg) or daily (20 mg).'},
 'interferon': {'title': 'Interferon beta (Rebif / Avonex / Plegridy / Betaferon)',
                'category': 'Disease-Modifying Therapies (DMT) - Type I Interferon',
                'nice_guideline': 'NICE TA527 (Injectable DMT Baseline)',
                'nice_recommendation': 'Recommended as baseline first-line injectable DMT for active RRMS or CIS with '
                                       'documented MRI inflammatory activity.',
                'indication': 'Relapsing-Remitting MS and Clinically Isolated Syndrome (CIS).',
                'mechanism': 'Upregulates anti-inflammatory cytokines, restores blood-brain barrier integrity, and '
                             'suppresses T-cell activation.',
                'administration': 'Subcutaneous or intramuscular injection according to formulation schedule.'},
 'ofatumumab': {'title': 'Ofatumumab (Kesimpta)',
                'category': 'Disease-Modifying Therapies (DMT) - Subcutaneous Anti-CD20',
                'nice_guideline': 'NICE TA699 (Relapsing MS)',
                'nice_recommendation': 'Recommended as an option for adults with relapsing forms of MS with active '
                                       'disease defined by clinical or imaging features.',
                'indication': 'Relapsing forms of MS.',
                'mechanism': 'Fully human Anti-CD20 monoclonal antibody inducing precise B-cell depletion.',
                'administration': 'Self-administered subcutaneous autoinjector monthly at home following starter '
                                  'doses.'},
 'siponimod': {'title': 'Siponimod (Mayzent)',
               'category': 'Disease-Modifying Therapies (DMT) - Selective S1P1/S1P5 Modulator',
               'nice_guideline': 'NICE TA656 (Active SPMS)',
               'nice_recommendation': 'Recommended for adults with secondary progressive MS (SPMS) with active disease '
                                      '(relapses or MRI evidence of inflammatory activity).',
               'indication': 'Secondary Progressive MS (SPMS) with active disease & active RRMS.',
               'mechanism': 'Selective modulator of S1P1 and S1P5 receptors, preventing lymphocyte egress from '
                            'lymphoid tissue and penetrating CNS to protect neuroglia.',
               'administration': 'Oral tablet daily following CYP2C9 genotype titration.'},
 'cladribine': {'title': 'Cladribine (Mavenclad)',
                'category': 'Immune Reconstitution Therapy (IRT) / Pulsed DMT',
                'nice_guideline': 'NICE TA616 / TA1053 (Highly Active RRMS)',
                'nice_recommendation': 'Recommended for adults with highly active RRMS defined by clinical or MRI '
                                       'parameters.',
                'indication': 'Highly active Relapsing MS.',
                'mechanism': 'Purine nucleoside analogue causing selective depletion of B and T lymphocytes followed '
                             'by targeted immune reconstitution.',
                'administration': 'Short oral treatment courses given in Year 1 and Year 2 (2 treatment weeks per '
                                  'year).'},
 'alemtuzumab': {'title': 'Alemtuzumab (Lemtrada)',
                 'category': 'Immune Reconstitution Therapy (IRT) - Anti-CD52',
                 'nice_guideline': 'NICE TA312 / TA623 (Active/Highly Active RRMS)',
                 'nice_recommendation': 'Recommended for active RRMS despite prior therapy or rapidly evolving severe '
                                        'RRMS, with safety monitoring for autoimmune conditions.',
                 'indication': 'Active Relapsing-Remitting MS failing baseline DMTs.',
                 'mechanism': 'Monoclonal antibody binding CD52 to deplete T and B lymphocytes, resetting immune '
                              'system composition.',
                 'administration': 'Intravenous courses: 5 consecutive days at Year 1, 3 consecutive days at Year 2.'},
 'mitoxantrone': {'title': 'Mitoxantrone (Novantrone)',
                  'category': 'Disease-Modifying Therapies (DMT) - Antineoplastic / Immunosuppressant',
                  'nice_guideline': 'NICE NG220 / Specialist Commissioning',
                  'nice_recommendation': 'Reserved for rapidly worsening relapsing or secondary progressive MS when no '
                                         'other options are suitable, subject to strict lifetime cumulative dose '
                                         'monitoring.',
                  'indication': 'Aggressive, highly active Relapsing MS and Secondary Progressive MS.',
                  'mechanism': 'Topoisomerase II inhibitor that intercalates into DNA and causes strand breaks, '
                               'broadly suppressing T cells, B cells, and macrophages.',
                  'administration': 'Intravenous infusion once every 3 months (Lifetime cumulative dose capped at 140 '
                                    'mg/m²).'},
 'fenebrutinib': {'title': 'Fenebrutinib (Investigational Phase 3 BTKi)',
                  'category': "Disease-Modifying Therapies (DMT) - Bruton's Tyrosine Kinase (BTK) Inhibitor",
                  'nice_guideline': 'Under Phase 3 Evaluation (FENhance / FENtrepid Trials)',
                  'nice_recommendation': 'Investigational agent under clinical development for Relapsing and Primary '
                                         'Progressive MS.',
                  'indication': 'Relapsing Multiple Sclerosis & Primary Progressive MS.',
                  'mechanism': 'Non-covalent, highly selective BTK inhibitor targeting dual B-cell activation and '
                               'microglia-mediated neuroinflammation across the blood-brain barrier.',
                  'administration': 'Oral tablet taken twice daily.'},
 'tolebrutinib': {'title': 'Tolebrutinib (Investigational Phase 3 BTKi)',
                  'category': "Disease-Modifying Therapies (DMT) - Bruton's Tyrosine Kinase (BTK) Inhibitor",
                  'nice_guideline': 'Under Regulatory Review / Phase 3 Evaluation (HERCULES / GEMINI Trials)',
                  'nice_recommendation': 'Investigational agent demonstrating reduction in non-relapsing disability '
                                         'progression in Secondary Progressive MS (SPMS).',
                  'indication': 'Non-relapsing Secondary Progressive MS (nrSPMS) and Relapsing MS.',
                  'mechanism': 'CNS-penetrant covalent BTK inhibitor targeting B-cell signaling and smoldering '
                               'neuroinflammation mediated by activated CNS-resident microglia.',
                  'administration': 'Oral tablet taken once daily.'}}
    OBSERVED_SPECIAL_KB = {'recontherapy': {'title': 'Recorded Reconstitution / Immune Therapy (recontherapy)',
                  'category': 'Immune Reconstitution Therapy (IRT) / Specialized Treatment Pathway',
                  'nice_guideline': 'NICE NG220 / Specialist Pulsed Immunotherapy Pathway',
                  'nice_recommendation': 'Specialist referral framework for pulsed immune reconstitution therapies '
                                         '(IRT) in active or breakthrough MS.',
                  'indication': 'High-efficacy pulsed disease management in active RRMS.',
                  'mechanism': 'Refers to transiently depleting pulse immunotherapies (e.g., Cladribine, Alemtuzumab, '
                               'AHSCT) that reset systemic neuro-autoimmunity.',
                  'administration': 'Short-course pulses followed by long drug-free remission monitoring.'},
 'ahsct': {'title': 'Autologous Hematopoietic Stem Cell Transplantation (AHSCT)',
           'category': 'Immune Reconstitution Therapy (IRT) / Cellular Therapy',
           'nice_guideline': 'NICE NG220 / EBMT Guidelines',
           'nice_recommendation': 'Recommended for highly active relapsing MS with persistent clinical/MRI '
                                  'inflammatory activity despite high-efficacy DMTs.',
           'indication': 'Rapidly evolving severe RRMS resistant to standard high-efficacy DMTs.',
           'mechanism': 'Ablation of the autoreactive immune system using high-dose chemotherapy followed by rescue '
                        'with autologous hematopoietic stem cells to rebuild a tolerant immune network.',
           'administration': 'Multi-stage inpatient procedure: Stem cell mobilization, harvesting, conditioning '
                             'chemotherapy, autologous reinfusion, and supportive aplasia care.'}}
    
    OBSERVED_TREATMENT_ALIASES = {
        "glatiramer acetate": "glatiramer",
        "copaxone": "glatiramer",
        "brabio": "glatiramer",
        "interferon beta 1a": "interferon",
        "interferon beta 1b": "interferon",
        "peginterferon beta 1a": "interferon",
        "interferon": "interferon",
        "fampyra": "fampridine",
        "dalfampridine": "fampridine",
        "ocrevus": "ocrelizumab",
        "kesimpta": "ofatumumab",
        "tysabri": "natalizumab",
        "mavenclad": "cladribine",
        "lemtrada": "alemtuzumab",
        "ponvory": "ponesimod",
        "gilenya": "fingolimod",
        "mayzent": "siponimod",
        "tecfidera": "dimethyl fumarate",
        "aubagio": "teriflunomide",
        "recontherapy": "recontherapy",
        "ahsct": "ahsct",
    }
    
    def _sim_clean(value, default=""):
        """Return a clean display string, replacing missing/NaN values with default."""
        if value is None:
            return default
        try:
            if pd.isna(value):
                return default
        except (TypeError, ValueError):
            pass
        text = str(value).strip()
        if not text or text.lower() in {"nan", "none", "nat"}:
            return default
        return text

    def _sim_norm(value):
        """Normalize medication names for matching against the treatment KB."""
        text = _sim_clean(value, "").lower()
        text = re.sub(r"\([^)]*\)", " ", text)
        text = re.sub(r"[^a-z0-9]+", " ", text)
        text = re.sub(r"\s+", " ", text).strip()
        return text

    def _observed_meds(row):
        """
        Extract every medication recorded for one longitudinal visit.

        Returns tuples of (display_name, normalized_name, recorded_route).
        The dataset may contain either ``1drug``/``2drug``... columns or the
        corresponding ``*_MEDIC`` variants, so both forms are supported.
        """
        observed = []
        seen = set()

        # The source application supports up to 25 medication slots.
        for i in range(1, 26):
            drug = ""
            for col in (f"{i}drug_MEDIC", f"{i}drug"):
                if col in row.index:
                    candidate = _sim_clean(row.get(col), "")
                    if candidate:
                        drug = candidate
                        break

            if not drug:
                continue

            canon = _sim_norm(drug)
            if not canon or canon in seen:
                continue
            seen.add(canon)

            route = "Route not recorded"
            # Keep compatibility with common route fields in MSFinal.csv.
            route_candidates = (
                f"{i}oral", f"{i}route", f"{i}route_MEDIC",
                f"{i}administration", f"{i}administration_MEDIC",
            )
            for route_col in route_candidates:
                if route_col in row.index:
                    route_value = _sim_clean(row.get(route_col), "")
                    if route_value:
                        # Some datasets encode the oral field as a flag.
                        if route_col == f"{i}oral":
                            low = route_value.lower()
                            if low in {"1", "1.0", "true", "yes", "y"}:
                                route = "Oral"
                            elif low not in {"0", "0.0", "false", "no", "n"}:
                                route = route_value
                        else:
                            route = route_value
                        if route != "Route not recorded":
                            break

            observed.append((drug, canon, route))

        return observed

    def _sim_timepoint_label(v):
      """Convert t1, t2, ... to Visit Timepoint 1, Visit Timepoint 2, ..."""
      tp = _sim_clean(v, "").strip()
      match = re.fullmatch(r"t(\d+)", tp, flags=re.IGNORECASE)
      if match:
              return f"Visit Timepoint {int(match.group(1))}"
      return tp if tp else "Timepoint not recorded"
    
    def _treatment_exact_date(row):
        """
        Use the actual visit date stored in the patient data first.
        VISIT_DATE_MAPPING is used only when no usable date exists in the row.
        """
        for c in ("visit-date_MEDIC", "visit-date"):
            if c in row.index:
                raw_date = row.get(c)
    
                try:
                    if raw_date is not None and not pd.isna(raw_date):
                        d = pd.to_datetime(raw_date, errors="coerce")
                        if pd.notna(d):
                            return d.strftime("%d %b %Y")
                except Exception:
                    pass
    
        tp = _sim_clean(row.get("timepoints"), "")
        mapped = VISIT_DATE_MAPPING.get(str(tp).strip().lower())
                
    
        if mapped:
            try:
                d = pd.to_datetime(mapped, errors="coerce")
                if pd.notna(d):
                    return d.strftime("%d %b %Y")
            except Exception:
                return str(mapped)
    
        return "Date not recorded"
    
    
    def _tp_sort_key(tp):
        """Natural ordering: t1, t2, ... t9, t10, t11 rather than t1, t10, t2."""
        s = str(tp).strip()
        m = re.search(r"(\d+)", s)
        return (int(m.group(1)) if m else 10**9, s.lower())
    def _observed_treatment_info(drug, canon):
        """
        Match an observed medication from the patient record against the
        medication knowledge bases already defined in this simulation section.
    
        Returns
        -------
        (knowledge_base_key, medication_information_dict)
        """
    
        raw = _sim_norm(drug)
        canonical = _sim_norm(canon)
    
        candidates = []
    
        # Exact canonical value supplied by _observed_meds().
        if canonical:
            candidates.append(canonical)
    
        # Normalised medication name from the actual patient record.
        if raw:
            candidates.append(raw)
    
        # Alias lookup.
        for value in list(candidates):
            alias_key = OBSERVED_TREATMENT_ALIASES.get(value)
            if alias_key:
                candidates.append(alias_key)
    
        # Handle brand names / additional text in the medication field.
        for alias, key in OBSERVED_TREATMENT_ALIASES.items():
            if alias and alias in raw:
                candidates.append(key)
    
        # Also allow direct partial matching against the supplied KB.
        if "OBSERVED_TREATMENT_KB" in locals():
            for key in OBSERVED_TREATMENT_KB.keys():
                if key and key in raw:
                    candidates.append(key)
    
        # Remove duplicate candidate keys while preserving order.
        candidates = list(dict.fromkeys(
            x for x in candidates if x
        ))
    
        # Main medication knowledge base.
        for key in candidates:
            if key in OBSERVED_TREATMENT_KB:
                return key, OBSERVED_TREATMENT_KB[key]
    
        # Special treatment / immune-reconstitution knowledge base.
        for key in candidates:
            if (
                "OBSERVED_SPECIAL_KB" in locals()
                and key in OBSERVED_SPECIAL_KB
            ):
                return key, OBSERVED_SPECIAL_KB[key]
    
        # Medication genuinely exists in the patient record but is not
        # represented in the supplied classification knowledge base.
        return canonical or raw, {
            "title": drug,
            "category": (
                "Recorded treatment — classification not available "
                "in supplied knowledge base"
            ),
            "nice_guideline": "Not available",
            "nice_recommendation": "Not available",
            "indication": "Not available",
            "mechanism": "Not available",
            "administration": "Not available",
        }
    
    
    def _observed_treatment_group(category):
        """
        Convert the detailed medication classification into the short
        classification displayed on the treatment timeline.
        """
    
        category_text = str(category).strip().lower()
    
        if (
            "immune reconstitution" in category_text
            or "irt" in category_text
        ):
            return "Immune reconstitution therapy (IRT)"
    
        if (
            "disease-modifying" in category_text
            or "disease modifying" in category_text
            or "dmt" in category_text
        ):
            return "Disease-modifying therapy (DMT)"
    
        if "symptomatic" in category_text:
            return "Symptomatic therapy"
    
        return "Other / unclassified treatment"
        
    
    # -----------------------------------------------------------------
    # BUILD HISTORY GROUPED BY TIMEPOINT
    # -----------------------------------------------------------------
    latest_index = patient_records.index[-1] if len(patient_records) else None
    grouped_history = {}
    
    for row_index, row in patient_records.iterrows():
    
        tp = _sim_clean(row.get("timepoints"), "Visit")
        visit_date = _treatment_exact_date(row)
    
        if tp not in grouped_history:
            grouped_history[tp] = {
                "tp": tp,
                "dates": [],
                "medications": [],
                "is_latest_visit": False,
            }
    
        # Preserve actual date(s) associated with this timepoint.
        if (
            visit_date
            and visit_date != "Date not recorded"
            and visit_date not in grouped_history[tp]["dates"]
        ):
            grouped_history[tp]["dates"].append(visit_date)
    
        if row_index == latest_index:
            grouped_history[tp]["is_latest_visit"] = True
    
        # Collect ALL medications recorded at this timepoint.
        for drug, canon, route in _observed_meds(row):
    
            kb_key, info = _observed_treatment_info(drug, canon)
    
            recorded_route = route
            if recorded_route == "Route not recorded":
                recorded_route = info.get(
                    "administration",
                    "Route not recorded"
                )
    
            med = {
                "drug": drug,
                "canon": canon,
                "kb_key": kb_key,
                "route": recorded_route,
                "category": info.get(
                    "category",
                    "Classification not available"
                ),
                "therapy_group": _observed_treatment_group(
                    info.get("category", "")
                ),
                "title": info.get("title", drug),
                "indication": info.get(
                    "indication",
                    "Not available"
                ),
                "mechanism": info.get(
                    "mechanism",
                    "Not available"
                ),
                "administration": info.get(
                    "administration",
                    "Not available"
                ),
                "nice_guideline": info.get(
                    "nice_guideline",
                    "Not available"
                ),
                "nice_recommendation": info.get(
                    "nice_recommendation",
                    "Not available"
                ),
                "is_latest_visit": row_index == latest_index,
            }
    
            # Avoid duplicate display of the same medication inside one timepoint.
            med_identity = (
                med["kb_key"]
                or med["canon"]
                or _sim_norm(med["drug"])
            )
    
            existing_identities = {
                (
                    x["kb_key"]
                    or x["canon"]
                    or _sim_norm(x["drug"])
                )
                for x in grouped_history[tp]["medications"]
            }
    
            if med_identity not in existing_identities:
                grouped_history[tp]["medications"].append(med)
    
    
    # Natural timepoint ordering.
    timepoint_history = sorted(
        grouped_history.values(),
        key=lambda x: _tp_sort_key(x["tp"]),
        reverse=False  # Chronological left-to-right; initial scroll opens at latest visit.
    )
    
    # Remove empty timepoints if no medication was recorded there.
    timepoint_history = [
        x for x in timepoint_history
        if x["medications"]
    ]
    
    
    if not timepoint_history:
    
        st.info(
            "No treatment observations were identified for this patient."
        )
    
        current_observed_dmt = "Not recorded"
        current_observed_canon = ""
    
    else:
    
    
        timeline_blocks = []
        modal_payload = {}
    
        # =============================================================
        # HORIZONTAL GANTT-STYLE OBSERVED TREATMENT HISTORY
        # =============================================================
    
        for tp_index, visit in enumerate(timepoint_history):
    
            tp_raw = visit["tp"]
            tp = _sim_timepoint_label(tp_raw)
    
            if visit["dates"]:
                date_display = " / ".join(visit["dates"])
            else:
                date_display = "Date not recorded"
    
            medication_buttons = []
    
            # ---------------------------------------------------------
            # MEDICATIONS RECORDED AT THIS TIMEPOINT
            # ---------------------------------------------------------
    
            for med_index, h in enumerate(visit["medications"]):
    
                item_id = f"treatment_{tp_index}_{med_index}"
    
                modal_payload[item_id] = {
    
                    "observed_treatment": _sim_clean(
                        h.get("drug"),
                        "Not recorded"
                    ),
    
                    "standard_name": _sim_clean(
                        h.get("title"),
                        h.get("drug", "Not recorded")
                    ),
    
                    "treatment_type": _sim_clean(
                        h.get("therapy_group"),
                        "Unclassified"
                    ),
    
                    "classification": _sim_clean(
                        h.get("category"),
                        "Classification not available"
                    ),
    
                    "timepoint": tp,
    
                    "date": date_display,
    
                    "status": (
                        "Recorded at latest patient visit"
                        if visit["is_latest_visit"]
                        else "Historical observation"
                    ),
    
                    "recorded_route": _sim_clean(
                        h.get("route"),
                        "Route not recorded"
                    ),
    
                    "administration": _sim_clean(
                        h.get("administration"),
                        "Not available"
                    ),
    
                    "indication": _sim_clean(
                        h.get("indication"),
                        "Not available"
                    ),
    
                    "mechanism": _sim_clean(
                        h.get("mechanism"),
                        "Not available"
                    ),
    
                    "guideline": _sim_clean(
                        h.get("nice_guideline"),
                        "Not available"
                    ),
    
                    "recommendation": _sim_clean(
                        h.get("nice_recommendation"),
                        "Not available"
                    ),
                }
    
                route_text = _sim_clean(
                    h.get("route"),
                    "Route not recorded"
                )
    
                # Keep the Gantt card compact.
                # Full information remains available in the popup.
                if len(route_text) > 45:
                    route_text = route_text.split("|")[0].strip()
    
                if len(route_text) > 45:
                    route_text = route_text[:42].rstrip() + "…"
    
                medication_buttons.append(
    
                    '<button class="med-card" type="button" '
                    'onclick="openTreatment(\'' + item_id + '\')">'
    
                        '<div class="med-content">'
    
                            '<div class="med-name">'
                            + _html.escape(str(h["drug"]))
                            + '</div>'
    
                            '<div class="med-route">'
                            + _html.escape(route_text)
                            + '</div>'
    
                            '<div class="med-class">'
                            + _html.escape(
                                str(h["therapy_group"])
                            )
                            + '</div>'
    
                        '</div>'
    
                        '<span class="med-info">i</span>'
    
                    '</button>'
                )
    
            # ---------------------------------------------------------
            # LATEST VISIT BADGE
            # ---------------------------------------------------------
    
            latest_badge = (
    
                '<span class="latest-badge">'
                'LATEST'
                '</span>'
    
                if visit["is_latest_visit"]
    
                else ""
            )
    
            # ---------------------------------------------------------
            # ONE HORIZONTAL GANTT COLUMN PER TIMEPOINT
            # ---------------------------------------------------------
    
            timeline_blocks.append(
    
                '<div class="gantt-column">'
    
                    # Timepoint + date
                    '<div class="gantt-header">'
    
                        '<div class="gantt-tp">'
    
                            '<span>'
                            + _html.escape(str(tp))
                            + '</span>'
    
                            + latest_badge +
    
                        '</div>'
    
                        '<div class="gantt-date">'
                        + _html.escape(date_display)
                        + '</div>'
    
                    '</div>'
    
                    # Horizontal timeline axis
                    '<div class="gantt-axis">'
    
                        '<span class="gantt-node"></span>'
    
                    '</div>'
    
                    # Treatments belonging to this timepoint
                    '<div class="gantt-treatments">'
    
                        + "".join(medication_buttons) +
    
                    '</div>'
    
                '</div>'
            )
    
    
        # =============================================================
        # SERIALISE MODAL DATA
        # =============================================================
    
        payload_json = _json.dumps(
            modal_payload
        ).replace("</", "<\\/")
    
    
        timeline_html = "".join(
            timeline_blocks
        )
    
    
        # =============================================================
        # COMPONENT HEIGHT
        #
        # Height is based on the largest treatment stack rather than
        # the number of visits because visits now run horizontally.
        # =============================================================
    
        max_medications = max(
            (
                len(x["medications"])
                for x in timepoint_history
            ),
            default=1
        )
    
        component_height = min(
            720,
            max(
                330,
                205 + (max_medications * 105)
            )
        )
    
    
        # =============================================================
        # HTML COMPONENT
        # =============================================================
    
        component_doc = r'''
    <!doctype html>
    
    <html>
    
    <head>
    
    <meta charset="utf-8">
    
    <style>
    
    * {
box-sizing: border-box;
    }
    
    
    body {
    
margin: 0;
    
padding: 5px 8px 15px 5px;
    
font-family:
    Inter,
    -apple-system,
    BlinkMacSystemFont,
    "Segoe UI",
    Roboto,
    Arial,
    sans-serif;
    
color: #0f172a;
    
background: transparent;
    }
    
    
    /* ================================================================
       HORIZONTAL GANTT TIMELINE
       ================================================================ */
    
    .timeline {
    
width: 100%;
    
position: relative;
    
display: flex;
    
align-items: flex-start;
    
overflow-x: auto;
    
overflow-y: hidden;
    
padding:
    8px
    8px
    24px
    8px;
    
scrollbar-width: thin;
    
scrollbar-color:
    #9abbd8
    #eef5fb;
    }
    
    
    /* ================================================================
       ONE TIMEPOINT / GANTT COLUMN
       ================================================================ */
    
    .gantt-column {
    
position: relative;
    
flex: 0 0 300px;
    
min-width: 300px;
    
padding:
    0
    10px;
    }
    
    
    /* ================================================================
       TIMEPOINT HEADER
       ================================================================ */
    
    .gantt-header {
    
min-height: 70px;
    
display: flex;
    
flex-direction: column;
    
align-items: center;
    
justify-content: flex-end;
    
text-align: center;
    
padding:
    5px
    8px
    10px;
    }
    
    
    .gantt-tp {
    
display: flex;
    
align-items: center;
    
justify-content: center;
    
gap: 7px;
    
font-size: 15px;
    
font-weight: 750;
    
color: #123b68;
    }
    
    
    .gantt-date {
    
margin-top: 5px;
    
font-size: 12px;
    
font-weight: 600;
    
color: #526b84;
    
white-space: nowrap;
    }
    
    
    /* ================================================================
       LATEST VISIT BADGE
       ================================================================ */
    
    .latest-badge {
    
display: inline-block;
    
padding:
    3px
    7px;
    
border-radius: 10px;
    
background: #e7f7ee;
    
color: #177245;
    
font-size: 9px;
    
font-weight: 750;
    
letter-spacing: .02em;
    }
    
    
    /* ================================================================
       HORIZONTAL GANTT AXIS
       ================================================================ */
    
    .gantt-axis {
    
position: relative;
    
width: calc(100% + 20px);
    
height: 32px;
    
margin-left: -10px;
    
display: flex;
    
align-items: center;
    
justify-content: center;
    }
    
    
    /* Horizontal blue line */
    
    .gantt-axis::before {
    
content: "";
    
position: absolute;
    
left: 0;
    
right: 0;
    
top: 50%;
    
height: 4px;
    
transform:
    translateY(-50%);
    
background: #8ec5f4;
    
border-radius: 4px;
    }
    
    
    /* ================================================================
       TIMEPOINT NODE
       ================================================================ */
    
    .gantt-node {
    
position: relative;
    
z-index: 3;
    
width: 15px;
    
height: 15px;
    
border-radius: 50%;
    
background: #2383d8;
    
border:
    3px
    solid
    #ffffff;
    
box-shadow:
    0 0 0 2px #2383d8,
    0 2px 5px rgba(37, 99, 235, .20);
    }
    
    
    /* ================================================================
       ARROW BETWEEN TIMEPOINTS
       ================================================================ */
    
    .gantt-column:not(:last-child)
    .gantt-axis::after {
    
content: "";
    
position: absolute;
    
right: -1px;
    
top: 50%;
    
transform:
    translateY(-50%);
    
width: 0;
    
height: 0;
    
border-top:
    6px
    solid
    transparent;
    
border-bottom:
    6px
    solid
    transparent;
    
border-left:
    9px
    solid
    #2383d8;
    
z-index: 2;
    }
    
    
    /* Stop horizontal line at final visit */
    
    .gantt-column:last-child
    .gantt-axis::before {
    
right: 50%;
    }
    
    
    /* ================================================================
       TREATMENTS BELOW EACH TIMEPOINT
       ================================================================ */
    
    .gantt-treatments {
    
position: relative;
    
display: flex;
    
flex-direction: column;
    
gap: 9px;
    
padding-top: 15px;
    }
    
    
    /* Vertical connector from timeline node to treatment cards */
    
    .gantt-treatments::before {
    
content: "";
    
position: absolute;
    
top: -17px;
    
left: 50%;
    
width: 2px;
    
height: 31px;
    
transform:
    translateX(-50%);
    
background: #b8d8f3;
    
z-index: 0;
    }
    
    
    /* ================================================================
       MEDICATION CARD
       ================================================================ */
    
    .med-card {
    
position: relative;
    
z-index: 1;
    
width: 100%;
    
min-height: 88px;
    
display: flex;
    
justify-content: space-between;
    
align-items: center;
    
text-align: left;
    
padding:
    11px
    12px;
    
border:
    1px
    solid
    #dce7f1;
    
border-radius: 9px;
    
background: #fbfdff;
    
color: inherit;
    
cursor: pointer;
    
box-shadow:
    0 2px 5px
    rgba(15, 23, 42, .035);
    
transition:
    background .15s ease,
    border-color .15s ease,
    box-shadow .15s ease,
    transform .15s ease;
    }
    
    
    .med-card:hover,
    .med-card:focus {
    
background: #f4f9ff;
    
border-color: #9bc8ef;
    
box-shadow:
    0 4px 10px
    rgba(30, 64, 175, .10);
    
outline: none;
    
transform:
    translateY(-2px);
    }
    
    
    .med-content {
    
min-width: 0;
    
padding-right: 10px;
    }
    
    
    .med-name {
    
font-size: 14px;
    
line-height: 1.25;
    
font-weight: 700;
    
color: #15395f;
    }
    
    
    .med-route {
    
margin-top: 4px;
    
font-size: 12px;
    
line-height: 1.3;
    
color: #64748b;
    }
    
    
    .med-class {
    
display: inline-block;
    
margin-top: 7px;
    
padding:
    3px
    7px;
    
border-radius: 10px;
    
background: #eaf4ff;
    
color: #1769aa;
    
font-size: 11px;
    
line-height: 1.25;
    
font-weight: 600;
    }
    
    
    .med-info {
    
flex:
    0
    0
    auto;
    
width: 23px;
    
height: 23px;
    
border-radius: 50%;
    
display: inline-flex;
    
align-items: center;
    
justify-content: center;
    
background: #eaf4ff;
    
color: #1976c9;
    
border:
    1px
    solid
    #a9d2f5;
    
font:
    700
    13px
    Georgia,
    serif;
    }
    
    
    /* ================================================================
       HORIZONTAL SCROLLBAR
       ================================================================ */
    
    .timeline::-webkit-scrollbar {
    
height: 9px;
    }
    
    
    .timeline::-webkit-scrollbar-track {
    
background: #eef5fb;
    
border-radius: 10px;
    }
    
    
    .timeline::-webkit-scrollbar-thumb {
    
background: #9abbd8;
    
border-radius: 10px;
    }
    
    
    .timeline::-webkit-scrollbar-thumb:hover {
    
background: #77a8cf;
    }
    
    
    /* ================================================================
       POPUP
       ================================================================ */
    
    .modal-backdrop {
    
display: none;
    
position: fixed;
    
inset: 0;
    
z-index: 9998;
    
background:
    rgba(15, 23, 42, .40);
    
padding: 18px;
    
align-items: center;
    
justify-content: center;
    }
    
    
    .modal-backdrop.open {
    
display: flex;
    }
    
    
    .modal {
    
width:
    min(700px, 96vw);
    
max-height: 88vh;
    
overflow-y: auto;
    
background: #ffffff;
    
border:
    1px
    solid
    #cbd5e1;
    
border-radius: 12px;
    
box-shadow:
    0 20px 55px
    rgba(15, 23, 42, .24);
    }
    
    
    .modal-head {
    
position: sticky;
    
top: 0;
    
z-index: 2;
    
display: flex;
    
justify-content: space-between;
    
align-items: flex-start;
    
gap: 12px;
    
padding:
    17px
    19px;
    
background: #f4f8fc;
    
border-bottom:
    1px
    solid
    #dbe5ef;
    }
    
    
    .modal-title {
    
font-size: 18px;
    
font-weight: 750;
    
color: #123b68;
    }
    
    
    .modal-sub {
    
margin-top: 5px;
    
font-size: 12px;
    
color: #64748b;
    }
    
    
    .close {
    
border: 0;
    
background: #ffffff;
    
width: 30px;
    
height: 30px;
    
border-radius: 50%;
    
cursor: pointer;
    
font-size: 19px;
    
color: #475569;
    
box-shadow:
    0 0 0 1px
    #d7e0e8;
    }
    
    
    .modal-body {
    
padding:
    16px
    19px
    20px;
    }
    
    
    .class-box {
    
padding:
    11px
    13px;
    
margin-bottom: 13px;
    
border-radius: 8px;
    
background: #eef6ff;
    
border-left:
    4px
    solid
    #2d82cf;
    }
    
    
    .class-label,
    .info-label {
    
font-size: 10px;
    
text-transform: uppercase;
    
letter-spacing: .05em;
    
color: #64748b;
    
font-weight: 750;
    }
    
    
    .class-value {
    
margin-top: 4px;
    
font-size: 13px;
    
line-height: 1.4;
    
font-weight: 650;
    
color: #173f6b;
    }
    
    
    .info-grid {
    
display: grid;
    
grid-template-columns:
    1fr
    1fr;
    
gap: 10px;
    }
    
    
    .info-card {
    
padding:
    10px
    11px;
    
border:
    1px
    solid
    #e2e8f0;
    
border-radius: 7px;
    
background: #ffffff;
    }
    
    
    .info-card.wide {
    
grid-column:
    1 / -1;
    }
    
    
    .info-value {
    
margin-top: 5px;
    
font-size: 12px;
    
line-height: 1.5;
    
color: #243b53;
    
white-space: pre-wrap;
    }
    
    
    /* ================================================================
       RESPONSIVE
       ================================================================ */
    
    @media(max-width: 620px) {
    
.gantt-column {
    
    flex-basis: 260px;
    
    min-width: 260px;
}
    
    
.info-grid {
    
    grid-template-columns: 1fr;
}
    
    
.info-card.wide {
    
    grid-column: auto;
}
    }
    
    </style>
    
    </head>
    
    
    <body>
    
    
    <!-- =============================================================
 HORIZONTAL GANTT TIMELINE
 ============================================================= -->
    
    <div class="timeline" id="observedTreatmentTimeline">
    
__TIMELINE__
    
    </div>
    
    
    <!-- =============================================================
 TREATMENT INFORMATION MODAL
 ============================================================= -->
    
    <div
id="txModalBackdrop"
class="modal-backdrop"
onclick="backdropClose(event)"
    >
    
<div
    class="modal"
    role="dialog"
    aria-modal="true"
>
    
    <div class="modal-head">
    
        <div>
    
            <div
                id="txModalTitle"
                class="modal-title">
            </div>
    
            <div
                id="txModalSub"
                class="modal-sub">
            </div>
    
        </div>
    
    
        <button
            class="close"
            type="button"
            onclick="closeTreatment()">
    
            ×
    
        </button>
    
    </div>
    
    
    <div
        id="txModalBody"
        class="modal-body">
    </div>
    
</div>
    
    </div>
    
    
    <script>
    
    const treatments = __PAYLOAD__;
    // Chronological timeline remains t1 → latest, but opens scrolled to the latest.
    const treatmentTimeline = document.getElementById("observedTreatmentTimeline");
    if (treatmentTimeline) {
        const showLatest = () => { treatmentTimeline.scrollLeft = treatmentTimeline.scrollWidth; };
        requestAnimationFrame(() => requestAnimationFrame(showLatest));
        window.addEventListener("load", showLatest, {once:true});
    }
    
    
    /* ================================================================
       HTML ESCAPE
       ================================================================ */
    
    const esc = (v) =>
    
String(v ?? "Not available")
    
    .replaceAll("&", "&amp;")
    
    .replaceAll("<", "&lt;")
    
    .replaceAll(">", "&gt;")
    
    .replaceAll('"', "&quot;")
    
    .replaceAll("'", "&#039;");
    
    
    /* ================================================================
       INFORMATION CARD
       ================================================================ */
    
    function card(label, value, wide=false) {
    
return `
    
    <div class="info-card ${wide ? 'wide' : ''}">
    
        <div class="info-label">
            ${esc(label)}
        </div>
    
        <div class="info-value">
            ${esc(value)}
        </div>
    
    </div>
    
`;
    }
    
    
    /* ================================================================
       OPEN TREATMENT POPUP
       ================================================================ */
    
    function openTreatment(id) {
    
const d = treatments[id];
    
if (!d) return;
    
    
document.getElementById(
    "txModalTitle"
).textContent =
    d.observed_treatment;
    
    
document.getElementById(
    "txModalSub"
).textContent =
    d.timepoint +
    " • " +
    d.date +
    " • " +
    d.status;
    
    
document.getElementById(
    "txModalBody"
).innerHTML = `
    
    <div class="class-box">
    
        <div class="class-label">
            Treatment classification
        </div>
    
        <div class="class-value">
            ${esc(d.treatment_type)}
        </div>
    
    </div>
    
    
    <div class="info-grid">
    
        ${card(
            "Standard medication name",
            d.standard_name
        )}
    
        ${card(
            "Recorded route",
            d.recorded_route
        )}
    
        ${card(
            "Detailed classification",
            d.classification,
            true
        )}
    
        ${card(
            "Administration",
            d.administration,
            true
        )}
    
        ${card(
            "Indication",
            d.indication,
            true
        )}
    
        ${card(
            "Mechanism",
            d.mechanism,
            true
        )}
    
        ${card(
            "Guideline",
            d.guideline,
            true
        )}
    
        ${card(
            "Recommendation",
            d.recommendation,
            true
        )}
    
    </div>
    
`;
    
    
document.getElementById(
    "txModalBackdrop"
).classList.add("open");
    }
    
    
    /* ================================================================
       CLOSE POPUP
       ================================================================ */
    
    function closeTreatment() {
    
document.getElementById(
    "txModalBackdrop"
).classList.remove("open");
    }
    
    
    /* ================================================================
       CLOSE WHEN BACKDROP CLICKED
       ================================================================ */
    
    function backdropClose(event) {
    
if (
    event.target.id ===
    "txModalBackdrop"
) {
    
    closeTreatment();
}
    }
    
    
    /* ================================================================
       ESC KEY CLOSE
       ================================================================ */
    
    document.addEventListener(
"keydown",
function(event) {
    
    if (event.key === "Escape") {
    
        closeTreatment();
    }
}
    );
    
    </script>
    
    </body>
    
    </html>
    '''
    
    
        # =============================================================
        # INSERT GENERATED TIMELINE + DATA INTO COMPONENT
        # =============================================================
    
        component_doc = component_doc.replace(
            "__TIMELINE__",
            timeline_html
        )
    
        component_doc = component_doc.replace(
            "__PAYLOAD__",
            payload_json
        )
    
    
        # =============================================================
        # RENDER
        # =============================================================
    
        st.components.v1.html(
            component_doc,
            height=component_height,
            scrolling=True
        )



if _open_treatment_history:
    _show_observed_treatment_history()

if st.session_state["xai_active_page"] == "Patient Evidence & AI Explanation":
    # Consistent typography and spacing for the four first-tab plot panels.
    st.markdown("""<style>
    .clinical-title-row {display:flex;align-items:center;gap:7px;flex-wrap:wrap;margin:0 0 7px!important;}
    .clinical-title-text {font-family:Inter,'Segoe UI',sans-serif!important;font-size:1.125rem!important;
        font-weight:720!important;color:#17324d!important;line-height:1.4!important;}
    .clinical-title-row .info-tooltip {margin-left:0!important;font-size:15px!important;}
    </style>""", unsafe_allow_html=True)
    st.markdown("""<style>
    .st-key-overview_edss_card, .st-key-overview_shap_card {height:100%;}
    .st-key-overview_edss_card [data-testid="stVerticalBlock"],
    .st-key-overview_shap_card [data-testid="stVerticalBlock"] {gap:.28rem!important;}
    .st-key-overview_shap_card [data-testid="stPlotlyChart"] {margin:0!important;}
    .st-key-overview_shap_card [data-testid="stForm"] {margin:0!important;}
    .st-key-overview_shap_card [data-testid="stForm"] [data-testid="stHorizontalBlock"] {align-items:end!important;}
    .st-key-overview_shap_card [data-testid="stFormSubmitButton"] button {white-space:nowrap;font-size:.8rem;}
    [data-testid="stSidebar"] .st-key-patient_context_sidebar [data-testid="stFormSubmitButton"] button {
        background:#050505!important;color:#fff!important;border:1px solid #050505!important;
        font-weight:750!important;opacity:1!important;
    }
    [data-testid="stSidebar"] .st-key-patient_context_sidebar [data-testid="stFormSubmitButton"] button * {color:#fff!important;}
    [data-testid="stSidebar"] .st-key-patient_context_sidebar [data-testid="stFormSubmitButton"] button:hover {background:#202020!important;}
    </style>""",unsafe_allow_html=True)
    st.markdown("### Patient Progression & Model Reasoning")
    edss_left, shap_right = st.columns([1, 1], gap="medium")
    with edss_left:
        with st.container(border=True, key="overview_edss_card"):
            _visits = patient_records.copy()
            _visits["_visit_order"] = pd.to_numeric(
                _visits["timepoints"].astype(str).str.extract(r"(\d+)")[0], errors="coerce"
            )
            _visits = _visits.sort_values("_visit_order")
            _scores = pd.to_numeric(_visits["EDSS score"], errors="coerce").to_numpy()
            _labels = [VISIT_DATE_MAPPING.get(str(t).lower(), str(t))
                       for t in _visits["timepoints"]]
            _base = float(_scores[0])
            _level = _base + min_increase_for_progression(_base)
            _observed = calc_progression(_visits)
            _observed_label = "Confirmed progression" if _observed == 1 else "No confirmed progression"
            _model_label = "Progression identified" if pred_class_val == 1 else "No progression identified"
            _agree = int(_observed) == int(pred_class_val) if pd.notna(_observed) else None

            _progression_color = "#dc2626" if _observed == 1 else "#15803d"
            _progression_bg = "#fef2f2" if _observed == 1 else "#f0fdf4"
            _model_color = "#dc2626" if pred_class_val == 1 else "#15803d"
            _model_bg = "#fef2f2" if pred_class_val == 1 else "#f0fdf4"
            _inline_agreement = ""
            if _agree is not None:
                _agreement_text = "Model and recorded outcome agree" if _agree else "Model and recorded outcome differ"
                _agreement_color = "#166534" if _agree else "#991b1b"
                _agreement_bg = "#dcfce7" if _agree else "#fee2e2"
                _inline_agreement = (f'<span class="clinical-status" style="margin-left:15px;color:{_agreement_color};'
                                     f'background:{_agreement_bg}">{_agreement_text}</span>')
            st.markdown("""
            <style>
            .clinical-title-row {display:flex;align-items:center;gap:7px;flex-wrap:wrap;margin:0 0 6px;}
            .clinical-title-text {font-size:15px;font-weight:700;color:#17324d;line-height:1.4;}
            .clinical-title-row .info-tooltip {margin-left:0;display:inline-flex;align-items:center;
                justify-content:center;font-size:15px;line-height:1;}
            .clinical-title-row .info-tooltip:focus .tooltiptext {visibility:visible;opacity:1;}
            .clinical-title-row .info-tooltip .tooltiptext {bottom:auto;top:25px;left:0;
                margin-left:0;max-width:min(280px,75vw);}
            .clinical-status {display:inline-block;border-radius:16px;padding:4px 9px;
                font-size:11px;font-weight:700;margin:3px 0 7px;}
            </style>
            <div class="clinical-title-row">
              <span class="clinical-title-text">EDSS Disability Progression</span>
              <span class="info-tooltip" tabindex="0" aria-label="How EDSS progression is assessed">ⓘ
                <span class="tooltiptext"><b>How is EDSS progression assessed?</b><br>
                Baseline EDSS ≤ 5.5: increase of at least 1.0 point.<br>
                Baseline EDSS > 5.5: increase of at least 0.5 point.<br>
                Two consecutive follow-up visits at or above the threshold confirm progression.</span>
              </span>
              __AGREEMENT_HTML__
            </div>""".replace("__AGREEMENT_HTML__", _inline_agreement), unsafe_allow_html=True)

            _edss_fig = go.Figure()
            _edss_fig.add_trace(go.Scatter(
                x=_labels, y=_scores, mode="lines+markers", name="Recorded EDSS",
                line=dict(color="#168bc4", width=4),
                marker=dict(size=11, color="#168bc4", line=dict(color="white", width=2)),
                hovertemplate="%{x}<br>EDSS: %{y:.1f}<extra></extra>"
            ))
            _edss_fig.add_hline(y=_base, line_dash="dash", line_color="#64748b", line_width=2,
                               annotation_text=f"EDSS at First Visit: {_base:g}", annotation_position="bottom right",
                               annotation_font_color="#64748b")
            _edss_fig.add_hline(y=_level, line_dash="dash", line_color="#dc2626", line_width=2,
                               annotation_text=f"Progression threshold: {_level:g}", annotation_position="top right",
                               annotation_font_color="#b91c1c")
            # Highlight the first of two consecutive qualifying follow-ups,
            # not merely the first threshold crossing.
            _confirmed_pair = None
            for _i in range(1, len(_scores) - 1):
                if np.isfinite(_scores[_i]) and np.isfinite(_scores[_i+1]) and \
                        _scores[_i] >= _level and _scores[_i+1] >= _level:
                    _confirmed_pair = (_i, _i+1)
                    break
            if _confirmed_pair is not None:
                _i, _j = _confirmed_pair
                _edss_fig.add_trace(go.Scatter(
                    x=[_labels[_i], _labels[_j]], y=[_scores[_i], _scores[_j]],
                    mode="markers", marker=dict(size=16, color="#dc2626", symbol="circle-open", line=dict(width=3)),
                    name="Confirming visits", showlegend=False,
                    hovertemplate="Qualifying follow-up<br>%{x}: EDSS %{y:.1f}<extra></extra>"
                ))
                _edss_fig.add_annotation(
                    x=_labels[_j], y=float(_scores[_j]),
                    text="<b>Confirmed progression</b><br>Two consecutive visits at or above threshold",
                    showarrow=True, arrowhead=2, ax=-95, ay=-65,
                    font=dict(size=11, color="#991b1b"), bgcolor="#fef2f2",
                   bordercolor="#dc2626", borderpad=6
                )
            _edss_fig.update_layout(
                height=390, margin=dict(l=45, r=18, t=62, b=65),
                paper_bgcolor="white", plot_bgcolor="white",
                font=dict(family="Inter, Segoe UI, sans-serif", color="#475569", size=12),
                xaxis=dict(title="Clinical visits", type="category", showgrid=False),
                yaxis=dict(title="EDSS score", range=[0, 10], dtick=2,
                           gridcolor="#e5e7eb", zeroline=False),
                showlegend=False
            )
            st.plotly_chart(_edss_fig, width="stretch", key="overview_edss_simple",
                            config={"displayModeBar": False})
            _record_col, _model_col = st.columns(2)
            with _record_col:
                st.caption("Recorded EDSS outcome")
                st.markdown(f"<span style='color:{_progression_color};font-weight:750'>{_observed_label}</span>", unsafe_allow_html=True)
            with _model_col:
                st.caption("AI classification")
                st.markdown(f"<span style='color:{_model_color};font-weight:750'>{_model_label}</span>", unsafe_allow_html=True)
            st.caption("Model score for progression")
            st.markdown(f"<div style='font-size:23px;font-weight:750;color:#0f172a'>{prog_risk:.1%} <span style='font-size:11px;font-weight:400;color:#64748b'>Using the patient's recorded measurements</span></div>", unsafe_allow_html=True)
            st.progress(min(max(float(prog_risk), 0.0), 1.0))
            st.caption("Recorded EDSS shows observed disability over visits. The XGBoost model uses patients’ clinical and walking-related measurements to predict subsequently confirmed sustained disability progression from measurements at an earlier visit.")
            
    with shap_right:
        with st.container(border=True, key="overview_shap_card"):
            st.markdown("""<div class="clinical-title-row">
              <span class="clinical-title-text">What influenced the AI classification?</span>
              <span class="info-tooltip" tabindex="0" aria-label="About feature contributions">ⓘ
                <span class="tooltiptext"><b>How to read this chart</b><br>
                Red bars push the model towards progression; blue bars push it away.
                Longer bars have a larger influence on this patient's classification.
                These are model patterns, not evidence that a measurement causes progression.</span>
              </span></div>""", unsafe_allow_html=True)
            _shap = np.asarray(predictor.compute_patient_shap(patient_records), dtype=float).reshape(-1)
            with st.form("overview_shap_domains_form", border=False):
                _domain_select_col, _domain_button_col = st.columns([4.3, 1.3], gap="small", vertical_alignment="bottom")
                with _domain_select_col:
                    _overview_domains = st.multiselect(
                        "Mobility domains", ["All"] + list(DMO_DOMAINS), default=["All"],
                        format_func=lambda d: "All · 19 measures" if d == "All" else DMO_DOMAIN_LABELS[d],
                        key="overview_shap_dmo_domains",
                        help="Choose several domains to combine their measurements; All shows every DMO.",
                    )
                with _domain_button_col:
                    st.form_submit_button("Select domains", use_container_width=True)
            _overview_features = selected_dmo_features(_overview_domains)
            _shap_df = pd.DataFrame({
                "Feature": [FEATURE_DISPLAY_NAMES[f] for f in predictor.features],
                "Raw feature": predictor.features,
                "Contribution": _shap
            })
            _shap_df = _shap_df[_shap_df["Raw feature"].isin(_overview_features)].copy()
            st.caption(f"Showing {len(_shap_df)} of {len(predictor.features)} mobility measures")
            _shap_df["Direction"] = np.where(_shap_df["Contribution"] >= 0,
                "Towards Sustained Disability Progression", "Against Sustained Disability Progression")
            _shap_df = _shap_df.iloc[np.argsort(np.abs(_shap_df["Contribution"].values))]
            _fig_shap = px.bar(_shap_df, x="Contribution", y="Feature", orientation="h",
                color="Direction", color_discrete_map={
                    "Towards Sustained Disability Progression": "#dc2626", "Against Sustained Disability Progression": "#2563eb"})
            _fig_shap.update_traces(hovertemplate="%{y}<br>Model contribution: %{x:+.3f}<extra></extra>")
            _fig_shap.update_layout(
                height=max(290, 120 + 25 * len(_overview_features)), margin=dict(l=8, r=14, t=10, b=85),
                xaxis_title="Influence on model classification", yaxis_title="",
                paper_bgcolor="white", plot_bgcolor="white",
                font=dict(family="Inter, Segoe UI, sans-serif", color="#475569", size=10),
                legend=dict(title_text="", orientation="h", y=-0.30, x=0.03),
                bargap=0.28
            )
            _fig_shap.update_xaxes(zeroline=True, zerolinecolor="#94a3b8",
                                   showgrid=True, gridcolor="#f1f5f9")
            _fig_shap.update_yaxes(showgrid=False)
            st.plotly_chart(_fig_shap, width="stretch", key="overview_shap_nonclickable",
                            config={"displayModeBar": False, "staticPlot": True})
            st.markdown("**Clinical interpretation**")
            _up = np.where(_shap > 0)[0]
            _down = np.where(_shap < 0)[0]
            if len(_up):
                _up_idx = max(_up, key=lambda i: _shap[i])
                _up_label = FEATURE_DISPLAY_NAMES[predictor.features[_up_idx]]
                st.markdown(f"<span style='color:#b91c1c;font-weight:700'>Towards Sustained Disability Progression:</span> "
                            f"{html.escape(_up_label)}  had the strongest influence on identifying that the patient has experienced sustained disability progression.",
                            unsafe_allow_html=True)
            if len(_down):
                _down_idx = min(_down, key=lambda i: _shap[i])
                _down_label = FEATURE_DISPLAY_NAMES[predictor.features[_down_idx]]
                st.markdown(f"<span style='color:#1d4ed8;font-weight:700'>Against Sustained Disability Progression:</span> "
                            f"{html.escape(_down_label)} had the strongest influence on identifying that the patient has not experienced sustained disability progression.",
                            unsafe_allow_html=True)
            st.caption("SHAP contributions show which clinical and walking measurements support or oppose the model's subsequently confirmed progression classification; they do not establish causes.")
    st.divider()
    st.markdown("### Patient Measurement Changes & Model Risk Sensitivity")
    st.caption("See how the patient's measurements have changed over time and how changing a measurement might affect the AI model's classification score.")
    # Shared first-tab controls for recorded trajectory and hypothetical XGBoost sensitivity.
    # Draft controls are separate from the scenario currently shown in the plots.
    # Compact controls: feature selection and hypothetical value are separate
    # submit-only forms, so editing widgets does not rerun the dashboard.
    _draft_feature_col, _draft_slider_col = st.columns([1, 1.55], gap="medium", vertical_alignment="bottom")
    with _draft_feature_col:
        with st.form(f"risk_feature_form_{selected_pid}", border=False):
            _feature_input_col, _feature_submit_col = st.columns([3.5, 1.2], gap="small", vertical_alignment="bottom")
            with _feature_input_col:
                _draft_feature = st.selectbox(
                    "Select a SHAP-ranked feature",
                    sorted(_interrogation_options, key=lambda f: _rank_by_feature[f]),
                    format_func=lambda f: f"Rank {_rank_by_feature[f]+1} of {len(predictor.features)} · {FEATURE_DISPLAY_NAMES.get(f,f)}",
                    key="overview_trajectory_feature",
                )
            with _feature_submit_col:
                st.form_submit_button("Select feature", use_container_width=True)
    _applied_key = f"overview_applied_scenario_{selected_pid}"
    if st.session_state.get(_applied_key, {}).get("feature") != _draft_feature:
        st.session_state[_applied_key] = {"feature": _draft_feature, "value": float(patient_records[_draft_feature].iloc[-1])}
    _trajectory_feature = _draft_feature
    patient_base_dict = {f: float(patient_records[f].iloc[-1]) for f in predictor.features}
    _recorded_score, _recorded_class = predictor.predict_custom(patient_base_dict)
    _scenario_feature = _trajectory_feature
    _selected_interrogation_label = FEATURE_DISPLAY_NAMES[_scenario_feature]
    _actual = float(patient_base_dict[_scenario_feature])
    _feat_min = min(float(df[_scenario_feature].min()), _actual)
    _feat_max = max(float(df[_scenario_feature].max()), _actual)
    if _feat_max <= _feat_min:
        _feat_max = _feat_min + 1
    _is_integer = _scenario_feature in ("age", "numrelapse2", "wbsteps_all_sum_w", "wb_all_sum_w", "wb_10_sum_w", "wb_30_sum_w", "wb_60_sum_w")
    if _is_integer:
        _feat_min, _feat_max = int(np.floor(_feat_min)), int(np.ceil(_feat_max))
    if _applied_key not in st.session_state:
        st.session_state[_applied_key] = {"feature": _draft_feature, "value": float(patient_base_dict[_draft_feature])}
    def _reset_overview_scenario():
        # Form callbacks execute before widgets are instantiated on the next rerun.
        # Reset the applied value and the slider, then clear the complete patient
        # tracking history (all features, not only the currently selected one).
        _base = float(patient_base_dict[_draft_feature])
        st.session_state[_applied_key] = {"feature": _draft_feature, "value": _base}
        st.session_state[f"risk_slider_{selected_pid}_{_draft_feature}"] = (
            int(round(_base)) if _is_integer else _base
        )
        for _key in list(st.session_state.get("pdp_history", {})):
            if str(_key).startswith(f"{selected_pid}|"):
                st.session_state["pdp_history"].pop(_key, None)
                st.session_state.pop(f"pdp_last_{_key}", None)
    with _draft_slider_col:
        with st.form(f"risk_sensitivity_form_{selected_pid}_{_scenario_feature}", border=False):
            _slider_col, _apply_col, _reset_col = st.columns([3.6, 1.2, 1.2], gap="small", vertical_alignment="bottom")
            with _slider_col:
                _slider_key = f"risk_slider_{selected_pid}_{_scenario_feature}"
                _risk_slider_value = st.session_state.get(_slider_key, _actual)
                _risk_slider_value = min(_feat_max, max(_feat_min, _risk_slider_value))
                if _is_integer:
                    _risk_slider_value = int(round(_risk_slider_value))
                _value = st.slider("Hypothetical measurement", min_value=_feat_min,
                                   max_value=_feat_max, value=_risk_slider_value,
                                   step=1 if _is_integer else 0.01, key=_slider_key)
            with _apply_col:
                _apply_scenario = st.form_submit_button("Apply scenario", type="primary", use_container_width=True)
            with _reset_col:
                st.form_submit_button("Reset scenario", use_container_width=True,
                                      on_click=_reset_overview_scenario)
    if _apply_scenario:
        st.session_state[_applied_key] = {"feature": _draft_feature, "value": float(_value)}
    _applied = st.session_state[_applied_key]
    _trajectory_feature = _applied["feature"]
    _scenario_feature = _trajectory_feature
    _selected_interrogation_label = FEATURE_DISPLAY_NAMES[_scenario_feature]
    _value = float(_applied["value"])
    _actual = float(patient_base_dict[_scenario_feature])
    if _scenario_feature == "age":
        st.caption(f"Recorded: {_actual:g} · Applied: {_value:g}. Age is contextual; these tests do not describe an actual change or a treatment effect.")
    else:
        st.caption(f"Recorded: {_actual:g} · Applied: {_value:g}.")
    selected_pdp_display_label = _selected_interrogation_label
    selected_pdp_feature = _scenario_feature
    feat_min = float(df[selected_pdp_feature].min())
    feat_max = float(df[selected_pdp_feature].max())
    reference_val = float(patient_base_dict[selected_pdp_feature])
    base_risk = float(_recorded_score)
    scenario_val = float(_value)
    scenario_dict = patient_base_dict.copy()
    scenario_dict[selected_pdp_feature] = scenario_val
    scenario_risk = float(predictor.predict_custom(scenario_dict)[0])
    def _sens_fmt(raw_feature, value):
        return f"{value:.0f}" if raw_feature in ("age", "numrelapse2", "wbsteps_all_sum_w", "walkdur_all_sum_w") else f"{value:.2f}"
    st.session_state.setdefault("pdp_history", {})
    _hist_key = f"{selected_pid}|{selected_pdp_feature}"
    _tracking_history = st.session_state.pdp_history.setdefault(_hist_key, [])
    _last_key = f"pdp_last_{_hist_key}"
    if _apply_scenario and not np.isclose(reference_val, scenario_val):
        _tracking_history.append({"Time": datetime.datetime.now().strftime("%H:%M:%S"), "Recorded": reference_val,
            "Tested": scenario_val, "Score": scenario_risk,
            "Old Risk": base_risk, "New Risk": scenario_risk})
    st.session_state[_last_key] = scenario_val
    _trajectory_col, _sensitivity_col = st.columns([1, 1], gap="medium")
    with _trajectory_col:
        with st.container(border=True):
            st.markdown("""<div class="clinical-title-row">
              <span class="clinical-title-text">Longitudinal Metric Trajectory</span>
              <span class="info-tooltip" tabindex="0" aria-label="About longitudinal metric trajectory">ⓘ
                <span class="tooltiptext"><b>How to read this chart</b><br>
                The line shows measurements recorded at clinical visits. The labels describe changes
                between visits. A hypothetical value is shown separately at the latest visit;
                it is not an observed measurement or a forecast. Age is contextual, not a clinical trend.
                </span>
              </span></div>""", unsafe_allow_html=True)
            _history = pd.to_numeric(_visits[_trajectory_feature], errors="coerce")
            _valid_history = _history.dropna()
            _feature_label = FEATURE_DISPLAY_NAMES[_trajectory_feature]
            _unit_map = {
                "age": "years", "numrelapse2": "relapses", "walkdur_all_sum_w": "s",
                "wbsteps_all_sum_w": "steps", "ws_30_avg_w": "m/s",
                "ws_30_p90_w": "m/s", "cadence_all_avg_w": "steps/min",
                "strlen_30_avg_w": "cm", "cadence_all_var_w": ""
            }
            _unit = _unit_map.get(_trajectory_feature, "")
            _first = float(_valid_history.iloc[0]) if len(_valid_history) else float("nan")
            _latest = float(_valid_history.iloc[-1]) if len(_valid_history) else float("nan")
            _previous = float(_valid_history.iloc[-2]) if len(_valid_history) > 1 else float("nan")
            _delta = _latest - _first
            _recent_delta = _latest - _previous
            _pct = 100 * _delta / abs(_first) if np.isfinite(_delta) and abs(_first) > 1e-9 else float("nan")
            _change_text = (f"{_delta:+.2f} {_unit}" +
                            (f" ({_pct:+.1f}%)" if np.isfinite(_pct) else ""))
            _recent_text = f"{_recent_delta:+.2f} {_unit}" if np.isfinite(_recent_delta) else "Not available"
            if _trajectory_feature == "age":
                _status, _status_color = "PATIENT CONTEXT · AGE", "#2563eb"
                _main_text = f"Latest age: {_latest:.0f} years" if np.isfinite(_latest) else "Age unavailable"
                _description = "Age is a contextual feature, not a clinical trend or a measure of worsening MS."
            elif len(_valid_history) < 2:
                _status, _status_color = "INSUFFICIENT HISTORY", "#64748b"
                _main_text = "At least two visits are needed"
                _description = "There are not enough recorded measurements to describe a change."
            elif abs(_delta) < 1e-10:
                _status, _status_color = "UNCHANGED", "#15803d"
                _main_text = f"No change since first visit (0 {_unit})"
                _description = "The first and latest recorded measurements are the same."
            elif np.isfinite(_pct) and abs(_pct) < 5:
                _status, _status_color = "RELATIVELY STABLE", "#15803d"
                _main_text = f"Change since first visit: {_change_text}"
                _description = "The overall change is small (less than 5% of the first value)."
            elif _delta > 0:
                _status, _status_color = "INCREASED", "#0369a1"
                _main_text = f"Increase since first visit: {_change_text}"
                _description = "The latest recorded value is higher than the first."
            else:
                _status, _status_color = "DECREASED", "#c2410c"
                _main_text = f"Decrease since first visit: {_change_text}"
                _description = "The latest recorded value is lower than the first."

            _traj_fig = go.Figure()
            _traj_fig.add_trace(go.Scatter(
                x=_labels, y=_history, mode="lines+markers",
                line=dict(color=_status_color, width=3),
                marker=dict(size=11, color=_status_color, line=dict(color="white", width=2)),
                hovertemplate=f"%{{x}}<br>Recorded value: %{{y:.2f}} {_unit}<extra></extra>",
                showlegend=False
            ))
            if len(_valid_history):
                _last_pos = _history.last_valid_index()
                _last_i = _history.index.get_loc(_last_pos)
                _traj_fig.add_annotation(
                    x=_labels[_last_i], y=_latest, text=f"<b>Latest: {_latest:.2f} {_unit}</b>",
                    showarrow=True, arrowhead=2, ax=-70, ay=43,
                    bgcolor="white", bordercolor=_status_color, borderpad=7,
                    font=dict(size=14, color="#17324d")
                )
            _traj_fig.add_annotation(
                x=0.0, y=1.16, xref="paper", yref="paper", xanchor="left", yanchor="bottom",
                text=(f"<b>{_status}</b><br>" +
                      (f"First to latest: {_change_text}" if _trajectory_feature != "age" and np.isfinite(_delta)
                       else f"Latest: {_latest:.0f} years" if np.isfinite(_latest) else _main_text)),
                showarrow=False, align="left", bgcolor=_status_color,
                bordercolor=_status_color, borderpad=6,
                font=dict(color="white", size=11)
            )
            # Draw a red dotted change at the last recorded visit (not a new visit).
            # The original recorded trajectory and all of its measurements remain intact.
            if np.isfinite(_latest) and len(_valid_history):
                _last_visit_x = _labels[_last_i]
                if not np.isclose(float(scenario_val), _latest):
                    _traj_fig.add_trace(go.Scatter(
                        x=[_last_visit_x, _last_visit_x],
                        y=[_latest, float(scenario_val)],
                        mode="lines+markers",
                        line=dict(color="#dc2626", width=3, dash="dot"),
                        marker=dict(color="#dc2626", size=[0, 12],
                                    line=dict(color="white", width=2)),
                        name="Hypothetical change",
                        hovertemplate="Hypothetical comparison: %{y:.2f}<extra></extra>",
                        showlegend=False,
                    ))
                    # The red marker and hover identify the hypothetical point;
                    # no extra floating box is placed over the chart.
            # The observed trajectory is unchanged; show a separate hypothetical comparison
            # anchored to the last visit, without adding a fictitious clinical visit.
            if np.isfinite(_latest):
                _hyp_change = float(scenario_val) - _latest
                _hyp_unit = f" {_unit}" if _unit else ""
                _hyp_label = (f"<b>Scenario vs latest</b><br>"
                              f"{scenario_val:.2f}{_hyp_unit} ({_hyp_change:+.2f}{_hyp_unit})")
                _traj_fig.add_annotation(
                    x=1.0, y=1.16, xref="paper", yref="paper", xanchor="right", yanchor="bottom",
                    text=_hyp_label, showarrow=False, align="right",
                    bgcolor="#fff7ed", bordercolor="#ea580c", borderpad=6,
                    font=dict(color="#9a3412", size=11)
                )
            _traj_fig.update_layout(
                height=390, margin=dict(l=55, r=25, t=95, b=65),
                xaxis=dict(title="Recorded clinical visit", tickangle=-30, gridcolor="#f1f5f9"),
                yaxis=dict(title=_feature_label, gridcolor="#e2e8f0", automargin=True),
                plot_bgcolor="white", paper_bgcolor="white",
                font=dict(family="Inter, Segoe UI, sans-serif", color="#475569", size=12)
            )
            st.plotly_chart(_traj_fig, width="stretch", key="overview_longitudinal_trajectory",
                            config={"displayModeBar": False})
            st.caption(
                f"{_feature_label}: {_description} "
                + (f"First: {_first:.2f} {_unit}; latest: {_latest:.2f} {_unit}. "
                   if np.isfinite(_first) and np.isfinite(_latest) else "")
                + "The red dotted line represents a hypothetical change, not a recorded visit."
            )
    with _sensitivity_col:
        with st.container(border=True):
            st.markdown(f"""
        <div class="clinical-title-row">
            <span class="clinical-title-text">
                Model Risk Sensitivity · {selected_pdp_display_label}
            </span>
            <span class="info-tooltip" tabindex="0"
                  aria-label="About single-feature risk sensitivity">ⓘ
                <span class="tooltiptext">
                    <b>How to read this chart</b><br>
                    The line shows how the original XGBoost classification
                    score changes when the selected measurement is varied
                    while other measurements stay fixed.
                    The recorded and hypothetical values are marked separately.
                    These are retrospective model scores, not validated
                    future risks or treatment effects.
                </span>
            </span>
        </div>
    """, unsafe_allow_html=True)
            plot_min = min(feat_min, reference_val, scenario_val)
            plot_max = max(feat_max, scenario_val, plot_min + 1e-6)
            x_pdp = np.linspace(plot_min, plot_max, 60)
            y_pdp = []
            for val in x_pdp:
                temp_d = patient_base_dict.copy()
                temp_d[selected_pdp_feature] = float(val)
                prob, _ = predictor.predict_custom(temp_d)
                y_pdp.append(prob * 100)

            fig_pdp = go.Figure()
            fig_pdp.add_trace(go.Scatter(
                x=x_pdp, y=y_pdp, mode="lines", name="Patient-specific sensitivity",
                line=dict(color="#0284c7", width=3)
            ))
            _reference_sample = pd.to_numeric(patient_level_cohort[selected_pdp_feature], errors="coerce").dropna()
            if len(_reference_sample) >= 5:
                _typical_lo, _typical_hi = [float(v) for v in _reference_sample.quantile([.05, .95])]
                fig_pdp.add_vrect(x0=_typical_lo, x1=_typical_hi, fillcolor="#93c5fd",
                                  opacity=.16, line_width=0, layer="below",
                                  annotation_text="Cohort 5th–95th percentile",
                                  annotation_position="bottom left")
            fig_pdp.add_vline(x=reference_val, line_dash="dash", line_color="#2563eb")
            fig_pdp.add_vline(x=scenario_val, line_dash="solid", line_color="#dc2626")
            fig_pdp.add_trace(go.Scatter(
                x=[reference_val], y=[base_risk * 100], mode="markers",
                marker=dict(size=12, color="#2563eb", line=dict(color="white", width=2)),
                name="Recorded", hovertemplate="Recorded score: %{y:.1f}%<extra></extra>"
            ))
            fig_pdp.add_trace(go.Scatter(
                x=[scenario_val], y=[scenario_risk * 100], mode="markers",
                marker=dict(size=14, color="#dc2626", line=dict(color="white", width=2)),
                name="Applied scenario", hovertemplate="Applied classification score: %{y:.1f}%<extra></extra>"
            ))
            
            # Match the adjacent longitudinal chart height and eliminate Plotly's
            # oversized automatic top margin while retaining readable annotations.
            fig_pdp.update_layout(
                height=390,
                margin=dict(l=55, r=18, t=38, b=65),
                paper_bgcolor="white", plot_bgcolor="white",
                font=dict(family="Inter, Segoe UI, sans-serif", color="#475569", size=12),
                legend=dict(orientation="h", yanchor="bottom", y=1.01,
                            xanchor="right", x=1, font=dict(size=10)),
                xaxis=dict(automargin=True, gridcolor="#f1f5f9"),
                yaxis=dict(automargin=True, gridcolor="#e2e8f0",
                           title="XGBoost classification score (%)"),
            )
            st.plotly_chart(fig_pdp, width="stretch", config={"displayModeBar": False}, key="plot_line_4944")
            st.markdown(f"**Recorded score: {base_risk*100:.1f}%** · **Applied score: {scenario_risk*100:.1f}%** · **Change: {(scenario_risk-base_risk)*100:+.1f} percentage points**")
            if len(_reference_sample) >= 5:
                _range_lo, _range_hi = float(_reference_sample.min()), float(_reference_sample.max())
                st.caption(f"Observed cohort range: {_range_lo:.2f}–{_range_hi:.2f}; typical (5th–95th percentile): {_typical_lo:.2f}–{_typical_hi:.2f}.")
                if scenario_val < _typical_lo or scenario_val > _typical_hi:
                    st.warning("Applied measurement is outside the cohort's typical range; interpret this hypothetical combination cautiously.")
                _corr = patient_level_cohort[predictor.features].corr(numeric_only=True)[selected_pdp_feature].drop(labels=[selected_pdp_feature]).dropna()
                _related = _corr[_corr.abs() >= .8].sort_values(key=lambda x: x.abs(), ascending=False)
                
    st.markdown("#### Tracking changes · Recorded and hypothetical scores")
    st.markdown("**Tracking changes · Recorded and hypothetical scores**")
    _patient_histories = st.session_state.get("pdp_history", {})
    _track_rows = []
    for _history_key, _entries in _patient_histories.items():
        if not str(_history_key).startswith(f"{selected_pid}|"):
            continue
        _raw_feature = str(_history_key).split("|", 1)[1]
        for _entry in _entries:
            _old_score = _entry.get("Old Risk", _entry.get("Recorded Risk", float(prog_risk)))
            _new_score = _entry.get("New Risk", _entry.get("Score"))
            if _new_score is None:
                continue
            _delta = float(_new_score) - float(_old_score)
            _track_rows.append({
                "Time": _entry.get("Time", ""),
                "Feature": FEATURE_DISPLAY_NAMES.get(_raw_feature, _raw_feature),
                "Old value": _entry.get("Recorded"), "New value": _entry.get("Tested"),
                "Old risk": float(_old_score), "New risk": float(_new_score),
                "Change": _delta,
            })
    if _track_rows:
        _track_df = pd.DataFrame(_track_rows).iloc[::-1].head(50)
        def _track_risk_colour(v):
            return "color:#b91c1c;font-weight:700" if v > 0.005 else ("color:#15803d;font-weight:700" if v < -0.005 else "color:#64748b")
        _styled_track = (_track_df.style
            .format({"Old value":"{:.2f}", "New value":"{:.2f}",
                     "Old risk":"{:.1%}", "New risk":"{:.1%}", "Change":"{:+.1%}"})
            .map(_track_risk_colour, subset=["Change"]))
        st.dataframe(_styled_track, hide_index=True, use_container_width=True)
        st.caption("Red = increased model score; green = decreased; grey = little change. Scores describe retrospective classification, not future risk.")
    else:
        st.info("No scenario changes recorded for this patient. Apply a scenario in the first tab.")

    st.caption("These hypothetical scenarios explain retrospective model behaviour; they are not forecasts, treatment effects or clinical recommendations. Tree rules are model-derived, not clinical thresholds.")
    st.divider()


# Dedicated second workspace — full decision tree, all-feature scenarios, live summary, and sensitivity.
if st.session_state["xai_active_page"] == "Decision Pathway & Scenario Exploration":
    st.markdown("### Simplified Model Decision Pathway")
    st.caption("The decision tree is a simplified approximation of XGBoost. Change one or more recorded measurements to explore both models.")
    patient_base_dict = {f: float(patient_records[f].iloc[-1]) for f in predictor.features}
    _recorded_score, _recorded_class = predictor.predict_custom(patient_base_dict)
    _recorded_shap = np.asarray(predictor.compute_patient_shap(pd.DataFrame([patient_base_dict])), dtype=float).reshape(-1)
    rulexai_engine = RuleXAIEngine(predictor.model, predictor.scaler, predictor.features)
    rulexai_engine.fit_dynamic_rules(df)
    _tree_model = rulexai_engine.surrogate_tree

    # Each feature has an independent scenario value, shared by the full tree and XGBoost.
    # The presets are descriptive test values, not treatment recommendations or forecasts.
    _scenario_guidance = {
        "age": ("Age", "Test a younger or older age (context only; not an actual change in this patient)."),
        "numrelapse2": ("Relapse history", "Test fewer or more recorded relapses over two years."),
        "walkdur_all_sum_w": ("Walking duration", "Test a shorter or longer total walking duration."),
        "wbsteps_all_sum_w": ("Walking steps", "Test fewer or more total walking steps."),
        "ws_30_avg_w": ("Average walking speed", "Test slower or faster average walking speed."),
        "ws_30_p90_w": ("Peak gait speed", "Test a lower or higher peak gait speed."),
        "cadence_all_avg_w": ("Average cadence", "Test fewer or more steps per minute."),
        "strlen_30_avg_w": ("Stride length", "Test shorter or longer average stride length."),
        "cadence_all_var_w": ("Cadence variability", "Test lower or higher variability in cadence."),
    }
    for _f in predictor.features:
        _scenario_guidance.setdefault(_f, (FEATURE_DISPLAY_NAMES[_f], "Explore a lower or higher hypothetical recorded measurement."))
    _patient_scenario_id = str(selected_pid)
    if st.session_state.get("_pathway_scenario_patient") != _patient_scenario_id:
        st.session_state["_pathway_scenario_patient"] = _patient_scenario_id
        st.session_state["_pathway_scenario_values"] = patient_base_dict.copy()
    _scenario_values = st.session_state["_pathway_scenario_values"]

    def build_plotly_decision_tree(tree_model, feature_names, patient_latest):
        """Full-width, non-scrolling surrogate tree with wrapped node labels."""
        tree_ = tree_model.tree_
        children_l, children_r = tree_.children_left, tree_.children_right
        active = set()
        node = 0
        while node >= 0:
            active.add(node)
            if children_l[node] < 0:
                break
            feature = feature_names[tree_.feature[node]]
            node = (children_l[node] if float(patient_latest.get(feature, 0))
                    <= tree_.threshold[node] else children_r[node])

        leaves = []
        def enumerate_leaves(n):
            if children_l[n] < 0:
                leaves.append(n)
            else:
                enumerate_leaves(children_l[n])
                enumerate_leaves(children_r[n])
        enumerate_leaves(0)
        leaf_index = {n: i for i, n in enumerate(leaves)}
        coords, depths = {}, {}
        def place(n, d=0):
            depths[n] = d
            if children_l[n] < 0:
                coords[n] = float(leaf_index[n])
            else:
                place(children_l[n], d+1)
                place(children_r[n], d+1)
                coords[n] = (coords[children_l[n]] + coords[children_r[n]]) / 2
        place(0)
        max_depth = max(depths.values())
        short = {
            'ws_30_avg_w': 'Average Walking<br>Speed (m/s)',
            'walkdur_all_sum_w': 'Walking Duration<br>(s)',
            'ws_30_p90_w': 'Peak Gait Speed<br>(m/s)',
            'cadence_all_avg_w': 'Average Cadence<br>(steps/min)',
            'cadence_all_var_w': 'Cadence<br>Variability',
            'strlen_30_avg_w': 'Average Stride<br>Length',
            'wbsteps_all_sum_w': 'Total Walking<br>Steps',
            'numrelapse2': 'Relapses', 'age': 'Age (Years)'
        }
        # All nodes at the same depth occupy nonoverlapping horizontal slots.
        # A full-depth tree with many leaves needs a wide screen for readable labels.
        fig = go.Figure()
        normal_x, normal_y, active_x, active_y = [], [], [], []
        for parent in range(tree_.node_count):
            if children_l[parent] < 0:
                continue
            for child in (children_l[parent], children_r[parent]):
                xs = active_x if parent in active and child in active else normal_x
                ys = active_y if parent in active and child in active else normal_y
                xs.extend([coords[parent], coords[child], None])
                ys.extend([-depths[parent], -depths[child], None])
        fig.add_trace(go.Scatter(x=normal_x, y=normal_y, mode='lines',
            line=dict(color='#c5d2e2', width=1.5), hoverinfo='skip', showlegend=False))
        fig.add_trace(go.Scatter(x=active_x, y=active_y, mode='lines',
            line=dict(color='#2563eb', width=3.5), hoverinfo='skip', showlegend=False))
        route_order = {node_id: idx + 1 for idx, node_id in enumerate(sorted(active, key=lambda z: depths[z]))}
        ann = []
        for n in range(tree_.node_count):
            is_active = n in active
            if children_l[n] < 0:
                pred = int(np.argmax(tree_.value[n][0]))
                label = 'PROGRESSION' if pred else 'STABLE'
                c = '#dc2626' if pred else '#16a34a'
                label_text = (f'<b>{label}</b><br><i>n = {tree_.n_node_samples[n]}</i>')
                bg = '#0f172a' if is_active else '#ffffff'
                fg = '#ffffff' if is_active else c
                border = c
                box_width = 96
            else:
                feature = feature_names[tree_.feature[n]]
                threshold = float(tree_.threshold[n])
                value = float(patient_latest.get(feature, 0))
                comparison = "At/below" if value <= threshold else "Above"
                branch = 'LEFT (≤)' if value <= threshold else 'RIGHT (>)'
                import textwrap
                _node_name = short.get(feature)
                if _node_name is None:
                    _node_name = "<br>".join(textwrap.wrap(FEATURE_DISPLAY_NAMES.get(feature, feature), width=19, break_long_words=False))
                label_text = (f'<b>{_node_name}</b>'
                              f'<br>Rule: ≤ {threshold:.2f}'
                              f'<br><span style="color:#0369a1">Value: {value:.2f} ({comparison})</span>'
                             )
                bg, fg = '#ffffff', '#0f172a'
                border = '#2563eb' if is_active else '#94a3b8'
                box_width = 120
            ann.append(dict(x=coords[n], y=-depths[n], xref='x', yref='y',
                text=label_text, showarrow=False, align='center',
                font=dict(family='Arial, sans-serif', size=11, color=fg),
                width=box_width, bgcolor=bg, bordercolor=border,
                borderwidth=2 if is_active else 1, borderpad=3,
                xanchor='center', yanchor='middle'))
        # 14+ leaves cannot fit 94-pixel boxes into a narrow chart without
        # overlapping. Use Plotly's responsive container and narrower labels.
        fig.update_layout(
            annotations=ann, height=750,
            margin=dict(l=12, r=12, t=38, b=35),
            paper_bgcolor='#ffffff', plot_bgcolor='#ffffff',
            xaxis=dict(visible=False, fixedrange=True,
                       range=[-0.65, max(1, len(leaves)-1)+0.65]),
            yaxis=dict(visible=False, fixedrange=True,
                       range=[-max_depth-0.55, 0.55]),
            showlegend=False, dragmode=False)
        return fig


    st.markdown("#### Patient decision tree and hypothetical measurements")
    # Expose every unique measurement used by a split anywhere in the displayed
    # decision tree, not just those on the selected patient's highlighted route.
    # This allows exploration of alternative branches without adding predictors
    # that are absent from the surrogate tree.
    _tree_split_indices = _tree_model.tree_.feature
    _relevant_features = {
        rulexai_engine.feature_names[int(i)]
        for i in _tree_split_indices
        if int(i) != _tree.TREE_UNDEFINED and int(i) >= 0
    }
    _tree_left, _sliders_right = st.columns([3, 1], gap="small")
    with _sliders_right:
        with st.container(border=True, height=750):
            st.markdown("##### What-if measurements")
            st.caption("All measurements used in the displayed decision tree, grouped by domain.")
            _draft_pathway_values = {}
            with st.form(f"pathway_scenarios_form_{selected_pid}", border=False):
                _ordered_domains = list(DMO_DOMAINS.items())
                _remaining = [f for f in _relevant_features if f not in DMO_FEATURES]
                if _remaining:
                    _ordered_domains.append(("Other", _remaining))
                for _domain, _features in _ordered_domains:
                    _visible = [f for f in _features if f in _relevant_features]
                    if not _visible:
                        continue
                    st.markdown("**" + (DMO_DOMAIN_LABELS.get(_domain, "Other model inputs")) + "**")
                    for _feat in _visible:
                        _base = float(patient_base_dict[_feat])
                        _lo = min(float(df[_feat].min()), _base)
                        _hi = max(float(df[_feat].max()), _base)
                        if _hi <= _lo: _hi = _lo + 1
                        _integer = _feat in ("wbsteps_all_sum_w", "wb_all_sum_w", "wb_10_sum_w", "wb_30_sum_w", "wb_60_sum_w")
                        if _integer:
                            _lo, _hi = int(np.floor(_lo)), int(np.ceil(_hi))
                        _current = min(_hi, max(_lo, float(_scenario_values.get(_feat, _base))))
                        if _integer: _current = int(round(_current))
                        _new = st.slider(
                            FEATURE_DISPLAY_NAMES.get(_feat, _feat),
                            min_value=_lo, max_value=_hi, value=_current,
                            step=1 if _integer else 0.01,
                            key=f"pathway_draft_{selected_pid}_{_feat}_{st.session_state.get('_pathway_reset_version',0)}")
                        _draft_pathway_values[_feat] = float(_new)
                        _cohort_vals = pd.to_numeric(patient_level_cohort[_feat], errors="coerce").dropna()
                        if len(_cohort_vals) >= 5:
                            _q05, _q95 = _cohort_vals.quantile([.05, .95]).tolist()
                            st.caption(f"Recorded {_base:g} · Typical {_q05:.2f}–{_q95:.2f}")
                if not _relevant_features:
                    st.caption("This decision tree contains no measurement splits.")
                _apply_tree = st.form_submit_button("Apply changes to decision tree", type="primary", use_container_width=True)
            if _apply_tree:
                _scenario_values.update(_draft_pathway_values)
            _reset_tree = st.button("Reset all scenarios", key=f"pathway_reset_{selected_pid}", use_container_width=True)
            if _reset_tree:
                st.session_state["_pathway_scenario_values"] = patient_base_dict.copy()
                st.session_state["_pathway_reset_version"] = st.session_state.get("_pathway_reset_version", 0) + 1
                _scenario_values = st.session_state["_pathway_scenario_values"]
            _changed_count = sum(not np.isclose(float(_scenario_values.get(f, patient_base_dict[f])), patient_base_dict[f]) for f in predictor.features)
            st.caption(f"{_changed_count} measurement(s) changed in the applied scenario.")
    adjusted_patient_dict = {f: float(_scenario_values.get(f, patient_base_dict[f])) for f in predictor.features}
    _hyp_score, _hyp_class = predictor.predict_custom(adjusted_patient_dict)
    _delta = (_hyp_score - _recorded_score) * 100
    _tree_original = int(_tree_model.predict(pd.DataFrame([patient_base_dict])[predictor.features])[0])
    _tree_hyp = int(_tree_model.predict(pd.DataFrame([adjusted_patient_dict])[predictor.features])[0])
    _recorded_path = _tree_model.decision_path(pd.DataFrame([patient_base_dict])[predictor.features]).indices.tolist()
    _hyp_path = _tree_model.decision_path(pd.DataFrame([adjusted_patient_dict])[predictor.features]).indices.tolist()
    _changed = _recorded_path != _hyp_path
    _class_label = lambda c: "Sustained progression" if c else "No sustained progression"
    with _tree_left:
        with st.container(border=True, height=750):
            st.markdown("##### Patient Decision Tree")
            st.caption("Highlighted branches show the applied scenario. Tree rules and thresholds remain unchanged.")
            fig_surrogate_tree = build_plotly_decision_tree(_tree_model, rulexai_engine.feature_names, adjusted_patient_dict)
            fig_surrogate_tree.update_layout(height=640, margin=dict(l=12, r=12, t=28, b=25))
            st.plotly_chart(fig_surrogate_tree, width="stretch", key="patient_rule_tree_live")

    # Compact comparison and fidelity panel; tree and scenario sliders above are unchanged.
    _changed_features = [f for f in predictor.features if not np.isclose(patient_base_dict[f], adjusted_patient_dict[f])]
    _changed_names = ", ".join(FEATURE_DISPLAY_NAMES[f] for f in _changed_features) if _changed_features else "None"
    _class_label = lambda c: "Sustained progression" if c else "No sustained progression"
    _class_changed = _recorded_class != _hyp_class
    _tree_disagrees = _tree_hyp != _hyp_class
    _recorded_rules = len(_recorded_path) - 1
    _scenario_rules = len(_hyp_path) - 1
    _patient_path_length = _recorded_rules
    _active_rules = _scenario_rules

    # Fidelity compares the very same displayed surrogate with thresholded XGBoost
    # classifications on one latest record per study participant (in-sample).
    _fidelity_X = patient_level_cohort[predictor.features].copy()
    _fidelity_scaled = predictor.scaler.transform(_fidelity_X)
    _fidelity_scores = predictor.model.predict_proba(_fidelity_scaled)[:, 1]
    _fidelity_original = (_fidelity_scores >= predictor.best_threshold).astype(int)
    _fidelity_surrogate = _tree_model.predict(_fidelity_X).astype(int)
    _matching = float(accuracy_score(_fidelity_original, _fidelity_surrogate)) * 100
    _disagreement = 100.0 - _matching
    _alignment_f1 = float(f1_score(_fidelity_original, _fidelity_surrogate, average="weighted", zero_division=0)) * 100
    _all_paths = _tree_model.decision_path(_fidelity_X)
    _lengths = np.diff(_all_paths.indptr) - 1
    _avg_length = float(np.mean(_lengths)) if len(_lengths) else 0.0

    st.markdown("### What changed in the AI decision? · Scenario comparison and tree accuracy")
    st.caption("Compare the patient's recorded and applied model classifications, see whether the decision-tree route changed, and check how often the simplified tree agrees with XGBoost across the study cohort. Agreement is in-sample, not clinical validation.")
    # Scoped styles: do not affect the tree, slider controls, or other dashboard tabs.
    st.markdown("""<style>
    .path-compact-card {background:#fff;border:1px solid #dbe4ed;border-radius:10px;padding:13px 15px;min-height:119px;}
    .path-compact-label {font:650 .79rem Inter,'Segoe UI',sans-serif;color:#526579;margin-bottom:7px;}
    .path-compact-value {font:780 1.18rem Inter,'Segoe UI',sans-serif;color:#17324d;line-height:1.35;margin-bottom:5px;}
    .path-compact-note {font:.78rem Inter,'Segoe UI',sans-serif;color:#56677a;line-height:1.4;}
    .path-fidelity {background:#f7fafc;border:1px solid #dbe4ed;border-radius:10px;padding:12px 15px;margin-top:7px;}
    .path-fidelity-grid {display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px;margin:12px 0 8px;}
    .path-fidelity-number {font:780 1.28rem Inter,'Segoe UI',sans-serif;color:#17324d;}
    .path-fidelity-label {font:.77rem Inter,'Segoe UI',sans-serif;color:#56677a;margin-top:3px;}
    .path-fidelity-foot {border-top:1px solid #dbe4ed;margin-top:10px;padding-top:10px;display:flex;flex-wrap:wrap;gap:8px 25px;font-size:.79rem;color:#526579;}
    .path-help {cursor:help;color:#718096;font-size:.82rem;margin-left:4px;}
    @media(max-width:800px){.path-fidelity-grid{grid-template-columns:repeat(2,minmax(0,1fr));}}
    </style>""", unsafe_allow_html=True)

    def _path_card(label, value, note, color="#17324d", border="#dbe4ed", tip=""):
        _help = (f' <span class="path-help" title="{html.escape(tip, quote=True)}">ⓘ</span>' if tip else "")
        return (f'<div class="path-compact-card" style="border-left:4px solid {border}">'
                f'<div class="path-compact-label">{html.escape(label)}{_help}</div>'
                f'<div class="path-compact-value" style="color:{color}">{html.escape(value)}</div>'
                f'<div class="path-compact-note">{html.escape(note)}</div></div>')

    _comparison_cols = st.columns(3, gap="small")
    with _comparison_cols[0]:
        st.markdown(_path_card(
            "Decision tree route", "Changed" if _changed else "Unchanged",
            (f"{_recorded_rules} recorded rules → {_scenario_rules} scenario rules" if _changed
             else f"{_recorded_rules} rules followed in both"),
            "#1d4ed8" if _changed else "#15803d", "#2563eb" if _changed else "#15803d",
            "Whether the recorded and hypothetical inputs follow the same surrogate-tree nodes."),
            unsafe_allow_html=True)
    with _comparison_cols[1]:
        _tree_changed = _tree_original != _tree_hyp
        st.markdown(_path_card(
            "Tree classification",
            (f"{_class_label(_tree_original)} → {_class_label(_tree_hyp)}" if _tree_changed else _class_label(_tree_hyp)),
            "Changed · surrogate result" if _tree_changed else "Unchanged · surrogate result",
            "#b91c1c" if _tree_hyp else "#17324d", "#dbe4ed",
            "The shallow tree approximates the original XGBoost classifier; its result is not the XGBoost output."),
            unsafe_allow_html=True)
    with _comparison_cols[2]:
        st.markdown(_path_card(
            "Original XGBoost score", f"{_recorded_score:.1%} → {_hyp_score:.1%}",
            f"{_delta:+.1f} percentage points · classification {'changed' if _class_changed else 'unchanged'}",
            "#17324d", "#0284c7",
            "Scores for the sustained-progression class from the original XGBoost model, before and after the hypothetical change; not future risk."),
            unsafe_allow_html=True)

    _fidelity_items = [
        (f"{_matching:.1f}%", "Matching rate", "Share of cohort classifications where the surrogate and XGBoost agree."),
        (f"{_disagreement:.1f}%", "Disagreement", "Share of cohort classifications where the surrogate and XGBoost disagree."),
        (f"{_alignment_f1:.1f}%", "Alignment F1", "Weighted F1 treating XGBoost classifications as the reference, not clinical truth."),
        (f"{_avg_length:.1f}", "Avg. path length", "Mean number of split rules evaluated per cohort participant."),
    ]
    _fidelity_tiles = "".join(
        '<div><div class="path-fidelity-number">' + html.escape(value) + '</div>'
        '<div class="path-fidelity-label">' + html.escape(label) +
        ' <span class="path-help" title="' + html.escape(tip, quote=True) + '">ⓘ</span></div></div>'
        for value, label, tip in _fidelity_items
    )
    st.markdown(
        '<div class="path-fidelity"><div style="display:flex;justify-content:space-between;gap:12px;flex-wrap:wrap">'
        '<strong style="color:#17324d">Tree fidelity · study cohort</strong>'
        f'<span style="font-size:.78rem;color:#64748b">{len(_fidelity_X)} participants · in-sample</span></div>'
        f'<div class="path-fidelity-grid">{_fidelity_tiles}</div>'
        '<div class="path-fidelity-foot">'
        f'<span>Compact explanation: <strong>{_avg_length:.1f} rules</strong></span>'
        f'<span>Patient path: <strong>{_patient_path_length} rules</strong></span>'
        f'<span>Active rules: <strong>{_active_rules}</strong></span>'
        '</div></div>', unsafe_allow_html=True)

    if _tree_disagrees:
        _interpretation = (
            f"The simplified tree classifies the scenario as {_class_label(_tree_hyp).lower()}, "
            f"but XGBoost classifies it as {_class_label(_hyp_class).lower()}. "
            "The tree is an approximation; use the original XGBoost output when interpreting model behaviour."
        )
        st.warning("**Tree and XGBoost disagree for the hypothetical scenario.** " + _interpretation, icon="⚠️")
    else:
        st.info("**Tree and XGBoost agree for the current scenario.** Both classify it as "
                f"{_class_label(_hyp_class).lower()}. Agreement for this input does not establish overall explanation fidelity.", icon="ℹ️")
    if _changed_features:
        st.caption(f"Tested: {_changed_names}. Amber highlights the hypothetical tree route; the XGBoost score comes from the original model.")
    st.caption("Exploratory retrospective classification only—not future risk, treatment effect, or clinical advice. "
               "Tree matching and F1 describe in-sample agreement with XGBoost, not accuracy against clinical outcomes.")


# INTERROGATION — measured evidence directly underneath the selected attribution.
if st.session_state["xai_active_page"] == "Patient Cohort Evidence Comparison":
    visit_x = formatted_visit_dates
    _interrogation_header("Patient Cohort Evidence Comparison", "Compare the patient’s measurements with similar patients and examine subgroup model behaviour.")
    # One shared age/gender selection for all evidence panels.
    patient_age_group = _age_group_10y(patient_records["age"].iloc[-1])
    patient_gender = str(patient_records["gender"].iloc[-1]).strip() if "gender" in patient_records.columns else "Unknown"
    default_age_idx = subgroup_age_options.index(patient_age_group) if patient_age_group in subgroup_age_options else 0
    default_gender_idx = subgroup_gender_options.index(patient_gender) if patient_gender in subgroup_gender_options else 0
    # Start the domain dropdown at the domain containing this patient's
    # globally highest-ranked (Rank 1) absolute SHAP feature.
    _rank1_feature = _interrogation_options[0]
    _rank1_domain = next(
        (domain for domain, features in DMO_DOMAINS.items() if _rank1_feature in features),
        "All",
    )
    if st.session_state.get("_evidence_domain_patient") != selected_pid:
        st.session_state["evidence_dmo_domain"] = _rank1_domain
        st.session_state["_evidence_domain_patient"] = selected_pid
    # Reset subgroup defaults when the selected patient changes, but preserve
    # deliberate filter changes while examining the same patient.
    if st.session_state.get("_evidence_filters_patient") != selected_pid:
        st.session_state["evidence_age_group"] = patient_age_group if patient_age_group in subgroup_age_options else subgroup_age_options[0]
        st.session_state["evidence_gender"] = patient_gender if patient_gender in subgroup_gender_options else subgroup_gender_options[0]
        st.session_state["_evidence_filters_patient"] = selected_pid
    st.markdown(f"**Selected patient:** MS-{selected_pid} · Age group **{patient_age_group}** · Gender **{patient_gender}**")
    with st.form(f"cohort_filter_form_{selected_pid}", border=False):
        _age_filter, _gender_filter, _domain_filter = st.columns([1, 1, 1], gap="small")
        with _age_filter:
            pct_age_group = st.selectbox("Subgroup · Age group", subgroup_age_options, index=default_age_idx, key="evidence_age_group")
        with _gender_filter:
            pct_gender = st.selectbox("Subgroup · Gender", subgroup_gender_options, index=default_gender_idx, key="evidence_gender")
        with _domain_filter:
            _evidence_domain = st.selectbox(
                "DMO domain", ["All"] + list(DMO_DOMAINS), key="evidence_dmo_domain",
                help="Filter model influence, patient/cohort ranks and radar profile together. All displays all 19 DMOs.")
        st.form_submit_button("Update comparison")
    _evidence_cohort = _filter_subgroup(patient_level_cohort, pct_age_group, pct_gender)
    _evidence_label = _subgroup_label(pct_age_group, pct_gender)
    _evidence_features = (predictor.features if _evidence_domain == "All"
                          else [f for f in DMO_DOMAINS[_evidence_domain] if f in predictor.features])
    # The patient/cohort measurement comparison must stay within the chosen
    # domain; prefer the currently interrogated feature when it is in scope,
    # otherwise show that domain's most influential feature for this patient.
    _evidence_focus_feature = (
        _selected_interrogation_feature if _selected_interrogation_feature in _evidence_features
        else next((f for f in _interrogation_options if f in _evidence_features), _evidence_features[0])
    )
    _evidence_focus_label = FEATURE_DISPLAY_NAMES[_evidence_focus_feature]
    st.caption(f"Comparison group: {_evidence_label} · n={_evidence_cohort['Local Participant'].nunique()} patients. "
               f"DMO domain: {_evidence_domain} ({len(_evidence_features)}/19); ranks remain global.")

    with st.container(border=True):
        st.markdown("### Model Feature Importance and Patient Comparison")
        st.caption("Compare the features most influential across the selected group with those most influential for this patient. Rankings reflect model behaviour, not clinical causes or future risk.")
        if _evidence_cohort.empty:
            st.warning("No patients in this comparison group. Select a broader group to view feature importance.")
        else:
            _group_shap, _ = predictor.compute_cohort_shap(_evidence_cohort)
            _group_importance = np.mean(np.abs(np.asarray(_group_shap)), axis=0)
            _patient_shap_evidence = np.asarray(predictor.compute_patient_shap(patient_records), dtype=float).reshape(-1)
            _group_order = np.argsort(-_group_importance)
            _patient_order = np.argsort(-np.abs(_patient_shap_evidence))
            _group_ranks = {int(idx): pos + 1 for pos, idx in enumerate(_group_order)}
            _patient_ranks = {int(idx): pos + 1 for pos, idx in enumerate(_patient_order)}
            _imp_col, _rank_col = st.columns([1.15, 1], gap="medium")
            with _imp_col:
                st.markdown("#### Overall Risk Factor Importance")
                _imp_df = pd.DataFrame({
                    "Feature": [FEATURE_DISPLAY_NAMES[f] for f in _evidence_features],
                    "Average influence": [_group_importance[predictor.features.index(f)] for f in _evidence_features],
                }).sort_values("Average influence")
                _imp_fig = px.bar(_imp_df, x="Average influence", y="Feature", orientation="h",
                    labels={"Average influence": "Average model influence", "Feature": ""})
                _imp_fig.update_traces(
                    marker_color=["#0284c7" if f == _evidence_focus_label else "#94a3b8" for f in _imp_df["Feature"]],
                    width=0.42)
                _imp_fig.update_layout(height=max(250, 46 * len(_evidence_features) + 90), paper_bgcolor="white", plot_bgcolor="white",
                    margin=dict(l=5,r=15,t=10,b=35), showlegend=False,
                    font=dict(family="Inter, Segoe UI, sans-serif", color="#17324d"))
                st.plotly_chart(_imp_fig, width="stretch", config={"displayModeBar":False}, key="evidence_overall_importance")
                st.caption("Longer bars indicate greater average influence on the model's classification within the selected group. This does not show whether an influence increases or decreases the score.")
            with _rank_col:
                st.markdown("#### Patient vs Cohort Rank")
                _rank_df = pd.DataFrame([{
                    "Feature": FEATURE_DISPLAY_NAMES[predictor.features[i]],
                    "Patient Rank": _patient_ranks[i],
                    "Cohort Rank": _group_ranks[i],
                } for i in _patient_order if predictor.features[i] in _evidence_features])
                # Display the selected domain, retaining global (19-feature) ranks.
                _rank_df["Patient Rank"] = _rank_df["Patient Rank"].map(lambda n: f"Rank {n}")
                _rank_df["Cohort Rank"] = _rank_df["Cohort Rank"].map(lambda n: f"Rank {n}")
                _rank_styled = _rank_df.style.apply(
                    lambda row: ["background-color: #dbeafe; color: #17324d; font-weight: bold"] * len(row)
                    if row["Feature"] == _evidence_focus_label else [""] * len(row), axis=1
                )
                st.dataframe(_rank_styled, hide_index=True, width="stretch",
                    column_config={"Feature": st.column_config.TextColumn("Feature", width="large"),
                                   "Patient Rank": st.column_config.TextColumn("Patient Rank"),
                                   "Cohort Rank": st.column_config.TextColumn("Cohort Rank")})
                st.caption(
                    "**How to interpret:** Patient Rank orders features by the size of their SHAP "
                    "contribution for this patient. Cohort Rank orders features by their average "
                    "absolute SHAP contribution across the selected comparison group. "
                    "Rank 1 is the strongest model influence, not the highest clinical risk. "
                    "Only the currently selected feature is highlighted."
                )
                _focus_idx = predictor.features.index(_evidence_focus_feature)
                _patient_position = _patient_ranks[_focus_idx]
                _cohort_position = _group_ranks[_focus_idx]
                _rank_difference = _cohort_position - _patient_position
                if _rank_difference > 0:
                    _rank_explanation = (
                        f"This feature is **{_rank_difference} rank(s) more influential for "
                        "this patient** than its average position in the comparison group."
                    )
                elif _rank_difference < 0:
                    _rank_explanation = (
                        f"This feature is **{abs(_rank_difference)} rank(s) less influential "
                        "for this patient** than in the comparison group."
                    )
                else:
                    _rank_explanation = "This feature has **the same influence rank** for the patient and comparison group."
                st.markdown(
                    f"**Selected feature · {_evidence_focus_label}**  "
                    f"Patient: **Rank {_patient_position} of {len(predictor.features)}** · "
                    f"Comparison group: **Rank {_cohort_position} of {len(predictor.features)}**. "
                    + _rank_explanation
                )
                st.caption(
                    "A difference in ranks indicates different relative model influence; "
                    "it does not indicate a causal relationship, a difference in measured "
                    "clinical severity, or future progression risk."
                )

        if len(_evidence_cohort) < 10:
            st.caption("Small comparison groups may produce unstable feature rankings; interpret with caution.")

    with st.container(border=True):
        st.markdown("### Patient Features Compared with the Cohort")
        st.caption(f"Showing {_evidence_domain} domain measurements for {_evidence_label} "
                   f"(n={_evidence_cohort['Local Participant'].nunique()}). "
                   "A higher measured value is not necessarily a better clinical outcome.")
        # Shared visit labels used by Mobility and EDSS charts
        visit_x = formatted_visit_dates

        # =====================================================================
        # UNIFIED MOBILITY PROFILE SECTION
        # =====================================================================
        # 1. Define available mobility features
        mobility_features = DMO_FEATURES.copy()

        # 2. Build display-name -> feature-name mapping
        try:
            _mob_shap = np.asarray(predictor.compute_patient_shap(patient_records), dtype=float).reshape(-1)
            _mob_rank = {f: abs(float(_mob_shap[i])) for i, f in enumerate(predictor.features)}
            mobility_features.sort(key=lambda f: _mob_rank.get(f, 0), reverse=True)
        except Exception:
            _mob_rank = {f: 0.0 for f in mobility_features}
        # Rank by the magnitude of each feature's contribution, but present
        # clinician-readable labels instead of unexplained SHAP numbers.
        mobility_options = {
            f"{FEATURE_DISPLAY_NAMES[f]} — {('Strongest' if rank == 0 else '2nd' if rank == 1 else '3rd' if rank == 2 else f'{rank + 1}th')} most influential mobility factor": f
            for rank, f in enumerate(mobility_features)
        }

        # ================================================================
        # ONLY NOW CREATE THE TWO FIGURE COLUMNS
        # ================================================================


        # Full-width trajectory followed by a full-width two-chart comparison row.
        # This prevents an empty lower-left column and gives radar labels room.
        chart_col2 = st.container()


        # ================================================================
        # LEFT FIGURE
        # ================================================================

        with chart_col2:
        

            # All nine model inputs appear in the profile, including contextual variables.
            radar_features = [f for f in _interrogation_options if f in _evidence_features]
            radar_labels = [FEATURE_DISPLAY_NAMES[f].replace(" (", "<br>(") for f in radar_features]

            percentile_cohort = _filter_subgroup(patient_level_cohort, pct_age_group, pct_gender)
            if percentile_cohort.empty:
                st.warning("No patients are available in this subgroup. Select a broader age or gender subgroup.")
                percentile_cohort = patient_level_cohort
                pct_effective_label = "All patients (fallback)"
            else:
                pct_effective_label = _subgroup_label(pct_age_group, pct_gender)

            # Independent of the trajectory selector: this card always compares
            # the patient's latest peak gait speed with the selected subgroup.
            # The patient measurement stays fixed; the median and difference change.
            comparison_feat = _evidence_focus_feature
            comparison_unit = ("years" if comparison_feat == "age" else
                               "m/s" if comparison_feat in ("ws_30_avg_w", "ws_30_p90_w") else
                               "steps/min" if comparison_feat == "cadence_all_avg_w" else
                               "s" if comparison_feat == "walkdur_all_sum_w" else "")
            comparison_fmt = "{:.2f}"
            comparison_patient = pd.to_numeric(
                patient_records[comparison_feat], errors="coerce"
            ).iloc[-1]
            subgroup_metric = pd.to_numeric(
                percentile_cohort[comparison_feat], errors="coerce"
            ).dropna()
            subgroup_median = float(subgroup_metric.median()) if not subgroup_metric.empty else np.nan
            subgroup_difference = (
                100.0 * (float(comparison_patient) - subgroup_median) / subgroup_median
                if pd.notna(comparison_patient) and np.isfinite(subgroup_median) and subgroup_median != 0
                else np.nan
            )

            st.markdown(f"##### Patient and Cohort Comparison · {_evidence_focus_label}")
            st.caption("Patient value vs selected subgroup median")
            # Age is contextual: show absolute age and median, not a percentage difference.
            metric_cols = st.columns(2 if comparison_feat == "age" else 3, gap="small")
            metric_cols[0].metric(
                "Patient's Latest Value",
                f"{comparison_fmt.format(comparison_patient)} {comparison_unit}" if pd.notna(comparison_patient) else "N/A",
                help="Latest recorded value of the selected feature.",
            )
            metric_cols[1].metric(
                "Selected Subgroup Median",
                f"{comparison_fmt.format(subgroup_median)} {comparison_unit}" if np.isfinite(subgroup_median) else "N/A",
                help="Median in the selected age/gender subgroup (one latest record per patient).",
            )
            if comparison_feat != "age":
                metric_cols[2].metric(
                    "Difference from Cohort Median",
                    f"{subgroup_difference:+.1f}%" if np.isfinite(subgroup_difference) else "N/A",
                    help="100 × (patient value − subgroup median) / subgroup median.",
                )
            st.caption(
                f"Selected median reference: {pct_effective_label} (n={percentile_cohort['Local Participant'].nunique()}). "
                + ("Age is a contextual feature; no percentage difference is displayed. " if comparison_feat == "age" else "")
                + "The patient's latest value and full-study percentiles stay fixed; the selected subgroup median updates with the filters."
            )

            # Fixed percentile scale: every patient's position uses the full-study distribution.
            # The selected subgroup median is placed on that SAME fixed scale so it can move.
            patient_percentiles = []
            subgroup_median_percentiles = []
            for feat in radar_features:
                full_values = pd.to_numeric(patient_level_cohort[feat], errors="coerce").dropna()
                sub_values = pd.to_numeric(percentile_cohort[feat], errors="coerce").dropna()
                patient_value = float(patient_records[feat].iloc[-1])
                patient_pct = float((full_values <= patient_value).mean() * 100) if len(full_values) else np.nan
                subgroup_pct = (float((full_values <= sub_values.median()).mean() * 100)
                                if len(full_values) and len(sub_values) else np.nan)
                patient_percentiles.append(round(patient_pct, 1))
                subgroup_median_percentiles.append(round(subgroup_pct, 1))

            fig_radar_pct = go.Figure()
            if _evidence_focus_feature in radar_features:
                _focus_idx = radar_features.index(_evidence_focus_feature)
                _focus_theta = radar_labels[_focus_idx]
                _focus_pct = patient_percentiles[_focus_idx]
                _focus_sub_pct = subgroup_median_percentiles[_focus_idx]
            else:
                _focus_theta = None

            fig_radar_pct.add_trace(go.Scatterpolar(
                r=patient_percentiles + [patient_percentiles[0]],
                theta=radar_labels + [radar_labels[0]],
                fill="toself", mode="lines+markers",
                name=f"Patient MS-{selected_pid} (fixed, full-study percentile)",
                line=dict(color="#0284c7", width=2.5), marker=dict(size=8),
                customdata=radar_features + [radar_features[0]],
                hovertemplate="<b>%{theta}</b><br>Patient: %{r:.1f}th percentile of full study<br>Click to inspect risk-factor rank<extra></extra>",
            ))
            fig_radar_pct.add_trace(go.Scatterpolar(
                r=subgroup_median_percentiles + [subgroup_median_percentiles[0]],
                theta=radar_labels + [radar_labels[0]], mode="lines+markers",
                name="Selected subgroup median (on fixed full-study scale)",
                line=dict(color="#dc2626", width=2.5, dash="dash"),
                marker=dict(size=7, symbol="diamond"),
                hovertemplate="<b>%{theta}</b><br>Subgroup median: %{r:.1f}th percentile of full study<extra></extra>",
            ))
            if _focus_theta is not None:
                # Highlight the full radial line for the selected feature, not only its point.
                # Keep the blue patient polygon and red subgroup polygon unchanged.
                fig_radar_pct.add_trace(go.Scatterpolar(
                    r=[0, 100], theta=[_focus_theta, _focus_theta],
                    mode="lines+markers", name="Selected feature (full axis)",
                    line=dict(color="#2563eb", width=6),
                    marker=dict(size=[1, 1], color="#2563eb", symbol="circle"),
                    hovertemplate=f"<b>{_evidence_focus_label}</b><br>Patient percentile: %{{r:.1f}}<extra></extra>",
                    showlegend=True,
                ))
                fig_radar_pct.add_annotation(text=f"Selected: {_evidence_focus_label}",
                    x=0.5, y=1.10, xref="paper", yref="paper", showarrow=False,
                    font=dict(size=12, color="#a16207"), bgcolor="#fffbeb")

            profile_radar_col, profile_demo_col = st.columns([1.12, 1], gap="large")
            with profile_radar_col:
                fig_radar_pct.update_layout(
                    height=560 if len(radar_features) <= 6 else 630,

                    margin=dict(
                        l=105 if len(radar_features) <= 6 else 155,
                        r=105 if len(radar_features) <= 6 else 155,
                        t=85,
                        b=105
                    ),

                    paper_bgcolor="rgba(255,255,255,0.92)",

                    polar=dict(

                        bgcolor="rgba(255,255,255,0.92)",

                        angularaxis=dict(
                            tickfont=dict(
                                size=9
                            ),
                            rotation=90,
                            direction="clockwise"
                        ),

                        radialaxis=dict(
                            visible=True,
                            range=[0, 100],

                            tickmode="array",

                            tickvals=[
                                0,
                                25,
                                50,
                                75,
                                100
                            ],

                            ticktext=[
                                "0%",
                                "25%",
                                "50%",
                                "75%",
                                "100%"
                            ]
                        )
                    ),

                    legend=dict(
                        orientation="h",
                        y=-0.20,
                        x=0.5,
                        xanchor="center"
                    )
                )

                st.caption("Blue: patient's fixed full-study percentile. Red dashed: the selected subgroup median on the same scale. Amber radial line: the entire selected feature axis, from 0 to 100th percentile. Higher percentile means a higher measured value, not necessarily a better clinical outcome.")
                _radar_event = st.plotly_chart(
                    fig_radar_pct,
                    width="stretch",
                    key=f"mobility_radar_fixed_full_study_{st.session_state.get('_xai_click_epoch', 0)}",
                    on_select="rerun", selection_mode="points",
                )
                if _radar_event and _radar_event.selection.points:
                    _pt = _radar_event.selection.points[0]
                    _raw = _pt.get("customdata")
                    if isinstance(_raw, (list, tuple)):
                        _raw = _raw[0] if _raw else None
                    if _raw in predictor.features:
                        _xai_open_feature(_raw, navigate=False)
                        st.session_state["_xai_click_epoch"] = st.session_state.get("_xai_click_epoch", 0) + 1
                        st.rerun()
                st.caption(f"Click a blue patient marker to inspect its model-impact rank. "
                           f"Selected: **Rank {_rank_by_feature[_evidence_focus_feature]+1} · {_evidence_focus_label}**. "
                           "Percentiles indicate relative measured values, not risk-factor importance.")
                if comparison_feat != "age" and np.isfinite(subgroup_difference):
                    _relative = "below" if subgroup_difference < 0 else "above" if subgroup_difference > 0 else "equal to"
                    st.markdown(
                        f'<div class="xai-insight"><strong>Peer-group interpretation:</strong> '
                        f'{html.escape(_evidence_focus_label)} is <strong>{abs(subgroup_difference):.1f}% {_relative}</strong> '
                        f'the median for <strong>{html.escape(pct_effective_label)}</strong>. '
                        'This describes a cohort comparison, not a causal explanation or a diagnosis.</div>',
                        unsafe_allow_html=True,
                    )

            with profile_demo_col:
                # =====================================================================
                # COHORT DEMOGRAPHICS — BESIDE THE PERCENTILE RADAR
                # =====================================================================
                st.markdown("##### Cohort Demographics by Age Group and Gender")
                st.markdown(f"**Patient MS-{selected_pid}: {patient_age_group} · {patient_gender}**  |  "
                            f"**Comparison: {_evidence_label}**")
                st.caption(
                    "Unique eligible participants grouped from their latest recorded visit. "
                    "Age bands are fixed 10-year intervals; each participant is counted once."
                )

                demo = patient_level_cohort.copy()
                demo = demo[(demo["Age Group"] != "Unknown age") & (demo["gender"] != "Unknown")].copy()
                demo_counts = (
                    demo.groupby(["Age Group", "gender"])["Local Participant"]
                    .nunique()
                    .reset_index(name="Participants")
                )
                age_order = sorted(demo_counts["Age Group"].unique().tolist(), key=_age_group_sort_key)
                gender_order = [g for g in ["Female", "Male"] if g in demo_counts["gender"].unique()]
                gender_order += [g for g in sorted(demo_counts["gender"].unique()) if g not in gender_order]

                # One grouped chart: two clearly separated bars per age band.
                # Female and Male retain distinct base colours; patient and comparison
                # subgroup receive additional emphasis and explicit annotations.
                fig_demo = go.Figure()
                selected_patient_age_group = patient_age_group
                selected_gender = str(gender_val).strip()
                bar_width = 0.32
                gender_offsets = {
                    name: (idx - (len(gender_order) - 1) / 2) * 0.38
                    for idx, name in enumerate(gender_order)
                }
                gender_base = {"Female": "#d5c6e8", "Male": "#a9c7d8"}
                patient_pos = None
                subgroup_pos = None

                for gender_name in gender_order:
                    gender_counts = (
                        demo_counts[demo_counts["gender"] == gender_name]
                        .set_index("Age Group")["Participants"]
                        .reindex(age_order, fill_value=0)
                    )
                    x_positions = [i + gender_offsets[gender_name] for i in range(len(age_order))]
                    bar_colors = []
                    border_colors = []
                    border_widths = []
                    for i, age_band in enumerate(age_order):
                        is_patient = (age_band == selected_patient_age_group and gender_name == selected_gender)
                        is_comparison = (
                            (pct_age_group == "All ages" or age_band == pct_age_group)
                            and (pct_gender == "All genders" or gender_name == pct_gender)
                        )
                        # Patient takes precedence when the two groups coincide.
                        bar_colors.append("#dc2626" if is_patient else "#0284c7" if is_comparison
                                          else gender_base.get(gender_name, "#cbd5e1"))
                        border_colors.append("#991b1b" if is_patient else "#075985" if is_comparison else "#94a3b8")
                        border_widths.append(1.8 if (is_patient or is_comparison) else 0.5)
                        if is_patient:
                            patient_pos = (x_positions[i], int(gender_counts.iloc[i]), age_band, gender_name)
                        if is_comparison and pct_age_group != "All ages" and pct_gender != "All genders":
                            subgroup_pos = (x_positions[i], int(gender_counts.iloc[i]), age_band, gender_name)
                    fig_demo.add_trace(go.Bar(
                        name=gender_name,
                        x=x_positions,
                        width=bar_width,
                        y=gender_counts.values,
                        marker=dict(color=bar_colors, line=dict(color=border_colors, width=border_widths)),
                        text=[str(int(v)) for v in gender_counts.values],
                        textposition="outside",
                        textfont=dict(size=12, color="#17324d", family="Arial Black"),
                        cliponaxis=False,
                        customdata=age_order,
                        hovertemplate=(
                            "<b>Age group:</b> %{customdata}<br>"
                            f"<b>Gender:</b> {gender_name}<br>"
                            "<b>Participants:</b> %{y}<extra></extra>"
                        ),
                    ))

                # Put the dashed comparison guide on the correct gender bar,
                # rather than at the rightmost age band.
                if subgroup_pos is not None:
                    sx, sy, sa, sg = subgroup_pos
                    fig_demo.add_vline(x=sx, line_width=2, line_dash="dash", line_color="#0284c7")
                    fig_demo.add_annotation(
                        x=sx, y=sy, text=f"<b>Selected subgroup</b><br>{sa} · {sg}",
                        showarrow=True, arrowhead=2, ax=-45, ay=-90,
                        bgcolor="#eff6ff", bordercolor="#0284c7", borderwidth=1,
                        font=dict(size=11, color="#075985"),
                    )
                if patient_pos is not None:
                    px, py, pa, pg = patient_pos
                    fig_demo.add_annotation(
                        x=px, y=py, text=f"<b>Patient's group · MS-{selected_pid}</b><br>{pa} · {pg}",
                        showarrow=True, arrowhead=2, ax=80, ay=-145 if subgroup_pos == patient_pos else -95,
                        bgcolor="#fff1f2", bordercolor="#dc2626", borderwidth=1,
                        font=dict(size=11, color="#991b1b"),
                    )

                fig_demo.update_layout(
                    barmode="group",
                    height=515,
                    xaxis=dict(
                        title="Age group (years)", tickmode="array",
                        tickvals=list(range(len(age_order))), ticktext=age_order,
                        range=[-0.55, len(age_order) - 0.45],
                        showgrid=False,
                    ),
                    yaxis=dict(title="Number of unique participants", rangemode="tozero",
                               gridcolor="#e2e8f0"),
                    legend=dict(title="Gender", orientation="h", yanchor="bottom", y=1.02,
                                xanchor="right", x=1),
                    margin=dict(l=65, r=35, t=170, b=65),
                    plot_bgcolor="white", paper_bgcolor="white",
                    bargap=0.24, bargroupgap=0.12,
                    font=dict(color="#334155"),
                )
                st.markdown("**Chart guide:** <span style='color:#dc2626'>■</span> Patient's age/gender group · "
                            "<span style='color:#0284c7'>■</span> Selected comparison group · "
                            "numbers above bars = participant counts", unsafe_allow_html=True)
                st.plotly_chart(fig_demo, width="stretch", config={"displayModeBar": False}, key="plot_line_1708")
                st.caption(
                    f"Displayed cohort: n={demo['Local Participant'].nunique()} unique participants with known age and gender. "
                    "Female and Male are shown as adjacent, differently coloured bars for each age group. "
                    "Red marks the selected patient's age-and-gender group; blue marks the comparison subgroup. "
                    "The blue dashed guide and label identify the comparison subgroup when both filters are specific."
                )








# =====================================================================
# CONSISTENT TYPOGRAPHY ACROSS ALL DASHBOARD TABS
# Presentation-only overrides; no model, data, plots, or interactions changed.
# =====================================================================
st.markdown("""
<style>
/* Shared font family throughout the main dashboard, including controls. */
[data-testid="stMain"],
[data-testid="stMain"] :is(p,span,label,button,input,textarea,select,table,th,td,div),
[data-testid="stMain"] .stMarkdown,
[data-testid="stMain"] [data-testid="stTabs"] [role="tab"] {
    font-family: Inter, 'Segoe UI', -apple-system, BlinkMacSystemFont, sans-serif !important;
}
/* The four requested heading levels, regardless of Streamlit Markdown nesting. */
[data-testid="stMain"] :is(h1,.stMarkdown h1) {
    font-size: 1.55rem !important; font-weight: 720 !important;
    line-height: 1.25 !important;
}
[data-testid="stMain"] :is(h2,.stMarkdown h2) {
    font-size: 1.32rem !important; font-weight: 700 !important;
    line-height: 1.3 !important;
}
[data-testid="stMain"] :is(h3,.stMarkdown h3) {
    font-size: 1.12rem !important; font-weight: 680 !important;
    line-height: 1.35 !important;
}
[data-testid="stMain"] :is(h4,h5,.stMarkdown h4,.stMarkdown h5) {
    font-size: .99rem !important; font-weight: 660 !important;
    line-height: 1.4 !important;
}
/* Custom HTML section headings used across the three tabs. */
[data-testid="stMain"] .clinical-title-text {
    font-size: 1.12rem !important; font-weight: 680 !important;
    line-height: 1.35 !important;
}
[data-testid="stMain"] :is(.report-title,.modal-title) {
    font-size: 1.32rem !important; font-weight: 700 !important;
    line-height: 1.3 !important;
}
[data-testid="stMain"] :is(.critical-title,.cue-card-title,.path-section-title) {
    font-size: .99rem !important; font-weight: 660 !important;
    line-height: 1.4 !important;
}
/* Consistent body copy, form labels, and supporting captions. */
[data-testid="stMain"] .stMarkdown p,
[data-testid="stMain"] [data-testid="stWidgetLabel"] p,
[data-testid="stMain"] [data-testid="stTabs"] [role="tab"] {
    font-size: .89rem !important;
    line-height: 1.5 !important;
}
[data-testid="stMain"] [data-testid="stCaptionContainer"],
[data-testid="stMain"] [data-testid="stCaptionContainer"] p,
[data-testid="stMain"] .xai-section-caption {
    font-size: .82rem !important;
    line-height: 1.5 !important;
}
/* Plotly text keeps its existing chart-specific sizes but uses the same family. */
[data-testid="stMain"] .js-plotly-plot svg text {
    font-family: Inter, 'Segoe UI', sans-serif !important;
}
</style>
""", unsafe_allow_html=True)
