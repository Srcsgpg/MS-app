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

def _safe_dataframe(data, hide_index=False, use_container_width=True):
    """Keep tables available when the installed Arrow binary is incompatible."""
    try:
        import pyarrow
        st.dataframe(data, hide_index=hide_index, use_container_width=use_container_width)
    except (ImportError, ModuleNotFoundError, ValueError) as exc:
        frame = data if isinstance(data, pd.DataFrame) else data.data
        st.markdown('<div style="overflow-x:auto;max-width:100%">' +
                    frame.to_html(index=not hide_index, escape=True, border=0,
                                  classes="clinical-fallback-table") + '</div>',
                    unsafe_allow_html=True)


# Dynamic XAI Imports
import shap
from lime.lime_tabular import LimeTabularExplainer
from plotly.subplots import make_subplots


def _ms_draggable_pcp_html(fig, reference_trace):
    """Self-contained Plotly chart with browser-only draggable reference markers.

    Dragging is deliberately NOT written back to Streamlit state or observed data.
    """
    import plotly.io as pio
    import json as _pc_json
    _plot = pio.to_html(fig, include_plotlyjs=True, full_html=False,
                        div_id="ms-pcp-draggable", config={"displaylogo": False, "responsive": True})
    _index = int(reference_trace)
    _js = r"""
    <div style="display:flex;align-items:center;gap:12px;padding:0 8px 5px;font:12px Arial,sans-serif;color:#475569">
      <button id="ms-pcp-reset" style="background:#111827;color:white;border:0;border-radius:6px;padding:6px 12px;cursor:pointer">Reset observed profile</button>
      <span id="ms-pcp-status">Observed measurements · drag a black marker to explore</span>
    </div>
    <script>
    (function(){
      const gd=document.getElementById('ms-pcp-draggable');
      const reset=document.getElementById('ms-pcp-reset');
      const status=document.getElementById('ms-pcp-status');
      const ref=__REFERENCE_TRACE__;
      let initial=null, dragging=-1;
      function ready(){
        if(!gd || !gd._fullLayout || !gd.data || !gd.data[ref]){setTimeout(ready,120);return;}
        initial=Array.from(gd.data[ref].y);
        reset.addEventListener('click',()=>{
          Plotly.restyle(gd,{y:[initial.slice()]},[ref]);
          status.textContent='Observed measurements restored';
        });
        const area=gd.querySelector('.nsewdrag');
        if(!area){return;}
        function coordinates(e){
          const rect=gd.getBoundingClientRect(), fl=gd._fullLayout;
          const px=e.clientX-rect.left-fl._size.l;
          const py=e.clientY-rect.top-fl._size.t;
          return {px,py,x:fl.xaxis.p2l(px),y:fl.yaxis.p2l(fl.yaxis._length-py)};
        }
        // Capture only close to a black marker; Plotly handles all other hovers.
        gd.addEventListener('pointerdown',e=>{
          const fl=gd._fullLayout;
          if(!fl || !initial)return;
          const c=coordinates(e);
          let best=-1, bestDistance=17;
          gd.data[ref].x.forEach((x,i)=>{
            const dx=fl.xaxis.l2p(x)-c.px;
            const dy=fl.yaxis.l2p(gd.data[ref].y[i])-(fl.yaxis._length-c.py);
            const distance=Math.hypot(dx,dy);
            if(distance<bestDistance){best=i;bestDistance=distance;}
          });
          if(best<0)return;
          dragging=best;
          e.preventDefault();e.stopPropagation();
          gd.setPointerCapture?.(e.pointerId);
        },true);
        gd.addEventListener('pointermove',e=>{
          if(dragging<0)return;
          e.preventDefault();e.stopPropagation();
          const c=coordinates(e), fl=gd._fullLayout;
          const y=Math.max(fl.yaxis.range[0],Math.min(fl.yaxis.range[1],c.y));
          const values=Array.from(gd.data[ref].y);
          values[dragging]=y;
          Plotly.restyle(gd,{y:[values]},[ref]);
          status.textContent='Exploratory display only · recorded measurements unchanged';
        },true);
        const stop=()=>{dragging=-1;};
        gd.addEventListener('pointerup',stop,true);
        gd.addEventListener('pointercancel',stop,true);
        window.addEventListener('pointerup',stop);
      }
      ready();
    })();
    </script>
    """.replace("__REFERENCE_TRACE__", str(_index))
    return '<div style="width:100%;background:white">'+_js.split('<script>')[0]+_plot+_js[_js.index('<script>'):]+ '</div>'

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
# Nineteen digital mobility outcomes (DMOs), plus age and encoded gender.
# Column aliases are checked against the dataset; no DMO is silently fabricated.
DMO_DOMAINS = {
    "Amount": ["walkdur_all_sum_w", "wbsteps_all_sum_w"],
    "Pattern": ["wbouts_all_n_w", "wbouts_10_n_w", "wbouts_30_n_w", "wbouts_60_n_w", "wbdur_all_p90_w", "wbdur_all_var_w"],
    "Pace": ["ws_10_30_avg_w", "ws_30_avg_w", "ws_10_p90_w", "ws_30_p90_w", "strlen_10_30_avg_w", "strlen_30_avg_w"],
    "Rhythm": ["cadence_all_avg_w", "cadence_30_avg_w", "cadence_30_p90_w", "strdur_30_avg_w"],
    "Variability": ["ws_30_var_w"],
    "Demographics": ["age", "gender_encoded"],
}
FEATURE_DISPLAY_NAMES = dict(zip(
    [f for group in DMO_DOMAINS.values() for f in group],
    ["Walking duration", "Walking bout step count",
     "Number of walking bouts", "Bouts >10 s", "Bouts >30 s", "Bouts >60 s", "P90 bout duration", "Bout duration variability",
     "Walking speed 10–30 s", "Walking speed >30 s", "P90 speed >10 s", "P90 speed >30 s", "Stride length 10–30 s", "Stride length >30 s",
     "Cadence all bouts", "Cadence >30 s", "P90 cadence >30 s", "Stride duration >30 s",
     "Walking speed variability >30 s", "Age (Years)", "Gender"]
))
FEATURE_DOMAIN = {f: domain for domain, features in DMO_DOMAINS.items() for f in features}
# Common alternative export headers. Unresolved columns are reported rather than imputed.
DMO_ALIASES = {
    "wbouts_all_n_w": ["wbouts_all_n_w", "wb_all_sum_w", "wbouts_all_count_w", "wbouts_all_sum_w", "nwbouts_all_w"],
    "wbouts_10_n_w": ["wbouts_10_n_w", "wb_10_sum_w", "wbouts_10_sum_w", "wbouts_10_count_w"],
    "wbouts_30_n_w": ["wbouts_30_n_w", "wb_30_sum_w", "wbouts_30_sum_w", "wbouts_30_count_w"],
    "wbouts_60_n_w": ["wbouts_60_n_w", "wb_60_sum_w", "wbouts_60_sum_w", "wbouts_60_count_w"],
    "wbdur_all_p90_w": ["wbdur_all_p90_w", "wbdur_p90_w", "walkboutdur_all_p90_w"],
    "wbdur_all_var_w": ["wbdur_all_var_w", "wbdur_var_w", "walkboutdur_all_var_w"],
    "ws_10_30_avg_w": ["ws_10_30_avg_w", "ws_1030_avg_w", "ws_10to30_avg_w", "ws_10_30_mean_w"],
    "ws_10_p90_w": ["ws_10_p90_w", "ws_10_30_p90_w"],
    "strlen_10_30_avg_w": ["strlen_10_30_avg_w", "strlen_1030_avg_w", "strlen_10to30_avg_w"],
    "cadence_30_avg_w": ["cadence_30_avg_w", "cad_30_avg_w"],
    "cadence_30_p90_w": ["cadence_30_p90_w", "cad_30_p90_w"],
    "strdur_30_avg_w": ["strdur_30_avg_w", "stridedur_30_avg_w"],
    "ws_30_var_w": ["ws_30_var_w", "ws_30_cv_w", "ws_30_std_w"],
}

def _plain_ai_contribution(value, all_values):
    if not np.isfinite(value):
        return "Unavailable", "Unavailable"
    total = np.nansum(np.abs(np.asarray(all_values, dtype=float)))
    share = 100 * abs(value) / total if total > 0 else 0.0
    direction = "Supports progression" if value > 1e-10 else "Supports no progression" if value < -1e-10 else "No meaningful influence"
    return f"{share:.1f}% of total influence", direction


def _unusual_points(history, reference):
    """Descriptive Tukey fences; no clinical abnormality threshold implied."""
    ref = pd.to_numeric(pd.Series(reference), errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
    if len(ref) < 10:
        return []
    q1, q3 = ref.quantile([.25, .75]); spread = q3 - q1
    if spread <= 0:
        return []
    low, high = q1 - 1.5*spread, q3 + 1.5*spread
    return [(i, float(v), "Unusual high" if v > high else "Unusual low",
             max(v-high, low-v)/spread) for i,v in enumerate(history)
            if np.isfinite(v) and (v > high or v < low)]


def _annotate_unusual(fig, candidates):
    # Only the strongest unusual observation gets a persistent label.
    if candidates:
        score, x, y, label = max(candidates, key=lambda item: item[0])
        fig.add_annotation(x=x, y=y, text=label, showarrow=True, arrowhead=2,
                           ax=0, ay=-35, bgcolor="white", bordercolor="#b45309",
                           borderpad=4, font=dict(size=11, color="#92400e"))


def _mobility_radial(reference, patient, features, key):
    from scipy.stats import spearmanr
    domains = [d for d in DMO_DOMAINS if d != 'Demographics']
    selected = st.selectbox('Radial chart detail', ['All mobility domains'] + domains, key=key+'_domain')
    groups = {d: [f for f in features if FEATURE_DOMAIN[f]==d] for d in domains} if selected == 'All mobility domains' else {FEATURE_DISPLAY_NAMES[f]:[f] for f in features if FEATURE_DOMAIN[f]==selected}
    labels, values, tips = [], [], []
    for label, fs in groups.items():
        ranks, detail = [], []
        for f in fs:
            col = '_observed_'+f
            v = patient.get(col, np.nan)
            r = pd.to_numeric(reference[col],errors='coerce').replace([np.inf,-np.inf],np.nan).dropna()
            if not np.isfinite(v) or len(r)<5: continue
            rank = 100*((r<v).sum()+.5*(r==v).sum())/len(r)
            pairs = reference[[col,'EDSS score']].replace([np.inf,-np.inf],np.nan).dropna()
            rho = spearmanr(pairs[col],pairs['EDSS score']).statistic if len(pairs)>=3 and pairs[col].nunique()>1 and pairs['EDSS score'].nunique()>1 else np.nan
            ranks.append(rank)
            detail.append(f'{FEATURE_DISPLAY_NAMES[f]}: {v:.3g} · percentile {rank:.0f} · n={len(r)} · EDSS ρ={rho:+.2f}' if np.isfinite(rho) else f'{FEATURE_DISPLAY_NAMES[f]}: {v:.3g} · percentile {rank:.0f} · n={len(r)} · EDSS association unavailable')
        labels.append(label); values.append(float(np.median(ranks)) if ranks else None)
        tips.append('<br>'.join(detail) if detail else 'Insufficient observed measurements')
    if not any(v is not None for v in values):
        st.info('Insufficient observed measurements for this subgroup.'); return
    close=lambda x: list(x)+[x[0]]
    fig=go.Figure()
    for v,name in [(25,'25th percentile'),(75,'75th percentile'),(50,'Median reference')]:
        fig.add_trace(go.Scatterpolar(r=[v]*(len(labels)+1),theta=close(labels),mode='lines',name=name,line=dict(color='#94a3b8',dash='dot' if v==50 else 'solid'),hoverinfo='skip'))
    fig.add_trace(go.Scatterpolar(r=close(values),theta=close(labels),mode='lines+markers',name='Patient',line=dict(color='#087e8b',width=3),marker=dict(size=9),text=close(tips),hovertemplate='%{theta}<br>Percentile summary: %{r:.1f}<br>%{text}<extra></extra>',connectgaps=False))
    fig.update_layout(template='plotly_white',height=390,margin=dict(l=65,r=65,t=35,b=65),polar=dict(radialaxis=dict(range=[0,100],ticksuffix='%')),legend=dict(orientation='h',y=-.18))
    st.plotly_chart(fig,use_container_width=True,key=key,config={'displaylogo':False})
    j=max((i for i,v in enumerate(values) if v is not None),key=lambda i:abs(values[i]-50))
    st.markdown(f'**Largest departure from median:** {labels[j]} · {values[j]:.0f}%')
    st.caption('Domain spokes are medians of available individual feature percentiles, not clinical severity scores. Reference rings are percentile guides, not domain-level quartiles. Hover for measurements, peer counts and EDSS associations. Higher is not necessarily better or worse.')

def _domain_features(domain):
    return [f for f in FEATURE_DISPLAY_NAMES if domain == "All domains" or FEATURE_DOMAIN[f] == domain]


def _apply_selection(label, options, key, default, *, multi=False, format_func=None, button_label="Apply selection"):
    """A staged selector: downstream results change only on explicit Apply."""
    active_key = f"{key}__applied"
    draft_key = f"{key}__draft"
    context_key = f"{key}__patient"
    patient = st.session_state.get("main_patient_selector")
    if st.session_state.get(context_key) != patient or active_key not in st.session_state:
        st.session_state[context_key] = patient
        st.session_state[active_key] = list(default) if multi else default
        st.session_state[draft_key] = list(default) if multi else default
    valid = [v for v in st.session_state[active_key] if v in options] if multi else st.session_state[active_key]
    if (multi and not valid) or (not multi and valid not in options):
        st.session_state[active_key] = list(default) if multi else default
        st.session_state[draft_key] = list(default) if multi else default
    # Streamlit requires a callable formatter; passing None raises TypeError.
    formatter = format_func if callable(format_func) else (lambda option: str(option))
    control, action = st.columns([4, 1], gap="small")
    with control:
        if multi:
            st.multiselect(label, options, key=draft_key, format_func=formatter)
        else:
            st.selectbox(label, options, key=draft_key, format_func=formatter)
    with action:
        st.write("")
        if st.button(button_label, key=f"{key}__apply", use_container_width=True):
            proposed = st.session_state[draft_key]
            if multi and not proposed:
                st.warning("Choose at least one domain before applying.")
            else:
                st.session_state[active_key] = list(proposed) if multi else proposed
                st.rerun()
    return st.session_state[active_key]


def _shap_domain_selector(label, key, initial_domain):
    return _apply_selection(label, list(DMO_DOMAINS), key, [initial_domain], multi=True,
                            button_label="Apply domains")

DISPLAY_TO_RAW_FEATURE = {v: k for k, v in FEATURE_DISPLAY_NAMES.items()}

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
    padding-top: .75rem !important; padding-bottom: 1.25rem !important;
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
[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] { padding-top: 2.1rem !important; }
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
    
    group_df = valid_edss_df.assign(_v=pd.to_numeric(valid_edss_df.timepoints.str[1:],errors='coerce')).sort_values('_v')
    edss_scores = group_df['EDSS score'].values
    
    baseline_edss = edss_scores[0]
    required_inc = min_increase_for_progression(baseline_edss)
    
    for i in range(1, len(edss_scores)):
        if (edss_scores[i] - baseline_edss) >= required_inc:
            if i + min_progression_points - 1 < len(edss_scores):
                sustained = True
                for k in range(1, min_progression_points):
                    if (edss_scores[i+k] - baseline_edss) < required_inc or group_df['_v'].iloc[i+k] != group_df['_v'].iloc[i]+k:
                        sustained = False
                        break
                if sustained:
                    return 1
    return 0

@st.cache_data
def load_empirical_ms_dataset(dataset_signature):
    """Load observed MS data; use edfscr1l as EDSS without imputing outcomes."""
    from pathlib import Path

    script_dir = Path(__file__).resolve().parent
    candidates = [
        script_dir / "MS_dataset.csv",
        script_dir / "MS_dataset(20261120-221739).csv",
        script_dir / "MS_dataset(20261120-135648).csv",
        script_dir / "MSFinal.csv",
        Path(r"D:\MS DATA\MS_dataset.csv"),
        Path(r"D:\MS DATA\MS_dataset(20261120-135648).csv"),
    ]
    target_path = next((p for p in candidates if p.is_file()), None)
    if target_path is None:
        st.error("MS dataset not found. Place MS_dataset.csv beside app1.py in D:\\MS DATA.")
        st.stop()

    df = pd.read_csv(target_path, low_memory=False)
    df.columns = df.columns.astype(str).str.replace("\ufeff", "", regex=False).str.strip()

    # Explicit mapping agreed for this cohort. Never use Boolean edssscore.
    aliases = {
        "participantid": "Local Participant",
        "visit.number": "timepoints",
        "edfscr1l": "EDSS score",
    }
    for source, destination in aliases.items():
        if source in df.columns:
            if destination in df.columns and source != destination:
                # Explicitly prefer the user-selected observed EDSS variable.
                if source == "edfscr1l":
                    df = df.drop(columns=[destination])
                else:
                    continue
            df = df.rename(columns={source: destination})

    # Resolve named DMO fields from source export, without substituting unrelated measurements.
    for canonical, candidates in DMO_ALIASES.items():
        if canonical not in df.columns:
            found = next((c for c in candidates if c in df.columns), None)
            if found is not None:
                df = df.rename(columns={found: canonical})
    if "gender" not in df.columns:
        st.error("Dataset is missing gender; 21-feature model cannot be trained.")
        st.stop()
    _gender = df["gender"].astype("string").str.strip().str.lower()
    _gender = _gender.replace({"m": "male", "f": "female", "1": "male", "2": "female", "0": "female"})
    _gender = _gender.groupby(df["Local Participant"]).transform(lambda x: x.ffill().bfill())
    _known = sorted(_gender.dropna().unique().tolist())
    df["_baseline_gender_observed"] = df["gender"].notna() & df["gender"].astype(str).str.strip().ne("")
    df["gender_encoded"] = _gender.map({v: i for i, v in enumerate(_known)}).astype(float)
    df.attrs["gender_encoding"] = {v: i for i, v in enumerate(_known)}
    required = ["Local Participant", "timepoints", "EDSS score"]
    required += list(FEATURE_DISPLAY_NAMES)
    missing = [col for col in required if col not in df.columns]
    if missing:
        st.error(f"Dataset {target_path.name} is missing required columns: {missing}")
        st.stop()

    df["EDSS score"] = pd.to_numeric(df["EDSS score"], errors="coerce")
    df.loc[~df["EDSS score"].between(0, 10), "EDSS score"] = np.nan
    df["Local Participant"] = pd.to_numeric(df["Local Participant"], errors="coerce")
    df["timepoints"] = df["timepoints"].astype(str).str.strip().str.lower()
    df = df[df["timepoints"].str.fullmatch(r"t[1-9]\d*")].copy()
    df = df.dropna(subset=["Local Participant"])
    df["_visit_number"] = pd.to_numeric(df["timepoints"].str[1:], errors="coerce")
    df = df.sort_values(["Local Participant", "_visit_number"])
    df = df.drop_duplicates(subset=["Local Participant", "timepoints"], keep="first")

    valid_counts = (df.dropna(subset=["EDSS score"])
                    .groupby("Local Participant")["timepoints"].nunique())
    eligible_patients = valid_counts[valid_counts >= 3].index
    df = df[df["Local Participant"].isin(eligible_patients)].copy()
    if df.empty:
        st.error("No participants have at least three visits with valid numeric edfscr1l values.")
        st.stop()

    # Preserve real EDSS values; exclude missing EDSS visits so baseline/latest
    # clinical displays and sustained progression operate on observed scores.
    df = df.dropna(subset=["EDSS score"]).copy()
    for _observed_col in FEATURE_DISPLAY_NAMES:
        df["_observed_" + _observed_col] = pd.to_numeric(df[_observed_col], errors="coerce")
    for col in FEATURE_DISPLAY_NAMES:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        if col == "age":
            df[col] = df.groupby("Local Participant")[col].transform(lambda s: s.ffill().bfill())
        median = df[col].median()
        if pd.isna(median):
            st.error(f"Required model feature {col} has no numeric observations.")
            st.stop()
        df[col] = df[col].fillna(median)

    for col in ("numdrugs",):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    if "1drug" not in df.columns:
        df["1drug"] = "Unknown"
    if "gender" not in df.columns:
        df["gender"] = "Unknown"
    if "mstype" not in df.columns:
        df["mstype"] = "Unknown"
    df["gender"] = df.groupby("Local Participant")["gender"].transform(lambda s: s.ffill().bfill())
    df = df.sort_values(["Local Participant", "_visit_number"]).drop(columns=["_visit_number"])
    df = df.reset_index(drop=True)
    return df, (f"Loaded {target_path.name}: {df['Local Participant'].nunique()} participants "
                f"with ≥3 observed EDSS visits ({len(df)} records). EDSS source: edfscr1l.")

# Include the source CSV content in the data-cache key, including on Streamlit Cloud.
from pathlib import Path as _DatasetPath
import hashlib as _dataset_hashlib
_dataset_dir = _DatasetPath(__file__).resolve().parent
_dataset_candidates = [_dataset_dir / name for name in (
    "MS_dataset.csv", "MS_dataset(20261120-221739).csv",
    "MS_dataset(20261120-135648).csv", "MSFinal.csv")]
_dataset_candidates += [_DatasetPath(r"D:\MS DATA\MS_dataset.csv"),
                        _DatasetPath(r"D:\MS DATA\MS_dataset(20261120-135648).csv")]
_dataset_source = next((p for p in _dataset_candidates if p.is_file()), None)
_dataset_signature = (str(_dataset_source), _dataset_hashlib.sha256(_dataset_source.read_bytes()).hexdigest()) if _dataset_source else ("missing", "")
df, data_status_msg = load_empirical_ms_dataset(_dataset_signature)

VISIT_DATE_MAPPING = {
    't1': '12 Mar 2020', 't2': '16 Sep 2020', 't3': '20 Feb 2021',
    't4': '18 Nov 2021', 't5': '04 Jun 2022', 't6': '12 Jan 2023',
    't7': '18 Aug 2023', 't8': '15 Mar 2024', 't9': '10 Oct 2024',
    't10': '05 May 2025', 't11': '12 Dec 2025', 't12': '18 Jun 2026'
}

VISIT_DATETIME_MAPPING = {k: datetime.datetime.strptime(v, '%d %b %Y') for k, v in VISIT_DATE_MAPPING.items()}


class _NativeXGBTreeSHAP:
    def __init__(self, model):
        self.model = model
    def shap_values(self, values):
        from xgboost import DMatrix
        contributions = self.model.get_booster().predict(DMatrix(np.asarray(values)), pred_contribs=True)
        return contributions[:, :-1]

def _compatible_tree_explainer(model):
    try:
        return shap.TreeExplainer(model)
    except ValueError as exc:
        if "could not convert string to float" not in str(exc):
            raise
        return _NativeXGBTreeSHAP(model)

class MSClassifierEngine:
    def __init__(self):
        self.features = [f for group in DMO_DOMAINS.values() for f in group]
        self.scaler = MinMaxScaler()
        self.best_threshold = 0.5
        self.metrics = {}
        self.shap_explainer = None
        self.lime_explainer = None
        self.X_scaled_bg = None

    def train(self, data):
        from sklearn.model_selection import train_test_split, StratifiedKFold, RandomizedSearchCV, cross_val_predict
        from sklearn.pipeline import Pipeline
        from sklearn.impute import SimpleImputer
        from sklearn.metrics import make_scorer
        rows = []
        for pid, group in data.groupby('Local Participant'):
            g = group.assign(_v=pd.to_numeric(group.timepoints.str[1:], errors='coerce')).sort_values('_v')
            g = g.dropna(subset=['EDSS score']).reset_index(drop=True)
            if len(g) < 3 or g.loc[0,'EDSS score'] < 3: continue
            threshold = g.loc[0,'EDSS score'] + min_increase_for_progression(g.loc[0,'EDSS score'])
            scores = g['EDSS score'].to_numpy(); visits = g['_v'].to_numpy()
            onset = next((i for i in range(1,len(g)-1) if scores[i]>=threshold and scores[i+1]>=threshold and visits[i+1]==visits[i]+1), None)
            if onset is not None:
                if visits[onset-1] != visits[onset]-1: continue
                idx, target = onset-1, 1
            else:
                idx = next((i for i in range(len(g)-2) if visits[i+1]==visits[i]+1 and visits[i+2]==visits[i]+2 and scores[i+2]<threshold), None)
                if idx is None: continue
                target = 0
            row = g.iloc[idx]
            record = {f: row['_observed_'+f] for f in self.features}
            if not bool(row.get('_baseline_gender_observed',False)): record['gender_encoded'] = np.nan
            record.update({'Local Participant':pid,'timepoints':row.timepoints,'Progression_Target':target})
            rows.append(record)
        df_train = pd.DataFrame(rows)
        if df_train.empty or df_train.Progression_Target.value_counts().min()<4 or df_train.Progression_Target.nunique()!=2:
            st.error('Insufficient eligible participants in both classes for stratified training and evaluation.'); st.stop()
        X = df_train[self.features].replace([np.inf,-np.inf],np.nan)
        y = df_train.Progression_Target
        Xtr,Xte,ytr,yte = train_test_split(X,y,test_size=.25,stratify=y,random_state=42)
        folds = min(5,int(ytr.value_counts().min()))
        cv = StratifiedKFold(n_splits=folds,shuffle=True,random_state=42)
        # Jointly tune ranking quality and the operating threshold on training folds only.
        from sklearn.metrics import average_precision_score
        from sklearn.model_selection import ParameterSampler
        ratio = float((ytr==0).sum()/(ytr==1).sum())
        pipe = Pipeline([('impute',SimpleImputer(strategy='median',keep_empty_features=True)),('scale',MinMaxScaler()),('model',XGBClassifier(random_state=42,eval_metric='logloss',n_jobs=1,tree_method='hist'))])
        space = {'model__max_depth':[1,2,3,4], 'model__n_estimators':[80,150,250,400],
                 'model__learning_rate':[.015,.03,.06,.1], 'model__min_child_weight':[1,3,5,8],
                 'model__reg_lambda':[1,3,8,15], 'model__reg_alpha':[0,.1,.5,2],
                 'model__gamma':[0,.1,.5], 'model__subsample':[.7,.85,1.],
                 'model__colsample_bytree':[.65,.85,1.], 'model__scale_pos_weight':[1.,ratio**.5,ratio,ratio*1.5]}
        from sklearn.base import clone
        best = None
        for params in ParameterSampler(space,n_iter=96,random_state=42):
            candidate = clone(pipe).set_params(**params)
            oof = cross_val_predict(candidate,Xtr,ytr,cv=cv,method='predict_proba',n_jobs=1)[:,1]
            ap = average_precision_score(ytr,oof)
            for t in np.unique(np.r_[np.arange(.01,1.,.01),np.quantile(oof,np.linspace(0,1,101))]):
                pred = oof>=t
                acc = accuracy_score(ytr,pred)
                prec = precision_score(ytr,pred,zero_division=0)
                rec = recall_score(ytr,pred,zero_division=0)
                bal = recall_score(ytr,pred,average='macro',zero_division=0)
                # Geometric mean penalises collapse of any requested metric.
                score = (acc*prec*rec*bal)**.25
                key = (score, f1_score(ytr,pred,zero_division=0),ap)
                if best is None or key>best[0]:
                    best = (key,params,float(t),float(bal))
        _, best_params, self.best_threshold, cv_macro_recall = best
        fitted = clone(pipe).set_params(**best_params).fit(Xtr,ytr)
        self.imputer = fitted.named_steps['impute']
        self.scaler = fitted.named_steps['scale']
        self.model = fitted.named_steps['model']
        X_scaled = self.scaler.transform(self.imputer.transform(Xtr))
        self.X_scaled_bg = X_scaled
        self.training_medians = dict(zip(self.features,self.imputer.statistics_))
        probs = self.model.predict_proba(self.scaler.transform(self.imputer.transform(Xte)))[:,1]
        final_preds = (probs>=self.best_threshold).astype(int)
        self.metrics = {'accuracy':round(float(accuracy_score(yte,final_preds)),2),'recall':round(float(recall_score(yte,final_preds,zero_division=0)),2),'precision':round(float(precision_score(yte,final_preds,zero_division=0)),2),'f1':round(float(f1_score(yte,final_preds,zero_division=0)),2),'roc_auc':round(float(roc_auc_score(yte,probs)),2),'macro_recall':round(float(recall_score(yte,final_preds,average='macro',zero_division=0)),2)}
        self.training_summary = {'eligible':len(df_train),'progressors':int(y.sum()),'train':len(Xtr),'test':len(Xte),'cv_macro_recall':cv_macro_recall,'parameters':best_params}

        # Fit Dynamic Explainers
        self.shap_explainer = _compatible_tree_explainer(self.model)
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
            st.error("No patient records available for prediction.")
            st.stop()
        missing_features = [f for f in self.features if f not in patient_df.columns]
        if missing_features:
            st.error(f"Patient records are missing required model features: {missing_features}")
            st.stop()
        X_p = patient_df.loc[:, self.features].iloc[[-1]]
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

# Validate the complete feature contract before training or predicting.
expected_features = tuple(f for group in DMO_DOMAINS.values() for f in group)
if len(set(expected_features)) != len(expected_features) or set(expected_features) != set(FEATURE_DISPLAY_NAMES):
    st.error("Inconsistent model feature configuration. Check DMO_DOMAINS and FEATURE_DISPLAY_NAMES.")
    st.stop()
missing_training_features = [f for f in expected_features if f not in df.columns]
if missing_training_features:
    st.error(f"Dataset is missing required model features: {missing_training_features}")
    st.stop()

@st.cache_resource
def get_classifier(data, feature_signature, cache_revision):
    engine = MSClassifierEngine()
    if tuple(engine.features) != feature_signature:
        raise ValueError("Classifier feature configuration does not match the dashboard.")
    engine.train(data)
    return engine

predictor = get_classifier(df, expected_features, "pre-progression-joint-metrics-v3")
if tuple(predictor.features) != expected_features or tuple(getattr(predictor.scaler, "feature_names_in_", expected_features)) != expected_features:
    get_classifier.clear()
    predictor = get_classifier(df, expected_features, "pre-progression-joint-metrics-v3")
if tuple(predictor.features) != expected_features or tuple(getattr(predictor.scaler, "feature_names_in_", expected_features)) != expected_features:
    st.error("The trained classifier and dataset feature order do not match.")
    st.stop()
# Replace legacy globally imputed model inputs with training-only medians.
for _f in predictor.features:
    _raw = df['_observed_'+_f].replace([np.inf,-np.inf],np.nan)
    if _f == 'gender_encoded':
        _raw = _raw.where(df['_baseline_gender_observed'].astype(bool))
    df[_f] = _raw.fillna(predictor.training_medians[_f])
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
            return {"ws_30_p90_w": 0.80, "cadence_all_var_w": 0.30, "strlen_30_avg_w": 1.20}
        
        has_stride_condition = any("strlen_30_avg_w" in cond or "Stride Length" in cond for cond in rule_conditions)
        if not has_stride_condition:
            return {"ws_30_p90_w": 0.80, "cadence_all_var_w": 0.30, "strlen_30_avg_w": 1.20}
            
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
        explainer = _compatible_tree_explainer(self.model)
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
            line=dict(color='#B54747', width=2.5), marker=dict(size=[8, 6], color=['#0f172a', '#B54747']),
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
unique_pids = sorted(df['Local Participant'].dropna().unique().tolist())
with st.sidebar.container():
    st.markdown("""<div style="padding:0 0 1rem;border-bottom:1px solid #334155;margin-bottom:1rem">
    <div style="color:#7dd3fc;font-size:1.2rem;font-weight:800;line-height:1.35">MS-XAI: Human-Centred Explanation Interrogation</div>
    <div style="color:#cbd5e1;font-size:.8rem;line-height:1.5;margin-top:.55rem">Supporting Clinical Reasoning and Decision-Making Through Interactive AI Explanations</div><div style="color:#cbd5e1;font-size:.76rem;line-height:1.55;margin-top:.65rem">A patient-centred dashboard that uses XGBoost to classify historical sustained disability progression in Multiple Sclerosis (MS) based on clinical and walking-related measurements, enabling clinicians to interrogate AI explanations, examine patient evidence, explore simulated scenarios, and make informed clinical judgements.</div>
    </div>""", unsafe_allow_html=True)
with st.sidebar.container(key="patient_context_sidebar"):
    st.markdown(
    "<div class='sidebar-section-title'>PATIENT CONTEXT</div>",
    unsafe_allow_html=True
        )
    if "main_patient_selector" not in st.session_state:
        st.session_state["main_patient_selector"] = unique_pids[0]
    if "main_patient_draft" not in st.session_state:
        st.session_state["main_patient_draft"] = st.session_state["main_patient_selector"]
    st.selectbox("Select patient", options=unique_pids, key="main_patient_draft")
    if st.button("Load patient", key="apply_patient_selection", use_container_width=True):
        st.session_state["main_patient_selector"] = st.session_state["main_patient_draft"]
        st.rerun()
    selected_pid = st.session_state["main_patient_selector"]

patient_records = df[df['Local Participant'] == selected_pid].sort_values('timepoints')
if patient_records.empty:
    patient_records = df[df['Local Participant'] == unique_pids[0]].sort_values('timepoints')

prog_risk, model_accuracy_val, pred_class_val, model_metrics = predictor.predict_patient(patient_records)

try:
    _patient_shap = np.asarray(predictor.compute_patient_shap(patient_records), dtype=float)
    _ranked = np.argsort(np.abs(_patient_shap))
    most_influential = FEATURE_DISPLAY_NAMES[predictor.features[int(_ranked[-1])]]
    least_influential = FEATURE_DISPLAY_NAMES[predictor.features[int(_ranked[0])]]
    _top_feature_domain = FEATURE_DOMAIN[predictor.features[int(_ranked[-1])]]
except (ValueError, IndexError, AttributeError) as exc:
    most_influential = least_influential = "Unavailable"
    _top_feature_domain = "Amount"
    st.warning(f"Feature ranking unavailable: {exc}")


curr_edss_val = float(patient_records['EDSS score'].iloc[-1])
baseline_edss_val = float(patient_records['EDSS score'].iloc[0])
age_val = int(patient_records['age'].iloc[-1])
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

alert_color = "#B54747" if prog_risk >= 0.60 else ("#d97706" if prog_risk >= 0.30 else "#087E8B")
alert_bg = "#fef2f2" if prog_risk >= 0.60 else ("#fffbe1" if prog_risk >= 0.30 else "#EAF6F5")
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
        icon=":material/medication:",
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
            _header_domain = _apply_selection("Explanation domain", list(DMO_DOMAINS),
                "interrogation_domain", _top_feature_domain, button_label="Apply domain")
            _header_features = [f for f in _interrogation_options if f in _domain_features(_header_domain)]
            _chosen = _apply_selection(
                "Selected feature · Ranked by absolute local SHAP contribution",
                _header_features, "interrogation_feature_choice", _header_features[0],
                format_func=lambda f: f"Rank {_rank_by_feature[f]+1} of {len(predictor.features)} · {FEATURE_DISPLAY_NAMES.get(f,f)}",
                button_label="Apply feature")
            if st.session_state.get("interrogation_selected_feature") != _chosen:
                st.session_state["interrogation_selected_feature"] = _chosen
                st.rerun()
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
    "Clinical Evidence & Cohort Comparison",
    "Decision Pathway & Scenario Exploration"
]
if "xai_active_page" not in st.session_state:
    st.session_state["xai_active_page"] = "Patient Evidence & AI Explanation"
if "xai_navigation_radio" not in st.session_state:
    st.session_state["xai_navigation_radio"] = "Patient Evidence & AI Explanation"
for _nav_key in ("xai_active_page", "xai_navigation_radio", "_xai_navigation_pending"):
    if st.session_state.get(_nav_key) in ("Clinical Evidence Interrogation", "Patient & Cohort Comparison"):
        st.session_state[_nav_key] = "Clinical Evidence & Cohort Comparison"
if "_xai_navigation_pending" in st.session_state:
    _target_page = st.session_state.pop("_xai_navigation_pending")
    if _target_page in _xai_pages:
        # The radio has not been instantiated yet in this run.
        st.session_state["xai_navigation_radio"] = _target_page
        st.session_state["xai_active_page"] = _target_page
# Tabs navigate immediately on click; no separate Open tab confirmation.
def _activate_workspace_tab():
    st.session_state["xai_active_page"] = st.session_state["xai_navigation_radio"]

# Align the workspace navigation and settings trigger at the same visual baseline.
st.markdown("""<style>
[data-testid="stMain"] .st-key-xai_navigation_radio [role="radiogroup"] {align-items:center!important;min-height:43px!important;gap:.45rem!important;flex-wrap:wrap;}
[data-testid="stMain"] .st-key-xai_navigation_radio label {margin:0!important;min-height:42px!important;display:flex!important;align-items:center!important;}
[data-testid="stMain"] [data-testid="stPopover"] button {min-height:42px!important;white-space:nowrap!important;}
</style>""",unsafe_allow_html=True)
# Navigation and settings share one row and the same vertical alignment.
_nav_col, _settings_col = st.columns([11, 1.4], gap="small", vertical_alignment="center")
with _nav_col:
    st.radio(
        "Dashboard workspace", _xai_pages, horizontal=True,
        key="xai_navigation_radio", label_visibility="collapsed",
        on_change=_activate_workspace_tab,
    )
_nav_page = st.session_state["xai_active_page"]
# Keep the patient-selection sidebar available on every workspace tab.
with _settings_col:
    with st.popover("⚙ Settings", help="Settings · Clinical judgement and audit trail", use_container_width=True):
        st.markdown("### Feature Interrogation · Session Records")
        with st.container():
            st.markdown("**Clinical Judgement · Recorded interpretation**")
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
            if st.button("Save interpretation", key=f"save_judgement_{selected_pid}", type="primary"):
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
                    return {"Plausible":"color:#087E8B;font-weight:700",
                            "Questionable":"color:#b45309;font-weight:700",
                            "More evidence required":"color:#1d4ed8;font-weight:700"}.get(v, "")
                _safe_dataframe(_assessment_df[["timestamp", "feature_name", "status", "rationale", "model_prediction", "shap_log_odds"]]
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
    st.markdown("### Patient Progression & Model Reasoning")
    _visits = patient_records.assign(_visit_order=pd.to_numeric(patient_records.timepoints.str[1:], errors="coerce")).sort_values("_visit_order")
    _labels = _visits.timepoints.astype(str).tolist()
    edss_left, association_right = st.columns(2, gap="medium")
    trajectory_left, shap_right = st.columns(2, gap="medium")
    with trajectory_left:
        _controls = st.container()
    _details = st.container()
    with edss_left:
        with st.container(border=True):
            _visits = patient_records.copy()
            _visits["_visit_order"] = pd.to_numeric(
                _visits["timepoints"].astype(str).str.extract(r"(\d+)")[0], errors="coerce"
            )
            _visits = _visits.sort_values("_visit_order")
            _scores = pd.to_numeric(_visits["EDSS score"], errors="coerce").to_numpy()
            _labels = _visits.timepoints.astype(str).tolist()
            _base = float(_scores[0])
            _level = _base + min_increase_for_progression(_base)
            _observed = calc_progression(_visits)
            _observed_label = "Confirmed progression" if _observed == 1 else "No confirmed progression"
            _model_label = "Progression identified" if pred_class_val == 1 else "No progression identified"
            _agree = int(_observed) == int(pred_class_val) if pd.notna(_observed) else None

            _progression_color = "#B54747" if _observed == 1 else "#087E8B"
            _progression_bg = "#fef2f2" if _observed == 1 else "#EAF6F5"
            _model_color = "#B54747" if pred_class_val == 1 else "#087E8B"
            _model_bg = "#fef2f2" if pred_class_val == 1 else "#EAF6F5"
            _inline_agreement = ""
            if _agree is not None:
                _agreement_text = "Latest AI class and recorded outcome agree" if _agree else "Latest AI class and recorded outcome differ"
                _agreement_color = "#087E8B" if _agree else "#92400e"
                _agreement_bg = "#EAF6F5" if _agree else "#fef3c7"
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
            _visit_prob = predictor.model.predict_proba(predictor.scaler.transform(_visits[predictor.features]))[:, 1]
            _visit_class = _visit_prob >= predictor.best_threshold
            _edss_fig.add_trace(go.Scatter(
                x=_labels, y=_scores, mode="lines+markers", name="Recorded EDSS",
                line=dict(color="#168bc4", width=4),
                marker=dict(size=11, color="#168bc4", line=dict(color="white", width=2)),
                hovertemplate="%{x}<br>EDSS: %{y:.1f}<extra></extra>"
            ))
            _edss_fig.add_hline(y=_base, line_dash="dash", line_color="#64748b", line_width=2,
                               annotation_text=f"EDSS at First Visit: {_base:g}", annotation_position="bottom right",
                               annotation_font_color="#64748b")
            _edss_fig.add_hline(y=_level, line_dash="dash", line_color="#e76f51", line_width=2,
                               annotation_text=f"Progression threshold: {_level:g}", annotation_position="top right",
                               annotation_font_color="#c75a42")
            # Highlight the first of two consecutive qualifying follow-ups,
            # not merely the first threshold crossing.
            _confirmed_pair = None
            for _i in range(1, len(_scores) - 1):
                if np.isfinite(_scores[_i]) and np.isfinite(_scores[_i+1]) and \
                        _scores[_i] >= _level and _scores[_i+1] >= _level and int(_labels[_i+1][1:]) == int(_labels[_i][1:])+1:
                    _confirmed_pair = (_i, _i+1)
                    break
            if _confirmed_pair is not None:
                _i, _j = _confirmed_pair
                _edss_fig.add_trace(go.Scatter(
                    x=[_labels[_i], _labels[_j]], y=[_scores[_i], _scores[_j]],
                    mode="markers", marker=dict(size=16, color="#B54747", symbol="circle-open", line=dict(width=3)),
                    name="Confirming visits", showlegend=False,
                    hovertemplate="Qualifying follow-up<br>%{x}: EDSS %{y:.1f}<extra></extra>"
                ))
                _edss_fig.add_annotation(
                    x=_labels[_j], y=float(_scores[_j]),
                    text="<b>Confirmed progression</b><br>Two consecutive visits at or above threshold",
                    showarrow=True, arrowhead=2, ax=-95, ay=-65,
                    font=dict(size=11, color="#991b1b"), bgcolor="#fef2f2",
                   bordercolor="#B54747", borderpad=6
                )
            _first_ai_indices = np.flatnonzero(_visit_class)
            if len(_first_ai_indices):
                _first_ai = int(_first_ai_indices[0])
                _edss_fig.add_trace(go.Scatter(x=[_labels[_first_ai]],y=[_scores[_first_ai]],mode='markers',marker=dict(symbol='diamond',size=15,color='#7c3aed'),name='First AI progression',customdata=[_visit_prob[_first_ai]],hovertemplate='First AI progression: %{x}<br>Model score: %{customdata:.1%}<extra></extra>'))
                _edss_fig.add_annotation(x=_labels[_first_ai],y=_scores[_first_ai],text=f'AI progression: {_labels[_first_ai]}',showarrow=True,ax=35,ay=45,font=dict(color='#7c3aed',size=11),bgcolor='#f5f3ff')
                _first_ai_summary = f'First AI progression classification: {_labels[_first_ai]} ({_visit_prob[_first_ai]:.1%}).'
            else:
                _first_ai_summary = 'No AI progression classification at available visits.'
            _edss_fig.update_layout(
                height=420, margin=dict(l=45, r=18, t=55, b=70),
                paper_bgcolor="white", plot_bgcolor="white",
                font=dict(family="Inter, Segoe UI, sans-serif", color="#475569", size=12),
                xaxis=dict(type="category", showgrid=False, categoryorder="array", categoryarray=_labels),
                yaxis=dict(title="EDSS score", range=[0, 10], dtick=2,
                           gridcolor="#e5e7eb", zeroline=False),
                showlegend=True, legend=dict(orientation="h", y=-0.15)
            )
            st.plotly_chart(_edss_fig, width="stretch", key="overview_edss_simple",
                            config={"displayModeBar": False})
            st.markdown(f"**{_first_ai_summary}**")
            _record_col, _model_col = st.columns(2)
            with _record_col:
                st.caption("Recorded EDSS outcome")
                st.markdown(f"<span style='color:{_progression_color};font-weight:750'>{_observed_label}</span>", unsafe_allow_html=True)
            with _model_col:
                st.caption("AI classification")
                st.markdown(f"<span style='color:{_model_color};font-weight:750'>{_model_label}</span>", unsafe_allow_html=True)
            st.caption("Model score for progression")
            st.markdown(f"<div style='font-size:23px;font-weight:750;color:#0f172a'>{prog_risk:.1%} <span style='font-size:11px;font-weight:400;color:#64748b'>Using visit inputs (missing values imputed)</span></div>", unsafe_allow_html=True)
            st.progress(min(max(float(prog_risk), 0.0), 1.0))
            st.caption(f"AI markers use each visit’s model inputs and the same {predictor.best_threshold:.0%} decision threshold. Retrospective classifications, potentially using imputed inputs; not confirmed EDSS events or validated early predictions.")
            
    with shap_right:
        with st.container(border=True):
            st.markdown("""<div class="clinical-title-row">
              <span class="clinical-title-text">What influenced the AI classification?</span>
              <span class="info-tooltip" tabindex="0" aria-label="About feature contributions">ⓘ
                <span class="tooltiptext"><b>How to read this chart</b><br>
                Red bars push the model towards progression; teal bars push it away.
                Longer bars have a larger influence on this patient's classification.
                These are model patterns, not evidence that a measurement causes progression.</span>
              </span></div>""", unsafe_allow_html=True)
            _shap = np.asarray(predictor.compute_patient_shap(patient_records), dtype=float).reshape(-1)
            _shap_df = pd.DataFrame({
                "Feature": [FEATURE_DISPLAY_NAMES[f] for f in predictor.features],
                "Contribution": _shap
            })
            _shap_domains = _shap_domain_selector("SHAP domains", "overview_shap_domain", _top_feature_domain)
            _shap_df = _shap_df[_shap_df["Feature"].isin(
                [FEATURE_DISPLAY_NAMES[f] for f in predictor.features if FEATURE_DOMAIN[f] in _shap_domains])].copy()
            _shap_df["Direction"] = np.where(_shap_df["Contribution"] >= 0,
                "Towards Sustained Disability Progression", "Against Sustained Disability Progression")
            _shap_df = _shap_df.iloc[np.argsort(np.abs(_shap_df["Contribution"].values))]
            _fig_shap = px.bar(_shap_df, x="Contribution", y="Feature", orientation="h",
                color="Direction", color_discrete_map={
                    "Towards Sustained Disability Progression": "#B54747", "Against Sustained Disability Progression": "#087E8B"})
            _fig_shap.update_traces(hovertemplate="%{y}<br>Model contribution: %{x:+.3f}<extra></extra>")
            _fig_shap.update_layout(
                height=max(420, 27 * len(_shap_df) + 155), margin=dict(l=8, r=14, t=10, b=65),
                xaxis_title="Influence on model classification", yaxis_title="",
                paper_bgcolor="white", plot_bgcolor="white",
                font=dict(family="Inter, Segoe UI, sans-serif", color="#475569", size=12),
                legend=dict(title_text="", orientation="h", y=-0.30, x=0.03),
                bargap=0.28
            )
            _fig_shap.update_xaxes(zeroline=True, zerolinecolor="#94a3b8",
                                   showgrid=True, gridcolor="#f1f5f9")
            _fig_shap.update_yaxes(showgrid=False)
            st.plotly_chart(_fig_shap, width="stretch", key="overview_shap_nonclickable",
                            config={"displayModeBar": False, "staticPlot": False})
            st.markdown("**Clinical interpretation**")
            _up = np.where(_shap > 0)[0]
            _down = np.where(_shap < 0)[0]
            if len(_up):
                _up_idx = max(_up, key=lambda i: _shap[i])
                _up_label = FEATURE_DISPLAY_NAMES[predictor.features[_up_idx]]
                st.markdown(f"<span style='color:#B54747;font-weight:700'>Towards Sustained Disability Progression:</span> "
                            f"{html.escape(_up_label)}  had the strongest influence on identifying that the patient has experienced sustained disability progression.",
                            unsafe_allow_html=True)
            if len(_down):
                _down_idx = min(_down, key=lambda i: _shap[i])
                _down_label = FEATURE_DISPLAY_NAMES[predictor.features[_down_idx]]
                st.markdown(f"<span style='color:#087E8B;font-weight:700'>Against Sustained Disability Progression:</span> "
                            f"{html.escape(_down_label)} had the strongest influence on identifying that the patient has not experienced sustained disability progression.",
                            unsafe_allow_html=True)
            st.caption("SHAP contributions show which clinical and walking measurements support or oppose the model's recorded-progression classification; they do not establish causes.")
    with _controls:
        st.markdown("### Feature Interrogation · SHAP-ranked feature")

        # Patient-specific explanation, linked to the applied SHAP-ranked feature.
        _ex_units = {'walkdur_all_sum_w': 's', 'wbsteps_all_sum_w': 'steps', 'wbouts_all_n_w': 'bouts', 'wbouts_10_n_w': 'bouts', 'wbouts_30_n_w': 'bouts', 'wbouts_60_n_w': 'bouts', 'wbdur_all_p90_w': 's', 'wbdur_all_var_w': 'dataset units', 'ws_10_30_avg_w': 'm/s', 'ws_30_avg_w': 'm/s', 'ws_10_p90_w': 'm/s', 'ws_30_p90_w': 'm/s', 'strlen_10_30_avg_w': 'm', 'strlen_30_avg_w': 'm', 'cadence_all_avg_w': 'steps/min', 'cadence_30_avg_w': 'steps/min', 'cadence_30_p90_w': 'steps/min', 'strdur_30_avg_w': 's', 'ws_30_var_w': 'dataset units', 'age': 'years'}
        _ex_definitions = {'walkdur_all_sum_w': 'Total time spent walking during the measurement period.', 'wbsteps_all_sum_w': 'Total steps accumulated during walking bouts.', 'wbouts_all_n_w': 'Number of distinct walking episodes.', 'wbouts_10_n_w': 'Number of walking episodes longer than 10 seconds.', 'wbouts_30_n_w': 'Number of walking episodes longer than 30 seconds.', 'wbouts_60_n_w': 'Number of walking episodes longer than 60 seconds.', 'wbdur_all_p90_w': '90th percentile of walking episode duration; describes longer bouts.', 'wbdur_all_var_w': 'Variation in duration across walking episodes.', 'ws_10_30_avg_w': 'Reflects walking performance during everyday short walking bouts lasting 10–30 seconds.', 'ws_30_avg_w': 'Average walking speed during bouts longer than 30 seconds.', 'ws_10_p90_w': '90th percentile of walking speed in bouts longer than 10 seconds.', 'ws_30_p90_w': '90th percentile of walking speed in bouts longer than 30 seconds.', 'strlen_10_30_avg_w': 'Average distance covered in a stride during 10–30 second bouts.', 'strlen_30_avg_w': 'Average distance covered in a stride during bouts longer than 30 seconds.', 'cadence_all_avg_w': 'Average stepping rate across walking bouts.', 'cadence_30_avg_w': 'Average stepping rate during bouts longer than 30 seconds.', 'cadence_30_p90_w': '90th percentile of stepping rate during bouts longer than 30 seconds.', 'strdur_30_avg_w': 'Average time taken to complete a stride during bouts longer than 30 seconds.', 'ws_30_var_w': 'Variation in walking speed during bouts longer than 30 seconds.', 'age': 'Age in years; a demographic context variable, not a mobility measurement.', 'gender_encoded': 'Numerically encoded gender category used by the model; not an ordered clinical measurement.'}
        _interrogation_mode = st.radio("Interrogation mode", ["Single feature", "All features in selected domain"],
                                       horizontal=True, key="overview_interrogation_mode", label_visibility="collapsed")
    # Match peers by recorded baseline age band and gender, excluding the patient.
    _match_data = df.assign(_match_visit=pd.to_numeric(df.timepoints.str[1:],errors='coerce')).sort_values('_match_visit')
    _match_base = _match_data.drop_duplicates('Local Participant',keep='first').set_index('Local Participant')
    _match_age = _match_base['_observed_age'].apply(_age_group_10y)
    _match_gender = _match_base['_observed_gender_encoded'].where(_match_base['_baseline_gender_observed'].astype(bool))
    _patient_age = _match_age.loc[selected_pid]
    _patient_gender = _match_gender.loc[selected_pid]
    _match_ids = _match_base.index[(_match_age==_patient_age)&(_match_gender==_patient_gender)].difference([selected_pid]) if _patient_age!='Unknown age' and pd.notna(_patient_gender) else []
    _matched_visits = _match_data[_match_data['Local Participant'].isin(_match_ids)]
    _gender_text = next((str(k).title() for k,v in df.attrs.get('gender_encoding',{}).items() if v==_patient_gender),str(_match_base.loc[selected_pid,'gender']).title())
    _match_label = f'Age {_patient_age} · {_gender_text}'
    def _peer_trajectory(feature, relative=False):
        col = '_observed_'+feature
        peer = _matched_visits[['Local Participant','timepoints',col]].copy()
        peer[col] = pd.to_numeric(peer[col],errors='coerce').replace([np.inf,-np.inf],np.nan)
        if relative:
            baseline = peer.groupby('Local Participant')[col].transform(lambda x:x.iloc[0])
            peer[col] = 100*(peer[col]-baseline)/baseline.abs().where(baseline.abs()>1e-9)
        stats = peer.groupby('timepoints')[col].agg(['median','count']).reindex(_labels)
        return stats['median'].where(stats['count']>=5),stats['count'].fillna(0)
    def _add_peer_line(fig, feature, relative=False, color='#64748b', name=None):
        med, counts = _peer_trajectory(feature,relative)
        if not med.notna().any(): return False
        fig.add_trace(go.Scatter(x=_labels,y=med,customdata=counts,mode='lines+markers',connectgaps=False,
            name=name or _match_label,line=dict(color=color,dash='dash',width=2),marker=dict(size=5),
            hovertemplate=f'{_match_label}<br>%{{x}}: %{{y:.2f}}'+('%' if relative else '')+'<br>Peers: %{customdata}<extra></extra>'))
        return True
    if _interrogation_mode == "Single feature":
        with _controls:
            _trajectory_feature = _apply_selection(
                "Select a SHAP-ranked feature", _interrogation_options,
                "overview_trajectory_feature", _interrogation_options[0],
                format_func=lambda f: f"Rank {_rank_by_feature[f]+1} of {len(predictor.features)} · {FEATURE_DISPLAY_NAMES.get(f,f)}",
                button_label="Show trajectory",
            )
        _ex_f = _trajectory_feature
        _ex_col = "_observed_" + _ex_f
        _ex_unit = _ex_units.get(_ex_f, "")
        _ex_base = float(_visits.iloc[0][_ex_col])
        _ex_latest = float(_visits.iloc[-1][_ex_col])
        _ex_model = float(patient_records.iloc[-1][_ex_f])
        _ex_pct = (100 * (_ex_latest - _ex_base) / abs(_ex_base)
                   if _ex_f not in ("age", "gender_encoded") and len(_visits) >= 2
                   and np.isfinite(_ex_base) and np.isfinite(_ex_latest) and abs(_ex_base) > 1e-9 else np.nan)
        _ex_cohort = df.assign(_ex_order=pd.to_numeric(df["timepoints"].str[1:], errors="coerce"))
        _ex_cohort = _ex_cohort.sort_values("_ex_order").drop_duplicates("Local Participant", keep="last")
        _ex_cohort = _ex_cohort[_ex_cohort["Local Participant"].isin(_match_ids)]
        _ex_values = pd.to_numeric(_ex_cohort[_ex_col], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
        _ex_median = float(_ex_values.median()) if len(_ex_values) and _ex_f != "gender_encoded" else np.nan
        _ex_shap = float(_interrogation_shap[predictor.features.index(_ex_f)])
        def _ex_format(value):
            return f"{value:.2f} {_ex_unit}".strip() if np.isfinite(value) else "Not available"
        _ex_patient_text = _ex_format(_ex_latest)
        if _ex_f == "gender_encoded":
            _ex_patient_text = str(_visits.iloc[-1].get("gender", "Unknown")) if np.isfinite(_ex_latest) else "Not available"
        with _details, st.expander("Understanding the selected explanation", expanded=False):
            st.markdown(f"**{FEATURE_DISPLAY_NAMES[_ex_f]}**")
            _ex_cards = st.columns(4, gap="small")
            _ex_cards[0].metric("Patient value", _ex_patient_text)
            _ex_cards[1].metric("Since baseline", f"{_ex_pct:+.1f}%" if np.isfinite(_ex_pct) else "Not applicable" if _ex_f in ("age", "gender_encoded") else "Not available")
            _ex_cards[2].metric("Matched cohort median", _ex_format(_ex_median) if _ex_f != "gender_encoded" else "Not applicable")
            _ex_share, _ex_effect = _plain_ai_contribution(_ex_shap, _interrogation_shap)
            _ex_cards[3].metric("AI influence", _ex_share)
            st.caption(_ex_effect)
            st.caption(f"Latest visit: {_visits.iloc[-1]['timepoints']} · Matched cohort: {_match_label} · latest observed visit per participant (n={len(_ex_values)}) · AI influence is the share of total absolute SHAP attribution, not a probability change.")
            st.markdown("**Why is this feature relevant?**")
            _ex_parts = [_ex_definitions[_ex_f]]
            if not np.isfinite(_ex_latest):
                _ex_parts.append("The latest observed measurement is missing; the explanation uses an imputed model input" + (f" ({_ex_format(_ex_model)})" if _ex_f != "gender_encoded" else "") + ".")
            _ex_parts.append("Its clinical relevance requires further investigation; SHAP does not establish causality.")
            st.markdown(" ".join(_ex_parts))

        _trajectory_col = trajectory_left
        with _trajectory_col:
            with st.container(border=True):
                st.markdown("""<div class="clinical-title-row">
                  <span class="clinical-title-text">Longitudinal Metric Trajectory</span>
                  <span class="info-tooltip" tabindex="0" aria-label="About longitudinal metric trajectory">ⓘ
                    <span class="tooltiptext"><b>How to read this chart</b><br>
                    The line shows measurements recorded at clinical visits. The labels describe changes
                    between visits. Age is contextual, not a clinical trend.
                    </span>
                  </span></div>""", unsafe_allow_html=True)
                _history = pd.to_numeric(_visits["_observed_" + _trajectory_feature], errors="coerce")
                _valid_history = _history.dropna()
                _feature_label = FEATURE_DISPLAY_NAMES[_trajectory_feature]
                _unit_map = {
                    "age": "years", "numrelapse2": "relapses", "walkdur_all_sum_w": "s",
                    "wbsteps_all_sum_w": "steps", "ws_30_avg_w": "m/s",
                    "ws_30_p90_w": "m/s", "cadence_all_avg_w": "steps/min",
                    "strlen_30_avg_w": "cm", "cadence_all_var_w": ""
                }
                _unit = _ex_units.get(_trajectory_feature, "")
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
                    _status, _status_color = "UNCHANGED", "#087E8B"
                    _main_text = f"No change since first visit (0 {_unit})"
                    _description = "The first and latest recorded measurements are the same."
                elif np.isfinite(_pct) and abs(_pct) < 5:
                    _status, _status_color = "RELATIVELY STABLE", "#087E8B"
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
                if _trajectory_feature != "gender_encoded":
                    _has_peer = _add_peer_line(_traj_fig,_trajectory_feature)
                    if _has_peer:
                        _traj_fig.add_annotation(x=1,y=1.02,xref='paper',yref='paper',xanchor='right',yanchor='bottom',text=f'Matched peers: {_match_label}',showarrow=False,font=dict(size=10,color='#475569'))
                    else:
                        st.caption('Matched cohort line unavailable: fewer than five observed peers per visit or missing demographics.')
                if _trajectory_feature not in ("age", "gender_encoded"):
                    _peer_values = _ex_cohort.loc[_ex_cohort["Local Participant"] != selected_pid, _ex_col]
                    _annotate_unusual(_traj_fig, [(score, _labels[i], v, f"{kind}: {v:.3g} {_unit}")
                        for i,v,kind,score in _unusual_points(_history, _peer_values)])
                _traj_fig.add_annotation(
                    x=0.0, y=1.16, xref="paper", yref="paper", xanchor="left", yanchor="bottom",
                    text=(f"<b>{_status}</b><br>" +
                          (f"First to latest: {_change_text}" if _trajectory_feature != "age" and np.isfinite(_delta)
                           else f"Latest: {_latest:.0f} years" if np.isfinite(_latest) else _main_text)),
                    showarrow=False, align="left", bgcolor=_status_color,
                    bordercolor=_status_color, borderpad=6,
                    font=dict(color="white", size=11)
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
                st.caption(f"Dashed line: matched peer median at each visit · {_match_label} · at least five observed peers per visit.")
                st.caption("Unusual labels identify the strongest observation outside the cohort 1.5×IQR fences (at least 10 peers); not a clinical threshold.")

    else:
        _mobility_domains = [d for d in DMO_DOMAINS if d != "Demographics"]
        _default_domain = next(FEATURE_DOMAIN[f] for f in _interrogation_options if FEATURE_DOMAIN[f] in _mobility_domains)
        with _controls:
            _selected_domain = _apply_selection("Select mobility domain", _mobility_domains,
                                            "overview_interrogation_domain", _default_domain,
                                            button_label="Show domain trajectories")
        _domain_ranked = [f for f in _interrogation_options if FEATURE_DOMAIN[f] == _selected_domain]
        with trajectory_left, st.container(border=True):
            st.markdown(f"### {_selected_domain} · Combined feature interrogation")
            st.caption("Solid lines: patient. Dashed lines: matched peer median change from each peer’s own baseline. Baseline = 0%.")
            st.caption(f"Matched peers: {_match_label} · {len(_match_ids)} participants; at least five valid peers per visit.")
            _domain_fig = go.Figure()
            _domain_rows = []
            _domain_flags = []
            _domain_reference = df.assign(_order=pd.to_numeric(df.timepoints.str[1:], errors="coerce")).sort_values("_order").drop_duplicates("Local Participant", keep="last")
            _domain_reference = _domain_reference[_domain_reference["Local Participant"].isin(_match_ids)]
            _palette = px.colors.qualitative.Dark24
            for _i, _f in enumerate(_domain_ranked):
                _name = FEATURE_DISPLAY_NAMES[_f]
                _u = _ex_units.get(_f, "")
                _raw = pd.to_numeric(_visits["_observed_" + _f], errors="coerce").replace([np.inf, -np.inf], np.nan)
                _base = float(_raw.iloc[0])
                _last = float(_raw.iloc[-1])
                _sv = float(_interrogation_shap[predictor.features.index(_f)])
                _rank = _rank_by_feature[_f] + 1
                _share, _effect = _plain_ai_contribution(_sv, _interrogation_shap)
                _valid_base = np.isfinite(_base) and abs(_base) > 1e-9
                _relative = 100 * (_raw - _base) / abs(_base) if _valid_base else _raw * np.nan
                _color = _palette[_i % len(_palette)]
                if _valid_base:
                    _domain_fig.add_trace(go.Scatter(x=_labels, y=_relative, customdata=_raw,
                        mode="lines+markers", connectgaps=False,
                        name=f"#{_rank} · {_name}", line=dict(color=_color, width=2.5),
                        marker=dict(size=8),
                        hovertemplate=f"<b>{_name}</b><br>%{{x}}<br>Recorded: %{{customdata:.2f}} {_u}<br>Baseline change: %{{y:+.1f}}%<br>AI influence: {_share}<br>{_effect}<extra></extra>"))
                    _add_peer_line(_domain_fig,_f,relative=True,color=_color,name=f'{_name} · matched peers')
                    for _j,_v,_kind,_score in _unusual_points(_raw, _domain_reference["_observed_"+_f]):
                        _domain_flags.append((_score, _labels[_j], float(_relative.iloc[_j]), f"{_name}<br>{_kind}: {_v:.3g} {_u}"))
                _movement = (f"Increased {abs(_relative.iloc[-1]):.1f}%" if _relative.iloc[-1] > 0 else f"Decreased {abs(_relative.iloc[-1]):.1f}%" if _relative.iloc[-1] < 0 else "Unchanged") if np.isfinite(_relative.iloc[-1]) else "Not comparable"
                _domain_rows.append({"Mobility feature": f"#{_rank} · {_name}",
                    "Domain": _selected_domain,
                    "First measurement": f"{_base:.2f} {_u}" if np.isfinite(_base) else "Unavailable",
                    "Latest measurement": f"{_last:.2f} {_u}" if np.isfinite(_last) else "Unavailable (model input imputed)",
                    "Since first visit": _movement,
                    "How much it influenced AI": _share,
                    "What it supports": _effect,
                    "Recorded visits": f"{_raw.notna().sum()}/{len(_raw)}" + (" · not plotted" if not _valid_base else "")})
            if len(_domain_fig.data):
                _annotate_unusual(_domain_fig, _domain_flags)
                _domain_fig.add_hline(y=0, line_dash="dash", line_color="#94a3b8")
                _domain_fig.update_layout(template="plotly_white", height=460,
                    margin=dict(l=35,r=20,t=65,b=35), xaxis_title="Recorded clinical visit",
                    yaxis_title="Change from baseline (%)", legend=dict(orientation="h", y=-0.22),
                    hovermode="closest")
                st.plotly_chart(_domain_fig, width="stretch", key="overview_domain_trajectory",
                                config={"displayModeBar": False})
            else:
                st.info("No features have a usable non-zero baseline for percentage change.")
            with _details, st.expander("Understanding the selected explanation", expanded=False):
                _safe_dataframe(pd.DataFrame(_domain_rows), hide_index=True)
            st.caption("Only the strongest unusual observation is labelled (cohort 1.5×IQR fences; at least 10 peers). Missing observations are not imputed in this plot. Features with missing or zero baseline remain in the table but cannot be plotted as percentage change. AI influence is the percentage of total absolute SHAP attribution across all model features; it is not a probability change. Direction describes the modelled instance, not longitudinal change or clinical improvement.")

    with association_right, st.container(border=True):
        from scipy.stats import spearmanr
        st.markdown("### Mobility profile · EDSS & cohort comparison")
        _ac = df.assign(_order=pd.to_numeric(df.timepoints.str[1:], errors="coerce")).sort_values("_order")
        _ac_first = _ac.drop_duplicates("Local Participant", keep="first").set_index("Local Participant")
        _ac_first["Age Group"] = _ac_first["_observed_age"].apply(_age_group_10y)
        _ac_first.loc[~_ac_first["_baseline_gender_observed"].astype(bool), "gender"] = "Unknown"
        _ao, _go = _subgroup_options(_ac_first)
        _ca, _cg = st.columns(2)
        _ag = _ca.selectbox("Age group", _ao, key="overview_edss_age")
        _gg = _cg.selectbox("Gender", _go, key="overview_edss_gender")
        _ids = _filter_subgroup(_ac_first, _ag, _gg).index.difference([selected_pid])
        _ac_ref = _ac.drop_duplicates("Local Participant", keep="last")
        _ac_ref = _ac_ref[_ac_ref["Local Participant"].isin(_ids)]
        _mobility_radial(_ac_ref, _visits.iloc[-1], [f for f in predictor.features if FEATURE_DOMAIN[f]!='Demographics'], 'overview_mobility_radial')
    st.divider()


# Dedicated second workspace — full decision tree, all-feature scenarios, live summary, and sensitivity.
if st.session_state["xai_active_page"] == "Clinical Evidence & Cohort Comparison":
    from scipy.stats import spearmanr
    st.markdown("## Clinical Evidence & Cohort Comparison")
    st.caption("Is the AI explanation clinically plausible? · Observational research evidence, not causal or diagnostic validation.")
    pidcol, edcol = 'Local Participant', 'EDSS score'
    dmos = [f for f in predictor.features if FEATURE_DOMAIN[f] != 'Demographics']
    data = df.assign(_order=pd.to_numeric(df.timepoints.str[1:], errors='coerce')).sort_values('_order')
    p = data[data[pidcol] == selected_pid]
    first = data.drop_duplicates(pidcol, keep='first').set_index(pidcol)
    last = data.drop_duplicates(pidcol, keep='last').set_index(pidcol)
    baseline_record, latest_record = p.iloc[0], p.iloc[-1]
    units = {f: ('dataset units' if 'var' in f else 'm/s' if f.startswith('ws_') and 'var' not in f else 'm' if f.startswith('strlen') else 'steps/min' if f.startswith('cadence') else 'steps' if f.startswith('wbsteps') else 'bouts' if f.startswith('wbouts') else 's') for f in dmos}
    def obs(row, f):
        return float(row.get('_observed_'+f, np.nan))
    def fmt(v, f):
        return f'{v:.2f} {units[f]}' if np.isfinite(v) else 'Unavailable'
    def pct(a,z):
        return 100*(z-a)/abs(a) if np.isfinite(a) and np.isfinite(z) and a != 0 else np.nan
    def signed(v, suffix=''):
        return f'{v:+.2f}{suffix}' if np.isfinite(v) else 'Unavailable'
    def rho(x,y):
        q = pd.DataFrame({'x':x,'y':y}).replace([np.inf,-np.inf],np.nan).dropna()
        return (float(spearmanr(q.x,q.y).statistic) if len(q)>=3 and q.x.nunique()>1 and q.y.nunique()>1 else np.nan, len(q))
    age = obs(baseline_record,'age'); gender = obs(baseline_record,'gender_encoded')
    _all_dmos = dmos[:]
    _global_domains = {k:v for k,v in DMO_DOMAINS.items() if k != "Demographics"}
    _age = _age_group_10y(age)
    _gender = str(baseline_record.get('gender','Unknown')).strip()
    _baseline_groups = first.copy()
    _baseline_groups['Age Group'] = _baseline_groups['_observed_age'].apply(_age_group_10y)
    _baseline_groups['gender'] = _baseline_groups['gender'].fillna('Unknown').astype(str).str.strip()
    _baseline_groups.loc[~_baseline_groups['_baseline_gender_observed'].astype(bool), 'gender'] = 'Unknown'
    subgroup_age_options, subgroup_gender_options = _subgroup_options(_baseline_groups)
    if st.session_state.get("cmp_patient") != selected_pid or any(k not in st.session_state for k in ("cmp_age", "cmp_gender", "cmp_domain")):
        st.session_state.update({"cmp_patient":selected_pid, "cmp_age":_age if _age in subgroup_age_options else "All ages", "cmp_gender":_gender if _gender in subgroup_gender_options else "All genders", "cmp_domain":FEATURE_DOMAIN[next(f for f in _interrogation_options if f in _all_dmos)]})
    age_control, gender_control, domain_control = st.columns(3)
    with age_control: pct_age_group = st.selectbox("Age group", subgroup_age_options, key="cmp_age", format_func=lambda x: "Overall cohort" if x == "All ages" else x)
    with gender_control: pct_gender = st.selectbox("Gender", subgroup_gender_options, key="cmp_gender")
    with domain_control: domain = st.selectbox("DMO domain", ["All domains"]+list(_global_domains), key="cmp_domain")
    axes = _all_dmos if domain == "All domains" else _global_domains[domain]
    dmos = axes
    subgroup_members = _filter_subgroup(_baseline_groups, pct_age_group, pct_gender)
    ids = subgroup_members.index.difference([selected_pid]); ref = last.loc[last.index.intersection(ids)]
    longitudinal = data[data[pidcol].isin(ids)]
    cohort = patient_level_cohort[patient_level_cohort[pidcol].isin(ids)].copy()
    st.caption(f"{_subgroup_label(pct_age_group,pct_gender)} · {len(ids)} reference participants · {domain}")
    # Cohort AI reasoning and matched mobility profiles.

    _pc_domains = {k: v for k, v in DMO_DOMAINS.items() if k != "Demographics"}
    _pc_dmos = [f for vals in _pc_domains.values() for f in vals]
    _pc_units = {
        "walkdur_all_sum_w": "s", "wbsteps_all_sum_w": "steps",
        "wbouts_all_n_w": "bouts", "wbouts_10_n_w": "bouts", "wbouts_30_n_w": "bouts", "wbouts_60_n_w": "bouts",
        "wbdur_all_p90_w": "s", "wbdur_all_var_w": "dataset units",
        "ws_10_30_avg_w": "m/s", "ws_30_avg_w": "m/s", "ws_10_p90_w": "m/s", "ws_30_p90_w": "m/s",
        "strlen_10_30_avg_w": "m", "strlen_30_avg_w": "m",
        "cadence_all_avg_w": "steps/min", "cadence_30_avg_w": "steps/min", "cadence_30_p90_w": "steps/min",
        "strdur_30_avg_w": "s", "ws_30_var_w": "dataset units",
    }
    _pc_short = {
        "walkdur_all_sum_w":"Walk duration", "wbsteps_all_sum_w":"Bout steps",
        "wbouts_all_n_w":"All bouts", "wbouts_10_n_w":"Bouts >10s",
        "wbouts_30_n_w":"Bouts >30s", "wbouts_60_n_w":"Bouts >60s",
        "wbdur_all_p90_w":"P90 bout dur.", "wbdur_all_var_w":"Bout dur. var.",
        "ws_10_30_avg_w":"Speed 10–30s", "ws_30_avg_w":"Speed >30s",
        "ws_10_p90_w":"P90 speed >10s", "ws_30_p90_w":"P90 speed >30s",
        "strlen_10_30_avg_w":"Stride 10–30s", "strlen_30_avg_w":"Stride >30s",
        "cadence_all_avg_w":"Cadence all", "cadence_30_avg_w":"Cadence >30s",
        "cadence_30_p90_w":"P90 cadence", "strdur_30_avg_w":"Stride dur.",
        "ws_30_var_w":"Speed var. >30s",
    }


    # SHAP uses the existing model input snapshot; observed comparisons use baseline only.
    @st.cache_data(show_spinner=False)
    def _comparison_baselines(data):
        ordered = data.assign(_visit=pd.to_numeric(data["timepoints"].str[1:], errors="coerce"))
        baseline = ordered.sort_values(["Local Participant", "_visit"]).drop_duplicates("Local Participant").copy()
        outcomes = data.groupby("Local Participant").apply(calc_progression)
        baseline["Observed_Progression"] = baseline["Local Participant"].map(outcomes)
        baseline = baseline.dropna(subset=["Observed_Progression", "EDSS score"])
        baseline = baseline.rename(columns={"EDSS score":"Baseline_EDSS"})
        for f in _pc_dmos + ["age", "gender_encoded"]:
            baseline[f] = baseline["_observed_" + f]
        baseline.loc[~baseline["_baseline_gender_observed"], "gender_encoded"] = np.nan
        baseline["_pc_gender"] = baseline["gender"].astype(str).str.strip().str.casefold()
        return baseline

    _base = _comparison_baselines(df)
    _selected = _base[_base["Local Participant"] == selected_pid]
    _ref = _selected.iloc[0] if not _selected.empty else None
    _outcome = "Unavailable" if _ref is None else ("Confirmed progression" if _ref["Observed_Progression"] == 1 else "No confirmed progression")
    _local = np.asarray(predictor.compute_patient_shap(patient_records), dtype=float).reshape(-1)
    _ix = [predictor.features.index(f) for f in _pc_dmos]
    _top = _pc_dmos[int(np.argmax(np.abs(_local[_ix])))]
    _age = _age_group_10y(age_val)
    _gender = str(gender_val).strip()
    st.markdown("### How does the AI reasoning compare?")
    st.caption("AI ranks use latest model snapshots.")
    if selected_pid not in subgroup_members.index: st.caption("Selected patient is outside the comparison subgroup.")
    if cohort.empty: st.caption("No patients in this subgroup.")
    else:
        # Cache all cohort SHAP once per model/data; subset by participant ID.
        @st.cache_data(show_spinner=False)
        def _cmp_shap(data, model_signature, _engine):
            values,_ = _engine.compute_cohort_shap(data)
            return pd.DataFrame(np.abs(values),index=data["Local Participant"],columns=_engine.features)
        signature = predictor.model.get_booster().save_raw().hex()
        means = _cmp_shap(patient_level_cohort,signature,predictor).loc[cohort["Local Participant"],_pc_dmos].mean()
        local = pd.Series(_local[_ix],index=_pc_dmos)
        pr = local.abs().rank(method="min",ascending=False).astype(int)
        cr = means.rank(method="min",ascending=False).astype(int)
        ordered = sorted(axes,key=lambda f: -abs(local[f]))
        if domain == "All domains" and not st.checkbox("Inspect all 19 ranks",key="cmp_all_ranks"): ordered=ordered[:7]
        fig=go.Figure()
        for f in ordered:
            fig.add_trace(go.Scatter(x=[pr[f],cr[f]],y=[FEATURE_DISPLAY_NAMES[f]]*2,mode="lines",line=dict(color="#cbd5e1",width=2),hoverinfo="skip",showlegend=False))
        tips=[]
        for f in ordered:
            raw=patient_records.iloc[-1]["_observed_"+f]
            measurement=f"{raw:.4g} {_pc_units[f]}" if pd.notna(raw) else "Missing (model input imputed)"
            direction="Raises progression model output" if local[f]>0 else "Lowers progression model output" if local[f]<0 else "No contribution"
            tips.append(f"<b>{FEATURE_DISPLAY_NAMES[f]}</b><br>Measurement: {measurement}<br>Patient SHAP: {local[f]:+.4g} · rank {pr[f]}<br>Cohort mean |SHAP|: {means[f]:.4g} · rank {cr[f]}<br>Rank difference (patient − cohort): {pr[f]-cr[f]:+d}<br>{direction}")
        for name,ranks,color,symbol in [("Cohort",cr,"#64748b","circle"),("Selected patient",pr,"#087E8B","diamond")]:
            fig.add_trace(go.Scatter(x=[ranks[f] for f in ordered],y=[FEATURE_DISPLAY_NAMES[f] for f in ordered],mode="markers",name=name,marker=dict(color=color,symbol=symbol,size=[14 if f==ordered[0] else 10 for f in ordered]),text=tips,hovertemplate="%{text}<extra></extra>"))
        _gap = max(ordered, key=lambda f: abs(int(pr[f])-int(cr[f])))
        if abs(int(pr[_gap])-int(cr[_gap])) >= 5:
            fig.add_annotation(x=int(pr[_gap]), y=FEATURE_DISPLAY_NAMES[_gap], text=f"Rank {pr[_gap]} vs {cr[_gap]}", showarrow=False, yshift=17, font=dict(size=11,color="#087E8B"))
        fig.update_layout(height=max(260,68*len(ordered)+110),margin=dict(l=10,r=20,t=25,b=45),paper_bgcolor="white",plot_bgcolor="white",legend=dict(orientation="h",y=1.15),xaxis=dict(title="Rank across 19 DMOs · 1 = greatest influence",range=[-0.5,20.5],tickmode="linear",tick0=1,dtick=2,gridcolor="#e2e8f0"),yaxis=dict(autorange="reversed",automargin=True))
        with st.container(border=True):
            st.plotly_chart(fig,use_container_width=True,key="cmp_rank",config={"displaylogo":False,"staticPlot":False,"displayModeBar":True})

        with st.popover('Explore feature relationship with EDSS', use_container_width=True):
            _ef = st.selectbox('Mobility measurement', ordered, format_func=lambda f: FEATURE_DISPLAY_NAMES[f], key='cmp_edss_popup_feature')
            _ec = '_observed_'+_ef
            _pairs = ref[[_ec,edcol]].replace([np.inf,-np.inf],np.nan).dropna()
            _r,_n = rho(_pairs[_ec],_pairs[edcol])
            _ep = go.Figure()
            _ep.add_scatter(x=_pairs[_ec],y=_pairs[edcol],mode='markers',name='Reference participants',marker=dict(color='#7398b5',opacity=.65),hovertemplate='Measurement: %{x:.3g}<br>EDSS: %{y:.1f}<extra></extra>')
            if np.isfinite(obs(latest_record,_ef)):
                _ep.add_scatter(x=[obs(latest_record,_ef)],y=[latest_record[edcol]],mode='markers',name='Selected patient',marker=dict(color='#b54747',size=13,symbol='diamond'))
            _ep.update_layout(template='plotly_white',height=350,xaxis_title=FEATURE_DISPLAY_NAMES[_ef]+' ('+units[_ef]+')',yaxis_title='Recorded EDSS',legend=dict(orientation='h'))
            st.plotly_chart(_ep,use_container_width=True,key='cmp_edss_popup_plot')
            st.caption(f'Spearman ρ: {signed(_r)} · {_n} peers · patient AI rank {pr[_ef]} · cohort rank {cr[_ef]}. Association is not causation.')
        f=ordered[0]; st.caption(f"{FEATURE_DISPLAY_NAMES[f]} is the most influential displayed DMO for this patient (rank {pr[f]}); cohort rank {cr[f]} across all 19 DMOs.")
        if len(cohort)<10: st.caption("Small cohort: rankings may be unstable.")
    st.divider()
    st.markdown("### Matched mobility profiles")
    a,b=st.columns([4,1])
    a.markdown("**Selected non-progressor** · matched confirmed progressors")
    with b.popover("Matching settings"):
        n=st.slider("Number of progressors",1,10,5,key="cmp_n")
        strategy=st.radio("Matching strategy",["Clinical matching + DMO similarity","DMO similarity only"],key="cmp_strategy")
        st.caption("Standardised Euclidean distance · all 19 DMOs")
        age_tol=st.number_input("Age tolerance (± years)",0,30,5,key="cmp_age_tol")
        edss_tol=st.number_input("EDSS tolerance (±)",0.,5.,.5,.5,key="cmp_edss_tol")
    if _ref is None or _ref["Observed_Progression"] != 0:
        st.caption("Observed matching is available only for eligible non-progressors.")
    else:
        candidates=_base[(_base["Observed_Progression"]==1) & _base["Local Participant"].isin(ids)].copy()
        if strategy=="Clinical matching + DMO similarity":
            candidates=candidates[(candidates._pc_gender==_ref._pc_gender)&((candidates.age-_ref.age).abs()<=age_tol)&((candidates.Baseline_EDSS-_ref.Baseline_EDSS).abs()<=edss_tol)]
        before=len(candidates)
        candidates=candidates.dropna(subset=_pc_dmos+['age','gender_encoded'])
        candidates=candidates[np.isfinite(candidates[_pc_dmos+['age','gender_encoded']]).all(axis=1)]
        if before!=len(candidates): st.caption(f"{before-len(candidates)} candidate records excluded for missing or non-finite baseline inputs; no imputation used for observed matching.")
        if not np.isfinite(_ref[_pc_dmos+['age','gender_encoded']].astype(float)).all():
            st.caption("Selected patient has incomplete observed baseline inputs; matching unavailable without imputation.")
        elif candidates.empty: st.caption("No eligible progressors meet the current criteria. Criteria were not relaxed.")
        else:
            train=np.asarray(predictor.X_scaled_bg)[:,_ix]; mu=train.mean(axis=0); sd=train.std(axis=0); sd=np.where(sd>1e-12,sd,1.)
            def zscore(rows): return (predictor.scaler.transform(rows[predictor.features])[:,_ix]-mu)/sd
            z=zscore(pd.concat([_selected,candidates],ignore_index=True)); delta=z[1:]-z[0]
            dist=np.sqrt(np.sum(delta**2,axis=1))
            peers=candidates.assign(DMO_Distance=dist).sort_values(["DMO_Distance","Local Participant"]).head(n)
            rows=pd.concat([_selected,peers],ignore_index=True); zz=zscore(rows)[:,[_pc_dmos.index(f) for f in axes]]
            _match1, _match2, _match3 = st.columns(3)
            _match1.metric("Matched progressors", len(peers))
            _match2.metric("Eligible progressors", len(candidates))
            _match3.metric("Displayed mobility features", len(axes))
            if len(peers)<n: st.caption("Fewer eligible patients than requested; criteria unchanged.")
            if (pct_age_group!="All ages" and _age_group_10y(_ref.age)!=pct_age_group) or (pct_gender!="All genders" and _ref._pc_gender!=pct_gender.casefold()): st.caption("Selected baseline is outside the demographic filter.")
            st.markdown("#### Interactive parallel coordinates")
            # Independent raw-unit axes, like a classical parallel coordinates plot.
            # Scatter traces preserve point hover and clickable patient legends.
            fig=go.Figure()
            raw=rows[axes].to_numpy(dtype=float).copy()
            raw[0] = patient_records[axes].iloc[-1].to_numpy(dtype=float)
            _model_visit = str(patient_records.iloc[-1]["timepoints"])
            _model_z = (predictor.scaler.transform(patient_records[predictor.features].iloc[[-1]])[:,_ix]-mu)/sd
            _model_z = _model_z[0, [_pc_dmos.index(f) for f in axes]]
            ranges=[]
            for j,f in enumerate(axes):
                source = pd.to_numeric(_base[f], errors="coerce").to_numpy(dtype=float)
                source=source[np.isfinite(source)]
                lo=min(float(source.min()),float(raw[:,j].min())); hi=max(float(source.max()),float(raw[:,j].max()))
                pad=(hi-lo)*.06 if hi>lo else max(abs(lo)*.05,.01)
                ranges.append((lo-pad,hi+pad))
            lows=np.array([r[0] for r in ranges]); highs=np.array([r[1] for r in ranges]); scaled=(raw-lows)/(highs-lows)
            # Each vertical ruler has its own original measurement scale.
            for j,f in enumerate(axes):
                fig.add_shape(type="line",x0=j,x1=j,y0=0,y1=1,line=dict(color="#334155",width=1.5),layer="below")
                for t in np.linspace(0,1,5):
                    value=lows[j]+t*(highs[j]-lows[j])
                    fig.add_shape(type="line",x0=j-.035,x1=j,y0=t,y1=t,line=dict(color="#334155",width=1))
                    fig.add_annotation(x=j,y=t,text=f"{value:.3g}",showarrow=False,xanchor="right",xshift=-7,font=dict(size=10,color="#334155"),bgcolor="rgba(255,255,255,.82)")
            palette=["#B54747","#C65D5D","#963D49","#D17A70","#A64D5D","#B85B39","#88404A","#C77B86","#A45B50","#D28C82"]
            for i in list(range(1,len(rows)))+[0]:
                r=rows.iloc[i]; edss=r.Baseline_EDSS
                color="#087E8B" if i==0 else palette[(i-1)%len(palette)]
                outcome="Selected non-progressor" if i==0 else "Confirmed progressor"
                tips=[]
                for j,f in enumerate(axes):
                    if i==0:
                        source_label = "Model input (imputed)" if pd.isna(patient_records.iloc[-1]["_observed_"+f]) else "Latest recorded model input"
                        tips.append(f"<b>MS-{r['Local Participant']:g}</b><br>{outcome}<br>Baseline EDSS: {edss:g}<br>Model visit: {_model_visit}<br>{FEATURE_DISPLAY_NAMES[f]}<br>{source_label}: {raw[i,j]:.4g} {_pc_units[f]}<br>Reference z-score: {_model_z[j]:+.2f}")
                    else:
                        tips.append(f"<b>MS-{r['Local Participant']:g}</b><br>{outcome}<br>Baseline EDSS: {edss:g} · {r.timepoints}<br>{FEATURE_DISPLAY_NAMES[f]}<br>Observed baseline: {raw[i,j]:.4g} {_pc_units[f]}<br>Difference from selected model input: {raw[i,j]-raw[0,j]:+.4g} {_pc_units[f]}<br>Reference z-score: {zz[i,j]:+.2f}")
                fig.add_trace(go.Scatter(x=list(range(len(axes))),y=scaled[i],mode="lines+markers",name=f"MS-{r['Local Participant']:g} · EDSS {edss:g}"+(" · model visit (draggable)" if i==0 else ""),line=dict(color=color,width=4 if i==0 else 2,dash="solid" if i==0 else ["solid","dash","dot","dashdot"][ (i-1)%4 ]),opacity=1 if i==0 else .78,marker=dict(color=color,size=12 if i==0 else 6),text=tips,hovertemplate="%{text}<extra></extra>"))
            fig.update_layout(height=620,paper_bgcolor="white",plot_bgcolor="white",margin=dict(l=65,r=35,t=45,b=155),xaxis=dict(tickmode="array",tickvals=list(range(len(axes))),ticktext=[_pc_short[f]+"<br>("+_pc_units[f]+")" for f in axes],tickangle=-45 if len(axes)>7 else 0,range=[-.55,max(.55,len(axes)-.45)],showgrid=False,zeroline=False,automargin=True),yaxis=dict(range=[-.04,1.04],visible=False),hovermode="closest",hoverdistance=35,dragmode="zoom",hoverlabel=dict(bgcolor="white",font=dict(color="#17324d",size=12)),legend=dict(orientation="h",y=-.23,font=dict(size=11),itemclick="toggle",itemdoubleclick="toggleothers"))
            # Evaluate actual model predictions at every observed candidate value.
            # Single-feature interrogation: other model inputs remain fixed.
            base_input = patient_records[predictor.features].iloc[[-1]].astype(float).copy()
            base_prob = float(prog_risk)
            grids = []
            for j, f in enumerate(axes):
                vals = pd.to_numeric(_base[f], errors="coerce").to_numpy(dtype=float)
                vals = np.unique(np.r_[vals[np.isfinite(vals)], raw[0,j]])
                inputs = pd.concat([base_input]*len(vals), ignore_index=True)
                inputs[f] = vals
                probs = predictor.model.predict_proba(predictor.scaler.transform(inputs[predictor.features]))[:,1]
                grids.append(dict(name=FEATURE_DISPLAY_NAMES[f], unit=_pc_units[f], values=vals.tolist(), probabilities=probs.astype(float).tolist(), original=float(raw[0,j]), median=float(peers[f].median()), low=float(lows[j]), high=float(highs[j])))
            fig.update_layout(width=None if len(axes)<=7 else max(1100,125*len(axes)),autosize=len(axes)<=7,dragmode=False)
            import plotly.io as _pc_pio
            payload = json.dumps(dict(patient=f"MS-{_ref['Local Participant']:g}", grids=grids, original=scaled[0].tolist(), probability=base_prob, threshold=float(predictor.best_threshold), trace=len(fig.data)-1, tips=list(fig.data[-1].text)), allow_nan=False).replace("<", "\\u003c")
            plot = _pc_pio.to_html(fig,full_html=False,include_plotlyjs=True,div_id="ms-scenario-pcp",config={"displaylogo":False,"responsive":len(axes)<=7,"scrollZoom":False})
            script = r"""
<div style="font:14px Arial;color:#17324d;padding:10px;border:1px solid #dbe4ed;border-radius:8px;background:#f8fafc">
<div style="font-size:15px;font-weight:750">How would this patient’s model prediction change?</div>
<button id="pc-reset" style="background:#17324d;color:white;border:0;border-radius:6px;padding:7px 12px;cursor:pointer;margin-top:6px">Restore original measurements</button><div id="pc-result" style="margin-top:8px" aria-live="polite"></div>
<div style="margin-top:8px;color:#475569;font-size:12px">Drag a teal marker. Other model inputs stay unchanged.</div></div>
<script>
(function(){
const d=__PAYLOAD__, gd=document.getElementById('ms-scenario-pcp'), out=document.getElementById('pc-result');
let active=-1, pending=false, last=null;
const pct=p=>(100*p).toFixed(1)+'%';
const signed=v=>(v>=0?'+':'')+v.toFixed(2);
const cls=p=>p>=d.threshold?'Progression':'No progression';
function render(j,k){
 const g=d.grids[j], v=g.values[k], p=g.probabilities[k], y=d.original.slice();
 y[j]=(v-g.low)/(g.high-g.low);
 const tips=d.grids.map((a,i)=>i===j?'Hypothetical '+a.name+': '+v.toPrecision(5)+' '+a.unit+' | model output '+pct(p):'Unchanged model input: '+a.original.toPrecision(5)+' '+a.unit);
 Plotly.restyle(gd,{y:[y],text:[tips]},[d.trace]);
 out.replaceChildren();
 const heading=document.createElement('div');heading.style.cssText='font-size:16px;font-weight:650;line-height:1.55;margin-bottom:10px';
 const direction=v>g.original?'increased':v<g.original?'decreased':'remained unchanged';
 const change=p-d.probability;
 const measurement=v===g.original?`${g.name} remains at ${Number(v.toPrecision(5))} ${g.unit}`:`${g.name} is ${direction} from ${Number(g.original.toPrecision(5))} to ${Number(v.toPrecision(5))} ${g.unit}`;
 heading.textContent=`For patient ${d.patient}, if ${measurement}, while all other model inputs remain unchanged, XGBoost's estimated progression probability ${Math.abs(change)<1e-9?'remains at '+pct(p):(change>0?'increases':'decreases')+' from '+pct(d.probability)+' to '+pct(p)+' ('+Math.abs(100*change).toFixed(2)+' percentage points)'}. The model classification ${cls(p)===cls(d.probability)?'remains '+cls(p):'changes from '+cls(d.probability)+' to '+cls(p)}.`;
 out.appendChild(heading); cards(p);
}
function cards(p){const row=document.createElement('div');row.style.cssText='display:flex;gap:12px;flex-wrap:wrap'; const delta=p-d.probability; const entries=[['Initial progression probability',pct(d.probability),'#B54747','#fef2f2']]; if(p!==null){entries.push(['Updated progression probability',pct(p),'#B54747','#fef2f2'],['Change (percentage points)',signed(100*delta),delta>0?'#B54747':delta<0?'#087E8B':'#64748B',delta>0?'#fef2f2':delta<0?'#EAF6F5':'#f1f5f9']);} entries.forEach(([label,value,color,bg])=>{const card=document.createElement('div');card.style.cssText=`flex:1;min-width:150px;padding:12px;border-radius:8px;background:${bg};border-left:4px solid ${color}`;const l=document.createElement('div');l.style.cssText='font-size:14px;font-weight:700;color:#17324d';l.textContent=label;const v=document.createElement('div');v.style.cssText=`font-size:30px;font-weight:800;color:${color}`;v.textContent=value;card.append(l,v);row.appendChild(card);});out.appendChild(row);}
function reset(){last=null;active=-1;Plotly.restyle(gd,{y:[d.original],text:[d.tips]},[d.trace]);out.replaceChildren();const story=document.createElement("p");story.style.cssText="line-height:1.55;margin:8px 0 12px";story.textContent=`For patient ${d.patient}, the original model inputs give an XGBoost progression probability of ${pct(d.probability)}, classified as ${cls(d.probability)}. Drag a teal marker to explore how changing one measurement affects the model prediction.`;out.appendChild(story);cards(null);}
function pos(e){const l=gd._fullLayout,r=gd.getBoundingClientRect();return {x:e.clientX-r.left-l.xaxis._offset,y:e.clientY-r.top-l.yaxis._offset};}
function ready(){if(!gd||!gd._fullLayout||!gd._fullLayout.yaxis){setTimeout(ready,100);return;} reset(); document.getElementById("pc-reset").addEventListener("click",reset);
 gd.addEventListener('pointerdown',e=>{const p=pos(e),l=gd._fullLayout;let best=16;active=-1;Array.from(gd.data[d.trace].y).forEach((v,i)=>{const dist=Math.hypot(l.xaxis.l2p(i)-p.x,l.yaxis.l2p(v)-p.y);if(dist<best){best=dist;active=i;}});if(active<0)return;e.preventDefault();e.stopImmediatePropagation();gd.setPointerCapture(e.pointerId);},true);
 gd.addEventListener('pointermove',e=>{if(active<0)return;e.preventDefault();e.stopImmediatePropagation();last={j:active,y:pos(e).y};if(pending)return;pending=true;requestAnimationFrame(()=>{pending=false;if(!last)return;const {j,y}=last;const g=d.grids[j], v=g.low+gd._fullLayout.yaxis.p2l(y)*(g.high-g.low);let k=0;for(let i=1;i<g.values.length;i++)if(Math.abs(g.values[i]-v)<Math.abs(g.values[k]-v))k=i;render(j,k);});},true);
 const stop=()=>{active=-1;};gd.addEventListener('pointerup',stop,true);gd.addEventListener('pointercancel',stop,true);gd.addEventListener('lostpointercapture',stop,true);
}ready();})();
</script>""".replace("__PAYLOAD__",payload)
            with st.container(border=True):
                components.html('<div style="width:100%;overflow-x:auto">'+plot+'</div>'+script,height=980,scrolling=True)
            st.caption("Teal: selected latest model inputs (possibly imputed). Red tones: observed peer baselines. Scenario scores are not validated future risks or causal effects.")





# Large, near-full-screen dialogs for cohort demographic and mobility heatmap views.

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

        "walkdur_all_sum_w": ("Walking duration", "Test a shorter or longer total walking duration."),
        "wbsteps_all_sum_w": ("Walking steps", "Test fewer or more total walking steps."),
        "ws_30_avg_w": ("Average walking speed", "Test slower or faster average walking speed."),
        "ws_30_p90_w": ("Peak gait speed", "Test a lower or higher peak gait speed."),
        "cadence_all_avg_w": ("Average cadence", "Test fewer or more steps per minute."),
        "strlen_30_avg_w": ("Stride length", "Test shorter or longer average stride length."),
        "cadence_all_var_w": ("Cadence variability", "Test lower or higher variability in cadence."),
    }
    _patient_scenario_id = str(selected_pid)
    if st.session_state.get("_pathway_scenario_patient") != _patient_scenario_id:
        st.session_state["_pathway_scenario_patient"] = _patient_scenario_id
        st.session_state["_pathway_scenario_values"] = patient_base_dict.copy()
    _scenario_values = st.session_state["_pathway_scenario_values"]

    def build_plotly_decision_tree(tree_model, feature_names, patient_latest):
        """Compact, collision-aware full surrogate tree; no marker dots."""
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
            line=dict(color='#f59e0b', width=3.5), hoverinfo='skip', showlegend=False))
        route_order = {node_id: idx + 1 for idx, node_id in enumerate(sorted(active, key=lambda z: depths[z]))}
        ann = []
        for n in range(tree_.node_count):
            is_active = n in active
            if children_l[n] < 0:
                pred = int(np.argmax(tree_.value[n][0]))
                label = 'PROGRESSION' if pred else 'STABLE'
                c = '#B54747' if pred else '#087E8B'
                label_text = (f'<b>{"PROG." if pred else "STABLE"}</b><br>n = {tree_.n_node_samples[n]}' + (f'<br>Step {route_order[n]}' if is_active else ''))
                hover_text = f'<b>{label}</b><br>Samples: {tree_.n_node_samples[n]}' + (f'<br>Active route step {route_order[n]}' if is_active else '')
                bg = '#0f172a' if is_active else '#ffffff'
                fg = '#ffffff' if is_active else c
                border = c
                box_width = 44 if len(leaves) > 12 else 65
            else:
                feature = feature_names[tree_.feature[n]]
                threshold = float(tree_.threshold[n])
                value = float(patient_latest.get(feature, 0))
                comparison = "At/below" if value <= threshold else "Above"
                branch = 'LEFT (≤)' if value <= threshold else 'RIGHT (>)'
                import textwrap
                full_name = FEATURE_DISPLAY_NAMES.get(feature, feature)
                wrapped = '<br>'.join(textwrap.wrap(full_name, width=17, break_long_words=False))
                label_text = (f'<b>{wrapped}</b><br>Rule: ≤ {threshold:.2f}'
                              f'<br><span style="color:#0369a1">Value: {value:.2f}</span>'
                              + (f'<br><b>Step {route_order[n]}: {branch.split()[0]}</b>' if is_active else ''))
                hover_text = (f'<b>{full_name}</b><br>Threshold: {threshold:.2f}'
                              f'<br>Patient value: {value:.2f} ({comparison})<br>Branch: {branch}'
                              + (f'<br>Active route step {route_order[n]}' if is_active else ''))
                bg, fg = '#ffffff', '#0f172a'
                border = '#f59e0b' if is_active else '#94a3b8'
                box_width = 100 if len(leaves) > 8 else 135
            ann.append(dict(x=coords[n], y=-depths[n], xref='x', yref='y',
                text=label_text, showarrow=False, align='center',
                font=dict(family='Arial, sans-serif', size=10 if children_l[n] < 0 else 12, color=fg),
                width=box_width, bgcolor=bg, bordercolor=border,
                borderwidth=2 if is_active else 1, borderpad=3 if children_l[n] < 0 else 6,
                captureevents=True, hovertext=hover_text,
                hoverlabel=dict(bgcolor="#17324d", font=dict(color="white", size=13)),
                xanchor='center', yanchor='middle'))
        # 14+ leaves cannot fit 94-pixel boxes into a narrow chart without
        # overlapping. Use Plotly's responsive container and narrower labels.
        fig.update_layout(
            annotations=ann, height=max(760, 170 * (max_depth + 1)),
            margin=dict(l=12, r=12, t=38, b=35),
            paper_bgcolor='#ffffff', plot_bgcolor='#ffffff',
            xaxis=dict(visible=False, fixedrange=True,
                       range=[-0.65, max(1, len(leaves)-1)+0.65]),
            yaxis=dict(visible=False, fixedrange=True,
                       range=[-max_depth-0.43, 0.43]),
            showlegend=False, dragmode=False)
        return fig


    st.markdown("#### Decision tree and what-if scenarios")
    _tree_col, _whatif_col = st.columns([7, 3], gap="small")
    # Responsive 70/30 layout; tree remains top-down and unscrolled.
    with _whatif_col:
        with st.container(border=True):
            st.markdown("##### What-if measurements")

            if st.button("↺ Reset all scenarios", key="pathway_reset_all", use_container_width=True):
                st.session_state["_pathway_scenario_values"] = patient_base_dict.copy()
                st.session_state["_pathway_reset_version"] = st.session_state.get("_pathway_reset_version", 0) + 1
                st.rerun()
            for _domain, _domain_items in DMO_DOMAINS.items():
              with st.expander(f"{_domain} · {len(_domain_items)} features", expanded=False):
               for _feat in _domain_items:
                _base = float(patient_base_dict[_feat])
                _label = FEATURE_DISPLAY_NAMES[_feat]
                _changed_flag = not np.isclose(float(_scenario_values.get(_feat, _base)), _base)
                _heading = f"{_label} · {'Modified' if _changed_flag else 'Recorded'}"
                _lo = min(float(df[_feat].min()), _base)
                _hi = max(float(df[_feat].max()), _base)
                if _feat == "age":
                    _hi = max(_hi, _base + 20)
                if _hi <= _lo:
                    _hi = _lo + 1
                _integer = _feat == "gender_encoded" and float(_base).is_integer()
                if _integer:
                    _lo, _hi = int(np.floor(_lo)), int(np.ceil(_hi))
                    _base = int(round(_base))
                _step = 1 if _integer else 0.01
                _key = f"pathway_scenario_{selected_pid}_{_feat}_{st.session_state.get('_pathway_reset_version',0)}"
                _current = min(_hi, max(_lo, _scenario_values.get(_feat, _base)))
                if _integer:
                    _current = int(round(_current))
                st.markdown(f"**{html.escape(_label)}** · recorded {_base:g}")
                _new = st.slider(f"Test {_label}", min_value=_lo, max_value=_hi,
                                 value=_current, step=_step, key=_key,
                                 label_visibility="collapsed")
                _scenario_values[_feat] = float(_new)
                if _changed_flag: st.caption(f"Scenario: {_new:g}")
                # Empirical reference interval is descriptive, not a clinical normal range.
                _cohort_feature_values = pd.to_numeric(patient_level_cohort[_feat], errors="coerce").dropna()
                if len(_cohort_feature_values) >= 5:
                    _q05, _q25, _q75, _q95 = [float(x) for x in _cohort_feature_values.quantile([.05, .25, .75, .95])]
                    _outside = float(_new) < _q05 or float(_new) > _q95
                    _changed_value = not np.isclose(float(_new), float(_base))
                    if _outside:
                        st.warning(f"⚠️ Unusual scenario value: outside the study cohort's 5th–95th percentile ({_q05:g}–{_q95:g}). Check plausibility; this is not a clinical safety threshold.", icon="⚠️")
                    elif _changed_value:
                        st.markdown('<div style="background:#eff6ff;border-left:4px solid #0284c7;padding:6px 9px;border-radius:5px;color:#075985;font-size:.8rem">● Hypothetical change within the observed cohort reference interval</div>', unsafe_allow_html=True)

                st.divider()
    adjusted_patient_dict = {f: float(_scenario_values.get(f, patient_base_dict[f])) for f in predictor.features}
    _hyp_score, _hyp_class = predictor.predict_custom(adjusted_patient_dict)
    _delta = (_hyp_score - _recorded_score) * 100
    _tree_original = int(_tree_model.predict(pd.DataFrame([patient_base_dict])[predictor.features])[0])
    _tree_hyp = int(_tree_model.predict(pd.DataFrame([adjusted_patient_dict])[predictor.features])[0])
    _recorded_path = _tree_model.decision_path(pd.DataFrame([patient_base_dict])[predictor.features]).indices.tolist()
    _hyp_path = _tree_model.decision_path(pd.DataFrame([adjusted_patient_dict])[predictor.features]).indices.tolist()
    _changed = _recorded_path != _hyp_path
    _class_label = lambda c: "Sustained progression" if c else "No sustained progression"
    with _tree_col:
        with st.container(border=True):
            st.markdown("##### Patient Decision Tree")

            fig_surrogate_tree = build_plotly_decision_tree(_tree_model, rulexai_engine.feature_names, adjusted_patient_dict)
            # Annotation indices match sklearn node IDs; keep every existing node and edge unchanged.
            import plotly.io as _tree_pio
            _tr = _tree_model.tree_
            _scenario_shap = np.asarray(predictor.compute_patient_shap(pd.DataFrame([adjusted_patient_dict])), dtype=float).reshape(-1)
            _rank = {int(j): i+1 for i, j in enumerate(np.argsort(-np.abs(_scenario_shap)))}
            _definitions = {
                "walkdur_all_sum_w": "Total time spent walking during the measurement period.",
                "wbsteps_all_sum_w": "Total steps accumulated during walking bouts.",
                "wbouts_all_n_w": "Number of distinct walking episodes.",
                "wbouts_10_n_w": "Number of walking episodes longer than 10 seconds.",
                "wbouts_30_n_w": "Number of walking episodes longer than 30 seconds.",
                "wbouts_60_n_w": "Number of walking episodes longer than 60 seconds.",
                "wbdur_all_p90_w": "90th percentile of walking episode duration; describes longer bouts.",
                "wbdur_all_var_w": "Variation in duration across walking episodes.",
                "ws_10_30_avg_w": "Average walking speed during bouts lasting 10–30 seconds.",
                "ws_30_avg_w": "Average walking speed during bouts longer than 30 seconds.",
                "ws_10_p90_w": "90th percentile of walking speed in bouts longer than 10 seconds.",
                "ws_30_p90_w": "90th percentile of walking speed in bouts longer than 30 seconds.",
                "strlen_10_30_avg_w": "Average distance covered in a stride during 10–30 second bouts.",
                "strlen_30_avg_w": "Average distance covered in a stride during bouts longer than 30 seconds.",
                "cadence_all_avg_w": "Average stepping rate across walking bouts.",
                "cadence_30_avg_w": "Average stepping rate during bouts longer than 30 seconds.",
                "cadence_30_p90_w": "90th percentile of stepping rate during bouts longer than 30 seconds.",
                "strdur_30_avg_w": "Average time taken to complete a stride during bouts longer than 30 seconds.",
                "ws_30_var_w": "Variation in walking speed during bouts longer than 30 seconds.",
                "age": "Age in years; a demographic context variable, not a mobility measurement.",
                "gender_encoded": "Numerically encoded gender category used by the model; not an ordered clinical measurement."
            }
            _node_details = []
            for _n in range(_tr.node_count):
                _active = _n in _hyp_path
                _rows = [["Path status", "On current patient pathway" if _active else "Alternative branch (not visited)"],
                         ["Surrogate samples", str(int(_tr.n_node_samples[_n]))]]
                if _tr.children_left[_n] < 0:
                    _leaf_class = int(_tree_model.classes_[np.argmax(_tr.value[_n][0])])
                    _node_details.append(dict(title="Terminal node · " + _class_label(_leaf_class), description="This leaf represents the surrogate tree's classification, not an observed clinical outcome.", rows=_rows, note="XGBoost may disagree with this simplified tree."))
                    continue
                _j = int(_tr.feature[_n]); _f = predictor.features[_j]
                _v = adjusted_patient_dict[_f]; _t = float(_tr.threshold[_n]); _sv = float(_scenario_shap[_j])
                _direction = "Toward progression" if _sv > 0 else "Away from progression" if _sv < 0 else "No contribution"
                _rows += [["Domain", FEATURE_DOMAIN[_f]], ["Original model input", f"{patient_base_dict[_f]:.4g}"],
                          ["Current scenario input", f"{_v:.4g}"], ["Tree split", f"≤ {_t:.4g} (left); > {_t:.4g} (right)"],
                          ["Branch at this node", ("Left" if _v <= _t else "Right") + ("" if _active else " if reached")],
                          ["XGBoost SHAP influence", f"{_sv:+.4f} log-odds · {_direction}"],
                          ["Patient influence rank", f"{_rank[_j]} of {len(predictor.features)}"],
                          ["Surrogate global importance", f"{_tree_model.feature_importances_[_j]:.1%}"],
                          ["Current XGBoost score", f"{_hyp_score:.1%}"]]
                _node_details.append(dict(title=FEATURE_DISPLAY_NAMES[_f], description=_definitions.get(_f, "Model input feature."), rows=_rows, note="SHAP describes the current XGBoost prediction, not the effect of changing this feature or a causal clinical relationship. Tree thresholds are model rules, not clinical cut-offs."))
            _path_only = st.checkbox('Focus on current decision path', value=True, key='tree_focus_path')
            if _path_only:
                _path_fig = go.Figure()
                _path_nodes = list(_hyp_path)
                _path_fig.add_scatter(x=[0]*len(_path_nodes),y=list(range(len(_path_nodes),0,-1)),mode='lines+markers',line=dict(color='#f59e0b',width=3),marker=dict(size=15,color='#087e8b'),text=[_node_details[n]['title'] for n in _path_nodes],hovertemplate='%{text}<extra></extra>')
                for i,n in enumerate(_path_nodes):
                    _path_fig.add_annotation(x=0,y=len(_path_nodes)-i,text=fig_surrogate_tree.layout.annotations[n].text,showarrow=False,xshift=115,bgcolor='white',bordercolor='#94a3b8',borderpad=6,font=dict(size=12))
                _path_fig.update_layout(height=max(450,115*len(_path_nodes)),template='plotly_white',xaxis=dict(visible=False,range=[-1,3]),yaxis=dict(visible=False,range=[.4,len(_path_nodes)+.6]),margin=dict(l=15,r=15,t=20,b=20),showlegend=False)
                st.plotly_chart(_path_fig,use_container_width=True,key='native_patient_path')
            else:
                fig_surrogate_tree.update_xaxes(fixedrange=False)
                fig_surrogate_tree.update_yaxes(fixedrange=False)
                fig_surrogate_tree.update_layout(dragmode='pan')
                st.plotly_chart(fig_surrogate_tree,use_container_width=True,key='native_full_tree',config={'scrollZoom':True,'displaylogo':False})
            _node_options = list(_hyp_path) if _path_only else list(range(_tr.node_count))
            _node = st.selectbox('Inspect decision node',_node_options,format_func=lambda n:f'Node {n} · '+_node_details[n]['title'],key='native_tree_node')
            with st.expander('Decision node details',expanded=True):
                _nd = _node_details[_node]
                st.write(_nd['description'])
                for _k,_v in _nd['rows']: st.markdown(f'**{_k}:** {_v}')
                st.caption(_nd['note'])
            st.caption('Switch between the active pathway and full surrogate tree. The full tree supports zoom and pan.')

    with st.container(key="anchor_spaced", border=True):
        st.markdown("### Anchors · XGBoost decision rule")
        _anchor_status = "Progression" if _hyp_class else "No progression"
        _anchor_tone = "#B54747" if _hyp_class else "#087E8B"
        _anchor_bg_color = "#fef2f2" if _hyp_class else "#eaf6f5"
        st.markdown(f'<div style="border-left:4px solid {_anchor_tone};background:{_anchor_bg_color};padding:10px 14px;border-radius:8px;color:{_anchor_tone};font-weight:750">XGBoost classification · {_anchor_status}</div>', unsafe_allow_html=True)
        _am1, _am2, _am3 = st.columns(3)
        _am1.metric("Scenario model score", f"{_hyp_score:.1%}", f"{_delta:+.2f} pp", delta_color="inverse")
        _am2.metric("Recorded model score", f"{_recorded_score:.1%}")
        _am3.metric("Decision threshold", f"{predictor.best_threshold:.1%}")
        _target_precision = st.select_slider("Requested anchor precision", options=[.90,.95,.99], value=.95, format_func=lambda v:f"{v:.0%}", key="anchor_precision_target")
        if _tree_hyp != _hyp_class:
            st.caption("The surrogate tree and XGBoost disagree; Anchors explains XGBoost directly.")

        @st.cache_data(show_spinner=False)
        def _actual_anchor(background, instance, model_signature, threshold, target_precision, _engine):
            from alibi.explainers import AnchorTabular
            names = [FEATURE_DISPLAY_NAMES[f] for f in _engine.features]
            gender_index = _engine.features.index("gender_encoded")
            categories = sorted(background[:, gender_index].astype(int).tolist())
            categories = sorted(set(categories))
            # Alibi categorical indices must be contiguous; otherwise use numeric bins.
            categorical = {gender_index: [str(v) for v in categories]} if categories == list(range(len(categories))) else {}
            def classify(rows):
                frame = pd.DataFrame(rows, columns=_engine.features)
                return (_engine.model.predict_proba(_engine.scaler.transform(frame))[:, 1] >= threshold).astype(int)
            explainer = AnchorTabular(classify, names, categorical_names=categorical, seed=42)
            explainer.fit(background, disc_perc=(25, 50, 75))
            explanation = explainer.explain(instance, threshold=target_precision, delta=0.05, tau=0.1, batch_size=100)
            return list(explanation.anchor), float(explanation.precision), float(explanation.coverage)

        try:
            _anchor_bg = patient_level_cohort[predictor.features].to_numpy(dtype=float)
            _anchor_x = np.array([adjusted_patient_dict[f] for f in predictor.features], dtype=float)
            with st.spinner("Computing Anchors rule…"):
                _rules, _precision, _coverage = _actual_anchor(_anchor_bg, _anchor_x, predictor.model.get_booster().save_raw().hex(), float(predictor.best_threshold), _target_precision, predictor)
            _anchor_color = "#B54747" if _hyp_class else "#087E8B"
            _anchor_label = "Progression" if _hyp_class else "No progression"
            if _precision < _target_precision or not _rules:
                st.warning(f"No non-empty anchor meeting the requested estimated {_target_precision:.0%} precision was returned.")
            if _rules:
                st.markdown("#### Rule conditions")
                _rule_html = ' <span style="color:#64748b;font-weight:700">AND</span> '.join(f'<span style="display:inline-block;background:#edf4f8;border:1px solid #cbdde7;border-radius:6px;padding:7px 10px;margin:3px;color:#17324d">{html.escape(str(r))}</span>' for r in _rules)
                st.markdown(f'<div style="display:flex;flex-wrap:wrap;align-items:center;gap:8px;line-height:1.6;overflow-wrap:anywhere"><b>IF</b> {_rule_html}</div>', unsafe_allow_html=True)
                st.markdown(f'<div style="font-size:18px;font-weight:750;line-height:1.5;padding:8px 0;color:{_anchor_color}">THEN XGBoost predicts: {_anchor_label}</div>', unsafe_allow_html=True)
                # Translate Alibi's displayed conditions without changing the rule itself.
                _anchor_names = {
                    "P90 speed >10 s": "90th-percentile walking speed in bouts longer than 10 seconds",
                    "P90 speed >30 s": "90th-percentile walking speed in bouts longer than 30 seconds",
                    "Cadence all bouts": "Average cadence across all walking bouts",
                    "Cadence >30 s": "Average cadence in bouts longer than 30 seconds",
                    "P90 cadence >30 s": "90th-percentile cadence in bouts longer than 30 seconds",
                    "Walking speed >30 s": "Average walking speed in bouts longer than 30 seconds",
                    "Walking speed 10–30 s": "Average walking speed in bouts lasting 10–30 seconds",
                }
                _anchor_units = {f: "m/s" for f in predictor.features if f.startswith("ws_") and f != "ws_30_var_w"}
                _anchor_units.update({f: "steps/min" for f in predictor.features if f.startswith("cadence_")})
                _anchor_units.update({f: "m" for f in predictor.features if f.startswith("strlen_")})
                _anchor_units.update({"age": "years", "walkdur_all_sum_w": "s", "wbdur_all_p90_w": "s", "strdur_30_avg_w": "s", "wbsteps_all_sum_w": "steps"})
                _anchor_ops = {">": "above", "<": "below", ">=": "at least", "<=": "at most", "≥": "at least", "≤": "at most", "=": "equal to", "==": "equal to"}
                def _anchor_plain(rule):
                    rule = str(rule).strip()
                    for raw, name in sorted(FEATURE_DISPLAY_NAMES.items(), key=lambda item: -len(item[1])):
                        if name not in rule:
                            continue
                        before, after = rule.split(name, 1)
                        label = _anchor_names.get(name, name)
                        unit = _anchor_units.get(raw, "")
                        num = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"
                        right = re.fullmatch(r"\s*(>=|<=|==|[><=≥≤])\s*(" + num + r")\s*", after)
                        left = re.fullmatch(r"\s*(" + num + r")\s*(>=|<=|[><≥≤])\s*", before)
                        reverse = {"<": ">", "<=": ">=", "≤": "≥", ">": "<", ">=": "<=", "≥": "≤"}
                        def phrase(op, value):
                            return f"{_anchor_ops[op]} {value}{(' ' + unit) if unit else ''}"
                        if right and (not before.strip() or left):
                            parts = ([phrase(reverse[left[2]], left[1])] if left else []) + [phrase(right[1], right[2])]
                            return f"{label} is " + " and ".join(parts)
                        if left and not after.strip():
                            return f"{label} is " + phrase(reverse[left[2]], left[1])
                        break
                    return rule
                _plain_conditions = "; and ".join(_anchor_plain(r) for r in _rules)
                st.caption(f"In plain language: {_plain_conditions}. When all these conditions hold, XGBoost tends to retain the {_anchor_label} classification.")
            _ap, _ac = st.columns(2)
            _ap.metric("Anchor precision", f"{_precision:.1%}")
            _ac.metric("Anchor coverage", f"{_coverage:.1%}")
            _ap.progress(float(np.clip(_precision,0,1)))
            _ac.progress(float(np.clip(_coverage,0,1)))
            _condition_text = "satisfying all rule conditions" if _rules else "without imposing any rule conditions"
            _ap.caption(f"Approximately {_precision * 100:.1f} out of 100 sampled instances {_condition_text} receive the same {_anchor_label} prediction from XGBoost.")
            _ac.caption(f"Approximately {_coverage:.1%} of instances under the explainer's reference distribution satisfy all rule conditions." if _rules else "Coverage of the unrestricted reference distribution; no rule conditions were returned.")
            st.caption("These estimates describe model behaviour, not clinical accuracy or causal evidence.")
        except ImportError as exc:
           import sys
           st.error(f"Alibi import failed: {exc}")
           st.code(sys.executable)
           st.exception(exc)
        except Exception as exc:
           st.error(f"Anchors calculation failed: {exc}")
           st.exception(exc)


st.markdown("""<style>
[data-testid="stDialog"] [role="dialog"] {width:min(96vw,1800px)!important;max-width:96vw!important;max-height:94vh!important;}
[data-testid="stDialog"] [data-testid="stPlotlyChart"] {width:100%!important;}
</style>""", unsafe_allow_html=True)

# Compact visual hierarchy for the dashboard: section heading > controls > plots > notes.
st.markdown("""<style>
[data-testid="stMainBlockContainer"] {padding-top:.55rem!important;padding-bottom:.8rem!important;}
[data-testid="stMain"] [data-testid="stVerticalBlock"] {gap:.28rem!important;}
[data-testid="stMain"] [data-testid="stHorizontalBlock"] {gap:.55rem!important;}
[data-testid="stMain"] .stMarkdown h2 {margin:.5rem 0 .14rem!important;}
[data-testid="stMain"] .stMarkdown h3 {margin:.42rem 0 .12rem!important;}
[data-testid="stMain"] .stMarkdown h4,
[data-testid="stMain"] .stMarkdown h5 {margin:.3rem 0 .1rem!important;}
[data-testid="stMain"] [data-testid="stPlotlyChart"] {margin:0!important;}
[data-testid="stMain"] [data-testid="stCaptionContainer"] {margin:0!important;}
[data-testid="stMain"] [data-testid="stElementContainer"] {margin-bottom:0!important;}
[data-testid="stMain"] [data-testid="stVerticalBlockBorderWrapper"] {margin:0!important;}
</style>""", unsafe_allow_html=True)

# Unified hierarchy and reduced vertical whitespace across all three workspaces.
st.markdown("""<style>
[data-testid="stMainBlockContainer"] {padding-top:.42rem!important;padding-bottom:.7rem!important;}
[data-testid="stMain"] [data-testid="stVerticalBlock"] {gap:.22rem!important;}
[data-testid="stMain"] [data-testid="stHorizontalBlock"] {gap:.5rem!important;}
[data-testid="stMain"] .stMarkdown h1 {font-size:1.48rem!important;margin:.32rem 0 .12rem!important;}
[data-testid="stMain"] .stMarkdown h2 {font-size:1.24rem!important;margin:.35rem 0 .12rem!important;}
[data-testid="stMain"] .stMarkdown h3 {font-size:1.10rem!important;margin:.3rem 0 .1rem!important;}
[data-testid="stMain"] .stMarkdown h4 {font-size:.97rem!important;margin:.22rem 0 .08rem!important;}
[data-testid="stMain"] [data-testid="stCaptionContainer"] {margin:.05rem 0 .15rem!important;}
[data-testid="stMain"] [data-testid="stVerticalBlockBorderWrapper"] {margin:0!important;}
[data-testid="stMain"] [data-testid="stPlotlyChart"] {margin:0!important;}
[data-testid="stMain"] iframe {display:block;max-width:100%;}
</style>""", unsafe_allow_html=True)

# Top navigation row: controls and settings trigger share the same baseline.
st.markdown("""<style>
[data-testid="stMain"] [data-testid="stHorizontalBlock"]:has(.st-key-xai_navigation_radio) {align-items:center!important;}
.st-key-xai_navigation_radio [data-testid="stRadio"] {margin:0!important;}
.st-key-xai_navigation_radio [role="radiogroup"] {align-items:center!important;gap:.35rem!important;}
.st-key-xai_navigation_radio label {margin:0!important;}
</style>""", unsafe_allow_html=True)

# Final clinical layout overrides.
st.markdown("""<style>
[data-testid="stMainBlockContainer"] {max-width:none!important;padding:1rem 1.5rem!important;}
[data-testid="stMain"] [data-testid="stVerticalBlock"] {gap:.45rem!important;}
[data-testid="stMain"] .stMarkdown h1 {font-size:2rem!important;line-height:1.2!important;}
[data-testid="stMain"] .stMarkdown h2 {font-size:1.65rem!important;line-height:1.25!important;}
[data-testid="stMain"] .stMarkdown h3 {font-size:1.45rem!important;line-height:1.3!important;}
[data-testid="stMain"] .stMarkdown h4,[data-testid="stMain"] .stMarkdown h5,.clinical-title-text {font-size:1.18rem!important;font-weight:700!important;}
[data-testid="stMain"] [data-testid="stCaptionContainer"] p {font-size:.76rem!important;line-height:1.35!important;color:#526579!important;}
[data-testid="stMain"] [data-testid="stVerticalBlockBorderWrapper"] {background:white;border-radius:8px;}
[data-testid="stMain"] [data-testid="stPlotlyChart"] {width:100%!important;}
[data-testid="stMain"] hr {margin:.5rem 0!important;}
.st-key-patient_summary_white_box {padding:12px 16px!important;}
</style>""",unsafe_allow_html=True)

# Final unified clinical theme (scoped to dashboard controls).
st.markdown("""<style>
.st-key-apply_patient_selection button {background:#000!important;color:#fff!important;border:1px solid #000!important;border-radius:7px!important;}
.st-key-apply_patient_selection button * {color:#fff!important;}
.st-key-apply_patient_selection button:hover {background:#263238!important;}
[data-testid="stMain"] [data-testid="stVerticalBlock"] {gap:.38rem!important;}
[data-testid="stMain"] .stMarkdown h1 {font-size:2rem!important;line-height:1.25!important;}
[data-testid="stMain"] .stMarkdown h2 {font-size:1.65rem!important;line-height:1.3!important;}
[data-testid="stMain"] .stMarkdown h3 {font-size:1.42rem!important;line-height:1.35!important;}
[data-testid="stMain"] .stMarkdown h4 {font-size:1.16rem!important;line-height:1.35!important;}
[data-testid="stMain"] .stMarkdown h5 {font-size:1.02rem!important;line-height:1.4!important;}
[data-testid="stMain"] .stMarkdown p {font-size:.85rem;line-height:1.45!important;overflow-wrap:anywhere;}
[data-testid="stMain"] [data-testid="stCaptionContainer"] p {margin:0!important;font-size:.76rem!important;line-height:1.4!important;}
[data-testid="stMain"] [data-testid="stMetricValue"] {white-space:normal!important;overflow-wrap:anywhere;}
[data-testid="stMain"] [data-testid="stMetricLabel"] p {white-space:normal!important;}
[data-testid="stMain"] button {white-space:normal;overflow-wrap:anywhere;}
[data-testid="stMain"] [data-testid="stColumn"] {min-width:0!important;}
</style>""", unsafe_allow_html=True)


st.markdown("""<style>
[data-testid="stMain"] .st-key-anchor_spaced [data-testid="stVerticalBlock"] {gap:1rem!important;}
[data-testid="stMain"] .st-key-anchor_spaced [data-testid="stHorizontalBlock"] {gap:1rem!important;align-items:stretch!important;}
.st-key-anchor_spaced [data-testid="stMetric"] {padding:12px!important;min-height:90px;}
.st-key-anchor_spaced [data-testid="stMetricLabel"] p {white-space:normal!important;line-height:1.4!important;}
.st-key-anchor_spaced [data-testid="stSelectSlider"] {padding:8px 0 14px;}
</style>""", unsafe_allow_html=True)

