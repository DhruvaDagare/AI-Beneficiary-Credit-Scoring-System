"""
╔══════════════════════════════════════════════════════════════════════════╗
║   AI-Powered Direct Digital Lending System  —  Full Upgrade v2          ║
╠══════════════════════════════════════════════════════════════════════════╣
║  NEW FEATURES                                                            ║
║  ├─ 📊 Analytics Dashboard   — 4 charts from real dataset               ║
║  ├─ 🧠 AI Explainability     — per-prediction factor chart (+ SHAP)     ║
║  ├─ 📄 PDF Report Generator  — professional downloadable report         ║
║  ├─ 🔁 What-If Simulator     — live score changes with sliders          ║
║  └─ 🌐 Multi-language         — English / Hindi toggle                  ║
╠══════════════════════════════════════════════════════════════════════════╣
║  Models (unchanged)                                                      ║
║  ├─ repayment_risk_model.pkl  4 features                                 ║
║  │   loan_amount · loan_tenure · on_time_payment_ratio · num_past_loans  ║
║  └─ income_need_model.pkl     3 features                                 ║
║       avg_monthly_electricity_kwh · avg_mobile_recharge · util_delay     ║
╚══════════════════════════════════════════════════════════════════════════╝
"""

import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import joblib, os, io
from datetime import datetime

# ── Optional imports ────────────────────────────────────────────────────
try:
    from reportlab.lib.pagesizes import A4
    from reportlab.lib import colors as rlc
    from reportlab.platypus import (SimpleDocTemplate, Table, TableStyle,
                                    Paragraph, Spacer, HRFlowable)
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import cm
    REPORTLAB = True
except ImportError:
    REPORTLAB = False

try:
    import shap
    SHAP = True
except ImportError:
    SHAP = False

# ════════════════════════════════════════════════════════════════════════
# PAGE CONFIG
# ════════════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="AI Credit Scoring | DDL",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ════════════════════════════════════════════════════════════════════════
# CUSTOM CSS
# ════════════════════════════════════════════════════════════════════════
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=DM+Sans:opsz,wght@9..40,300;9..40,400;9..40,500&display=swap');

html, body, [class*="css"] { font-family:'DM Sans',sans-serif; background:#06090F; color:#DDE6F0; }
#MainMenu, footer, header { visibility:hidden; }
.block-container { padding:0 2.5rem 5rem; max-width:1000px; margin:0 auto; }
section[data-testid="stSidebar"] { display:none !important; }
div[data-testid="stAppViewContainer"] { background:#06090F; }

/* ── Banner ── */
.banner { background:linear-gradient(135deg,#080F1C 0%,#0A1F3D 60%,#080F1C 100%); border:1px solid #162640; border-radius:18px; padding:44px 52px 40px; margin:28px 0 0; position:relative; overflow:hidden; }
.banner::before { content:''; position:absolute; top:-80px; right:-60px; width:260px; height:260px; background:radial-gradient(circle,rgba(0,180,255,.12) 0%,transparent 70%); border-radius:50%; }
.banner::after  { content:''; position:absolute; bottom:-60px; left:20px; width:180px; height:180px; background:radial-gradient(circle,rgba(0,230,170,.08) 0%,transparent 70%); border-radius:50%; }
.banner-eyebrow { font-size:.72rem; letter-spacing:.18em; text-transform:uppercase; color:#2E7FB8; font-weight:600; margin:0 0 10px; }
.banner-title   { font-family:'Syne',sans-serif; font-size:2.4rem; font-weight:800; letter-spacing:-.025em; line-height:1.1; background:linear-gradient(100deg,#28C8FF,#00F0A8); -webkit-background-clip:text; -webkit-text-fill-color:transparent; margin:0 0 12px; }
.banner-desc    { font-size:.95rem; color:#6A8FAA; font-weight:300; max-width:580px; line-height:1.6; margin:0; }
.banner-badge   { position:absolute; top:28px; right:32px; background:rgba(0,180,255,.1); border:1px solid rgba(0,180,255,.25); border-radius:20px; padding:6px 14px; font-size:.72rem; color:#28C8FF; letter-spacing:.06em; font-weight:600; text-transform:uppercase; }

/* ── Progress steps ── */
.progress-wrap { display:flex; align-items:flex-start; justify-content:center; margin:28px 0 36px; }
.step-node { display:flex; flex-direction:column; align-items:center; flex:1; }
.step-ring { width:44px; height:44px; border-radius:50%; display:flex; align-items:center; justify-content:center; font-family:'Syne',sans-serif; font-weight:700; font-size:.82rem; z-index:2; transition:all .3s; }
.step-ring.done   { background:#28C8FF; color:#06090F; box-shadow:0 0 0 4px rgba(40,200,255,.15); }
.step-ring.active { background:#00F0A8; color:#06090F; box-shadow:0 0 0 6px rgba(0,240,168,.18),0 0 24px rgba(0,240,168,.3); }
.step-ring.todo   { background:#0D1D30; color:#2E5070; border:2px solid #162640; }
.step-tag { font-size:.6rem; margin-top:8px; text-align:center; white-space:nowrap; letter-spacing:.05em; font-weight:500; text-transform:uppercase; }
.step-tag.done   { color:#28C8FF; }
.step-tag.active { color:#00F0A8; }
.step-tag.todo   { color:#2E5070; }
.step-line { flex:1; height:2px; margin-top:21px; border-radius:2px; background:#162640; }
.step-line.done  { background:linear-gradient(90deg,#28C8FF,#00F0A8); }

/* ── Cards ── */
.card { background:#0B1422; border:1px solid #162640; border-radius:16px; padding:32px 36px 28px; margin-bottom:24px; }
.card-heading { font-family:'Syne',sans-serif; font-size:1.1rem; font-weight:700; color:#28C8FF; margin:0 0 24px; display:flex; align-items:center; gap:10px; }
.card-sub { font-size:.8rem; color:#3A6080; margin-left:auto; font-weight:400; }

/* ── Callouts ── */
.callout { border-radius:10px; padding:12px 18px; font-size:.82rem; margin-top:14px; line-height:1.5; }
.callout.info { background:#08192C; border:1px solid #162F4A; color:#6A9FBE; }
.callout.warn { background:#1C1006; border:1px solid #3A2000; color:#BF8A30; }
.callout.good { background:#06180E; border:1px solid #0A3A1C; color:#2AB870; }

/* ── Health pill ── */
.health-pill { display:inline-flex; align-items:center; gap:7px; border-radius:20px; padding:7px 16px; font-size:.82rem; font-weight:600; margin-top:14px; }
.health-pill.green  { background:rgba(0,200,118,.1); border:1px solid rgba(0,200,118,.3); color:#00C876; }
.health-pill.yellow { background:rgba(255,185,0,.1);  border:1px solid rgba(255,185,0,.3);  color:#FFB900; }
.health-pill.red    { background:rgba(255,50,80,.1);  border:1px solid rgba(255,50,80,.3);  color:#FF3250; }

/* ── Inputs ── */
div[data-testid="stNumberInput"] input { background:#08121E !important; border:1px solid #162640 !important; color:#DDE6F0 !important; border-radius:9px !important; }
label { color:#7A9BB5 !important; font-size:.84rem !important; }
div[data-testid="stSlider"] > div > div > div { background:linear-gradient(90deg,#28C8FF,#00F0A8) !important; }

/* ── Buttons ── */
div[data-testid="stButton"] > button { border-radius:10px !important; font-family:'Syne',sans-serif !important; font-weight:700 !important; font-size:.88rem !important; letter-spacing:.04em !important; border:none !important; padding:11px 32px !important; transition:all .2s !important; width:100% !important; background:linear-gradient(135deg,#1490CC,#0A6A98) !important; color:#fff !important; }
div[data-testid="stButton"] > button:hover { transform:translateY(-2px) !important; box-shadow:0 8px 28px rgba(20,144,204,.35) !important; }
div[data-testid="stDownloadButton"] > button { border-radius:10px !important; font-family:'Syne',sans-serif !important; font-weight:700 !important; font-size:.88rem !important; border:none !important; padding:11px 32px !important; width:100% !important; background:linear-gradient(135deg,#006B3C,#004A28) !important; color:#fff !important; }

/* ── Metrics ── */
.mrow { display:flex; gap:14px; flex-wrap:wrap; margin:26px 0 10px; }
.mbox { flex:1; min-width:150px; background:#0B1422; border:1px solid #162640; border-radius:13px; padding:20px 22px; text-align:center; }
.mval { font-family:'Syne',sans-serif; font-size:1.8rem; font-weight:800; background:linear-gradient(90deg,#28C8FF,#00F0A8); -webkit-background-clip:text; -webkit-text-fill-color:transparent; line-height:1; }
.mlbl { font-size:.68rem; color:#2E5070; margin-top:6px; text-transform:uppercase; letter-spacing:.1em; }
.mdelta { font-size:.72rem; margin-top:4px; font-weight:600; }

/* ── Result banners ── */
.res-box { border-radius:18px; padding:40px 44px 36px; text-align:center; margin-bottom:28px; }
.res-approved { background:linear-gradient(135deg,#031A0D,#062816); border:2px solid #00C876; }
.res-rejected { background:linear-gradient(135deg,#1A030C,#260610); border:2px solid #FF3250; }
.res-icon  { font-size:3.2rem; line-height:1; margin-bottom:12px; }
.res-title { font-family:'Syne',sans-serif; font-size:2.2rem; font-weight:800; margin:0 0 8px; }
.res-approved .res-title { color:#00C876; }
.res-rejected .res-title { color:#FF3250; }
.res-sub  { font-size:.9rem; color:#5A7A8A; max-width:440px; margin:0 auto; line-height:1.6; }
.res-rule { display:inline-block; margin-top:14px; background:rgba(255,50,80,.12); border:1px solid rgba(255,50,80,.3); border-radius:20px; padding:5px 16px; font-size:.75rem; color:#FF3250; font-weight:600; }

hr.sdiv { border:none; border-top:1px solid #162640; margin:28px 0; }
.status-chip { position:fixed; bottom:20px; right:24px; background:#0B1422; border:1px solid #162640; border-radius:20px; padding:6px 14px; font-size:.7rem; color:#2E5070; z-index:999; }
</style>
""", unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════════════════
# MULTI-LANGUAGE TRANSLATIONS
# ════════════════════════════════════════════════════════════════════════
LANG = {
    "en": {
        "eyebrow":       "Direct Digital Lending — AI Assessment",
        "title":         "AI-Powered Credit\nScoring System",
        "desc":          "Advanced dual-model evaluation of repayment risk and income profile. Transparent, fast, and data-driven loan decisions.",
        "nav_home":      "🏦 Assessment",
        "nav_analytics": "📊 Analytics",
        "nav_whatif":    "🔁 What-If",
        "lang_btn":      "🇮🇳 हिंदी में देखें",
        "steps":         ["Loan Details", "Borrower Profile", "Income Signals", "Review", "Decision"],
        "approved":      "Loan Approved",
        "rejected":      "Loan Rejected",
        "approved_sub":  "The AI assessment confirms this application meets all eligibility criteria. Both repayment risk and income profile are within acceptable thresholds.",
        "rejected_sub":  "The AI assessment indicates this application does not meet the eligibility threshold. Review the factor analysis below.",
        "next":          "Next →",
        "back":          "← Back",
        "submit":        "🔍 Run AI Analysis",
        "restart":       "🔄 New Assessment",
        "dl_pdf":        "📄 Download PDF Report",
        "go_whatif":     "🔁 Try What-If Simulator",
        "why_title":     "🧠 Why did the AI decide this?",
        "policy_title":  "🛡️ Hard Policy Rules",
        "analytics_h":   "📊 Loan Portfolio Analytics",
        "whatif_h":      "🔁 What-If Simulator",
        "whatif_sub":    "Adjust the sliders to see how changes to key inputs affect the loan decision in real time.",
    },
    "hi": {
        "eyebrow":       "डायरेक्ट डिजिटल लेंडिंग — AI मूल्यांकन",
        "title":         "AI-संचालित क्रेडिट\nस्कोरिंग सिस्टम",
        "desc":          "चुकौती जोखिम और आय प्रोफ़ाइल का उन्नत दोहरा-मॉडल मूल्यांकन। पारदर्शी और डेटा-आधारित ऋण निर्णय।",
        "nav_home":      "🏦 मूल्यांकन",
        "nav_analytics": "📊 विश्लेषण",
        "nav_whatif":    "🔁 क्या-अगर",
        "lang_btn":      "🇬🇧 Switch to English",
        "steps":         ["ऋण विवरण", "उधारकर्ता प्रोफ़ाइल", "आय संकेत", "समीक्षा", "निर्णय"],
        "approved":      "ऋण स्वीकृत",
        "rejected":      "ऋण अस्वीकृत",
        "approved_sub":  "AI मूल्यांकन के अनुसार यह आवेदन सभी पात्रता मानदंडों को पूरा करता है।",
        "rejected_sub":  "AI मूल्यांकन के अनुसार यह आवेदन वर्तमान में पात्रता सीमा को पूरा नहीं करता।",
        "next":          "अगला →",
        "back":          "← वापस",
        "submit":        "🔍 AI विश्लेषण करें",
        "restart":       "🔄 नया मूल्यांकन",
        "dl_pdf":        "📄 PDF रिपोर्ट डाउनलोड करें",
        "go_whatif":     "🔁 क्या-अगर सिम्युलेटर",
        "why_title":     "🧠 AI ने यह निर्णय क्यों लिया?",
        "policy_title":  "🛡️ अनिवार्य नीति नियम",
        "analytics_h":   "📊 ऋण पोर्टफोलियो विश्लेषण",
        "whatif_h":      "🔁 क्या-अगर सिम्युलेटर",
        "whatif_sub":    "स्लाइडर समायोजित करें और देखें कि बदलाव से ऋण निर्णय कैसे बदलता है।",
    }
}

def t(key):
    return LANG[st.session_state.get("lang", "en")].get(key, key)


# ════════════════════════════════════════════════════════════════════════
# SESSION STATE
# ════════════════════════════════════════════════════════════════════════
_DEFAULTS = dict(
    page="home", lang="en", step=1,
    loan_amount=150_000, loan_tenure=24,
    num_past_loans=1, on_time_ratio=0.8,
    late_payments=1, days_past_due=5, repeat_borrower=0,
    electricity=120, mobile=300, utility_delay=2,
    household_size=4, assets=3, govt_scheme=0,
    done=False, R_score=None, I_score=None, composite=None,
    approved=None, hard_reject=False, reject_reason="", income_class=None,
)
for k, v in _DEFAULTS.items():
    if k not in st.session_state:
        st.session_state[k] = v


# ════════════════════════════════════════════════════════════════════════
# MODEL LOADING
# ════════════════════════════════════════════════════════════════════════
@st.cache_resource(show_spinner=False)
def load_models():
    candidates = [
        ("models/repayment_risk_model.pkl", "models/income_need_model.pkl"),
        ("repayment_risk_model.pkl",         "income_need_model.pkl"),
    ]
    for rp, ip in candidates:
        if os.path.exists(rp) and os.path.exists(ip):
            return joblib.load(rp), joblib.load(ip), True
    return None, None, False

repayment_model, income_model, models_loaded = load_models()

# Real feature importances from training:
# R-model: [loan_amount=0.370, loan_tenure=0.237, on_time_ratio=0.276, num_past_loans=0.116]
# I-model: [electricity=0.406, mobile=0.429, utility_delay=0.164]
R_FI = np.array([0.370, 0.237, 0.276, 0.116])
I_FI = np.array([0.406, 0.429, 0.164])


# ════════════════════════════════════════════════════════════════════════
# CORE SCORING ENGINE  (reusable by both main flow and What-If)
# ════════════════════════════════════════════════════════════════════════
def compute_scores(loan_amount, loan_tenure, on_time_ratio, num_past_loans,
                   electricity, mobile, utility_delay):
    """Returns (R_score, I_score, composite, income_class, default_prob)"""
    X_r = np.array([[loan_amount, loan_tenure, on_time_ratio, num_past_loans]])
    X_i = np.array([[electricity, mobile, utility_delay]])

    if models_loaded:
        default_prob = float(repayment_model.predict_proba(X_r)[0][1])
        income_class = int(income_model.predict(X_i)[0])
    else:
        default_prob = float(np.clip(0.3 - (on_time_ratio - 0.5) * 0.4 + (num_past_loans / 10) * 0.1, 0.05, 0.95))
        s_i = electricity / 400 * 2 + mobile / 600 * 2 - utility_delay / 15
        income_class = 0 if s_i > 2.5 else (1 if s_i > 1.5 else 2)

    R_score  = round((1 - default_prob) * 100, 2)
    I_score  = {0: 80, 1: 50, 2: 20}[income_class]
    composite = round(0.6 * R_score + 0.4 * I_score, 2)
    return R_score, I_score, composite, income_class, default_prob


def check_hard_rules(on_time_ratio, num_past_loans, electricity, mobile):
    """Returns (hard_reject: bool, reason: str)"""
    if on_time_ratio < 0.3:
        return True, "On-time payment ratio below 30% minimum threshold"
    if num_past_loans >= 5 and on_time_ratio < 0.5:
        return True, "5+ previous loans with less than 50% on-time payment rate"
    if electricity > 350 and mobile > 800:
        return True, "High utility consumption pattern (Elec > 350 kWh + Mobile > ₹800)"
    return False, ""


def run_prediction():
    s = st.session_state
    R, I, comp, ic, _ = compute_scores(
        s.loan_amount, s.loan_tenure, s.on_time_ratio, s.num_past_loans,
        s.electricity, s.mobile, s.utility_delay)
    hard_reject, reason = check_hard_rules(s.on_time_ratio, s.num_past_loans, s.electricity, s.mobile)
    st.session_state.update(dict(
        R_score=R, I_score=I, composite=comp, income_class=ic,
        approved=(not hard_reject) and (comp >= 50),
        hard_reject=hard_reject, reject_reason=reason, done=True,
    ))


# ════════════════════════════════════════════════════════════════════════
# AI EXPLAINABILITY  (uses SHAP if installed, otherwise smart heuristic)
# ════════════════════════════════════════════════════════════════════════
def get_feature_contributions(s):
    """
    Returns list of (feature_name, contribution_value) sorted by |impact|.
    Positive = helped approval, Negative = hurt approval.
    """
    X_r = np.array([[s.loan_amount, s.loan_tenure, s.on_time_ratio, s.num_past_loans]])
    X_i = np.array([[s.electricity, s.mobile, s.utility_delay]])

    # ── Try SHAP first ──
    if SHAP and models_loaded:
        try:
            exp_r = shap.TreeExplainer(repayment_model)
            sv_r  = exp_r.shap_values(X_r)
            # sv_r[1] = contributions toward default (class 1); negate → toward non-default
            c_r = (-sv_r[1][0] * 100).tolist()

            exp_i = shap.TreeExplainer(income_model)
            sv_i  = exp_i.shap_values(X_i)
            # class 0 = low need = best I_score; contributions toward class 0
            c_i = (sv_i[0][0] * 30).tolist()

            r_pairs = list(zip(["Loan Amount", "Loan Tenure", "On-Time Ratio", "Past Loans Count"], c_r))
            i_pairs = list(zip(["Electricity Usage", "Mobile Recharge", "Utility Payment Delay"], c_i))
            all_pairs = sorted(r_pairs + i_pairs, key=lambda x: abs(x[1]), reverse=True)
            return all_pairs, "Powered by SHAP TreeExplainer"
        except Exception:
            pass

    # ── Heuristic fallback (always works, uses real feature importances) ──
    # Direction: how much does this value push toward approval?
    la_norm  = -(s.loan_amount - 10_000) / (500_000 - 10_000) * 2    # more loan = more risk
    lt_norm  = (s.loan_tenure - 6) / (48 - 6) * 0.6                  # longer = slight positive
    otr_norm = (s.on_time_ratio - 0.5) * 2                            # 0.5 neutral
    npl_norm = -(s.num_past_loans / 6)                                 # more prior loans = risk
    el_norm  = (s.electricity - 50) / (400 - 50)                      # higher usage = lower need
    mob_norm = (s.mobile - 100) / (600 - 100)                         # higher = lower need
    ud_norm  = -(s.utility_delay / 15)                                 # delay = bad

    r_norms = [la_norm, lt_norm, otr_norm, npl_norm]
    i_norms = [el_norm, mob_norm, ud_norm]

    r_pairs = [(name, float(R_FI[i] * r_norms[i] * 30))
               for i, name in enumerate(["Loan Amount", "Loan Tenure", "On-Time Payment Ratio", "Past Loans Count"])]
    i_pairs = [(name, float(I_FI[i] * i_norms[i] * 30))
               for i, name in enumerate(["Electricity Usage", "Mobile Recharge", "Utility Payment Delay"])]
    all_pairs = sorted(r_pairs + i_pairs, key=lambda x: abs(x[1]), reverse=True)
    return all_pairs, "AI Feature Attribution (install shap for exact values)"


# ════════════════════════════════════════════════════════════════════════
# PDF REPORT GENERATOR
# ════════════════════════════════════════════════════════════════════════
def generate_pdf(s) -> bytes:
    if not REPORTLAB:
        return b""

    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4,
                            leftMargin=2*cm, rightMargin=2*cm,
                            topMargin=2*cm, bottomMargin=2*cm)
    styles = getSampleStyleSheet()

    # Custom styles
    H1  = ParagraphStyle("H1",  parent=styles["Title"],   fontSize=20, fontName="Helvetica-Bold",
                          textColor=rlc.HexColor("#0A2540"), spaceAfter=4)
    H2  = ParagraphStyle("H2",  parent=styles["Heading2"], fontSize=11, fontName="Helvetica-Bold",
                          textColor=rlc.HexColor("#0A2540"), spaceBefore=16, spaceAfter=6)
    SUB = ParagraphStyle("SUB", parent=styles["Normal"],   fontSize=9,
                          textColor=rlc.HexColor("#4A6A8A"), spaceAfter=12)
    FTR = ParagraphStyle("FTR", parent=styles["Normal"],   fontSize=7.5,
                          textColor=rlc.HexColor("#999999"))

    dec_color = rlc.HexColor("#006B3C") if s.approved else rlc.HexColor("#8B0000")
    dec_bg    = rlc.HexColor("#E8F5E9") if s.approved else rlc.HexColor("#FFEBEE")
    dec_text  = "LOAN APPROVED - ELIGIBLE" if s.approved else "LOAN REJECTED - NOT ELIGIBLE"

    elems = []

    # ── Header ──
    elems.append(Paragraph("Direct Digital Lending System", H1))
    elems.append(Paragraph("AI-Powered Credit Assessment Report", SUB))
    elems.append(Paragraph(
        f"Generated: {datetime.now().strftime('%d %B %Y  %I:%M %p')}   |   "
        f"Ref: DDL-{datetime.now().strftime('%Y%m%d%H%M')}",
        ParagraphStyle("meta", parent=styles["Normal"], fontSize=8, textColor=rlc.HexColor("#7A9BB5"))))
    elems.append(HRFlowable(width="100%", thickness=1, color=rlc.HexColor("#D0DCE8"), spaceAfter=14))

    # ── Decision box ──
    dec_style = ParagraphStyle("dec", parent=styles["Normal"], fontSize=14,
                                fontName="Helvetica-Bold", textColor=dec_color, alignment=1)
    elems.append(Table([[Paragraph(dec_text, dec_style)]], colWidths=["100%"],
                        style=TableStyle([
                            ("BACKGROUND",   (0,0), (-1,-1), dec_bg),
                            ("TOPPADDING",   (0,0), (-1,-1), 14),
                            ("BOTTOMPADDING",(0,0), (-1,-1), 14),
                            ("ALIGN",        (0,0), (-1,-1), "CENTER"),
                        ])))
    elems.append(Spacer(1, 14))

    # ── Score summary table ──
    elems.append(Paragraph("Score Summary", H2))
    inc_lbl = {0: "Low Need", 1: "Moderate Need", 2: "High Need"}.get(s.income_class, "—")
    score_data = [
        ["Metric", "Value", "Weight", "Weighted Score"],
        ["Repayment Score (R)",   f"{s.R_score:.1f} / 100",  "60%", f"{s.R_score * 0.6:.1f}"],
        ["Income Need Score (I)", f"{s.I_score} / 100",       "40%", f"{s.I_score * 0.4:.1f}"],
        ["Composite Score",       f"{s.composite:.1f} / 100", "—",   "Threshold: 50"],
        ["Income Category",       inc_lbl,                    "—",   "—"],
    ]
    score_table = Table(score_data, colWidths=[5.5*cm, 3.5*cm, 2.5*cm, 4.5*cm])
    score_table.setStyle(TableStyle([
        ("BACKGROUND",    (0,0), (-1,0),  rlc.HexColor("#0A2540")),
        ("TEXTCOLOR",     (0,0), (-1,0),  rlc.white),
        ("FONTNAME",      (0,0), (-1,0),  "Helvetica-Bold"),
        ("FONTSIZE",      (0,0), (-1,-1), 9),
        ("ROWBACKGROUNDS",(0,1), (-1,-1), [rlc.white, rlc.HexColor("#F5F8FC")]),
        ("GRID",          (0,0), (-1,-1), 0.5, rlc.HexColor("#D0DCE8")),
        ("TOPPADDING",    (0,0), (-1,-1), 7),
        ("BOTTOMPADDING", (0,0), (-1,-1), 7),
        ("LEFTPADDING",   (0,0), (-1,-1), 8),
        ("ALIGN",         (1,0), (-1,-1), "CENTER"),
    ]))
    elems.append(score_table)

    # ── Application details ──
    elems.append(Paragraph("Application Details", H2))
    detail_data = [
        ["Parameter", "Value", "Parameter", "Value"],
        ["Loan Amount",        f"Rs.{s.loan_amount:,}",     "Loan Tenure",      f"{s.loan_tenure} months"],
        ["Previous Loans",     str(s.num_past_loans),       "On-Time Ratio",    f"{s.on_time_ratio:.0%}"],
        ["Late Payments",      str(s.late_payments),        "Days Past Due",    str(s.days_past_due)],
        ["Electricity (kWh)",  str(s.electricity),          "Mobile Recharge",  f"Rs.{s.mobile}"],
        ["Utility Delay (d)",  str(s.utility_delay),        "Household Size",   str(s.household_size)],
        ["Asset Score",        str(s.assets),               "Govt Scheme",      "Yes" if s.govt_scheme else "No"],
    ]
    detail_table = Table(detail_data, colWidths=[4.5*cm, 3.5*cm, 4.5*cm, 3.5*cm])
    detail_table.setStyle(TableStyle([
        ("BACKGROUND",    (0,0), (-1,0),  rlc.HexColor("#0A2540")),
        ("TEXTCOLOR",     (0,0), (-1,0),  rlc.white),
        ("FONTNAME",      (0,0), (-1,0),  "Helvetica-Bold"),
        ("FONTNAME",      (0,1), (0,-1),  "Helvetica-Bold"),
        ("FONTNAME",      (2,1), (2,-1),  "Helvetica-Bold"),
        ("FONTSIZE",      (0,0), (-1,-1), 9),
        ("ROWBACKGROUNDS",(0,1), (-1,-1), [rlc.white, rlc.HexColor("#F5F8FC")]),
        ("GRID",          (0,0), (-1,-1), 0.5, rlc.HexColor("#D0DCE8")),
        ("TOPPADDING",    (0,0), (-1,-1), 7),
        ("BOTTOMPADDING", (0,0), (-1,-1), 7),
        ("LEFTPADDING",   (0,0), (-1,-1), 8),
    ]))
    elems.append(detail_table)

    # ── Policy rules ──
    elems.append(Paragraph("Hard Policy Rules Checklist", H2))
    rules_check = [
        ("On-time payment ratio >= 30%",
         s.on_time_ratio >= 0.3,
         f"Current: {s.on_time_ratio:.0%}"),
        ("If 5+ previous loans, on-time ratio >= 50%",
         not (s.num_past_loans >= 5 and s.on_time_ratio < 0.5),
         f"Loans: {s.num_past_loans}  |  Ratio: {s.on_time_ratio:.0%}"),
        ("Not (Electricity > 350 kWh AND Mobile > Rs.800)",
         not (s.electricity > 350 and s.mobile > 800),
         f"Elec: {s.electricity} kWh  |  Mobile: Rs.{s.mobile}"),
    ]
    pol_data = [["Rule", "Status", "Detail"]] + [
        [r, "PASS" if p else "FAIL", d] for r, p, d in rules_check]
    pol_table = Table(pol_data, colWidths=[7.5*cm, 2*cm, 6.5*cm])
    pol_table.setStyle(TableStyle([
        ("BACKGROUND",    (0,0), (-1,0),  rlc.HexColor("#0A2540")),
        ("TEXTCOLOR",     (0,0), (-1,0),  rlc.white),
        ("FONTNAME",      (0,0), (-1,0),  "Helvetica-Bold"),
        ("FONTSIZE",      (0,0), (-1,-1), 9),
        ("ROWBACKGROUNDS",(0,1), (-1,-1), [rlc.white, rlc.HexColor("#F5F8FC")]),
        ("GRID",          (0,0), (-1,-1), 0.5, rlc.HexColor("#D0DCE8")),
        ("TOPPADDING",    (0,0), (-1,-1), 7),
        ("BOTTOMPADDING", (0,0), (-1,-1), 7),
        ("LEFTPADDING",   (0,0), (-1,-1), 8),
        ("ALIGN",         (1,0), (1,-1),  "CENTER"),
        *[("TEXTCOLOR", (1, i+1), (1, i+1),
           rlc.HexColor("#006B3C") if rules_check[i][1] else rlc.HexColor("#8B0000"))
          for i in range(3)],
        *[("FONTNAME", (1, i+1), (1, i+1), "Helvetica-Bold") for i in range(3)],
    ]))
    elems.append(pol_table)

    # ── Footer ──
    elems.append(Spacer(1, 20))
    elems.append(HRFlowable(width="100%", thickness=0.5, color=rlc.HexColor("#D0DCE8"), spaceAfter=8))
    elems.append(Paragraph(
        "This report is generated by an AI system for informational purposes only. "
        "Final lending decisions are subject to human review and applicable institutional policies.",
        FTR))

    doc.build(elems)
    return buf.getvalue()


# ════════════════════════════════════════════════════════════════════════
# SHARED UI COMPONENTS
# ════════════════════════════════════════════════════════════════════════
def render_banner():
    badge = "🟢 ML Models Active" if models_loaded else "🟡 Heuristic Mode"
    title_html = t("title").replace("\n", "<br>")
    st.markdown(f"""
    <div class="banner">
        <div class="banner-badge">{badge}</div>
        <p class="banner-eyebrow">{t("eyebrow")}</p>
        <h1 class="banner-title">{title_html}</h1>
        <p class="banner-desc">{t("desc")}</p>
    </div>""", unsafe_allow_html=True)


def render_navbar():
    nav_items = [
        ("home",      t("nav_home")),
        ("analytics", t("nav_analytics")),
        ("whatif",    t("nav_whatif")),
    ]
    cur = st.session_state.page
    c1, c2, c3, _, c_lang = st.columns([2, 2, 2, 2, 2])
    for col, (pg, label) in zip([c1, c2, c3], nav_items):
        with col:
            marker = "▶ " if cur == pg else ""
            if st.button(f"{marker}{label}", key=f"nav_{pg}"):
                st.session_state.page = pg
                st.rerun()
    with c_lang:
        if st.button(t("lang_btn"), key="lang_toggle"):
            st.session_state.lang = "hi" if st.session_state.lang == "en" else "en"
            st.rerun()


def render_steps(current):
    steps = t("steps")
    html = '<div class="progress-wrap">'
    for i, label in enumerate(steps, 1):
        cls = "done" if i < current else ("active" if i == current else "todo")
        icon = "✓" if i < current else str(i)
        html += (f'<div class="step-node">'
                 f'<div class="step-ring {cls}">{icon}</div>'
                 f'<div class="step-tag {cls}">{label}</div>'
                 f'</div>')
        if i < len(steps):
            html += f'<div class="step-line {"done" if i < current else ""}"></div>'
    st.markdown(html + "</div>", unsafe_allow_html=True)


def nav_buttons(prev=True, submit=False):
    cols = st.columns([1, 2, 1])
    if prev:
        with cols[0]:
            if st.button(t("back"), key=f"back_{st.session_state.step}"):
                st.session_state.step -= 1
                st.rerun()
    with cols[2]:
        if submit:
            if st.button(t("submit"), key="submit_btn"):
                run_prediction()
                st.session_state.step = 5
                st.rerun()
        else:
            if st.button(t("next"), key=f"fwd_{st.session_state.step}"):
                st.session_state.step += 1
                st.rerun()


def make_gauge(value, title, color):
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=value,
        number={"font": {"size": 30, "color": "#DDE6F0", "family": "Syne, sans-serif"}},
        title={"text": title, "font": {"size": 12, "color": "#6A8FAA", "family": "DM Sans, sans-serif"}},
        gauge={
            "axis": {"range": [0, 100], "tickcolor": "#162640",
                     "tickfont": {"color": "#2E5070", "size": 9}},
            "bar": {"color": color, "thickness": 0.22},
            "bgcolor": "#0B1422", "borderwidth": 0,
            "steps": [
                {"range": [0,  40], "color": "#12060C"},
                {"range": [40, 65], "color": "#0A1220"},
                {"range": [65,100], "color": "#061412"},
            ],
            "threshold": {"line": {"color": "#28C8FF", "width": 3},
                          "thickness": 0.75, "value": 50},
        }
    ))
    fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font_color="#DDE6F0", height=220,
                      margin=dict(l=16, r=16, t=44, b=10))
    return fig


# ════════════════════════════════════════════════════════════════════════
# STEP 1 — LOAN DETAILS
# ════════════════════════════════════════════════════════════════════════
def step1():
    st.markdown('<div class="card"><div class="card-heading">💳 Loan Details'
                '<span class="card-sub">Step 1 of 4</span></div>', unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1:
        st.session_state.loan_amount = st.number_input(
            "Requested Loan Amount (₹)" if st.session_state.lang == "en" else "अनुरोधित ऋण राशि (₹)",
            min_value=10_000, max_value=5_000_000,
            value=st.session_state.loan_amount, step=10_000)
    with c2:
        st.session_state.loan_tenure = st.slider(
            "Loan Tenure (months)" if st.session_state.lang == "en" else "ऋण अवधि (महीने)",
            6, 48, st.session_state.loan_tenure, 3)

    P, n, r = st.session_state.loan_amount, st.session_state.loan_tenure, 12 / 1200
    emi = P * r / (1 - (1 + r) ** (-n)) if n > 0 else 0
    st.markdown(f"""
    <div style="display:flex;gap:28px;background:#08121E;border:1px solid #162640;
                border-radius:11px;padding:14px 20px;margin-top:14px;">
        <div><div style="font-size:.68rem;color:#2E5070;text-transform:uppercase;letter-spacing:.1em">
             Monthly EMI (12% p.a.)</div>
             <div style="font-family:'Syne',sans-serif;font-size:1.4rem;font-weight:800;color:#00F0A8">
             ₹{emi:,.0f}</div></div>
        <div><div style="font-size:.68rem;color:#2E5070;text-transform:uppercase;letter-spacing:.1em">
             Total Repayment</div>
             <div style="font-family:'Syne',sans-serif;font-size:1.4rem;font-weight:800;color:#28C8FF">
             ₹{emi*n:,.0f}</div></div>
        <div><div style="font-size:.68rem;color:#2E5070;text-transform:uppercase;letter-spacing:.1em">
             Tenure</div>
             <div style="font-family:'Syne',sans-serif;font-size:1.4rem;font-weight:800;color:#DDE6F0">
             {n} mo</div></div>
    </div>
    <div class="callout info">ℹ️ EMI is indicative at 12% p.a. The AI model evaluates risk independently.</div>
    """, unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)
    nav_buttons(prev=False)


# ════════════════════════════════════════════════════════════════════════
# STEP 2 — BORROWER PROFILE
# ════════════════════════════════════════════════════════════════════════
def step2():
    st.markdown('<div class="card"><div class="card-heading">👤 Borrower Credit Profile'
                '<span class="card-sub">Step 2 of 4</span></div>', unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1:
        st.session_state.num_past_loans = st.number_input("Number of Previous Loans", 0, 10, st.session_state.num_past_loans)
        st.session_state.late_payments  = st.number_input("Total Late Payments", 0, 20, st.session_state.late_payments)
        st.session_state.days_past_due  = st.number_input("Average Days Past Due", 0, 90, st.session_state.days_past_due)
    with c2:
        st.session_state.on_time_ratio   = st.slider("On-Time Payment Ratio  (0=never · 1=always)",
                                                       0.0, 1.0, st.session_state.on_time_ratio, 0.05)
        st.session_state.repeat_borrower = st.selectbox("Repeat Borrower?", [0, 1],
            format_func=lambda x: ("No — First-time" if x == 0 else "Yes — Returning"),
            index=st.session_state.repeat_borrower)

    otr, npl = st.session_state.on_time_ratio, st.session_state.num_past_loans
    if otr < 0.3:
        st.markdown('<div class="callout warn">⚠️ On-time ratio < 30% triggers automatic policy rejection.</div>', unsafe_allow_html=True)
    elif npl >= 5 and otr < 0.5:
        st.markdown('<div class="callout warn">⚠️ 5+ prior loans with < 50% on-time rate triggers policy rejection.</div>', unsafe_allow_html=True)
    else:
        cls = "green" if otr >= 0.7 else ("yellow" if otr >= 0.5 else "red")
        lbl = "✓ Strong" if otr >= 0.7 else ("⚡ Moderate" if otr >= 0.5 else "✗ Weak")
        st.markdown(f'<div class="health-pill {cls}">{lbl} repayment history — {otr:.0%} on-time</div>', unsafe_allow_html=True)
    st.markdown('<p style="font-size:.74rem;color:#2E5070;margin-top:16px">🔒 <b>Repayment Model uses:</b> loan_amount · loan_tenure · on_time_ratio · num_past_loans</p>', unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)
    nav_buttons()


# ════════════════════════════════════════════════════════════════════════
# STEP 3 — INCOME SIGNALS
# ════════════════════════════════════════════════════════════════════════
def step3():
    st.markdown('<div class="card"><div class="card-heading">📱 Income & Lifestyle Signals'
                '<span class="card-sub">Step 3 of 4</span></div>', unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1:
        st.session_state.electricity   = st.number_input("Monthly Electricity Consumption (kWh)", 30, 500, st.session_state.electricity)
        st.session_state.mobile        = st.number_input("Monthly Mobile Recharge Amount (₹)", 100, 2000, st.session_state.mobile)
        st.session_state.utility_delay = st.slider("Avg Utility Payment Delay (days)", 0, 15, st.session_state.utility_delay)
    with c2:
        st.session_state.household_size = st.number_input("Household Size (members)", 1, 15, st.session_state.household_size)
        st.session_state.assets         = st.slider("Asset Ownership Score (0–10)", 0, 10, st.session_state.assets)
        st.session_state.govt_scheme    = st.selectbox("Govt Scheme Beneficiary?", [0, 1],
            format_func=lambda x: "No" if x == 0 else "Yes", index=st.session_state.govt_scheme)

    if st.session_state.electricity > 350 and st.session_state.mobile > 800:
        st.markdown('<div class="callout warn">⚠️ High electricity (>350 kWh) + high mobile recharge (>₹800) triggers policy rejection.</div>', unsafe_allow_html=True)
    else:
        st.markdown('<div class="callout info">ℹ️ These alternative-data signals are used by the Income Need Model to estimate household income category.</div>', unsafe_allow_html=True)
    st.markdown('<p style="font-size:.74rem;color:#2E5070;margin-top:16px">🔒 <b>Income Model uses:</b> avg_monthly_electricity_kwh · avg_mobile_recharge · utility_payment_delay</p>', unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)
    nav_buttons()


# ════════════════════════════════════════════════════════════════════════
# STEP 4 — REVIEW
# ════════════════════════════════════════════════════════════════════════
def step4():
    s = st.session_state
    st.markdown('<div class="card"><div class="card-heading">📋 Review Application'
                '<span class="card-sub">Verify before submitting</span></div>', unsafe_allow_html=True)
    fields = [
        ("Loan Amount", f"₹{s.loan_amount:,}"),   ("Loan Tenure",   f"{s.loan_tenure} mo"),
        ("Previous Loans", s.num_past_loans),       ("On-Time Ratio", f"{s.on_time_ratio:.0%}"),
        ("Late Payments",  s.late_payments),        ("Days Past Due", s.days_past_due),
        ("Electricity",    f"{s.electricity} kWh"), ("Mobile Recharge", f"₹{s.mobile}"),
        ("Utility Delay",  f"{s.utility_delay}d"),  ("Household Size", s.household_size),
        ("Asset Score",    s.assets),               ("Govt Scheme",  "Yes" if s.govt_scheme else "No"),
    ]
    cols = st.columns(3)
    for idx, (lbl, val) in enumerate(fields):
        with cols[idx % 3]:
            st.markdown(f"""<div style="background:#08121E;border:1px solid #162640;border-radius:9px;
                padding:12px 14px;margin-bottom:10px;">
                <div style="font-size:.66rem;color:#2E5070;text-transform:uppercase;letter-spacing:.08em;margin-bottom:4px">{lbl}</div>
                <div style="font-family:'Syne',sans-serif;font-weight:700;font-size:.96rem;color:#DDE6F0">{val}</div>
            </div>""", unsafe_allow_html=True)

    warns = []
    if s.on_time_ratio < 0.3:                                    warns.append("On-time ratio < 30%")
    if s.num_past_loans >= 5 and s.on_time_ratio < 0.5:          warns.append("5+ loans with ratio < 50%")
    if s.electricity > 350 and s.mobile > 800:                   warns.append("High utility combo")
    if warns:
        for w in warns: st.markdown(f'<div class="callout warn">⚠️ Policy violation: {w}</div>', unsafe_allow_html=True)
    else:
        st.markdown('<div class="callout good">✓ No policy violations detected. Ready for AI analysis.</div>', unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)
    nav_buttons(submit=True)


# ════════════════════════════════════════════════════════════════════════
# STEP 5 — RESULT DASHBOARD
# ════════════════════════════════════════════════════════════════════════
def step5():
    s = st.session_state

    # ── Decision banner ──────────────────────────────────────────────
    if s.approved:
        st.markdown(f"""<div class="res-box res-approved">
            <div class="res-icon">✅</div>
            <div class="res-title">{t("approved")}</div>
            <div class="res-sub">{t("approved_sub")}</div>
        </div>""", unsafe_allow_html=True)
    else:
        rule_html = f'<div class="res-rule" style="margin-top:14px">📋 {s.reject_reason}</div>' if s.hard_reject else ""
        st.markdown(f"""<div class="res-box res-rejected">
            <div class="res-icon">❌</div>
            <div class="res-title">{t("rejected")}</div>
            <div class="res-sub">{t("rejected_sub")}</div>
            {rule_html}
        </div>""", unsafe_allow_html=True)

    # ── Metric row ───────────────────────────────────────────────────
    sc = "#00C876" if s.approved else "#FF3250"
    status_txt = "APPROVED" if s.approved else "REJECTED"
    st.markdown(f"""<div class="mrow">
        <div class="mbox"><div class="mval">{s.R_score:.1f}</div><div class="mlbl">Repayment Score (R)</div></div>
        <div class="mbox"><div class="mval">{s.I_score}</div><div class="mlbl">Income Need Score (I)</div></div>
        <div class="mbox"><div class="mval">{s.composite:.1f}</div><div class="mlbl">Composite Score</div></div>
        <div class="mbox">
            <div class="mval" style="color:{sc};-webkit-text-fill-color:{sc}">{status_txt}</div>
            <div class="mlbl">Final Decision</div>
        </div>
    </div>""", unsafe_allow_html=True)

    # ── Three gauge charts ───────────────────────────────────────────
    g1, g2, g3 = st.columns(3)
    rc = "#00C876" if s.R_score  >= 65 else ("#FFB900" if s.R_score  >= 45 else "#FF3250")
    ic = "#00C876" if s.I_score  >= 65 else ("#FFB900" if s.I_score  >= 45 else "#FF3250")
    cc = "#00C876" if s.composite >= 65 else ("#FFB900" if s.composite >= 50 else "#FF3250")
    with g1: st.plotly_chart(make_gauge(s.R_score,    "Repayment Score (R)",         rc), use_container_width=True, config={"displayModeBar": False})
    with g2: st.plotly_chart(make_gauge(s.I_score,    "Income Need Score (I)",        ic), use_container_width=True, config={"displayModeBar": False})
    with g3: st.plotly_chart(make_gauge(s.composite,  "Composite  (0.6R + 0.4I)",    cc), use_container_width=True, config={"displayModeBar": False})

    st.markdown('<hr class="sdiv">', unsafe_allow_html=True)

    # ── AI Explainability ────────────────────────────────────────────
    st.markdown(f'<div style="font-family:Syne,sans-serif;font-size:1rem;font-weight:700;color:#28C8FF;margin-bottom:16px">{t("why_title")}</div>', unsafe_allow_html=True)

    contribs, method_label = get_feature_contributions(s)
    names  = [c[0] for c in contribs]
    values = [c[1] for c in contribs]
    bar_colors = ["#00C876" if v > 0 else "#FF3250" for v in values]

    fig_exp = go.Figure(go.Bar(
        x=values, y=names, orientation="h",
        marker_color=bar_colors,
        text=[f"{'↑' if v > 0 else '↓'} {abs(v):.1f}" for v in values],
        textposition="outside",
        textfont={"color": "#DDE6F0", "size": 11},
    ))
    fig_exp.add_vline(x=0, line_color="#2E5070", line_width=1)
    fig_exp.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(showgrid=False, zeroline=False, color="#2E5070", tickfont={"size": 9}),
        yaxis=dict(color="#A0B8CC", tickfont={"size": 11}, autorange="reversed"),
        height=320, showlegend=False,
        margin=dict(l=0, r=70, t=10, b=10),
    )

    exp_col, legend_col = st.columns([3, 1])
    with exp_col:
        st.plotly_chart(fig_exp, use_container_width=True, config={"displayModeBar": False})
    with legend_col:
        st.markdown('<div style="background:#08121E;border:1px solid #162640;border-radius:11px;padding:16px;margin-top:8px">'
                    '<div style="font-size:.78rem;color:#6A9FBE;font-weight:600;margin-bottom:10px">Top Factors</div>',
                    unsafe_allow_html=True)
        for name, val in contribs[:4]:
            icon   = "📈" if val > 0 else "📉"
            col_v  = "#00C876" if val > 0 else "#FF3250"
            impact = "helped" if val > 0 else "hurt"
            st.markdown(f'<div style="font-size:.76rem;color:{col_v};margin-bottom:9px">{icon} <b>{name}</b><br><span style="color:#3A6080">{impact} your score</span></div>', unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown(f'<div style="font-size:.7rem;color:#2E5070;margin-top:-4px">ℹ️ {method_label}</div>', unsafe_allow_html=True)

    st.markdown('<hr class="sdiv">', unsafe_allow_html=True)

    # ── Policy Rules Checklist ───────────────────────────────────────
    st.markdown(f'<div style="font-family:Syne,sans-serif;font-size:1rem;font-weight:700;color:#28C8FF;margin-bottom:16px">{t("policy_title")}</div>', unsafe_allow_html=True)
    rules = [
        ("On-time ratio ≥ 30%",               s.on_time_ratio >= 0.3,
         f"Current: {s.on_time_ratio:.0%}"),
        ("If 5+ loans → ratio ≥ 50%",         not (s.num_past_loans >= 5 and s.on_time_ratio < 0.5),
         f"{s.num_past_loans} loans / {s.on_time_ratio:.0%}"),
        ("Not (Elec>350 AND Mobile>₹800)",    not (s.electricity > 350 and s.mobile > 800),
         f"{s.electricity} kWh / ₹{s.mobile}"),
    ]
    rcols = st.columns(3)
    for i, (rule, passed, detail) in enumerate(rules):
        clr = "#00C876" if passed else "#FF3250"
        bg  = "#06180E" if passed else "#1A060C"
        bdr = "#0A3A1C" if passed else "#3A0E1C"
        with rcols[i]:
            st.markdown(f"""<div style="background:{bg};border:1px solid {bdr};border-radius:11px;
                padding:14px 16px;text-align:center">
                <div style="font-size:1.5rem;color:{clr};font-weight:800">{"✓" if passed else "✗"}</div>
                <div style="font-size:.76rem;color:#7A9BB5;margin:6px 0">{rule}</div>
                <div style="font-size:.7rem;color:{clr}">{detail}</div>
            </div>""", unsafe_allow_html=True)

    st.markdown('<hr class="sdiv">', unsafe_allow_html=True)

    # ── Action Buttons ───────────────────────────────────────────────
    b1, b2, b3 = st.columns(3)
    with b1:
        if st.button(t("restart"), key="restart_btn"):
            for k in list(st.session_state.keys()): del st.session_state[k]
            st.rerun()
    with b2:
        if st.button(t("go_whatif"), key="go_whatif_btn"):
            st.session_state.page = "whatif"
            st.rerun()
    with b3:
        if REPORTLAB:
            pdf_bytes = generate_pdf(st.session_state)
            st.download_button(
                label=t("dl_pdf"),
                data=pdf_bytes,
                file_name=f"DDL_CreditReport_{datetime.now().strftime('%Y%m%d_%H%M')}.pdf",
                mime="application/pdf",
                key="download_pdf_btn",
            )
        else:
            st.markdown('<div class="callout warn">📄 Install reportlab for PDF: <code>pip install reportlab</code></div>', unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════════════════
# ANALYTICS PAGE
# ════════════════════════════════════════════════════════════════════════
def analytics_page():
    st.markdown(f'<div style="font-family:Syne,sans-serif;font-size:1.5rem;font-weight:800;color:#28C8FF;margin:24px 0">{t("analytics_h")}</div>',
                unsafe_allow_html=True)

    # Load dataset
    df = None
    for path in ["data/beneficiary_data.csv", "beneficiary_data.csv", "../data/beneficiary_data.csv"]:
        if os.path.exists(path):
            df = pd.read_csv(path)
            break

    if df is None:
        st.markdown('<div class="callout warn">⚠️ Dataset not found. Place <b>beneficiary_data.csv</b> in the <b>data/</b> folder to view analytics.</div>', unsafe_allow_html=True)
        return

    # ── KPI row ──
    total    = len(df)
    def_rate = df["default"].mean() * 100
    avg_loan = df["loan_amount"].mean()
    avg_otr  = df["on_time_payment_ratio"].mean() * 100
    good_pct = (df["default"] == 0).sum() / total * 100

    st.markdown(f"""<div class="mrow">
        <div class="mbox"><div class="mval">{total:,}</div><div class="mlbl">Total Records</div></div>
        <div class="mbox"><div class="mval">{good_pct:.1f}%</div><div class="mlbl">Approval-Eligible</div></div>
        <div class="mbox"><div class="mval">{def_rate:.1f}%</div><div class="mlbl">Default Rate</div></div>
        <div class="mbox"><div class="mval">₹{avg_loan/1000:.0f}K</div><div class="mlbl">Avg Loan Amount</div></div>
        <div class="mbox"><div class="mval">{avg_otr:.1f}%</div><div class="mlbl">Avg On-Time Ratio</div></div>
    </div>""", unsafe_allow_html=True)

    CHART_LAYOUT = dict(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font_color="#DDE6F0", height=280,
        margin=dict(l=0, r=0, t=40, b=10),
    )

    col1, col2 = st.columns(2)

    # Chart 1 — Loan Amount Distribution
    with col1:
        fig1 = px.histogram(df, x="loan_amount", nbins=30,
                             title="Loan Amount Distribution",
                             color_discrete_sequence=["#28C8FF"])
        fig1.update_layout(**CHART_LAYOUT,
                           xaxis=dict(color="#3A6080", tickfont={"size": 9}, title="Loan Amount (₹)"),
                           yaxis=dict(color="#3A6080", tickfont={"size": 9}, title="Count"),
                           title_font={"size": 13, "color": "#6A8FAA"}, bargap=0.05)
        fig1.update_traces(marker_line_width=0, opacity=0.85)
        st.plotly_chart(fig1, use_container_width=True, config={"displayModeBar": False})

    # Chart 2 — Default Rate by Income Category
    with col2:
        inc_def = df.groupby("income_category")["default"].mean().reset_index()
        inc_def["label"] = inc_def["income_category"].map({0: "Low Need", 1: "Moderate Need", 2: "High Need"})
        inc_def["pct"]   = (inc_def["default"] * 100).round(1)
        fig2 = px.bar(inc_def, x="label", y="pct",
                      title="Default Rate by Income Category",
                      color="pct",
                      color_continuous_scale=["#00C876", "#FFB900", "#FF3250"],
                      text="pct")
        fig2.update_traces(texttemplate="%{text:.1f}%", textposition="outside",
                           textfont={"color": "#DDE6F0", "size": 11}, marker_line_width=0)
        fig2.update_layout(**CHART_LAYOUT,
                           xaxis=dict(color="#3A6080", tickfont={"size": 9}),
                           yaxis=dict(color="#3A6080", tickfont={"size": 9}, title="Default Rate (%)"),
                           title_font={"size": 13, "color": "#6A8FAA"},
                           showlegend=False, coloraxis_showscale=False)
        st.plotly_chart(fig2, use_container_width=True, config={"displayModeBar": False})

    col3, col4 = st.columns(2)

    # Chart 3 — On-Time Ratio vs Loan Amount scatter
    with col3:
        sample = df.sample(min(400, len(df)), random_state=42)
        fig3 = px.scatter(sample, x="on_time_payment_ratio", y="loan_amount",
                          color="default",
                          title="On-Time Ratio vs Loan Amount",
                          color_continuous_scale=["#00C876", "#FF3250"],
                          opacity=0.6)
        fig3.update_layout(**CHART_LAYOUT,
                           xaxis=dict(color="#3A6080", tickfont={"size": 9}, title="On-Time Ratio"),
                           yaxis=dict(color="#3A6080", tickfont={"size": 9}, title="Loan Amount (₹)"),
                           title_font={"size": 13, "color": "#6A8FAA"},
                           coloraxis_showscale=False)
        st.plotly_chart(fig3, use_container_width=True, config={"displayModeBar": False})

    # Chart 4 — On-Time Ratio Distribution (defaulted vs not)
    with col4:
        fig4 = go.Figure()
        for val, label, color in [(0, "Non-Default", "#00C876"), (1, "Default", "#FF3250")]:
            subset = df[df["default"] == val]["on_time_payment_ratio"]
            fig4.add_trace(go.Histogram(x=subset, name=label, nbinsx=20,
                                         marker_color=color, opacity=0.75, marker_line_width=0))
        fig4.update_layout(**CHART_LAYOUT,
                           title="On-Time Ratio: Default vs Non-Default",
                           title_font={"size": 13, "color": "#6A8FAA"},
                           xaxis=dict(color="#3A6080", tickfont={"size": 9}, title="On-Time Ratio"),
                           yaxis=dict(color="#3A6080", tickfont={"size": 9}, title="Count"),
                           barmode="overlay",
                           legend=dict(font={"color": "#7A9BB5"}, bgcolor="rgba(0,0,0,0)"))
        st.plotly_chart(fig4, use_container_width=True, config={"displayModeBar": False})

    # Model feature importance chart
    st.markdown('<hr class="sdiv">', unsafe_allow_html=True)
    st.markdown('<div style="font-family:Syne,sans-serif;font-size:1rem;font-weight:700;color:#28C8FF;margin-bottom:16px">🤖 Model Feature Importances</div>', unsafe_allow_html=True)
    fi_col1, fi_col2 = st.columns(2)
    with fi_col1:
        r_names = ["Loan Amount", "Loan Tenure", "On-Time Ratio", "Past Loans"]
        r_vals  = R_FI.tolist()
        fig_r = go.Figure(go.Bar(x=r_vals, y=r_names, orientation="h",
                                  marker_color="#28C8FF", marker_line_width=0, opacity=0.85,
                                  text=[f"{v:.1%}" for v in r_vals], textposition="outside",
                                  textfont={"color": "#DDE6F0", "size": 11}))
        fig_r.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                             title="Repayment Risk Model", title_font={"size": 12, "color": "#6A8FAA"},
                             xaxis=dict(color="#2E5070", tickfont={"size": 9}, showgrid=False),
                             yaxis=dict(color="#A0B8CC", tickfont={"size": 11}),
                             height=200, showlegend=False, margin=dict(l=0, r=60, t=36, b=10))
        st.plotly_chart(fig_r, use_container_width=True, config={"displayModeBar": False})
    with fi_col2:
        i_names = ["Electricity Usage", "Mobile Recharge", "Utility Delay"]
        i_vals  = I_FI.tolist()
        fig_i = go.Figure(go.Bar(x=i_vals, y=i_names, orientation="h",
                                  marker_color="#00F0A8", marker_line_width=0, opacity=0.85,
                                  text=[f"{v:.1%}" for v in i_vals], textposition="outside",
                                  textfont={"color": "#DDE6F0", "size": 11}))
        fig_i.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                             title="Income Need Model", title_font={"size": 12, "color": "#6A8FAA"},
                             xaxis=dict(color="#2E5070", tickfont={"size": 9}, showgrid=False),
                             yaxis=dict(color="#A0B8CC", tickfont={"size": 11}),
                             height=200, showlegend=False, margin=dict(l=0, r=60, t=36, b=10))
        st.plotly_chart(fig_i, use_container_width=True, config={"displayModeBar": False})


# ════════════════════════════════════════════════════════════════════════
# WHAT-IF SIMULATOR PAGE
# ════════════════════════════════════════════════════════════════════════
def whatif_page():
    s = st.session_state
    st.markdown(f'<div style="font-family:Syne,sans-serif;font-size:1.5rem;font-weight:800;color:#28C8FF;margin:24px 0 8px">{t("whatif_h")}</div>',
                unsafe_allow_html=True)
    st.markdown(f'<div style="color:#6A8FAA;font-size:.9rem;margin-bottom:28px">{t("whatif_sub")}</div>',
                unsafe_allow_html=True)

    if s.done:
        st.markdown(f"""
        <div style="background:#08121E;border:1px solid #162640;border-radius:11px;
                    padding:12px 18px;margin-bottom:20px;font-size:.82rem;color:#6A9FBE">
            📌 Starting from your last assessment.
            Original scores — R: <b>{s.R_score:.1f}</b> |
            I: <b>{s.I_score}</b> |
            Composite: <b>{s.composite:.1f}</b> |
            Decision: <b style="color:{"#00C876" if s.approved else "#FF3250"}">
            {"APPROVED" if s.approved else "REJECTED"}</b>
        </div>""", unsafe_allow_html=True)

    # ── Sliders ──────────────────────────────────────────────────────
    st.markdown('<div class="card"><div class="card-heading">⚙️ Adjust Model Inputs</div>', unsafe_allow_html=True)
    col_r, col_i = st.columns(2)

    with col_r:
        st.markdown('<div style="font-size:.78rem;color:#28C8FF;font-weight:600;margin-bottom:12px;text-transform:uppercase;letter-spacing:.06em">🔵 Repayment Model</div>', unsafe_allow_html=True)
        wi_la  = st.slider("Loan Amount (₹ thousands)", 10, 5000,
                            max(10, (s.loan_amount if s.done else 150_000) // 1000), 10, key="wi_la") * 1000
        wi_lt  = st.slider("Loan Tenure (months)", 6, 48,
                            s.loan_tenure if s.done else 24, 3, key="wi_lt")
        wi_otr = st.slider("On-Time Payment Ratio", 0.0, 1.0,
                            float(s.on_time_ratio) if s.done else 0.8, 0.05, key="wi_otr")
        wi_npl = st.slider("Number of Previous Loans", 0, 10,
                            int(s.num_past_loans) if s.done else 1, 1, key="wi_npl")
    with col_i:
        st.markdown('<div style="font-size:.78rem;color:#00F0A8;font-weight:600;margin-bottom:12px;text-transform:uppercase;letter-spacing:.06em">🟢 Income Model</div>', unsafe_allow_html=True)
        wi_el  = st.slider("Electricity Consumption (kWh)", 30, 500,
                            int(s.electricity) if s.done else 120, 10, key="wi_el")
        wi_mob = st.slider("Mobile Recharge (₹)", 100, 2000,
                            int(s.mobile) if s.done else 300, 50, key="wi_mob")
        wi_ud  = st.slider("Utility Payment Delay (days)", 0, 15,
                            int(s.utility_delay) if s.done else 2, 1, key="wi_ud")

    # ── Live computation ─────────────────────────────────────────────
    R_wi, I_wi, comp_wi, ic_wi, _ = compute_scores(wi_la, wi_lt, wi_otr, wi_npl, wi_el, wi_mob, wi_ud)
    hard_wi, reason_wi = check_hard_rules(wi_otr, wi_npl, wi_el, wi_mob)
    approved_wi = (not hard_wi) and (comp_wi >= 50)

    res_cls  = "res-approved" if approved_wi else "res-rejected"
    res_icon = "✅" if approved_wi else "❌"
    res_txt  = "APPROVED" if approved_wi else "REJECTED"
    res_col  = "#00C876" if approved_wi else "#FF3250"
    rule_note = f'<div class="res-rule">📋 {reason_wi}</div>' if hard_wi else ""

    _wi_html = (
        f'<div class="res-box {res_cls}" style="padding:28px 36px;text-align:center;">' +
        f'<span style="font-size:2.2rem">{res_icon}</span>&nbsp;&nbsp;' +
        f'<span style="font-family:Syne,sans-serif;font-size:1.8rem;font-weight:800;color:{res_col}">{res_txt}</span>' +
        (f'<br><div class="res-rule" style="margin-top:12px">📋 {reason_wi}</div>' if hard_wi else '') +
        '</div>'
    )
    st.markdown(_wi_html, unsafe_allow_html=True)

    # ── Score metrics with delta indicators — using native st.metric() ──
    orig_r = s.R_score   if s.done else None
    orig_i = float(s.I_score)   if s.done else None
    orig_c = s.composite if s.done else None

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        delta_r = round(R_wi - orig_r, 1) if orig_r is not None else None
        st.metric(
            label="Repayment Score (R)",
            value=f"{R_wi:.1f}",
            delta=f"{delta_r:+.1f} vs original" if delta_r is not None else None,
            delta_color="normal",
        )
    with m2:
        delta_i = round(I_wi - orig_i, 1) if orig_i is not None else None
        st.metric(
            label="Income Score (I)",
            value=f"{I_wi}",
            delta=f"{delta_i:+.1f} vs original" if delta_i is not None else None,
            delta_color="normal",
        )
    with m3:
        delta_c = round(comp_wi - orig_c, 1) if orig_c is not None else None
        st.metric(
            label="Composite Score",
            value=f"{comp_wi:.1f}",
            delta=f"{delta_c:+.1f} vs original" if delta_c is not None else None,
            delta_color="normal",
        )
    with m4:
        st.metric(
            label="Live Decision",
            value=res_txt,
        )
        # Colour the decision label with a small indicator below
        if approved_wi:
            st.markdown('<div style="color:#00C876;font-size:.78rem;font-weight:600;margin-top:-8px">✅ Meets threshold</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div style="color:#FF3250;font-size:.78rem;font-weight:600;margin-top:-8px">❌ Below threshold</div>', unsafe_allow_html=True)

    # ── Guidance message ─────────────────────────────────────────────
    if not approved_wi and not hard_wi:
        gap = 50 - comp_wi
        st.markdown(f'<div class="callout warn">📊 You need <b>{gap:.1f} more points</b> to reach the approval threshold of 50. '
                    'Try improving your on-time payment ratio or reducing your loan amount.</div>', unsafe_allow_html=True)
    elif approved_wi and s.done and not s.approved:
        st.markdown('<div class="callout good">🎉 With these adjustments, this application <b>would be approved!</b> '
                    'Consider making these improvements before reapplying.</div>', unsafe_allow_html=True)
    elif approved_wi and not (s.done and s.approved):
        st.markdown('<div class="callout good">✓ These values would result in approval.</div>', unsafe_allow_html=True)

    # ── Comparison bar chart (only if original assessment exists) ────
    if s.done:
        st.markdown('<hr class="sdiv">', unsafe_allow_html=True)
        st.markdown('<div style="font-family:Syne,sans-serif;font-size:.9rem;font-weight:700;color:#28C8FF;margin-bottom:14px">📊 Original vs Adjusted Scores</div>', unsafe_allow_html=True)

        categories = ["Repayment Score (R)", "Income Score (I)", "Composite Score"]
        fig_cmp = go.Figure()
        fig_cmp.add_trace(go.Bar(name="Original", x=categories,
                                  y=[s.R_score, s.I_score, s.composite],
                                  marker_color="#2E5070", marker_line_width=0, opacity=0.9,
                                  text=[f"{v:.1f}" for v in [s.R_score, s.I_score, s.composite]],
                                  textposition="outside", textfont={"color": "#DDE6F0", "size": 11}))
        fig_cmp.add_trace(go.Bar(name="Adjusted", x=categories,
                                  y=[R_wi, I_wi, comp_wi],
                                  marker_color="#28C8FF", marker_line_width=0, opacity=0.9,
                                  text=[f"{v:.1f}" for v in [R_wi, I_wi, comp_wi]],
                                  textposition="outside", textfont={"color": "#DDE6F0", "size": 11}))
        fig_cmp.add_hline(y=50, line_dash="dot", line_color="#FFB900", line_width=2,
                           annotation_text="Approval Threshold: 50",
                           annotation_font={"color": "#FFB900", "size": 11})
        fig_cmp.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font_color="#DDE6F0", height=300, barmode="group",
            xaxis=dict(color="#3A6080", tickfont={"size": 10}),
            yaxis=dict(color="#3A6080", range=[0, 115], tickfont={"size": 9}),
            legend=dict(font={"color": "#7A9BB5"}, bgcolor="rgba(0,0,0,0)"),
            margin=dict(l=0, r=0, t=20, b=10),
        )
        st.plotly_chart(fig_cmp, use_container_width=True, config={"displayModeBar": False})


# ════════════════════════════════════════════════════════════════════════
# MAIN RENDER
# ════════════════════════════════════════════════════════════════════════
render_banner()
render_navbar()

page = st.session_state.page

if page == "home":
    step = st.session_state.step
    if step < 5:
        render_steps(step)
    if   step == 1: step1()
    elif step == 2: step2()
    elif step == 3: step3()
    elif step == 4: step4()
    elif step == 5: step5()

elif page == "analytics":
    analytics_page()

elif page == "whatif":
    whatif_page()

# ── Bottom status chip ──
st.markdown(
    f'<div class="status-chip">{"🟢 ML Models Active" if models_loaded else "🟡 Heuristic Mode"}</div>',
    unsafe_allow_html=True)
