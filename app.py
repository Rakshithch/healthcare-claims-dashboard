import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime, timedelta
import time
import random
from data_generator import generate_claims, generate_live_claim, PAYERS, CLAIM_TYPES, DEPARTMENTS
from ml_model import DenialRiskModel

# ── PAGE CONFIG ──────────────────────────────────────────────
st.set_page_config(
    page_title="Healthcare Claims Analytics",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── THEME ────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=JetBrains+Mono:wght@400;500&display=swap');

    html, body, [class*="css"] { font-family: 'Syne', sans-serif; }
    .stApp { background-color: #07090f; color: #eef0f8; }

    section[data-testid="stSidebar"] {
        background: #0e1018;
        border-right: 1px solid rgba(255,255,255,0.07);
    }
    section[data-testid="stSidebar"] * { color: #eef0f8 !important; }

    .kpi-card {
        background: #13161f;
        border: 1px solid rgba(57,255,160,0.12);
        border-radius: 10px;
        padding: 1.4rem 1.6rem;
        text-align: center;
        transition: transform .2s;
    }
    .kpi-card:hover { transform: translateY(-3px); }
    .kpi-value { font-size: 2.2rem; font-weight: 800; line-height: 1.1; }
    .kpi-label { font-family: 'JetBrains Mono', monospace; font-size: .68rem; color: #7a8090; text-transform: uppercase; letter-spacing: .12em; margin-top: .4rem; }
    .kpi-delta { font-size: .78rem; margin-top: .3rem; }

    .section-title {
        font-size: 1.15rem; font-weight: 700;
        color: #eef0f8; margin: 1.5rem 0 1rem;
        display: flex; align-items: center; gap: .6rem;
    }
    .section-title::after { content: ''; flex: 1; height: 1px; background: rgba(255,255,255,0.07); }

    .risk-badge {
        display: inline-block;
        padding: .4rem 1rem; border-radius: 4px;
        font-family: 'JetBrains Mono', monospace;
        font-size: .85rem; font-weight: 700;
        letter-spacing: .08em;
    }
    .live-dot {
        display: inline-block; width: 8px; height: 8px;
        background: #39ffa0; border-radius: 50%;
        animation: blink 1.2s infinite;
        margin-right: .5rem;
    }
    @keyframes blink { 0%,100%{opacity:1;} 50%{opacity:.2;} }

    .stButton > button {
        background: #39ffa0; color: #07090f;
        font-family: 'Syne', sans-serif; font-weight: 700;
        border: none; border-radius: 4px;
        padding: .6rem 1.5rem;
        transition: opacity .2s;
    }
    .stButton > button:hover { opacity: .85; background: #39ffa0; color: #07090f; }

    div[data-testid="stMetric"] {
        background: #13161f;
        border: 1px solid rgba(57,255,160,0.1);
        border-radius: 8px; padding: 1rem;
    }

    .stDataFrame { background: #13161f; }
    .stSelectbox > div, .stMultiselect > div { background: #13161f; }

    hr { border-color: rgba(255,255,255,0.07); }

    .claim-feed-item {
        background: #13161f;
        border: 1px solid rgba(255,255,255,0.06);
        border-left: 3px solid #39ffa0;
        border-radius: 6px; padding: .8rem 1rem;
        margin-bottom: .5rem;
        font-size: .82rem;
    }
    .denied-item { border-left-color: #ff4444 !important; }
    .pending-item { border-left-color: #ffaa00 !important; }
</style>
""", unsafe_allow_html=True)

# ── SESSION STATE ────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def load_data():
    return generate_claims(n=10000, days_back=180)

@st.cache_resource(show_spinner=False)
def load_model(df):
    model = DenialRiskModel()
    auc = model.train(df)
    return model, auc

if 'live_claims' not in st.session_state:
    st.session_state.live_claims = []
if 'total_live' not in st.session_state:
    st.session_state.total_live = 0

# ── LOAD DATA ────────────────────────────────────────────────
with st.spinner('🔄 Loading claims data...'):
    df = load_data()
    model, auc_score = load_model(df)

# ── SIDEBAR ──────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🏥 Claims Analytics")
    st.markdown("---")

    page = st.radio(
        "Navigate",
        ["📊 Overview", "🔍 Claims Explorer", "🤖 Denial Predictor", "📈 Trend Analysis"],
        label_visibility="collapsed"
    )

    st.markdown("---")
    st.markdown("### 🎛️ Global Filters")

    date_range = st.date_input(
        "Date Range",
        value=(df['date'].min().date(), df['date'].max().date()),
        min_value=df['date'].min().date(),
        max_value=df['date'].max().date()
    )

    selected_payers = st.multiselect("Payers", options=sorted(df['payer'].unique()), default=list(df['payer'].unique()))
    selected_types = st.multiselect("Claim Types", options=sorted(df['claim_type'].unique()), default=list(df['claim_type'].unique()))

    st.markdown("---")
    st.markdown(f"""
    <div style='font-family: JetBrains Mono, monospace; font-size: .68rem; color: #4a5060; text-align: center;'>
        Model AUC-ROC: <span style='color:#39ffa0'>{auc_score}</span><br>
        Total Claims: <span style='color:#39ffa0'>{len(df):,}</span><br>
        Last Updated: <span style='color:#39ffa0'>{datetime.now().strftime('%H:%M:%S')}</span>
    </div>
    """, unsafe_allow_html=True)

# ── FILTER DATA ──────────────────────────────────────────────
if len(date_range) == 2:
    start, end = pd.Timestamp(date_range[0]), pd.Timestamp(date_range[1])
    filtered = df[(df['date'] >= start) & (df['date'] <= end) & (df['payer'].isin(selected_payers)) & (df['claim_type'].isin(selected_types))]
else:
    filtered = df[df['payer'].isin(selected_payers) & df['claim_type'].isin(selected_types)]

PLOT_THEME = dict(
    paper_bgcolor='rgba(0,0,0,0)',
    plot_bgcolor='rgba(0,0,0,0)',
    font=dict(color='#7a8090', family='Syne'),
    xaxis=dict(gridcolor='rgba(255,255,255,0.05)', linecolor='rgba(255,255,255,0.08)'),
    yaxis=dict(gridcolor='rgba(255,255,255,0.05)', linecolor='rgba(255,255,255,0.08)'),
    margin=dict(l=10, r=10, t=30, b=10)
)

# ════════════════════════════════════════════════════════════
# PAGE 1 — OVERVIEW
# ════════════════════════════════════════════════════════════
if page == "📊 Overview":
    st.markdown("## 📊 Claims Overview Dashboard")
    st.markdown(f'<span class="live-dot"></span><span style="font-family:JetBrains Mono,monospace;font-size:.72rem;color:#4a5060;">LIVE · {len(filtered):,} claims loaded · Auto-refreshing</span>', unsafe_allow_html=True)

    total = len(filtered)
    denied = len(filtered[filtered['status'] == 'Denied'])
    denial_rate = round(denied / total * 100, 1) if total else 0
    avg_amount = round(filtered['amount'].mean(), 0) if total else 0
    revenue_risk = round(filtered['revenue_at_risk'].sum() / 1e6, 2) if total else 0
    approved = len(filtered[filtered['status'] == 'Approved'])
    approval_rate = round(approved / total * 100, 1) if total else 0

    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        st.markdown(f'<div class="kpi-card"><div class="kpi-value" style="color:#39ffa0">{total:,}</div><div class="kpi-label">Total Claims</div></div>', unsafe_allow_html=True)
    with c2:
        st.markdown(f'<div class="kpi-card"><div class="kpi-value" style="color:#ff4444">{denial_rate}%</div><div class="kpi-label">Denial Rate</div></div>', unsafe_allow_html=True)
    with c3:
        st.markdown(f'<div class="kpi-card"><div class="kpi-value" style="color:#7b8cff">${avg_amount:,.0f}</div><div class="kpi-label">Avg Claim Value</div></div>', unsafe_allow_html=True)
    with c4:
        st.markdown(f'<div class="kpi-card"><div class="kpi-value" style="color:#ffaa00">${revenue_risk}M</div><div class="kpi-label">Revenue at Risk</div></div>', unsafe_allow_html=True)
    with c5:
        st.markdown(f'<div class="kpi-card"><div class="kpi-value" style="color:#39ffa0">{approval_rate}%</div><div class="kpi-label">Approval Rate</div></div>', unsafe_allow_html=True)

    st.markdown("")

    # Row 1: Claims over time + Status breakdown
    col1, col2 = st.columns([2, 1])
    with col1:
        st.markdown('<div class="section-title">Claims Volume Over Time</div>', unsafe_allow_html=True)
        daily = filtered.groupby(filtered['date'].dt.date).size().reset_index()
        daily.columns = ['date', 'count']
        fig = px.area(daily, x='date', y='count', color_discrete_sequence=['#39ffa0'])
        fig.update_traces(line_color='#39ffa0', fillcolor='rgba(57,255,160,0.08)')
        fig.update_layout(**PLOT_THEME, height=260)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.markdown('<div class="section-title">Claim Status</div>', unsafe_allow_html=True)
        status_counts = filtered['status'].value_counts().reset_index()
        status_counts.columns = ['status', 'count']
        colors = {'Approved': '#39ffa0', 'Denied': '#ff4444', 'Pending': '#ffaa00', 'Under Review': '#7b8cff', 'Appealed': '#ff6b35'}
        fig2 = px.pie(status_counts, names='status', values='count', color='status',
                      color_discrete_map=colors, hole=0.55)
        fig2.update_layout(**PLOT_THEME, height=260, showlegend=True,
                           legend=dict(orientation='v', font=dict(size=10)))
        fig2.update_traces(textinfo='none')
        st.plotly_chart(fig2, use_container_width=True)

    # Row 2: Denial rate by payer + claim type
    col3, col4 = st.columns(2)
    with col3:
        st.markdown('<div class="section-title">Denial Rate by Payer</div>', unsafe_allow_html=True)
        payer_denial = filtered.groupby('payer').apply(lambda x: (x['status'] == 'Denied').mean() * 100).reset_index()
        payer_denial.columns = ['payer', 'denial_rate']
        payer_denial = payer_denial.sort_values('denial_rate', ascending=True)
        fig3 = px.bar(payer_denial, x='denial_rate', y='payer', orientation='h',
                      color='denial_rate', color_continuous_scale=[[0,'#39ffa0'],[0.5,'#ffaa00'],[1,'#ff4444']])
        fig3.update_layout(**PLOT_THEME, height=280, coloraxis_showscale=False)
        fig3.update_traces(marker_line_width=0)
        st.plotly_chart(fig3, use_container_width=True)

    with col4:
        st.markdown('<div class="section-title">Avg Claim Value by Type</div>', unsafe_allow_html=True)
        type_amt = filtered.groupby('claim_type')['amount'].mean().reset_index().sort_values('amount', ascending=False)
        fig4 = px.bar(type_amt, x='claim_type', y='amount', color='amount',
                      color_continuous_scale=[[0,'#7b8cff'],[1,'#39ffa0']])
        fig4.update_layout(**PLOT_THEME, height=280, coloraxis_showscale=False)
        fig4.update_traces(marker_line_width=0)
        st.plotly_chart(fig4, use_container_width=True)

    # Live Feed
    st.markdown('<div class="section-title">🔴 Live Claims Feed</div>', unsafe_allow_html=True)
    if st.button("⚡ Generate New Claims"):
        for _ in range(5):
            claim = generate_live_claim()
            result = model.predict_single(claim)
            claim['risk_pct'] = result['risk_pct']
            claim['risk_level'] = result['risk_level']
            st.session_state.live_claims.insert(0, claim)
            st.session_state.total_live += 1
        st.session_state.live_claims = st.session_state.live_claims[:15]

    if st.session_state.live_claims:
        for c in st.session_state.live_claims[:8]:
            risk_color = '#ff4444' if c['risk_level'] == 'HIGH' else '#ffaa00' if c['risk_level'] == 'MEDIUM' else '#39ffa0'
            css_class = 'denied-item' if c['risk_level'] == 'HIGH' else 'pending-item' if c['risk_level'] == 'MEDIUM' else 'claim-feed-item'
            st.markdown(f"""
            <div class="claim-feed-item {css_class}">
                <span style="color:#eef0f8;font-weight:700">{c['claim_id']}</span>
                &nbsp;·&nbsp; {c['payer']} &nbsp;·&nbsp; {c['claim_type']} &nbsp;·&nbsp;
                <span style="color:#7b8cff">${c['amount']:,.0f}</span>
                &nbsp;·&nbsp; Dept: {c['department']}
                &nbsp;&nbsp;
                <span style="color:{risk_color};font-family:JetBrains Mono,monospace;font-size:.72rem;font-weight:700">
                    ⬤ {c['risk_level']} RISK ({c['risk_pct']}%)
                </span>
            </div>
            """, unsafe_allow_html=True)
    else:
        st.markdown('<p style="color:#4a5060;font-size:.85rem">Click "Generate New Claims" to see live feed</p>', unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════
# PAGE 2 — CLAIMS EXPLORER
# ════════════════════════════════════════════════════════════
elif page == "🔍 Claims Explorer":
    st.markdown("## 🔍 Claims Explorer")

    col1, col2, col3 = st.columns(3)
    with col1:
        dept_filter = st.multiselect("Department", options=sorted(filtered['department'].unique()), default=list(filtered['department'].unique()))
    with col2:
        status_filter = st.multiselect("Status", options=sorted(filtered['status'].unique()), default=list(filtered['status'].unique()))
    with col3:
        amt_range = st.slider("Amount Range ($)", 0, 60000, (0, 60000), step=500)

    explored = filtered[
        filtered['department'].isin(dept_filter) &
        filtered['status'].isin(status_filter) &
        (filtered['amount'] >= amt_range[0]) &
        (filtered['amount'] <= amt_range[1])
    ]

    st.markdown(f'<p style="color:#39ffa0;font-family:JetBrains Mono,monospace;font-size:.75rem">{len(explored):,} claims match your filters</p>', unsafe_allow_html=True)

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown('<div class="section-title">Claims by Department</div>', unsafe_allow_html=True)
        dept_counts = explored.groupby(['department', 'status']).size().reset_index(name='count')
        fig = px.bar(dept_counts, x='department', y='count', color='status',
                     color_discrete_map={'Approved':'#39ffa0','Denied':'#ff4444','Pending':'#ffaa00','Under Review':'#7b8cff','Appealed':'#ff6b35'},
                     barmode='stack')
        fig.update_layout(**PLOT_THEME, height=300)
        st.plotly_chart(fig, use_container_width=True)

    with col_b:
        st.markdown('<div class="section-title">Amount Distribution</div>', unsafe_allow_html=True)
        fig2 = px.histogram(explored, x='amount', nbins=40, color_discrete_sequence=['#7b8cff'])
        fig2.update_layout(**PLOT_THEME, height=300)
        st.plotly_chart(fig2, use_container_width=True)

    st.markdown('<div class="section-title">Claims Table</div>', unsafe_allow_html=True)
    display_cols = ['claim_id', 'date', 'payer', 'claim_type', 'department', 'diagnosis_code', 'amount', 'status', 'denial_reason']
    show_df = explored[display_cols].copy()
    show_df['date'] = show_df['date'].dt.strftime('%Y-%m-%d')
    show_df['amount'] = show_df['amount'].apply(lambda x: f'${x:,.2f}')
    st.dataframe(show_df.head(500), use_container_width=True, height=380)

    csv = explored[display_cols].to_csv(index=False)
    st.download_button("⬇ Export CSV", csv, "claims_export.csv", "text/csv")


# ════════════════════════════════════════════════════════════
# PAGE 3 — ML DENIAL PREDICTOR
# ════════════════════════════════════════════════════════════
elif page == "🤖 Denial Predictor":
    st.markdown("## 🤖 ML Denial Risk Predictor")
    st.markdown(f'<p style="color:#4a5060;font-size:.85rem;font-family:JetBrains Mono,monospace">Random Forest · AUC-ROC: <span style="color:#39ffa0">{auc_score}</span> · Trained on 10,000 claims</p>', unsafe_allow_html=True)

    col_form, col_result = st.columns([1, 1])

    with col_form:
        st.markdown('<div class="section-title">Enter Claim Details</div>', unsafe_allow_html=True)
        payer = st.selectbox("Payer", PAYERS)
        claim_type = st.selectbox("Claim Type", CLAIM_TYPES)
        department = st.selectbox("Department", DEPARTMENTS)
        amount = st.number_input("Claim Amount ($)", min_value=50, max_value=100000, value=3500, step=100)
        prior_auth = st.radio("Prior Authorization", [1, 0], format_func=lambda x: "Yes" if x else "No", horizontal=True)
        doc_complete = st.radio("Documentation Complete", [1, 0], format_func=lambda x: "Yes" if x else "No", horizontal=True)
        in_network = st.radio("In-Network Provider", [1, 0], format_func=lambda x: "Yes" if x else "No", horizontal=True)
        prev_denials = st.slider("Previous Denials (this patient)", 0, 10, 0)
        proc_days = st.slider("Processing Days", 1, 60, 7)

        predict_btn = st.button("🔍 Predict Denial Risk")

    with col_result:
        st.markdown('<div class="section-title">Prediction Result</div>', unsafe_allow_html=True)
        if predict_btn:
            claim_input = {
                'payer': payer, 'claim_type': claim_type, 'department': department,
                'amount': amount, 'prior_auth': prior_auth, 'documentation_complete': doc_complete,
                'in_network': in_network, 'previous_denials': prev_denials, 'processing_days': proc_days,
                'diagnosis_code': 'I10'
            }
            result = model.predict_single(claim_input)

            st.markdown(f"""
            <div style="background:#13161f;border:1px solid {result['color']};border-radius:10px;padding:2rem;text-align:center;margin-bottom:1.5rem;">
                <div style="font-family:JetBrains Mono,monospace;font-size:.75rem;color:#4a5060;text-transform:uppercase;letter-spacing:.12em;margin-bottom:.5rem">Denial Risk Score</div>
                <div style="font-size:4rem;font-weight:800;color:{result['color']};line-height:1">{result['risk_pct']}%</div>
                <div style="margin-top:.8rem">
                    <span style="background:{result['color']}22;color:{result['color']};font-family:JetBrains Mono,monospace;font-size:.82rem;font-weight:700;padding:.4rem 1.2rem;border-radius:4px;border:1px solid {result['color']}44">
                        {result['risk_level']} RISK
                    </span>
                </div>
            </div>
            """, unsafe_allow_html=True)

            st.markdown("**⚠️ Key Risk Factors:**")
            for risk in result['top_risks']:
                icon = "🔴" if result['risk_level'] == 'HIGH' else "🟡" if result['risk_level'] == 'MEDIUM' else "🟢"
                st.markdown(f"{icon} {risk}")

            st.markdown("---")
            st.markdown("**📊 Feature Importance:**")
            fi = model.get_feature_importance()
            fi_df = pd.DataFrame(list(fi.items()), columns=['Feature', 'Importance'])
            fi_df = fi_df.sort_values('Importance', ascending=True)
            fig = px.bar(fi_df, x='Importance', y='Feature', orientation='h',
                         color='Importance', color_continuous_scale=[[0,'#7b8cff'],[1,'#39ffa0']])
            fig.update_layout(**PLOT_THEME, height=300, coloraxis_showscale=False)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.markdown('<p style="color:#4a5060;font-size:.88rem">Fill in the claim details and click Predict to see the denial risk assessment.</p>', unsafe_allow_html=True)
            st.markdown("""
            <div style="background:#13161f;border:1px solid rgba(57,255,160,0.1);border-radius:8px;padding:1.5rem;margin-top:1rem">
                <div style="font-family:JetBrains Mono,monospace;font-size:.7rem;color:#4a5060;margin-bottom:1rem;text-transform:uppercase;letter-spacing:.1em">Model Info</div>
                <div style="font-size:.85rem;color:#7a8090;line-height:1.8">
                    ✦ Algorithm: Random Forest (100 trees)<br>
                    ✦ Training data: 8,000 claims<br>
                    ✦ Features: 9 clinical & administrative<br>
                    ✦ Output: Denial probability (0–100%)
                </div>
            </div>
            """, unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════
# PAGE 4 — TREND ANALYSIS
# ════════════════════════════════════════════════════════════
elif page == "📈 Trend Analysis":
    st.markdown("## 📈 Trend Analysis")

    # Monthly trends
    st.markdown('<div class="section-title">Monthly Claims & Denial Trends</div>', unsafe_allow_html=True)
    monthly = filtered.groupby('month').agg(
        total_claims=('claim_id', 'count'),
        denied_claims=('is_denied', 'sum'),
        total_revenue=('amount', 'sum'),
        revenue_at_risk=('revenue_at_risk', 'sum')
    ).reset_index()
    monthly['denial_rate'] = (monthly['denied_claims'] / monthly['total_claims'] * 100).round(1)

    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Bar(x=monthly['month'], y=monthly['total_claims'], name='Total Claims',
                         marker_color='rgba(123,140,255,0.4)', marker_line_width=0), secondary_y=False)
    fig.add_trace(go.Scatter(x=monthly['month'], y=monthly['denial_rate'], name='Denial Rate %',
                             line=dict(color='#ff4444', width=2.5), mode='lines+markers',
                             marker=dict(size=6, color='#ff4444')), secondary_y=True)
    fig.update_layout(**PLOT_THEME, height=320, legend=dict(orientation='h', y=1.1))
    fig.update_yaxes(title_text="Claims Volume", secondary_y=False, title_font_color='#4a5060')
    fig.update_yaxes(title_text="Denial Rate %", secondary_y=True, title_font_color='#ff4444')
    st.plotly_chart(fig, use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown('<div class="section-title">Revenue at Risk by Month</div>', unsafe_allow_html=True)
        fig2 = px.area(monthly, x='month', y='revenue_at_risk', color_discrete_sequence=['#ff6b35'])
        fig2.update_traces(line_color='#ff6b35', fillcolor='rgba(255,107,53,0.08)')
        fig2.update_layout(**PLOT_THEME, height=280)
        st.plotly_chart(fig2, use_container_width=True)

    with col2:
        st.markdown('<div class="section-title">Denial Heatmap: Dept × Payer</div>', unsafe_allow_html=True)
        heat = filtered.groupby(['department', 'payer']).apply(lambda x: (x['status'] == 'Denied').mean() * 100).reset_index()
        heat.columns = ['department', 'payer', 'denial_rate']
        heat_pivot = heat.pivot(index='department', columns='payer', values='denial_rate').fillna(0)
        fig3 = px.imshow(heat_pivot, color_continuous_scale=[[0,'#07090f'],[0.5,'#ffaa00'],[1,'#ff4444']],
                         aspect='auto')
        fig3.update_layout(**PLOT_THEME, height=280)
        st.plotly_chart(fig3, use_container_width=True)

    # Anomaly detection
    st.markdown('<div class="section-title">🚨 Anomaly Detection — Unusual Claim Patterns</div>', unsafe_allow_html=True)
    daily_denial = filtered.groupby(filtered['date'].dt.date).apply(lambda x: (x['status'] == 'Denied').mean() * 100).reset_index()
    daily_denial.columns = ['date', 'denial_rate']
    mean_dr = daily_denial['denial_rate'].mean()
    std_dr = daily_denial['denial_rate'].std()
    daily_denial['anomaly'] = daily_denial['denial_rate'] > (mean_dr + 1.5 * std_dr)

    fig4 = go.Figure()
    fig4.add_trace(go.Scatter(x=daily_denial['date'], y=daily_denial['denial_rate'],
                              mode='lines', line=dict(color='#7b8cff', width=1.5), name='Daily Denial Rate'))
    fig4.add_hline(y=mean_dr + 1.5 * std_dr, line_dash='dash', line_color='#ff4444',
                   annotation_text='Anomaly Threshold', annotation_font_color='#ff4444')
    anomalies = daily_denial[daily_denial['anomaly']]
    fig4.add_trace(go.Scatter(x=anomalies['date'], y=anomalies['denial_rate'],
                              mode='markers', marker=dict(color='#ff4444', size=9, symbol='x'),
                              name=f'Anomalies ({len(anomalies)})'))
    fig4.update_layout(**PLOT_THEME, height=300, legend=dict(orientation='h', y=1.1))
    st.plotly_chart(fig4, use_container_width=True)

    if len(anomalies) > 0:
        st.markdown(f'<p style="color:#ff4444;font-family:JetBrains Mono,monospace;font-size:.78rem">⚠️ {len(anomalies)} anomalous days detected — denial rates significantly above baseline</p>', unsafe_allow_html=True)
    else:
        st.markdown('<p style="color:#39ffa0;font-family:JetBrains Mono,monospace;font-size:.78rem">✓ No anomalies detected — denial rates within normal range</p>', unsafe_allow_html=True)
