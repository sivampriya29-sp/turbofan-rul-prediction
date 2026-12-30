import streamlit as st
import requests
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from streamlit_echarts import st_echarts
import time

st.set_page_config(
    page_title="Turbofan Engine RUL Analytics",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown("""
<style>
html, body, [data-testid="stAppViewContainer"] {
    background-color: #0d1117;
    color: #e6edf3;
    height: 100vh;
    padding: 0;
}
[data-testid="stHeader"] {
    background-color: #161b22;
    height: 60px;
    border-bottom: 1px solid #30363d;
}
[data-testid="stMainBlockContainer"] {
    padding-top: 1.5rem;
    padding-bottom: 0rem;
}
h1 {
    margin-bottom: 0rem !important;
    padding-bottom: 0rem !important;
    color: #58a6ff !important;
}
[data-testid="stMetric"] {
    background: #161b22;
    border: 1px solid #30363d;
    border-radius: 10px;
    padding: 12px 14px;
}
[data-testid="stMetricLabel"] p {
    color: #8b949e !important;
    font-size: 11px !important;
    text-transform: uppercase;
    letter-spacing: 1px;
}
[data-testid="stMetricValue"] {
    color: #58a6ff !important;
    font-size: 26px !important;
    font-weight: 700 !important;
}
div[data-testid="stAlertContainer"] {
    border-radius: 8px;
}
p { font-weight: bold; }
span { font-weight: bold; }
</style>
""", unsafe_allow_html=True)

API     = "http://localhost:5000"
MAX_RUL = 200
 
SENSOR_NAMES = {
    "s2":"LPC Outlet Temp","s3":"HPC Outlet Temp",
    "s4":"LPT Outlet Temp","s7":"HPC Outlet Pressure",
    "s11":"Coolant Bleed","s12":"Fuel/Core Ratio",
    "s14":"Bypass Ratio","s20":"HP Turbine Bleed","s21":"LP Turbine Bleed",
}
SMAX = {
    "s2":660,"s3":1610,"s4":1420,"s7":560,
    "s11":50,"s12":535,"s14":8400,"s20":42,"s21":25,
}

@st.cache_data(ttl=3)
def fetch_live():
    try:
        r = requests.get(f"{API}/live", timeout=3)
        return r.json(), True
    except Exception:
        return None, False
 
@st.cache_data(ttl=3)
def fetch_history(engine_id):
    try:
        r = requests.get(f"{API}/history/{engine_id}", timeout=3)
        return r.json()
    except Exception:
        return None
 
@st.cache_data(ttl=3)
def fetch_alerts():
    try:
        r = requests.get(f"{API}/alerts", timeout=3)
        return r.json().get("alerts", [])
    except Exception:
        return []

header_col, engine_col, interval_col = st.columns([6, 2, 1])
 
with header_col:
    st.title("✈ Turbofan Engine RUL Analytics")
 
with engine_col:
    selected = st.selectbox(
        "Select Engine",
        ["ENG-001","ENG-002","ENG-003","ENG-004","ENG-005","ENG-006"],
        key="engine",
        help="Select engine to view detailed data"
    )
 
with interval_col:
    refresh = st.selectbox(
        "Refresh (s)",
        ["3","5","10","30"],
        key="refresh",
        help="Dashboard refresh interval"
    )

live_data, online = fetch_live()
hist_data         = fetch_history(selected)
alerts            = fetch_alerts()

if not online or live_data is None:
    st.error(
        "⚠️ **Cannot connect to service.** "
        "Run: `py -3.11 service.py`  then refresh."
    )
    time.sleep(3)
    st.rerun()
 
# ── Unpack live data ──────────────────────────────────────
engines     = live_data.get("engines", {})
sel_eng     = engines.get(selected, {})
true_rul    = sel_eng.get("true_rul",  0)
pred_rul    = sel_eng.get("pred_rul",  0)
condition   = sel_eng.get("condition", "Healthy")
cycle       = sel_eng.get("cycle",     0)
sensors     = sel_eng.get("sensors",   {})
avg_rul     = live_data.get("avg_rul",  0)
healthy_cnt = live_data.get("healthy",  0)
warning_cnt = live_data.get("warning",  0)
critical_cnt= live_data.get("critical", 0)

kpi1, kpi2, kpi3, chart = st.columns([1, 1, 1, 2], gap="small")
 
# ── KPI1 — Engine Health Gauge ─────────────────────────────
rul_pct = round(max(0, true_rul / MAX_RUL * 100), 1)
rul_gauge = {
    "title": {
        "text": "Engine Health",
        "left": "center", "top": "25px",
        "textStyle": {"color": "#ffffff", "fontSize": "14px"}
    },
    "series": [{
        "type": "gauge",
        "center": ["50%", "70%"],
        "startAngle": 180, "endAngle": 0,
        "min": 0, "max": 100,
        "pointer": {"length": "60%", "width": 6},
        "axisLine": {"lineStyle": {"width": 10, "color": [
            [0.15, "#FF0000"],
            [0.40, "#FF7700"],
            [1.0,  "#00FF11"],
        ]}},
        "axisTick": {"show": True},
        "splitLine": {"show": True},
        "axisLabel": {"show": False},
        "detail": {
            "formatter": f"{condition}  {rul_pct}%",
            "fontSize": "12px", "color": "#ffffff"
        },
        "data": [{"value": rul_pct}]
    }]
}
 
# ── KPI1 — Prediction Accuracy Gauge ─────────────────────
error = abs(true_rul - pred_rul)
accuracy = round(max(0, 100 - (error / max(1, true_rul) * 100)), 1)
acc_gauge = {
    "title": {
        "text": "LSTM Accuracy",
        "left": "center", "top": "25px",
        "textStyle": {"color": "#ffffff", "fontSize": "14px"}
    },
    "series": [{
        "type": "gauge",
        "center": ["50%", "70%"],
        "startAngle": 180, "endAngle": 0,
        "min": 0, "max": 100,
        "pointer": {"length": "60%", "width": 6},
        "axisLine": {"lineStyle": {"width": 10, "color": [
            [0.50, "#FF0000"],
            [0.75, "#FF7700"],
            [1.0,  "#02C526"],
        ]}},
        "axisTick": {"show": True},
        "splitLine": {"show": True},
        "axisLabel": {"show": False},
        "detail": {
            "formatter": f"Accuracy  {accuracy}%",
            "fontSize": "12px", "color": "#ffffff"
        },
        "data": [{"value": accuracy}]
    }]
}
 
with kpi1:
    st.markdown(
        "<div style='text-align:center;font-size:15px;font-weight:bold;"
        "color:#e6edf3;padding-bottom:4px'>Engine Health Status</div>",
        unsafe_allow_html=True
    )
    st_echarts(rul_gauge, height="185px", key="g_rul")
    st_echarts(acc_gauge, height="185px", key="g_acc")
 
# ── KPI2 — Status Badge + Metrics ────────────────────────
with kpi2:
    # Status badge (matches your reference st.badge style)
    if condition == "Healthy":
        st.success(f"✅  Engine Status: Running  —  {selected}")
    elif condition == "Warning":
        st.warning(f"⚠️  Engine Status: Warning  —  {selected}")
    else:
        st.error(f"🔴  Engine Status: Critical  —  {selected}")
 
    st.metric(label="True RUL (cycles)",   value=true_rul,  border=True)
    st.metric(
        label="Predicted RUL (LSTM)",
        value=pred_rul,
        delta=round(pred_rul - true_rul, 1),
        border=True
    )
    st.metric(label="Current Cycle",       value=cycle,     border=True)
    st.metric(label="Fleet Avg RUL",       value=avg_rul,   border=True)
 
# ── KPI3 — ML Prediction Panel ────────────────────────────
with kpi3:
    st.markdown(
        "<div style='text-align:center;font-size:15px;font-weight:bold;"
        "color:#e6edf3;padding-bottom:10px'>ML Prediction</div>",
        unsafe_allow_html=True
    )
 
    # Failure type description
    if condition == "Critical":
        failure_msg = (
            "🔴 **Critical Failure Imminent**\n\n"
            "Engine degradation has exceeded safe threshold. "
            "Predicted RUL is below 30 cycles. "
            "Schedule immediate maintenance."
        )
        st.error(failure_msg)
    elif condition == "Warning":
        warning_msg = (
            "⚠️ **Warning — Monitor Closely**\n\n"
            "Engine showing degradation signs. "
            f"RUL = {true_rul} cycles remaining. "
            "Plan maintenance within next service window."
        )
        st.warning(warning_msg)
    else:
        st.success(
            "✅ All operating parameters within safe limits.\n\n"
            f"Predicted RUL = **{pred_rul} cycles**. "
            "Continue normal operation."
        )
 
    # Fleet summary metrics
    col_a, col_b, col_c = st.columns(3)
    col_a.metric("Healthy", healthy_cnt,  border=True)
    col_b.metric("Warning", warning_cnt,  border=True)
    col_c.metric("Critical",critical_cnt, border=True)

with chart:
    if hist_data and hist_data.get("cycles"):
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=hist_data["cycles"],
            y=hist_data["true_rul"],
            name="True RUL",
            line=dict(color="#8b949e", dash="dot", width=1.5),
        ))
        fig.add_trace(go.Scatter(
            x=hist_data["cycles"],
            y=hist_data["pred_rul"],
            name="LSTM Predicted",
            line=dict(color="#58a6ff", width=2.5),
            fill="tonexty",
            fillcolor="rgba(88,166,255,0.06)",
        ))
        fig.update_layout(
            title=dict(text=f"RUL Timeline — {selected}", font=dict(size=14,color="#e6edf3")),
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#8b949e",size=10),
            height=260,
            margin=dict(l=10,r=10,t=45,b=10),
            legend=dict(orientation="h",y=-0.2,x=0.5,xanchor="center",
                        font=dict(size=11,color="#8b949e"),bgcolor="rgba(0,0,0,0)"),
            xaxis=dict(title="Cycle",gridcolor="#21262d"),
            yaxis=dict(title="RUL (cycles)",gridcolor="#21262d"),
        )
        st.plotly_chart(fig, use_container_width=True, key="rul_chart")
 
        # Sensor trend chart below
        cycles = hist_data["cycles"]
        s2_sim  = [round(641 + 6*(c/MAX_RUL) + np.random.normal(0,.3),2) for c in cycles]
        s3_sim  = [round(1590-20*(c/MAX_RUL) + np.random.normal(0,1.5),2) for c in cycles]
        s14_sim = [round(8138+80*(c/MAX_RUL) + np.random.normal(0,8),2)  for c in cycles]
 
        fig2 = go.Figure()
        for name, vals, color in [
            ("s2 (LPC Temp)",  s2_sim,  "#58a6ff"),
            ("s3 (HPC Temp)",  s3_sim,  "#ff4757"),
            ("s14 (Bypass)",   s14_sim, "#3fb950"),
        ]:
            fig2.add_trace(go.Scatter(
                x=cycles, y=vals, name=name,
                line=dict(color=color, width=1.5)
            ))
        fig2.update_layout(
            title=dict(text="Sensor Trends Over Time (Computed)",
                       font=dict(size=14,color="#e6edf3")),
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#8b949e",size=10),
            height=160,
            margin=dict(l=10,r=10,t=40,b=10),
            legend=dict(orientation="h",y=-0.3,x=0.4,xanchor="center",
                        font=dict(size=11,color="#8b949e"),bgcolor="rgba(0,0,0,0)",
                        entrywidthmode="fraction",entrywidth=0.35),
            xaxis=dict(gridcolor="#21262d"),
            yaxis=dict(gridcolor="#21262d"),
        )
        st.plotly_chart(fig2, use_container_width=True, key="sensor_trend")

if alerts:
    st.divider()
    st.markdown(
        "<div style='font-size:13px;color:#8b949e;text-transform:uppercase;"
        "letter-spacing:1px;margin-bottom:8px'>⚡ Recent Alerts from Database</div>",
        unsafe_allow_html=True
    )
    for a in alerts[:4]:
        if a["level"] == "Critical":
            st.error(f"🚨 **{a['engine_id']}** — {a['message']}")
        else:
            st.warning(f"⚠️ **{a['engine_id']}** — {a['message']}")

st.divider()
sens_col, fleet_col, bar_col = st.columns([1.3, 1.5, 2.2], gap="small")
 
# ── Sensor Readings ───────────────────────────────────────
with sens_col:
    st.markdown(
        f"<div style='font-size:13px;color:#8b949e;text-transform:uppercase;"
        f"letter-spacing:1px;margin-bottom:10px'>Sensor Readings — {selected}</div>",
        unsafe_allow_html=True
    )
    if sensors:
        for key, val in sensors.items():
            smax  = SMAX.get(key, max(abs(val)+1, 1))
            pct   = min(100, round(abs(val) / smax * 100, 1))
            color = "#ff4757" if pct > 85 else "#ffa657" if pct > 65 else "#58a6ff"
            filled = int(pct / 5)
            empty  = 20 - filled
            bar    = (
                f"<span style='color:{color}'>{'█'*filled}</span>"
                f"<span style='color:#30363d'>{'█'*empty}</span>"
            )
            st.markdown(
                f"<div style='display:flex;align-items:center;gap:8px;padding:5px 0;"
                f"border-bottom:1px solid #21262d;font-size:12px'>"
                f"<span style='width:32px;color:#58a6ff;font-weight:700;font-family:monospace'>{key}</span>"
                f"<span style='flex:1;color:#8b949e;font-size:10px'>{SENSOR_NAMES.get(key,'')}</span>"
                f"<span style='font-family:monospace'>{bar}</span>"
                f"<span style='width:65px;text-align:right;font-family:monospace;font-size:11px'>{round(val,3)}</span>"
                f"</div>",
                unsafe_allow_html=True
            )
    else:
        st.info("Waiting for sensor data from simulator...")

with fleet_col:
    st.markdown(
        "<div style='font-size:13px;color:#8b949e;text-transform:uppercase;"
        "letter-spacing:1px;margin-bottom:10px'>Fleet Status — All 6 Engines</div>",
        unsafe_allow_html=True
    )
    rows = []
    for eid, eng in engines.items():
        c     = eng["condition"]
        emoji = "🟢" if c=="Healthy" else "🟡" if c=="Warning" else "🔴"
        rows.append({
            "Engine":   eid,
            "Status":   f"{emoji} {c}",
            "True RUL": eng["true_rul"],
            "Predicted":eng["pred_rul"],
            "Cycle":    eng["cycle"],
        })
 
    fleet_df = pd.DataFrame(rows)
    st.dataframe(
        fleet_df,
        use_container_width=True,
        hide_index=True,
        height=320,
        column_config={
            "True RUL": st.column_config.ProgressColumn(
                "True RUL", min_value=0, max_value=MAX_RUL, format="%d"
            ),
            "Predicted": st.column_config.NumberColumn("Predicted", format="%d"),
        }
    )

with bar_col:
    eng_ids  = list(engines.keys())
    true_arr = [engines[e]["true_rul"] for e in eng_ids]
    pred_arr = [engines[e]["pred_rul"] for e in eng_ids]
    colors   = [
        "#ff4757" if engines[e]["condition"]=="Critical" else
        "#ffa657" if engines[e]["condition"]=="Warning"  else
        "#3fb950"
        for e in eng_ids
    ]
 
    fig_bar = go.Figure()
    fig_bar.add_trace(go.Bar(
        name="True RUL", x=eng_ids, y=true_arr,
        marker_color=colors, opacity=0.85,
        text=true_arr, textposition="outside",
        textfont=dict(color="#e6edf3",size=11),
    ))
    fig_bar.add_trace(go.Bar(
        name="Predicted (LSTM)", x=eng_ids, y=pred_arr,
        marker_color="#58a6ff", opacity=0.65,
        text=pred_arr, textposition="outside",
        textfont=dict(color="#e6edf3",size=11),
    ))
    # Fleet health donut (small, inset)
    fig_pie = go.Figure(go.Pie(
        labels=["Healthy","Warning","Critical"],
        values=[healthy_cnt, warning_cnt, critical_cnt],
        hole=0.60,
        marker_colors=["#3fb950","#ffa657","#ff4757"],
        textinfo="label+percent",
        textfont=dict(color="#e6edf3",size=11),
        showlegend=False,
        domain={"x":[0.72,1.0],"y":[0.45,1.0]}
    ))
 
    fig_bar.update_layout(
        title=dict(
            text="True RUL vs Predicted RUL — All Engines",
            font=dict(size=14,color="#e6edf3")
        ),
        barmode="group",
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#8b949e",size=11),
        height=320,
        margin=dict(l=10,r=10,t=45,b=10),
        legend=dict(orientation="h",y=-0.12,x=0.5,xanchor="center",
                    font=dict(size=11,color="#8b949e"),bgcolor="rgba(0,0,0,0)"),
        xaxis=dict(gridcolor="#21262d"),
        yaxis=dict(title="RUL (cycles)",gridcolor="#21262d"),
    )
    st.plotly_chart(fig_bar, use_container_width=True, key="bar_chart")

interval = int(st.session_state.get("refresh","3"))
time.sleep(interval)
st.rerun()