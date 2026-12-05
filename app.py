from __future__ import annotations
import os
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from dotenv import load_dotenv

from bp.config import MARKETS, DEFAULT_SETTINGS, TIMEFRAMES
from bp.data import MarketDataHub
from bp.analysis import analyze_market
from bp.ui import apply_theme, render_signal, render_stage, render_market_chart

load_dotenv()
st.set_page_config(page_title="BLACK PYRAMID", page_icon="▲", layout="wide", initial_sidebar_state="expanded")
apply_theme()

if "settings" not in st.session_state:
    st.session_state.settings = DEFAULT_SETTINGS.copy()
if "last_analysis" not in st.session_state:
    st.session_state.last_analysis = None
if "data_hub" not in st.session_state:
    st.session_state.data_hub = MarketDataHub()

st.markdown("""
<div class="bp-header">
  <div class="bp-brand">▲ BLACK PYRAMID</div>
  <div class="bp-subtitle">INSTITUTIONAL MARKET INTELLIGENCE · SMC · VOLUME PROFILE · FUNDAMENTAL CONTEXT</div>
</div>
""", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("## CONTROL CENTER")
    asset_class = st.selectbox("Market", ["Forex", "Gold", "Crypto"], index=0)
    symbols = [s for s, meta in MARKETS.items() if meta["class"] == asset_class]
    symbol = st.selectbox("Trading pair", symbols, index=0)
    st.caption(MARKETS[symbol]["description"])
    st.divider()
    st.markdown("### EXECUTION SETTINGS")
    st.session_state.settings["min_rr"] = st.number_input("Minimum R:R", min_value=1.0, max_value=5.0, value=float(st.session_state.settings["min_rr"]), step=0.25)
    st.session_state.settings["risk_pct"] = st.number_input("Risk per trade (%)", min_value=0.1, max_value=2.0, value=float(st.session_state.settings["risk_pct"]), step=0.1)
    st.session_state.settings["account_balance"] = st.number_input("Account balance (USD)", min_value=0.0, value=float(st.session_state.settings["account_balance"]), step=100.0)
    st.session_state.settings["session_filter"] = st.toggle("Session filter (Forex/Gold)", value=st.session_state.settings["session_filter"])
    st.session_state.settings["news_buffer"] = st.number_input("News blackout buffer (minutes)", min_value=0, max_value=120, value=int(st.session_state.settings["news_buffer"]), step=5)
    st.session_state.settings["partial_pct"] = st.slider("TP1 partial close (%)", 10, 90, int(st.session_state.settings["partial_pct"]), 5)
    st.divider()
    run = st.button("▶ RUN FULL ANALYSIS", type="primary", use_container_width=True)
    check = st.button("CHECK DATA CONNECTIONS", use_container_width=True)
    st.caption("The system analyzes only the selected symbol. No automatic order execution.")

st.markdown("### MARKET OVERVIEW")
now_local = datetime.now(ZoneInfo("Africa/Cairo"))
c1, c2, c3, c4 = st.columns(4)
c1.metric("LOCAL TIME", now_local.strftime("%H:%M:%S"))
c2.metric("MARKET", asset_class.upper())
c3.metric("SELECTED SYMBOL", symbol)
c4.metric("ENGINE", "READY")

hub: MarketDataHub = st.session_state.data_hub

if check:
    with st.spinner("Testing configured market data providers..."):
        statuses = hub.check_connections(symbol)
    st.markdown("#### DATA SOURCE DIAGNOSTICS")
    for name, status in statuses.items():
        st.write(("🟢 " if status["ok"] else "🟠 ") + f"**{name}** — {status['message']}")

if run:
    with st.spinner(f"Collecting multi-timeframe data and analyzing {symbol}..."):
        result = analyze_market(symbol, MARKETS[symbol], hub, st.session_state.settings)
        st.session_state.last_analysis = result

result = st.session_state.last_analysis
if result is None:
    st.info("Select a market and press **RUN FULL ANALYSIS** to start the institutional workflow.")
    st.markdown("#### ANALYSIS WORKFLOW")
    cols = st.columns(4)
    for col, (n, title, desc) in zip(cols, [
        ("01", "CONTEXT", "D1/H4 bias · sessions · news status · liquidity draw"),
        ("02", "NARRATIVE", "Premium/Discount · sweeps · OB/FVG · Volume Profile"),
        ("03", "EXECUTION", "H1 scenario · M15 setup · M5 confirmation"),
        ("04", "MANAGEMENT", "Entry · invalidation SL · TP1/TP2 · partials · BE"),
    ]):
        with col:
            st.markdown(f'<div class="bp-card"><div class="bp-step">{n}</div><h4>{title}</h4><span>{desc}</span></div>', unsafe_allow_html=True)
else:
    st.markdown("---")
    render_signal(result)
    st.markdown("### SOP STAGE MONITOR")
    stages = st.columns(4)
    for col, stage in zip(stages, result["stages"]):
        with col:
            render_stage(stage)
    st.markdown("### MULTI-TIMEFRAME STRUCTURE")
    tf_cols = st.columns(5)
    for col, tf in zip(tf_cols, ["D1", "H4", "H1", "M15", "M5"]):
        info = result["timeframes"].get(tf, {})
        with col:
            st.markdown(f'<div class="bp-card"><div class="bp-muted">{tf}</div><h3>{info.get("bias","N/A")}</h3><div>{info.get("structure","No data")}</div><small>{info.get("detail","")}</small></div>', unsafe_allow_html=True)
    st.markdown("### PRICE ACTION & VOLUME PROFILE")
    chart_col, profile_col = st.columns([2.2, 1])
    with chart_col:
        render_market_chart(result.get("chart"))
    with profile_col:
        vp = result.get("volume_profile", {})
        st.markdown('<div class="bp-card"><h4>VOLUME PROFILE</h4>', unsafe_allow_html=True)
        for key in ["POC", "VAH", "VAL", "HVN"]:
            val = vp.get(key)
            st.metric(key, f"{val:.5f}" if isinstance(val, (float, int)) else "Unavailable")
        st.markdown("</div>", unsafe_allow_html=True)
    st.markdown("### SOP CHECKLIST")
    for item in result.get("checklist", []):
        icon = "🟢" if item["passed"] else "🟠" if item.get("warning") else "🔴"
        st.write(f"{icon} **{item['name']}** — {item['detail']}")
    st.markdown("### DATA INTEGRITY")
    st.write(f"**Analysis time:** {result.get('analysis_time','N/A')} · **Primary source:** {result.get('source','N/A')}")
    for tf, meta in result.get("data_meta", {}).items():
        st.caption(f"{tf}: {meta.get('source','N/A')} · {meta.get('rows',0)} candles · last candle {meta.get('last_time','N/A')}")
    if result.get("warnings"):
        st.warning(" | ".join(result["warnings"]))
    st.caption("Educational decision-support software. Signals are conditional scenarios, not guaranteed outcomes or financial advice.")

st.markdown("---")
st.markdown('<div class="bp-footer">BLACK PYRAMID · BUILD 1.0.0 · DATA-DRIVEN · NO TRADE IS A VALID DECISION</div>', unsafe_allow_html=True)
