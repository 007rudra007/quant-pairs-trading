import streamlit as st
import pandas as pd
import numpy as np
import requests
import plotly.express as px

API_URL = "http://localhost:8000"

st.set_page_config(page_title="Aladdin Streamlit MVP", layout="wide", page_icon="📈")

st.title("Aladdin Risk & Monitoring Dashboard (Phase 6)")
st.markdown("Upload a portfolio or configure weights to simulate VaR and view AI agent telemetry.")

# ---- Sidebar Configuration ----
with st.sidebar:
    st.header("Portfolio Configuration")
    ptf_value = st.number_input("Portfolio Value (INR)", value=10000000, step=100000)
    lookback = st.slider("Lookback Days", 60, 500, 252)
    
    st.subheader("Manual Weights")
    ticker_1 = st.text_input("Ticker 1", "RELIANCE.NS")
    w1 = st.slider(f"Weight: {ticker_1}", 0.0, 1.0, 0.4)
    ticker_2 = st.text_input("Ticker 2", "TCS.NS")
    w2 = st.slider(f"Weight: {ticker_2}", 0.0, 1.0, 0.6)
    
    if st.button("Run Portfolio Simulation"):
        st.session_state["run_sim"] = True

if st.session_state.get("run_sim"):
    st.success("Simulation trigger sent.")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Simulated VaR Heatmap")
        # Mocking a VaR surface for demonstration
        var_data = np.random.normal(-0.02, 0.01, (10, 10))
        fig = px.imshow(var_data, color_continuous_scale='RdBu_r', 
                        title="99% Value at Risk (VaR) Matrix",
                        labels=dict(x="Asset B Beta", y="Asset A Beta", color="VaR Constraint"))
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("Compliance Run")
        payload = {
            "weights": {ticker_1: w1, ticker_2: w2},
            "sectors": {ticker_1: "Energy", ticker_2: "IT"},
            "betas": {ticker_1: 1.1, ticker_2: 0.8},
            "fno_tickers": [],
            "cash_pct": 5.0,
            "leverage": 1.0,
            "portfolio_value": ptf_value
        }
        try:
            res = requests.post(f"{API_URL}/portfolio/compliance", json=payload)
            if res.status_code == 200:
                comp_data = res.json()
                if comp_data.get("passed"):
                    st.success("SEBI Compliance: PASSED")
                else:
                    st.error(f"SEBI Compliance: FAILED ({len(comp_data.get('errors', []))} Violations)")
                
                st.json(comp_data)
            else:
                st.error("API Error connecting to Aladdin Backend.")
        except Exception as e:
            st.warning("Ensure FastAPI backend is running on port 8000.")
            st.code(str(e))

    st.subheader("LangGraph Multi-Agent Telemetry")
    # Fetch from /agents/debate or similar if implemented, else mock the trace
    st.info("Agent pipeline traces will stream here. (Connect ELK logs to map raw LangGraph traces).")
    trace_df = pd.DataFrame({
        "timestamp": pd.date_range(start="2026-04-03", periods=4, freq="min"),
        "agentNode": ["DataFetcher", "MacroAgent", "QuantAgent", "ConsensusAgent"],
        "status": ["SUCCESS", "SUCCESS", "SUCCESS", "PENDING"],
        "message": ["Fetched 5y data", "Extracted hawkish RBI sentiment", "GARCH vol spiked", "Awaiting deliberation"]
    })
    st.dataframe(trace_df, use_container_width=True)
