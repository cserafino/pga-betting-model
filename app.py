import os
import sys
import pandas as pd
import streamlit as st

# Ensure src/ modules are importable
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from data_loader import load_field
from simulator import simulate_tournament
from edge_finder import evaluate_kalshi, evaluate_novig, evaluate_prizepicks
from kalshi_loader import fetch_open_golf_events, fetch_kalshi_event_markets
from novig_loader import fetch_novig_markets

st.set_page_config(page_title="PGA Betting Model", page_icon="⛳", layout="wide")
st.title("⛳ PGA Tour Monte Carlo & +EV Finder")

# --- Sidebar Controls ---
st.sidebar.header("Simulation Settings")
n_sims = st.sidebar.selectbox("Monte Carlo Iterations", [5000, 10000, 25000], index=1)
field_avg_score = st.sidebar.number_input("Field Avg Score", value=71.2, step=0.1)

st.sidebar.subheader("Round 1 Wave Adjustments (Strokes)")
st.sidebar.caption("Negative = easier/calm, Positive = harder/windy")
r1_am = st.sidebar.slider("R1 AM Wave (0)", -1.5, 1.5, -0.3, 0.1)
r1_pm = st.sidebar.slider("R1 PM Wave (1)", -1.5, 1.5, 0.5, 0.1)

st.sidebar.subheader("Round 2 Wave Adjustments (Strokes)")
r2_am = st.sidebar.slider("R2 AM Wave (0)", -1.5, 1.5, 0.0, 0.1)
r2_pm = st.sidebar.slider("R2 PM Wave (1)", -1.5, 1.5, 0.0, 0.1)

st.sidebar.subheader("Course Fit Weights")
w_ott = st.sidebar.slider("SG: Off-the-Tee", 0.5, 1.5, 1.0, 0.05)
w_app = st.sidebar.slider("SG: Approach", 0.5, 1.5, 1.15, 0.05)
w_arg = st.sidebar.slider("SG: Around-the-Green", 0.5, 1.5, 0.9, 0.05)
w_putt = st.sidebar.slider("SG: Putting", 0.5, 1.5, 0.85, 0.05)

# Optional: upload a new weekly CSV straight from your phone/browser
uploaded_file = st.sidebar.file_uploader("Upload Weekly field.csv (optional)", type=["csv"])

if uploaded_file is not None:
    field_df = pd.read_csv(uploaded_file)
    field_df.columns = [c.strip().lower() for c in field_df.columns]
    if "std_dev" not in field_df.columns:
        field_df["std_dev"] = 2.85
    if "wave" not in field_df.columns:
        field_df["wave"] = 0
else:
    csv_file = os.path.join(os.path.dirname(__file__), "data", "raw", "field.csv")
    field_df = load_field(source="csv", csv_path=csv_file)

players_list = field_df["player"].tolist()

# --- Tabs for Mobile-Friendly Navigation ---
tab_sim, tab_kalshi, tab_novig, tab_pp = st.tabs(
    ["📊 Simulator", "Kalshi (+EV)", "Novig (+EV)", "PrizePicks (R1)"]
)

# Run simulation (cached by inputs so sliders feel snappy)
@st.cache_data(show_spinner=False)
def run_sim(df, sims, avg_score, weights, r1_adj, r2_adj, r1_lines_dict):
    return simulate_tournament(
        field=df,
        n_sims=sims,
        field_avg_score=avg_score,
        cut_rank=min(65, len(df)),
        course_weights=weights,
        r1_wave_adj=r1_adj,
        r2_wave_adj=r2_adj,
        r1_lines=r1_lines_dict,
    )

# Default PrizePicks R1 lines editable in the PrizePicks tab
default_pp_lines = pd.DataFrame({
    "player": players_list[:5],
    "r1_line": [68.5, 69.5, 69.5, 69.5, 70.5][: len(players_list[:5])],
})

with tab_pp:
    st.subheader("PrizePicks R1 Stroke Lines")
    st.caption("Edit or add lines below, then view which legs clear 2-Pick Power (57.74%) or 5-Pick Flex (54.25%).")
    edited_pp = st.data_editor(
        default_pp_lines,
        num_rows="dynamic",
        use_container_width=True,
        key="pp_editor",
    )
    r1_lines_dict = {
        str(row["player"]): float(row["r1_line"])
        for _, row in edited_pp.dropna().iterrows()
    }

sim_out = run_sim(
    field_df,
    n_sims,
    field_avg_score,
    {"ott": w_ott, "app": w_app, "arg": w_arg, "putt": w_putt},
    {0: r1_am, 1: r1_pm},
    {0: r2_am, 1: r2_pm},
    r1_lines_dict,
)

with tab_sim:
    st.subheader(f"Fair Probabilities ({n_sims:,} sims)")
    display_cols = [
        "player", "wave", "win_prob", "top5_prob", "top10_prob",
        "top20_prob", "make_cut_prob", "exp_r1_score", "kalshi_win_¢"
    ]
    st.dataframe(sim_out[display_cols], use_container_width=True, hide_index=True)

with tab_kalshi:
    st.subheader("Kalshi Event Contracts")
    fee_mode = st.radio("Fee Mode", ["taker", "maker"], horizontal=True)

    # Auto-fetch controls
    col1, col2 = st.columns([2, 1])
    with col1:
        kw = st.text_input("Search Kalshi Golf Event (optional)", placeholder="e.g. American Express, Masters, PGA")
    with col2:
        st.write("")
        st.write("")
        if st.button("Fetch Live Kalshi Events", use_container_width=True):
            with st.spinner("Pulling open Kalshi markets..."):
                st.session_state["kalshi_events"] = fetch_open_golf_events(keyword=kw)

    kalshi_events = st.session_state.get("kalshi_events", [])
    if kalshi_events:
        ev_map = {f"{e['title']} ({e['event_ticker']})": e["event_ticker"] for e in kalshi_events}
        selected_label = st.selectbox("Select Event", list(ev_map.keys()))
        if st.button("Load Odds for Selected Event"):
            df_k = fetch_kalshi_event_markets(ev_map[selected_label])
            if not df_k.empty:
                st.session_state["kalshi_loaded_df"] = df_k[["player", "market", "price_cents"]]
            else:
                st.warning("No priced YES markets found for that event.")

    default_kalshi = st.session_state.get(
        "kalshi_loaded_df",
        pd.DataFrame([
            {"player": players_list[0], "market": "win", "price_cents": 22},
            {"player": players_list[min(1, len(players_list)-1)], "market": "top5", "price_cents": 52},
        ]),
    )
    edited_kalshi = st.data_editor(default_kalshi, num_rows="dynamic", use_container_width=True, key="kalshi_editor")
    kalshi_markets = edited_kalshi.dropna().to_dict("records")
    if kalshi_markets:
        k_res = evaluate_kalshi(sim_out, kalshi_markets, fee_mode=fee_mode)
        st.dataframe(k_res, use_container_width=True, hide_index=True)

with tab_novig:
    st.subheader("Novig Exchange (+EV)")

    col1, col2 = st.columns([2, 1])
    with col1:
        novig_league = st.text_input("Novig League", value="PGA")
    with col2:
        st.write("")
        st.write("")
        if st.button("Fetch Live Novig Odds", use_container_width=True):
            key_id = st.secrets.get("NOVIG_KEY_ID", "")
            pem_str = st.secrets.get("NOVIG_PEM", "")
            if not key_id or not pem_str:
                st.error("Add NOVIG_KEY_ID and NOVIG_PEM in Streamlit Cloud Settings → Secrets.")
            else:
                with st.spinner("Pulling live Novig PGA order book..."):
                    try:
                        df_n = fetch_novig_markets(key_id, pem_str, league=novig_league)
                        if not df_n.empty:
                            st.session_state["novig_loaded_df"] = df_n[["player", "market", "american_odds"]]
                            st.success(f"Loaded {len(df_n)} live Novig prices.")
                        else:
                            st.warning("No active PGA markets with resting liquidity found on Novig right now.")
                    except Exception as e:
                        st.error(f"Novig API error: {e}")

    default_novig = st.session_state.get(
        "novig_loaded_df",
        pd.DataFrame([
            {"player": players_list[0], "market": "win", "american_odds": 350},
            {"player": players_list[min(1, len(players_list)-1)], "market": "top5", "american_odds": -105},
        ]),
    )
    edited_novig = st.data_editor(default_novig, num_rows="dynamic", use_container_width=True, key="novig_editor")
    novig_markets = edited_novig.dropna().to_dict("records")
    if novig_markets:
        n_res = evaluate_novig(sim_out, novig_markets)
        st.dataframe(n_res, use_container_width=True, hide_index=True)

with tab_pp:
    st.subheader("PrizePicks Edge Flags")
    pp_res = evaluate_prizepicks(sim_out)
    st.dataframe(pp_res, use_container_width=True, hide_index=True)
