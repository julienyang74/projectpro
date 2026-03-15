"""
Heston Family Option Pricing & Calibration App
===============================================
Run with:  streamlit run app.py

Features:
  - Upload a vol-surface CSV (or use built-in sample data)
  - Input market parameters: spot, rates, dividend yield, valuation date
  - Choose model: Heston / Bates / Double Heston
  - Run calibration and inspect results (params + residuals + surface plots)
  - Price individual vanilla, binary, or variance-swap contracts
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import io
import threading
import time
from datetime import date

# ── local modules ──────────────────────────────────────────────────────────
from models import (
    HestonParams, BatesParams, DoubleHestonParams,
    vanilla_price, implied_vol, bs_price,
    binary_cash_or_nothing, binary_asset_or_nothing,
    variance_swap_strike, maturity_to_years,
    validate_params, validate_price, ValidationIssue,
)
from calibration import calibrate, calibrate_parallel, compute_residuals, CalibrationResult
from data_utils import parse_vol_surface_csv, surface_to_dataframe, generate_sample_csv
from spread import quote_vanilla, quote_binary, quote_varswap


# ──────────────────────────────────────────────────────────────────────────
# PAGE CONFIG
# ──────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Heston Suite",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ──────────────────────────────────────────────────────────────────────────
# CUSTOM CSS  (dark, finance-grade aesthetic)
# ──────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600&family=IBM+Plex+Sans:wght@300;400;600&display=swap');

html, body, [class*="css"] {
    font-family: 'IBM Plex Sans', sans-serif;
}
code, .stCode, [data-testid="stMetricValue"] {
    font-family: 'IBM Plex Mono', monospace !important;
}

/* Main background */
.main .block-container { padding-top: 1.5rem; max-width: 1400px; }

/* Sidebar */
[data-testid="stSidebar"] { background: #0d1117; border-right: 1px solid #21262d; }
[data-testid="stSidebar"] .stMarkdown, [data-testid="stSidebar"] label { color: #c9d1d9 !important; }

/* Metric cards */
[data-testid="stMetric"] {
    background: #161b22;
    border: 1px solid #30363d;
    border-radius: 8px;
    padding: 14px 18px;
}
[data-testid="stMetricLabel"] { color: #8b949e !important; font-size: 0.78rem !important; text-transform: uppercase; letter-spacing: 0.08em; }
[data-testid="stMetricValue"] { color: #58a6ff !important; font-size: 1.5rem !important; }

/* Section headers */
h1 { color: #e6edf3 !important; font-weight: 600; }
h2 { color: #c9d1d9 !important; font-weight: 600; border-bottom: 1px solid #21262d; padding-bottom: 0.3rem; }
h3 { color: #8b949e !important; font-weight: 400; text-transform: uppercase; font-size: 0.78rem; letter-spacing: 0.1em; }

/* Tabs */
[data-testid="stTabs"] button { color: #8b949e; font-size: 0.9rem; }
[data-testid="stTabs"] button[aria-selected="true"] { color: #58a6ff !important; border-bottom: 2px solid #58a6ff; }

/* Buttons */
.stButton button {
    background: #238636; color: #fff; border: 1px solid #2ea043;
    border-radius: 6px; font-weight: 600; transition: background 0.2s;
}
.stButton button:hover { background: #2ea043; }

/* Info boxes */
.stAlert { border-radius: 6px; }

/* DataFrame */
[data-testid="stDataFrame"] { border: 1px solid #21262d; border-radius: 8px; }
</style>
""", unsafe_allow_html=True)


# ──────────────────────────────────────────────────────────────────────────
# VALIDATION DISPLAY HELPER
# ──────────────────────────────────────────────────────────────────────────

def render_validation_issues(issues, context=""):
    """
    Render a list of ValidationIssue objects in the Streamlit UI.
    Errors → st.error, Warnings → st.warning, Info → st.info.
    Returns True if any errors were found.
    """
    if not issues:
        return False
    has_error = False
    for issue in issues:
        icon = {"error": "❌", "warning": "⚠️", "info": "ℹ️"}.get(issue.level, "·")
        prefix = f"**[{issue.test.upper()}]** " if issue.test else ""
        msg = f"{icon} {prefix}{issue.message}"
        if issue.level == "error":
            st.error(msg)
            has_error = True
        elif issue.level == "warning":
            st.warning(msg)
        else:
            st.info(msg)
    return has_error


defaults = {
    "market_data": [],
    "df_surface": None,
    "calib_result": None,
    "params": None,
    "calib_results_all": {},   # {"Heston": CalibrationResult, "Bates": ..., "DoubleHeston": ...}
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v


# ──────────────────────────────────────────────────────────────────────────
# SIDEBAR  — Market parameters
# ──────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 📊 Market Parameters")

    val_date = st.date_input("Valuation Date", value=date.today(),
                             min_value=date(2010, 1, 1),
                             max_value=date(2100, 12, 31))

    spot = st.number_input("Spot Price  S₀", min_value=1.0, value=4427.61,
                            step=10.0, format="%.2f")
    r    = st.number_input("Risk-Free Rate  r (%)", min_value=-5.0, max_value=30.0,
                            value=5.0, step=0.1, format="%.3f") / 100.0
    q    = st.number_input("Dividend Yield  q (%)", min_value=0.0, max_value=20.0,
                            value=1.5, step=0.1, format="%.3f") / 100.0

    st.markdown("---")
    st.markdown("## ⚙️ Model Selection")
    model_name = st.selectbox(
        "Stochastic Vol Model",
        ["Heston", "Bates", "DoubleHeston"],
        format_func=lambda x: {"Heston": "Heston (1993)",
                                "Bates":  "Bates (1996)",
                                "DoubleHeston": "Double Heston (2009)"}[x],
    )

    opt_type_surface = st.selectbox("Option Type (surface)", ["call", "put"])

    st.markdown("---")
    st.markdown("## 🔧 Calibration Settings")
    use_price = st.checkbox("Minimise price error (vs IV error)", value=False)
    de_maxiter = st.slider("DE Max Iterations", 30, 500, 150, 10)
    de_popsize = st.slider("DE Population Size", 5, 20, 8, 1,
                           help="Lower = faster. 8 is a good balance.")
    fast_mode_all = st.checkbox(
        "⚡ Fast Mode for 'Calibrate All 3'", value=True,
        help="Uses a shorter DE sweep (≈⅓ iterations) followed by a full L-BFGS-B polish. "
             "Typically 2–3× faster with negligible loss in accuracy. "
             "Disable if RMSE > 1% after calibration."
    )

    st.markdown("---")
    st.markdown("<small style='color:#484f58'>Heston (1993) · Bates (1996) · Christoffersen et al. (2009)</small>",
                unsafe_allow_html=True)


# ──────────────────────────────────────────────────────────────────────────
# MAIN AREA — Tabs
# ──────────────────────────────────────────────────────────────────────────
st.title("📈 Heston Family · Pricing & Calibration Suite")

tab_data, tab_calib, tab_price, tab_exotic = st.tabs([
    "📂 Data Input",
    "🎯 Calibration",
    "💰 Vanilla Pricing",
    "🔮 Exotic Instruments",
])


# ══════════════════════════════════════════════════════════════════════════
# TAB 1 — DATA INPUT
# ══════════════════════════════════════════════════════════════════════════
with tab_data:
    st.header("Volatility Surface Input")

    col_up, col_sample = st.columns([2, 1])
    with col_up:
        uploaded = st.file_uploader(
            "Upload CSV vol surface", type=["csv"],
            help="CSV with maturity rows and strike moneyness columns (see sample format below)."
        )
    with col_sample:
        st.markdown("<br>", unsafe_allow_html=True)
        sample_csv = generate_sample_csv()
        st.download_button(
            "⬇ Download Sample CSV",
            data=sample_csv,
            file_name="sample_vol_surface.csv",
            mime="text/csv",
        )

    # Parse CSV
    if uploaded is not None:
        try:
            text = uploaded.read().decode("utf-8")
            df_surf, mkt_data = parse_vol_surface_csv(
                text, spot=spot, r=r, q=q, option_type=opt_type_surface
            )
            st.session_state["df_surface"]  = df_surf
            st.session_state["market_data"] = mkt_data
            st.success(f"✅ Loaded {len(mkt_data)} data points from uploaded file.")
        except Exception as e:
            st.error(f"CSV parsing error: {e}")
    else:
        # Auto-load sample data
        if not st.session_state["market_data"]:
            df_surf, mkt_data = parse_vol_surface_csv(
                generate_sample_csv(), spot=spot, r=r, q=q, option_type=opt_type_surface
            )
            st.session_state["df_surface"]  = df_surf
            st.session_state["market_data"] = mkt_data
        st.info("ℹ️ Using built-in sample data. Upload your own CSV to override.")

    # ── Display vol surface ────────────────────────────────────────────────
    if st.session_state["df_surface"] is not None:
        df_surf = st.session_state["df_surface"]

        st.subheader("Implied Volatility Surface (%)")
        st.dataframe(
            df_surf.style.background_gradient(cmap="RdYlGn_r", axis=None)
                         .format("{:.2f}"),
            use_container_width=True,
        )

        # 3D surface plot
        st.subheader("3D Volatility Surface")
        try:
            x_labels = df_surf.columns.tolist()
            y_labels = df_surf.index.tolist()
            z_vals   = df_surf.values.astype(float)

            fig3d = go.Figure(data=[go.Surface(
                z=z_vals,
                x=x_labels,
                y=y_labels,
                colorscale="RdYlGn_r",
                colorbar=dict(title="IV (%)", thickness=15),
            )])
            fig3d.update_layout(
                scene=dict(
                    xaxis_title="Moneyness",
                    yaxis_title="Maturity",
                    zaxis_title="IV (%)",
                    bgcolor="#0d1117",
                    xaxis=dict(gridcolor="#21262d"),
                    yaxis=dict(gridcolor="#21262d"),
                    zaxis=dict(gridcolor="#21262d"),
                ),
                paper_bgcolor="#0d1117",
                font=dict(color="#c9d1d9", family="IBM Plex Mono"),
                margin=dict(l=0, r=0, t=30, b=0),
                height=500,
            )
            st.plotly_chart(fig3d, use_container_width=True)
        except Exception as e:
            st.warning(f"Could not render 3D chart: {e}")

        # Summary
        mkt = st.session_state["market_data"]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Data Points", len(mkt))
        c2.metric("Maturities",  df_surf.shape[0])
        c3.metric("Strikes",     df_surf.shape[1])
        c4.metric("IV Range (%)", f"{df_surf.min().min():.1f} – {df_surf.max().max():.1f}")


# ══════════════════════════════════════════════════════════════════════════
# TAB 2 — CALIBRATION
# ══════════════════════════════════════════════════════════════════════════
with tab_calib:
    st.header(f"Calibration · {model_name}")

    if not st.session_state["market_data"]:
        st.warning("Load a vol surface in the **Data Input** tab first.")
    else:
        col_run, col_run_all, col_info = st.columns([1, 1, 3])
        with col_run:
            run_calib = st.button("▶ Run Calibration", type="primary",
                                   use_container_width=True)
        with col_run_all:
            run_calib_all = st.button("▶▶ Calibrate All 3 Models", type="secondary",
                                       use_container_width=True,
                                       help="Runs Heston → Bates → DoubleHeston sequentially. "
                                            "Enables composite best-bid / best-offer quotes.")
        with col_info:
            n_pts = len(st.session_state["market_data"])
            model_params_count = {"Heston": 5, "Bates": 8, "DoubleHeston": 10}
            st.info(f"Model: **{model_name}**  |  Data points: **{n_pts}**  |  "
                    f"Parameters: **{model_params_count[model_name]}**  |  "
                    f"Objective: **{'Price RMSE' if use_price else 'IV RMSE (vol%)'}**")

        if run_calib:
            progress_bar = st.progress(0, text="Initialising global search…")
            status_text  = st.empty()
            counter = [0]

            def _progress(it, rmse):
                counter[0] = it
                pct = min(int(it / de_maxiter * 80), 80)
                progress_bar.progress(pct, text=f"DE iteration {it} · RMSE = {rmse:.4f} vol%")
                status_text.text(f"Best RMSE so far: {rmse:.4f} vol%")

            with st.spinner("Calibrating…"):
                result = calibrate(
                    st.session_state["market_data"],
                    S=spot, r=r, q=q,
                    model_name=model_name,
                    use_price=use_price,
                    de_maxiter=de_maxiter,
                    de_popsize=de_popsize,
                    fast_mode=False,
                    progress_callback=_progress,
                )
            progress_bar.progress(100, text="Done ✓")
            status_text.empty()

            st.session_state["calib_result"] = result
            st.session_state["params"]       = result.params

        if run_calib_all:
            all_models   = ["Heston", "Bates", "DoubleHeston"]
            all_labels   = {"Heston": "Heston (1993)", "Bates": "Bates (1996)",
                            "DoubleHeston": "Double Heston (2009)"}

            mode_label = "⚡ Fast Mode" if fast_mode_all else "Standard Mode"
            overall_bar  = st.progress(0, text=f"Starting parallel calibration ({mode_label})…")
            model_status = st.empty()
            model_status.info(
                f"🔄 Calibrating **Heston · Bates · Double Heston** in parallel — {mode_label}…"
            )

            import multiprocessing as mp
            n_workers = min(3, mp.cpu_count())
            model_status.info(
                f"🔄 Calibrating all 3 models in parallel "
                f"({n_workers} workers, {mode_label})…"
            )

            with st.spinner(f"Running parallel calibration on {n_workers} cores…"):
                results_all = calibrate_parallel(
                    st.session_state["market_data"],
                    S=spot, r=r, q=q,
                    models=all_models,
                    use_price=use_price,
                    de_maxiter=de_maxiter,
                    de_popsize=de_popsize,
                    fast_mode=fast_mode_all,
                    n_workers=n_workers,
                )

            overall_bar.progress(100, text="All 3 models done ✓")
            rmse_summary = "  ·  ".join(
                f"{all_labels[mn]}: {results_all[mn].rmse:.4f}%" for mn in all_models
            )
            model_status.success(f"✅ All 3 models calibrated in parallel — {rmse_summary}")
            st.session_state["calib_results_all"] = results_all
            # Also set the sidebar-selected model as the active single-model result
            st.session_state["calib_result"] = results_all[model_name]
            st.session_state["params"]       = results_all[model_name].params

        # ── Display calibration results ────────────────────────────────────
        if st.session_state["calib_result"] is not None:
            res: CalibrationResult = st.session_state["calib_result"]

            if res.success:
                st.success(f"✅ {res.message}")
            else:
                st.error(f"❌ {res.message}")

            # ── Validation checks ──────────────────────────────────────────
            if res.validation_issues:
                with st.expander("🔍 Model Validation Checks", expanded=res.has_errors):
                    render_validation_issues(res.validation_issues,
                                             context="post-calibration")
            else:
                st.success("✅ All post-calibration validation checks passed "
                           "(Feller condition, forward price, RMSE threshold).")

            # Param cards
            st.subheader("Calibrated Parameters")
            param_items = list(res.param_dict.items())
            cols = st.columns(min(len(param_items), 5))
            for i, (k, v) in enumerate(param_items):
                cols[i % len(cols)].metric(k, f"{v:.5f}")

            # Residual table + chart
            st.subheader("Model vs Market IV")
            residuals = compute_residuals(
                st.session_state["market_data"], spot, r, q, res.params
            )
            df_res = pd.DataFrame(residuals)

            # ── Residual heatmap ───────────────────────────────────────────
            if not df_res.empty and "error" in df_res.columns:
                try:
                    mats = sorted(df_res["T"].unique())
                    ks   = sorted(df_res["K"].unique())
                    err_grid = np.full((len(mats), len(ks)), np.nan)
                    for _, row in df_res.iterrows():
                        ti = mats.index(row["T"])
                        ki = ks.index(row["K"])
                        err_grid[ti, ki] = row["error"]

                    y_labels_res = [f"{t:.2f}Y" for t in mats]
                    x_labels_res = [f"{k:.0f}" for k in ks]

                    fig_hm = go.Figure(data=go.Heatmap(
                        z=err_grid,
                        x=x_labels_res,
                        y=y_labels_res,
                        colorscale="RdBu",
                        zmid=0,
                        colorbar=dict(title="Error (vol%)", thickness=15),
                        text=np.round(err_grid, 2),
                        texttemplate="%{text}",
                    ))
                    fig_hm.update_layout(
                        title="IV Calibration Error Heatmap (Model − Market, vol%)",
                        xaxis_title="Strike K",
                        yaxis_title="Maturity",
                        paper_bgcolor="#0d1117",
                        plot_bgcolor="#0d1117",
                        font=dict(color="#c9d1d9", family="IBM Plex Mono"),
                        height=400,
                    )
                    st.plotly_chart(fig_hm, use_container_width=True)
                except Exception:
                    pass

            # Scatter: market vs model IV
            fig_scatter = go.Figure()
            for T_val in sorted(df_res["T"].unique()):
                sub = df_res[df_res["T"] == T_val].dropna(subset=["market_iv", "model_iv"])
                if sub.empty:
                    continue
                lbl = f"T={T_val:.2f}Y"
                fig_scatter.add_trace(go.Scatter(
                    x=sub["K"], y=sub["market_iv"], mode="markers",
                    name=f"{lbl} mkt", marker=dict(symbol="circle", size=7),
                ))
                fig_scatter.add_trace(go.Scatter(
                    x=sub["K"], y=sub["model_iv"], mode="lines",
                    name=f"{lbl} model", line=dict(dash="dot"),
                ))
            fig_scatter.update_layout(
                title="Market IV vs Model IV by Maturity",
                xaxis_title="Strike K",
                yaxis_title="Implied Volatility (%)",
                paper_bgcolor="#0d1117",
                plot_bgcolor="#0d1117",
                font=dict(color="#c9d1d9"),
                legend=dict(orientation="h", yanchor="bottom", y=1.02),
                height=450,
            )
            st.plotly_chart(fig_scatter, use_container_width=True)

            # Raw residuals table
            with st.expander("📋 Full Residuals Table"):
                st.dataframe(
                    df_res.style.format({
                        "T": "{:.4f}", "K": "{:.2f}",
                        "market_iv": "{:.2f}", "model_iv": "{:.2f}", "error": "{:+.3f}"
                    }).background_gradient(subset=["error"], cmap="RdBu", vmin=-3, vmax=3),
                    use_container_width=True,
                )


# ══════════════════════════════════════════════════════════════════════════
# TAB 3 — VANILLA PRICING
# ══════════════════════════════════════════════════════════════════════════
with tab_price:
    st.header("Vanilla Option Pricing")

    if st.session_state["params"] is None:
        st.warning("Run **Calibration** first to obtain model parameters.")
    else:
        params       = st.session_state["params"]
        results_all  = st.session_state["calib_results_all"]
        multi_mode   = len(results_all) == 3

        if multi_mode:
            st.success("🟢 All 3 models calibrated — showing composite best-bid / best-offer quote.")
        else:
            st.info(f"Using calibrated **{params.model}** parameters.  "
                    f"_Calibrate all 3 models to enable composite quotes._")

        st.subheader("Single Contract Quote")
        c1, c2, c3, c4 = st.columns(4)
        p_K    = c1.number_input("Strike K",        value=float(round(spot, 2)), step=50.0, format="%.2f")
        p_T    = c2.number_input("Maturity T (yrs)", value=1.0, min_value=1/252, step=0.25, format="%.4f")
        p_type = c3.selectbox("Option Type", ["call", "put"])
        p_udl  = c4.selectbox("Underlying Type", ["index", "equity"],
                               format_func=lambda x: "Major Index (S&P, SX5E…)" if x=="index"
                                                      else "Liquid Equity (AAPL, LVMH…)")

        if st.button("💲 Compute Price", key="price_btn"):
            with st.spinner("Pricing…"):

                if multi_mode:
                    # ── Price with all three models ────────────────────────
                    model_quotes = {}
                    for mn, res_i in results_all.items():
                        try:
                            q_i = quote_vanilla(
                                spot, p_K, p_T, r, q, res_i.params,
                                option_type=p_type,
                                underlying_type=p_udl,
                                rmse=res_i.rmse,
                            )
                            model_quotes[mn] = q_i
                        except Exception as e:
                            st.warning(f"{mn} pricing failed: {e}")

                    if model_quotes:
                        # Composite: best bid = highest bid, best offer = lowest offer
                        best_bid_model   = max(model_quotes, key=lambda m: model_quotes[m].bid_price)
                        best_offer_model = min(model_quotes, key=lambda m: model_quotes[m].offer_price)
                        best_bid         = model_quotes[best_bid_model].bid_price
                        best_offer       = model_quotes[best_offer_model].offer_price
                        best_bid_iv      = model_quotes[best_bid_model].bid_iv
                        best_offer_iv    = model_quotes[best_offer_model].offer_iv

                        # ── Composite quote banner ─────────────────────────
                        st.markdown("---")
                        st.markdown("### 🏆 Composite Best Quote")
                        cb1, cb2, cb3, cb4 = st.columns(4)
                        cb1.metric("Best Bid",   f"{best_bid:.4f}",
                                   delta=f"{best_bid_iv:.3f}% IV", delta_color="off")
                        cb2.metric("Best Offer", f"{best_offer:.4f}",
                                   delta=f"{best_offer_iv:.3f}% IV", delta_color="off")
                        cb3.metric("Spread",     f"{best_offer - best_bid:.4f}",
                                   delta=f"{best_offer_iv - best_bid_iv:.3f} vol%", delta_color="off")
                        cb4.metric("Mid (avg)",  f"{(best_bid + best_offer)/2:.4f}")

                        st.caption(
                            f"Bid driven by **{best_bid_model}**  ·  "
                            f"Offer driven by **{best_offer_model}**"
                        )

                        # ── Per-model columns ──────────────────────────────
                        st.markdown("---")
                        st.markdown("#### Per-Model Breakdown")
                        model_cols = st.columns(len(model_quotes))
                        colors = {"Heston": "#58a6ff", "Bates": "#3fb950", "DoubleHeston": "#d2a8ff"}
                        labels = {"Heston": "Heston (1993)", "Bates": "Bates (1996)",
                                  "DoubleHeston": "Double Heston (2009)"}
                        for col, (mn, qi) in zip(model_cols, model_quotes.items()):
                            is_bid_driver   = (mn == best_bid_model)
                            is_offer_driver = (mn == best_offer_model)
                            badges = []
                            if is_bid_driver:   badges.append("🔵 BID")
                            if is_offer_driver: badges.append("🟢 OFFER")
                            badge_str = "  ".join(badges) if badges else ""
                            col.markdown(
                                f"<div style='border:1px solid {colors[mn]};"
                                f"border-radius:6px;padding:10px;margin-bottom:8px'>"
                                f"<b style='color:{colors[mn]}'>{labels[mn]}</b>"
                                f"<br><small style='color:#8b949e'>RMSE: {results_all[mn].rmse:.3f}%</small>"
                                f"{'<br><small>' + badge_str + '</small>' if badge_str else ''}"
                                f"</div>",
                                unsafe_allow_html=True,
                            )
                            col.metric("Bid",   f"{qi.bid_price:.4f}",
                                       delta=f"{qi.bid_iv:.3f}% IV", delta_color="off")
                            col.metric("Mid",   f"{qi.mid_price:.4f}",
                                       delta=f"{qi.mid_iv:.3f}% IV", delta_color="off")
                            col.metric("Offer", f"{qi.offer_price:.4f}",
                                       delta=f"{qi.offer_iv:.3f}% IV", delta_color="off")
                            col.metric("½ Spread", f"{qi.half_spread_iv*2:.3f} vol%")
                            with col.expander("Spread breakdown"):
                                for lbl, val in qi.spread_breakdown.items():
                                    st.markdown(f"**{lbl}**  \n{val}")

                else:
                    # ── Single model (unchanged behaviour) ────────────────
                    try:
                        rmse_val = (st.session_state["calib_result"].rmse
                                    if st.session_state["calib_result"] else None)
                        quote = quote_vanilla(
                            spot, p_K, p_T, r, q, params,
                            option_type=p_type,
                            underlying_type=p_udl,
                            rmse=rmse_val,
                        )
                        price_model = quote.mid_price
                        intrinsic   = max(spot * np.exp(-q*p_T) - p_K * np.exp(-r*p_T), 0.0) \
                                      if p_type=="call" else \
                                      max(p_K * np.exp(-r*p_T) - spot * np.exp(-q*p_T), 0.0)
                        all_issues = validate_price(
                            price_model, spot, p_K, p_T, r, q, params, p_type, check_pcp=True,
                        ) + validate_params(params, S=spot, r=r, q=q, T_check=p_T)
                    except Exception as e:
                        st.error(f"Pricing error: {e}")
                        quote, price_model, intrinsic, all_issues = None, None, None, []

                    if quote is not None:
                        st.markdown("#### 💹 Price Quote")
                        qc1, qc2, qc3 = st.columns(3)
                        qc1.metric("Bid",   f"{quote.bid_price:.4f}",
                                   delta=f"{quote.bid_iv:.3f}% IV",   delta_color="off")
                        qc2.metric("Mid",   f"{quote.mid_price:.4f}",
                                   delta=f"{quote.mid_iv:.3f}% IV",   delta_color="off")
                        qc3.metric("Offer", f"{quote.offer_price:.4f}",
                                   delta=f"{quote.offer_iv:.3f}% IV", delta_color="off")

                        st.markdown("#### 📐 Greeks & Structure")
                        cc1, cc2, cc3, cc4 = st.columns(4)
                        cc1.metric("Intrinsic Value",     f"{intrinsic:.4f}")
                        cc2.metric("Time Value",           f"{max(price_model - intrinsic, 0):.4f}")
                        cc3.metric("IV Spread (total)",    f"{quote.half_spread_iv*2:.3f} vol%")
                        cc4.metric("Price Spread (total)", f"{quote.offer_price - quote.bid_price:.4f}")

                        with st.expander("🔍 Spread Breakdown", expanded=False):
                            for label, value in quote.spread_breakdown.items():
                                col_l, col_r = st.columns([1, 2])
                                col_l.markdown(f"**{label}**")
                                col_r.markdown(value)

                        if all_issues:
                            render_validation_issues(all_issues, context="vanilla pricing")
                        else:
                            st.success("✅ Price validation passed.")

        # ── Smile strip ────────────────────────────────────────────────────
        st.subheader("Implied Volatility Smile / Skew")
        sc1, sc2 = st.columns(2)
        smile_T   = sc1.number_input("Tenor (yrs)", value=1.0, min_value=0.02, step=0.25, key="smile_T")
        smile_type = sc2.selectbox("Option Type", ["call", "put"], key="smile_ot")

        if st.button("📈 Plot Smile", key="smile_btn"):
            K_range = np.linspace(spot * 0.7, spot * 1.3, 40)
            ivs = []
            for k in K_range:
                try:
                    p = vanilla_price(spot, k, smile_T, r, q, params, option_type=smile_type)
                    iv = implied_vol(p, spot, k, smile_T, r, q, option_type=smile_type)
                    ivs.append(iv * 100.0 if not np.isnan(iv) else np.nan)
                except Exception:
                    ivs.append(np.nan)

            fig_smile = go.Figure()
            fig_smile.add_trace(go.Scatter(
                x=K_range, y=ivs, mode="lines+markers",
                line=dict(color="#58a6ff", width=2),
                marker=dict(size=5),
                name=f"{params.model} T={smile_T}Y",
            ))
            fig_smile.add_vline(x=spot, line_dash="dash", line_color="#f78166",
                                annotation_text="Spot", annotation_position="top right")
            fig_smile.update_layout(
                title=f"IV Smile — {params.model} — T={smile_T:.2f}Y",
                xaxis_title="Strike K",
                yaxis_title="Implied Vol (%)",
                paper_bgcolor="#0d1117",
                plot_bgcolor="#0d1117",
                font=dict(color="#c9d1d9"),
                height=400,
            )
            st.plotly_chart(fig_smile, use_container_width=True)

        # ── Term structure ─────────────────────────────────────────────────
        st.subheader("ATM Implied Vol Term Structure")
        if st.button("📉 Plot Term Structure", key="ts_btn"):
            tenors = [1/12, 2/12, 3/12, 6/12, 1.0, 1.5, 2.0, 3.0, 5.0, 7.0, 10.0]
            atm_ivs = []
            for t in tenors:
                try:
                    p  = vanilla_price(spot, spot, t, r, q, params, option_type="call")
                    iv = implied_vol(p, spot, spot, t, r, q, option_type="call")
                    atm_ivs.append(iv * 100.0 if not np.isnan(iv) else np.nan)
                except Exception:
                    atm_ivs.append(np.nan)

            fig_ts = go.Figure()
            fig_ts.add_trace(go.Scatter(
                x=tenors, y=atm_ivs, mode="lines+markers",
                line=dict(color="#3fb950", width=2),
                marker=dict(size=7),
            ))
            fig_ts.update_layout(
                title=f"ATM IV Term Structure — {params.model}",
                xaxis_title="Maturity (years)",
                yaxis_title="ATM Implied Vol (%)",
                paper_bgcolor="#0d1117",
                plot_bgcolor="#0d1117",
                font=dict(color="#c9d1d9"),
                height=380,
            )
            st.plotly_chart(fig_ts, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════
# TAB 4 — EXOTIC INSTRUMENTS
# ══════════════════════════════════════════════════════════════════════════
with tab_exotic:
    st.header("Exotic Instrument Pricing")

    if st.session_state["params"] is None:
        st.warning("Run **Calibration** first to obtain model parameters.")
    else:
        params      = st.session_state["params"]
        results_all = st.session_state["calib_results_all"]
        multi_mode  = len(results_all) == 3

        if multi_mode:
            st.success("🟢 All 3 models calibrated — composite quotes active.")
        else:
            st.info(f"Using calibrated **{params.model}** parameters.  "
                    f"_Calibrate all 3 models to enable composite quotes._")

        exotic_type = st.radio(
            "Instrument",
            ["Binary Option (Cash-or-Nothing)",
             "Binary Option (Asset-or-Nothing)",
             "Variance Swap"],
            horizontal=True,
        )
        st.markdown("---")

        # ── Binary options ─────────────────────────────────────────────────
        if "Binary" in exotic_type:
            st.subheader("Binary Option Pricer")
            bc1, bc2, bc3, bc4 = st.columns(4)
            b_K    = bc1.number_input("Strike K", value=float(round(spot, 2)),
                                       step=50.0, format="%.2f", key="b_K")
            b_T    = bc2.number_input("Maturity T (yrs)", value=1.0,
                                       min_value=1/252, step=0.25, key="b_T")
            b_type = bc3.selectbox("Option Type", ["call", "put"], key="b_otype")
            _      = bc4.markdown("")

            st.markdown(
                "_A **cash-or-nothing** call pays \\$1 if $S_T > K$; "
                "an **asset-or-nothing** call pays $S_T$ if $S_T > K$._"
            )

            if st.button("💲 Price Binary Option", key="bin_btn"):
                with st.spinner("Pricing…"):
                    bin_kind = "cash" if "Cash" in exotic_type else "asset"

                    if multi_mode:
                        bin_quotes = {}
                        for mn, res_i in results_all.items():
                            try:
                                bq = quote_binary(
                                    spot, b_K, b_T, r, q, res_i.params,
                                    option_type=b_type,
                                    binary_type=bin_kind,
                                    rmse=res_i.rmse,
                                )
                                bin_quotes[mn] = bq
                            except Exception as e:
                                st.warning(f"{mn} binary pricing failed: {e}")

                        if bin_quotes:
                            best_bid_m   = max(bin_quotes, key=lambda m: bin_quotes[m].bid_price)
                            best_offer_m = min(bin_quotes, key=lambda m: bin_quotes[m].offer_price)
                            best_bid     = bin_quotes[best_bid_m].bid_price
                            best_offer   = bin_quotes[best_offer_m].offer_price

                            st.markdown("---")
                            st.markdown("### 🏆 Composite Best Quote")
                            cb1, cb2, cb3, cb4 = st.columns(4)
                            cb1.metric("Best Bid",   f"{best_bid:.6f}",
                                       delta=f"{best_bid*100:.3f}%", delta_color="off")
                            cb2.metric("Best Offer", f"{best_offer:.6f}",
                                       delta=f"{best_offer*100:.3f}%", delta_color="off")
                            cb3.metric("Spread",     f"{best_offer - best_bid:.6f}")
                            cb4.metric("Mid (avg)",  f"{(best_bid+best_offer)/2:.6f}")
                            st.caption(
                                f"Bid driven by **{best_bid_m}**  ·  "
                                f"Offer driven by **{best_offer_m}**"
                            )

                            st.markdown("---")
                            st.markdown("#### Per-Model Breakdown")
                            model_cols = st.columns(len(bin_quotes))
                            colors = {"Heston": "#58a6ff", "Bates": "#3fb950", "DoubleHeston": "#d2a8ff"}
                            labels = {"Heston": "Heston (1993)", "Bates": "Bates (1996)",
                                      "DoubleHeston": "Double Heston (2009)"}
                            for col, (mn, bqi) in zip(model_cols, bin_quotes.items()):
                                badges = []
                                if mn == best_bid_m:   badges.append("🔵 BID")
                                if mn == best_offer_m: badges.append("🟢 OFFER")
                                col.markdown(
                                    f"<div style='border:1px solid {colors[mn]};border-radius:6px;"
                                    f"padding:10px;margin-bottom:8px'>"
                                    f"<b style='color:{colors[mn]}'>{labels[mn]}</b>"
                                    f"<br><small style='color:#8b949e'>RMSE: {results_all[mn].rmse:.3f}%</small>"
                                    f"{'<br><small>' + '  '.join(badges) + '</small>' if badges else ''}"
                                    f"</div>",
                                    unsafe_allow_html=True,
                                )
                                col.metric("Bid",   f"{bqi.bid_price:.6f}",
                                           delta=f"{bqi.bid_price*100:.3f}%", delta_color="off")
                                col.metric("Mid",   f"{bqi.mid_price:.6f}",
                                           delta=f"{bqi.mid_price*100:.3f}%", delta_color="off")
                                col.metric("Offer", f"{bqi.offer_price:.6f}",
                                           delta=f"{bqi.offer_price*100:.3f}%", delta_color="off")
                                col.metric("½ Spread", f"{bqi.half_spread_pct*2:.2f} payoff pts")
                                with col.expander("Spread breakdown"):
                                    for lbl, val in bqi.spread_breakdown.items():
                                        st.markdown(f"**{lbl}**  \n{val}")

                    else:
                        try:
                            rmse_val = (st.session_state["calib_result"].rmse
                                        if st.session_state["calib_result"] else None)
                            bquote = quote_binary(
                                spot, b_K, b_T, r, q, params,
                                option_type=b_type,
                                binary_type=bin_kind,
                                rmse=rmse_val,
                            )
                            from scipy.stats import norm as _norm
                            if b_T > 0:
                                _iv_atm = implied_vol(
                                    vanilla_price(spot, spot, b_T, r, q, params, "call"),
                                    spot, spot, b_T, r, q, "call"
                                )
                                _iv_atm = _iv_atm if not np.isnan(_iv_atm) else 0.2
                                d2 = (np.log(spot/b_K) + (r - q - 0.5*_iv_atm**2)*b_T) / \
                                     (_iv_atm * np.sqrt(b_T))
                                bs_bin = np.exp(-r*b_T) * (_norm.cdf(d2) if b_type=="call"
                                                            else _norm.cdf(-d2))
                            else:
                                bs_bin = np.nan
                        except Exception as e:
                            st.error(f"Pricing error: {e}")
                            bquote, bs_bin = None, np.nan

                        if bquote is not None:
                            payout_desc = ("Pays $1 if in-the-money at expiry"
                                           if bin_kind == "cash"
                                           else "Pays S_T if in-the-money at expiry")
                            st.markdown("#### 💹 Price Quote  *(fraction of payoff)*")
                            qc1, qc2, qc3 = st.columns(3)
                            qc1.metric("Bid",   f"{bquote.bid_price:.6f}",
                                       delta=f"{bquote.bid_price*100:.3f}%",   delta_color="off")
                            qc2.metric("Mid",   f"{bquote.mid_price:.6f}",
                                       delta=f"{bquote.mid_price*100:.3f}%",   delta_color="off")
                            qc3.metric("Offer", f"{bquote.offer_price:.6f}",
                                       delta=f"{bquote.offer_price*100:.3f}%", delta_color="off")
                            mc1, mc2, mc3 = st.columns(3)
                            mc1.metric("BS Reference",  f"{bs_bin:.6f}" if not np.isnan(bs_bin) else "N/A")
                            mc2.metric("Spread (total)", f"{bquote.half_spread_pct*2:.2f} payoff pts")
                            mc3.metric("Price Spread",   f"{bquote.offer_price - bquote.bid_price:.6f}")
                            st.caption(payout_desc)
                            with st.expander("🔍 Spread Breakdown", expanded=False):
                                for label, value in bquote.spread_breakdown.items():
                                    col_l, col_r = st.columns([1, 2])
                                    col_l.markdown(f"**{label}**")
                                    col_r.markdown(value)
                            bin_issues = validate_params(params, S=spot, r=r, q=q, T_check=b_T)
                            upper = np.exp(-r * b_T) if "Cash" in exotic_type else spot * np.exp(-q * b_T)
                            if bquote.mid_price < -1e-8 or bquote.mid_price > upper + 1e-6:
                                bin_issues.append(ValidationIssue(
                                    level="error", test="binary_bounds",
                                    message=f"Binary mid price {bquote.mid_price:.6f} outside valid range "
                                            f"[0, {upper:.4f}]. Check model parameters."))
                            if bin_issues:
                                render_validation_issues(bin_issues, context="binary pricing")
                            else:
                                st.success("✅ Binary price is within valid bounds.")

            # ── Binary smile plot ──────────────────────────────────────────
            if st.button("📈 Plot Binary Price vs Strike", key="bin_smile"):
                K_rng = np.linspace(spot * 0.7, spot * 1.3, 50)
                prices_bin = []
                for k in K_rng:
                    try:
                        if "Cash" in exotic_type:
                            p = binary_cash_or_nothing(spot, k, b_T, r, q, params, b_type)
                        else:
                            p = binary_asset_or_nothing(spot, k, b_T, r, q, params, b_type)
                        prices_bin.append(p)
                    except Exception:
                        prices_bin.append(np.nan)

                fig_bin = go.Figure()
                fig_bin.add_trace(go.Scatter(
                    x=K_rng, y=prices_bin,
                    mode="lines", line=dict(color="#d2a8ff", width=2),
                    name=exotic_type.replace("Binary Option ", ""),
                ))
                fig_bin.add_vline(x=spot, line_dash="dash", line_color="#f78166",
                                  annotation_text="Spot")
                fig_bin.update_layout(
                    title=f"{exotic_type} vs Strike (T={b_T:.2f}Y)",
                    xaxis_title="Strike K",
                    yaxis_title="Price at t=0",
                    paper_bgcolor="#0d1117",
                    plot_bgcolor="#0d1117",
                    font=dict(color="#c9d1d9"),
                    height=400,
                )
                st.plotly_chart(fig_bin, use_container_width=True)

        # ── Variance Swap ──────────────────────────────────────────────────
        else:
            st.subheader("Variance Swap — Fair Vol Strike")
            st.markdown(
                "A **variance swap** pays the difference between realised variance "
                "and the fixed (fair) variance strike $K_{var}$. "
                "The quoted output is the **annualised vol strike** $\\sqrt{K_{var}}$ (%)."
            )

            vc1, vc2, vc3 = st.columns(3)
            vs_tenors = vc1.multiselect(
                "Select Maturities (years)",
                [1/12, 2/12, 3/12, 6/12, 1.0, 1.5, 2.0, 3.0, 5.0, 7.0, 10.0],
                default=[0.25, 0.5, 1.0, 2.0, 5.0],
                format_func=lambda t: f"{t:.3f}Y",
            )
            vs_udl = vc2.selectbox("Underlying Type", ["index", "equity"], key="vs_udl",
                                    format_func=lambda x: "Major Index" if x=="index"
                                                           else "Liquid Equity")

            if st.button("📊 Compute Variance Swap Strikes", key="vs_btn"):
                if not vs_tenors:
                    st.warning("Select at least one tenor.")
                else:
                    if multi_mode:
                        # ── Compute for all three models ───────────────────
                        colors = {"Heston": "#58a6ff", "Bates": "#3fb950", "DoubleHeston": "#d2a8ff"}
                        labels_m = {"Heston": "Heston (1993)", "Bates": "Bates (1996)",
                                    "DoubleHeston": "Double Heston (2009)"}

                        vs_data = {}   # mn → list of VarSwapQuote per tenor
                        for mn, res_i in results_all.items():
                            vs_data[mn] = []
                            for T_vs in sorted(vs_tenors):
                                try:
                                    vsq = quote_varswap(spot, T_vs, r, q, res_i.params,
                                                        underlying_type=vs_udl, rmse=res_i.rmse)
                                    vs_data[mn].append((T_vs, vsq))
                                except Exception:
                                    vs_data[mn].append((T_vs, None))

                        # Composite table: best bid = max bid, best offer = min offer per tenor
                        tenors_sorted = sorted(vs_tenors)
                        table_rows = []
                        for i, T_vs in enumerate(tenors_sorted):
                            row = {"T (years)": round(T_vs, 4)}
                            valid = {mn: vs_data[mn][i][1] for mn in vs_data
                                     if vs_data[mn][i][1] is not None}
                            if valid:
                                best_bid_m   = max(valid, key=lambda m: valid[m].bid_vol)
                                best_offer_m = min(valid, key=lambda m: valid[m].offer_vol)
                                row["Best Bid (vol%)"]   = round(valid[best_bid_m].bid_vol, 4)
                                row["Best Offer (vol%)"] = round(valid[best_offer_m].offer_vol, 4)
                                row["Composite Spread"]  = round(
                                    valid[best_offer_m].offer_vol - valid[best_bid_m].bid_vol, 4)
                                row["Bid driver"]   = best_bid_m
                                row["Offer driver"] = best_offer_m
                                for mn in vs_data:
                                    q_i = vs_data[mn][i][1]
                                    if q_i:
                                        row[f"{mn} Mid"] = round(q_i.mid_vol, 4)
                            table_rows.append(row)

                        df_comp = pd.DataFrame(table_rows)
                        st.markdown("### 🏆 Composite Best Quote — Variance Swap Term Structure")
                        st.dataframe(df_comp, use_container_width=True)

                        # Spread breakdown for first tenor, all models
                        with st.expander("🔍 Spread Breakdown (first tenor, all models)"):
                            for mn in results_all:
                                q0 = vs_data[mn][0][1]
                                if q0:
                                    st.markdown(f"**{labels_m[mn]}** (RMSE={results_all[mn].rmse:.3f}%)")
                                    for lbl, val in q0.spread_breakdown.items():
                                        cl, cr = st.columns([1, 2])
                                        cl.markdown(f"_{lbl}_")
                                        cr.markdown(val)
                                    st.markdown("---")

                        # Chart: all three mids + composite band
                        fig_vs = go.Figure()
                        for mn in vs_data:
                            t_arr   = [r[0] for r in vs_data[mn] if r[1] is not None]
                            mid_arr = [r[1].mid_vol for r in vs_data[mn] if r[1] is not None]
                            fig_vs.add_trace(go.Scatter(
                                x=t_arr, y=mid_arr, mode="lines+markers",
                                line=dict(color=colors[mn], width=2, dash="dot"),
                                marker=dict(size=7),
                                name=f"{labels_m[mn]} Mid",
                            ))
                        # Composite bid / offer bands
                        c_bids   = [r.get("Best Bid (vol%)")   for r in table_rows]
                        c_offers = [r.get("Best Offer (vol%)") for r in table_rows]
                        t_arr    = [r["T (years)"] for r in table_rows]
                        fig_vs.add_trace(go.Scatter(
                            x=t_arr + t_arr[::-1],
                            y=c_offers + c_bids[::-1],
                            fill="toself", fillcolor="rgba(255,166,87,0.12)",
                            line=dict(color="rgba(255,255,255,0)"),
                            name="Composite Bid-Offer Band",
                        ))
                        fig_vs.add_trace(go.Scatter(
                            x=t_arr, y=c_bids, mode="lines",
                            line=dict(color="#f78166", width=2, dash="dot"), name="Composite Bid"))
                        fig_vs.add_trace(go.Scatter(
                            x=t_arr, y=c_offers, mode="lines",
                            line=dict(color="#3fb950", width=2, dash="dot"), name="Composite Offer"))
                        fig_vs.update_layout(
                            title="Variance Swap — All Models + Composite Bid-Offer Band",
                            xaxis_title="Maturity (years)", yaxis_title="Vol Strike (%)",
                            paper_bgcolor="#0d1117", plot_bgcolor="#0d1117",
                            font=dict(color="#c9d1d9"),
                            legend=dict(orientation="h", yanchor="bottom", y=1.02),
                            height=450,
                        )
                        st.plotly_chart(fig_vs, use_container_width=True)

                    else:
                        # ── Single model (unchanged) ───────────────────────
                        rmse_val = (st.session_state["calib_result"].rmse
                                    if st.session_state["calib_result"] else None)
                        results = []
                        first_breakdown = {}
                        for T_vs in sorted(vs_tenors):
                            try:
                                vsq = quote_varswap(spot, T_vs, r, q, params,
                                                    underlying_type=vs_udl, rmse=rmse_val)
                                results.append({
                                    "T (years)":     round(T_vs, 4),
                                    "Bid Vol (%)":   round(vsq.bid_vol,   4),
                                    "Mid Vol (%)":   round(vsq.mid_vol,   4),
                                    "Offer Vol (%)": round(vsq.offer_vol, 4),
                                    "Spread (vol pts)": round(vsq.half_spread_vol * 2, 4),
                                })
                                if T_vs == sorted(vs_tenors)[0]:
                                    first_breakdown = vsq.spread_breakdown
                            except Exception:
                                results.append({
                                    "T (years)": round(T_vs, 4),
                                    "Bid Vol (%)": np.nan, "Mid Vol (%)": np.nan,
                                    "Offer Vol (%)": np.nan, "Spread (vol pts)": np.nan,
                                })

                        df_vs = pd.DataFrame(results)
                        st.markdown("#### 💹 Variance Swap Term Structure")
                        st.dataframe(
                            df_vs.style.format({c: "{:.4f}" for c in df_vs.columns})
                                 .background_gradient(subset=["Spread (vol pts)"], cmap="YlOrRd"),
                            use_container_width=True,
                        )

                        if first_breakdown:
                            with st.expander("🔍 Spread Breakdown (first tenor)", expanded=False):
                                for label, value in first_breakdown.items():
                                    col_l, col_r = st.columns([1, 2])
                                    col_l.markdown(f"**{label}**")
                                    col_r.markdown(value)

                        vs_issues = validate_params(params, S=spot, r=r, q=q,
                                                   T_check=float(sorted(vs_tenors)[0]))
                        bad_strikes = [r for r in results
                                       if np.isnan(r["Mid Vol (%)"]) or r["Mid Vol (%)"] <= 0]
                        if bad_strikes:
                            vs_issues.append(ValidationIssue(
                                level="error", test="varswap_positive",
                                message=f"Non-positive or NaN vol strike at "
                                        f"T={bad_strikes[0]['T (years)']}Y."))
                        if vs_issues:
                            render_validation_issues(vs_issues, context="variance swap")
                        else:
                            st.success("✅ Variance swap strikes are valid.")

                        fig_vs = go.Figure()
                        for col, color, dash in [
                            ("Bid Vol (%)",    "#f78166", "dot"),
                            ("Mid Vol (%)",    "#ffa657", "solid"),
                            ("Offer Vol (%)","#3fb950",  "dot"),
                        ]:
                            fig_vs.add_trace(go.Scatter(
                                x=df_vs["T (years)"], y=df_vs[col],
                                mode="lines+markers",
                                line=dict(color=color, width=2, dash=dash),
                                marker=dict(size=7), name=col,
                            ))
                        fig_vs.update_layout(
                            title=f"Variance Swap Bid/Mid/Offer — {params.model}",
                            xaxis_title="Maturity (years)", yaxis_title="Vol Strike (%)",
                            paper_bgcolor="#0d1117", plot_bgcolor="#0d1117",
                            font=dict(color="#c9d1d9"),
                            legend=dict(orientation="h", yanchor="bottom", y=1.02),
                            height=420,
                        )
                        st.plotly_chart(fig_vs, use_container_width=True)


# ──────────────────────────────────────────────────────────────────────────
# FOOTER
# ──────────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    "<small style='color:#484f58'>"
    "Models: Heston (1993) · Bates (1996) · Double Heston (Christoffersen et al., 2009) · "
    "Numerical integration via scipy.integrate.quad · "
    "Global calibration via Differential Evolution + L-BFGS-B polish"
    "</small>",
    unsafe_allow_html=True
)
