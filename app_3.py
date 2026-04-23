import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix
from sklearn.cluster import KMeans
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="India MPI Dashboard",
    page_icon="🇮🇳",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
# CSS
# ─────────────────────────────────────────────
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(135deg, #1a237e 0%, #283593 50%, #0d47a1 100%);
        padding: 2rem 2.5rem;
        border-radius: 14px;
        margin-bottom: 2rem;
        color: white;
        text-align: center;
    }
    .main-header h1 { font-size: 2.1rem; margin-bottom: 0.3rem; }
    .main-header p  { opacity: 0.85; font-size: 0.95rem; }
    .insight-box {
        background: #e3f2fd;
        border-left: 4px solid #1565c0;
        border-radius: 6px;
        padding: 0.9rem 1rem;
        margin: 0.5rem 0;
        font-size: 0.88rem;
        color: #0d47a1;
    }
    .stMetric { background: #f8f9fa; border-radius: 8px; padding: 0.8rem; }
    div[data-testid="metric-container"] {
        background: #f0f4ff;
        border-radius: 10px;
        padding: 0.6rem 1rem;
    }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# DATA LOADER
# ─────────────────────────────────────────────
@st.cache_data
def load_data():
    DATA_PATH = "data/mpi_project_data_sources.xlsx"

    # ── MPI ──
    mpi = pd.read_excel(DATA_PATH, sheet_name="NITI_MPI_States")
    mpi = mpi.rename(columns={
        "headcount_2019_21_pct": "headcount_2019_21",
        "headcount_2015_16_pct": "headcount_2015_16",
        "change_pct_points":     "change_pct",
    })

    def categorize(v):
        if v >= 30:  return "High Poverty (≥30%)"
        if v >= 15:  return "Moderate Poverty (15–30%)"
        if v >= 5:   return "Low Poverty (5–15%)"
        return "Very Low Poverty (<5%)"

    mpi["poverty_category"]  = mpi["headcount_2019_21"].apply(categorize)
    mpi["improvement_rate"]  = (
        (mpi["headcount_2015_16"] - mpi["headcount_2019_21"])
        / mpi["headcount_2015_16"] * 100
    ).round(1)

    # ── SHDI ──
    hdi = pd.read_excel(DATA_PATH, sheet_name="GDL_SHDI_States")
    hdi = hdi[hdi["state_ut"] != "Total"].copy()

    hdi_long = hdi.melt(
        id_vars=["state_ut"],
        value_vars=["2019", "2020", "2021", "2022", "2023"],
        var_name="year",
        value_name="hdi_value",
    )
    hdi_long["year"] = hdi_long["year"].astype(int)

    # ── MERGED ──
    merged = pd.merge(
        mpi[["state_ut", "headcount_2019_21", "change_pct", "headcount_2015_16",
             "poverty_category", "improvement_rate"]],
        hdi[["state_ut", "2019", "2023"]].rename(
            columns={"2019": "hdi_2019", "2023": "hdi_2023"}),
        on="state_ut", how="inner",
    )

    return mpi, hdi, hdi_long, merged


mpi_df, hdi_df, hdi_long, merged = load_data()


# ─────────────────────────────────────────────
# ML PIPELINE  (cached so it runs once)
# ─────────────────────────────────────────────
@st.cache_resource
def run_ml(merged_df):
    df = merged_df.copy()
    median_pov = df["headcount_2019_21"].median()
    df["high_poverty"] = (df["headcount_2019_21"] > median_pov).astype(int)

    features = ["hdi_2019", "hdi_2023", "change_pct"]
    X = df[features].values
    y = df["high_poverty"].values

    scaler = StandardScaler()
    X_sc   = scaler.fit_transform(X)

    # KMeans
    km = KMeans(n_clusters=3, random_state=42, n_init=10)
    df["Cluster"] = km.fit_predict(X_sc)
    cluster_summary = df.groupby("Cluster")[
        ["headcount_2019_21", "change_pct", "hdi_2019", "hdi_2023"]
    ].mean().round(3)
    risk_map   = cluster_summary["headcount_2019_21"].rank().astype(int).to_dict()
    label_map  = {k: ["Low Risk", "Medium Risk", "High Risk"][v - 1] for k, v in risk_map.items()}
    df["RiskSegment"] = df["Cluster"].map(label_map)

    # TOPSIS
    topsis_m  = df[["hdi_2023", "headcount_2019_21", "change_pct"]].values.astype(float)
    norm      = topsis_m / np.sqrt((topsis_m ** 2).sum(axis=0))
    weights   = np.array([0.40, 0.35, 0.25])
    weighted  = norm * weights
    benefit   = [True, False, False]
    ideal_b   = np.where(benefit, weighted.max(0), weighted.min(0))
    ideal_w   = np.where(benefit, weighted.min(0), weighted.max(0))
    d_b       = np.sqrt(((weighted - ideal_b) ** 2).sum(axis=1))
    d_w       = np.sqrt(((weighted - ideal_w) ** 2).sum(axis=1))
    df["TOPSIS_Score"] = d_w / (d_b + d_w)

    # Logistic Regression
    X_tr, X_te, y_tr, y_te = train_test_split(X_sc, y, test_size=0.25,
                                               random_state=42, stratify=y)
    lr = LogisticRegression(max_iter=1000, random_state=42)
    lr.fit(X_tr, y_tr)
    y_pred  = lr.predict(X_te)
    y_prob  = lr.predict_proba(X_te)[:, 1]
    auc     = roc_auc_score(y_te, y_prob)
    cm      = confusion_matrix(y_te, y_pred)
    report  = classification_report(y_te, y_pred,
                                    target_names=["Low Poverty", "High Poverty"],
                                    output_dict=True)

    return df, km, scaler, lr, median_pov, cluster_summary, auc, cm, report


ml_df, km_model, scaler_obj, lr_model, median_pov, cluster_summary, auc_score, cm, lr_report = run_ml(merged)


# ─────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────
with st.sidebar:
    st.image(
        "https://upload.wikimedia.org/wikipedia/en/thumb/4/41/Flag_of_India.svg/320px-Flag_of_India.svg.png",
        width=90,
    )
    st.markdown("## 🗂️ Navigation")
    page = st.radio(
        "",
        ["📊 Overview",
         "🗺️ State Explorer",
         "📈 HDI Trends",
         "🔬 ML Analysis",
         "🔮 MPI Predictor",
         "📋 Data Table"],
        label_visibility="collapsed",
    )
    st.markdown("---")
    st.markdown("### 🔧 Filters")
    cat_options = sorted(mpi_df["poverty_category"].unique().tolist())
    sel_cats    = st.multiselect("Poverty Categories", cat_options, default=cat_options)
    lo, hi      = float(mpi_df["headcount_2019_21"].min()), float(mpi_df["headcount_2019_21"].max())
    rng         = st.slider("Poverty Rate Range (%)", lo, hi, (lo, hi), step=0.5)
    st.markdown("---")
    st.caption("**Sources:** NITI Aayog MPI 2023 · Global Data Lab SHDI")

fmpi   = mpi_df[mpi_df["poverty_category"].isin(sel_cats) &
                 mpi_df["headcount_2019_21"].between(*rng)]
fml_df = ml_df[ml_df["poverty_category"].isin(sel_cats) &
               ml_df["headcount_2019_21"].between(*rng)]


# ─────────────────────────────────────────────
# PAGE 1 — OVERVIEW
# ─────────────────────────────────────────────
if page == "📊 Overview":
    st.markdown("""
    <div class="main-header">
        <h1>🇮🇳 India Multidimensional Poverty Index Dashboard</h1>
        <p>NITI Aayog MPI Progress Review 2023 · Applied Business Analytics</p>
    </div>
    """, unsafe_allow_html=True)

    # KPIs
    c1, c2, c3, c4 = st.columns(4)
    avg_21  = mpi_df["headcount_2019_21"].mean()
    avg_16  = mpi_df["headcount_2015_16"].mean()
    best    = mpi_df.loc[mpi_df["change_pct"].idxmin()]
    high_n  = int((mpi_df["headcount_2019_21"] >= 30).sum())

    c1.metric("States / UTs", len(mpi_df))
    c2.metric("Avg MPI Headcount 2019-21", f"{avg_21:.1f}%",
              delta=f"{avg_21 - avg_16:.1f} pp vs 2015-16", delta_color="inverse")
    c3.metric("Best Improvement", best["state_ut"],
              delta=f"{best['change_pct']:.1f} pp", delta_color="inverse")
    c4.metric("High Poverty States (≥30%)", high_n)

    st.markdown("---")
    col1, col2 = st.columns(2)

    # Bar: Top 10 / Bottom 10
    with col1:
        st.subheader("🔴 Top 10 Most Impoverished (2019-21)")
        top10 = fmpi.nlargest(10, "headcount_2019_21").sort_values("headcount_2019_21")
        fig   = px.bar(top10, x="headcount_2019_21", y="state_ut", orientation="h",
                       color="headcount_2019_21",
                       color_continuous_scale="Reds",
                       labels={"headcount_2019_21": "MPI Headcount (%)", "state_ut": "State/UT"},
                       text="headcount_2019_21")
        fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        fig.update_layout(coloraxis_showscale=False, height=380,
                          margin=dict(l=0, r=20, t=10, b=0))
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("🟢 Top 10 Least Impoverished (2019-21)")
        bot10 = fmpi.nsmallest(10, "headcount_2019_21").sort_values("headcount_2019_21", ascending=False)
        fig   = px.bar(bot10, x="headcount_2019_21", y="state_ut", orientation="h",
                       color="headcount_2019_21",
                       color_continuous_scale="Greens_r",
                       labels={"headcount_2019_21": "MPI Headcount (%)", "state_ut": "State/UT"},
                       text="headcount_2019_21")
        fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        fig.update_layout(coloraxis_showscale=False, height=380,
                          margin=dict(l=0, r=20, t=10, b=0))
        st.plotly_chart(fig, use_container_width=True)

    # Poverty category pie + distribution histogram
    col3, col4 = st.columns(2)
    with col3:
        st.subheader("📂 States by Poverty Category")
        cat_counts = fmpi["poverty_category"].value_counts().reset_index()
        cat_counts.columns = ["Category", "Count"]
        fig = px.pie(cat_counts, names="Category", values="Count",
                     color_discrete_sequence=["#e74c3c", "#e67e22", "#f1c40f", "#2ecc71"],
                     hole=0.4)
        fig.update_layout(height=340, margin=dict(t=10, b=0))
        st.plotly_chart(fig, use_container_width=True)

    with col4:
        st.subheader("📉 Distribution: 2015-16 vs 2019-21")
        fig = go.Figure()
        fig.add_trace(go.Histogram(x=fmpi["headcount_2015_16"], name="2015-16",
                                   marker_color="#e74c3c", opacity=0.65, nbinsx=15))
        fig.add_trace(go.Histogram(x=fmpi["headcount_2019_21"], name="2019-21",
                                   marker_color="#2ecc71", opacity=0.65, nbinsx=15))
        fig.update_layout(barmode="overlay", xaxis_title="Poverty Headcount (%)",
                          yaxis_title="Count", height=340,
                          margin=dict(t=10, b=0), legend=dict(x=0.7, y=0.95))
        st.plotly_chart(fig, use_container_width=True)

    # Change waterfall
    st.subheader("📉 Poverty Reduction by State: 2015-16 → 2019-21")
    ms = fmpi.sort_values("change_pct")
    bar_colors = ["#e74c3c" if x < -10 else "#f39c12" if x < -5 else "#2ecc71"
                  for x in ms["change_pct"]]
    fig = go.Figure(go.Bar(x=ms["change_pct"], y=ms["state_ut"], orientation="h",
                           marker_color=bar_colors,
                           hovertemplate="%{y}: %{x:.2f} pp<extra></extra>"))
    fig.add_vline(x=0, line_width=1, line_color="black")
    fig.update_layout(height=600, xaxis_title="Change (pp) — Negative = Improvement",
                      margin=dict(l=0, r=20, t=10, b=0))
    st.plotly_chart(fig, use_container_width=True)

    # Key insights
    st.markdown("---")
    st.subheader("💡 Key Findings")
    best3  = mpi_df.nsmallest(3, "change_pct")[["state_ut", "change_pct"]]
    worst3 = mpi_df.nlargest(3, "headcount_2019_21")[["state_ut", "headcount_2019_21"]]
    c1, c2 = st.columns(2)
    with c1:
        st.markdown(f'<div class="insight-box">📌 National average MPI poverty rate (2019-21): <strong>{avg_21:.2f}%</strong> (down from {avg_16:.2f}% in 2015-16)</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="insight-box">🏆 Biggest reducers: <strong>{best3.iloc[0]["state_ut"]}</strong> ({best3.iloc[0]["change_pct"]:.1f} pp), '
                    f'<strong>{best3.iloc[1]["state_ut"]}</strong> ({best3.iloc[1]["change_pct"]:.1f} pp)</div>', unsafe_allow_html=True)
    with c2:
        st.markdown(f'<div class="insight-box">⚠️ Most impoverished: <strong>{worst3.iloc[0]["state_ut"]}</strong> ({worst3.iloc[0]["headcount_2019_21"]:.1f}%), '
                    f'<strong>{worst3.iloc[1]["state_ut"]}</strong> ({worst3.iloc[1]["headcount_2019_21"]:.1f}%)</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="insight-box">📊 {high_n} states/UTs still have MPI headcount ≥30% (High Poverty category)</div>', unsafe_allow_html=True)


# ─────────────────────────────────────────────
# PAGE 2 — STATE EXPLORER
# ─────────────────────────────────────────────
elif page == "🗺️ State Explorer":
    st.markdown("## 🗺️ State-Level Explorer")
    st.markdown("Drill into any state's MPI data and its development profile.")

    state_list = sorted(ml_df["state_ut"].tolist())
    sel_state  = st.selectbox("Select a State/UT", state_list)
    row        = ml_df[ml_df["state_ut"] == sel_state].iloc[0]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("MPI Headcount 2019-21", f"{row['headcount_2019_21']:.2f}%")
    c2.metric("MPI Headcount 2015-16", f"{row['headcount_2015_16']:.2f}%")
    c3.metric("Change (pp)",           f"{row['change_pct']:.2f}",
              delta_color="inverse" if row["change_pct"] < 0 else "normal")
    c4.metric("Improvement Rate",      f"{row['improvement_rate']:.1f}%")

    c5, c6, c7 = st.columns(3)
    c5.metric("HDI 2019",      f"{row['hdi_2019']:.3f}")
    c6.metric("HDI 2023",      f"{row['hdi_2023']:.3f}")
    c7.metric("Risk Segment",  row["RiskSegment"])

    st.markdown("---")
    # Scatter: all states, highlight selected
    st.subheader("📍 MPI vs HDI — State Positioning")
    fig = px.scatter(
        ml_df, x="hdi_2019", y="headcount_2019_21",
        color="RiskSegment",
        color_discrete_map={"Low Risk": "#2ecc71", "Medium Risk": "#f39c12", "High Risk": "#e74c3c"},
        size="headcount_2019_21", hover_name="state_ut",
        labels={"hdi_2019": "HDI 2019", "headcount_2019_21": "MPI Headcount 2019-21 (%)"},
        size_max=40,
    )
    # Highlight selected
    sel_row = ml_df[ml_df["state_ut"] == sel_state]
    fig.add_trace(go.Scatter(
        x=sel_row["hdi_2019"], y=sel_row["headcount_2019_21"],
        mode="markers+text",
        marker=dict(size=18, color="navy", symbol="star"),
        text=[sel_state], textposition="top center",
        name="Selected",
    ))
    fig.update_layout(height=460, margin=dict(t=10, b=0))
    st.plotly_chart(fig, use_container_width=True)

    # TOPSIS ranking
    st.subheader("🏅 TOPSIS Development Ranking")
    topsis_sorted = ml_df.sort_values("TOPSIS_Score", ascending=False).reset_index(drop=True)
    topsis_sorted["Rank"] = topsis_sorted.index + 1
    rank_val = topsis_sorted[topsis_sorted["state_ut"] == sel_state]["Rank"].values[0]
    st.info(f"**{sel_state}** ranks **#{rank_val}** out of {len(topsis_sorted)} states/UTs on the TOPSIS Development Score.")

    bar_cols = ["#2ecc71" if v >= 0.6 else "#f39c12" if v >= 0.4 else "#e74c3c"
                for v in topsis_sorted["TOPSIS_Score"]]
    fig2 = go.Figure(go.Bar(
        x=topsis_sorted["TOPSIS_Score"], y=topsis_sorted["state_ut"],
        orientation="h", marker_color=bar_cols,
        hovertemplate="%{y}: %{x:.3f}<extra></extra>",
    ))
    fig2.add_vline(x=0.5, line_dash="dash", line_color="black")
    fig2.update_layout(height=620, xaxis_title="TOPSIS Score (higher = better developed)",
                       margin=dict(l=0, r=20, t=10, b=0))
    st.plotly_chart(fig2, use_container_width=True)


# ─────────────────────────────────────────────
# PAGE 3 — HDI TRENDS
# ─────────────────────────────────────────────
elif page == "📈 HDI Trends":
    st.markdown("## 📈 Subnational HDI Trends (2019–2023)")

    all_states    = sorted(hdi_df["state_ut"].unique().tolist())
    default_sel   = ["Bihar", "Kerala", "Uttar Pradesh", "Tamil Nadu", "Jharkhand", "Goa"]
    default_sel   = [s for s in default_sel if s in all_states]
    sel_states    = st.multiselect("Select States to Compare", all_states, default=default_sel)

    if sel_states:
        filtered_long = hdi_long[hdi_long["state_ut"].isin(sel_states)]
        fig = px.line(filtered_long, x="year", y="hdi_value", color="state_ut",
                      markers=True,
                      labels={"year": "Year", "hdi_value": "HDI Value", "state_ut": "State/UT"},
                      title="HDI Trends for Selected States (2019–2023)")
        fig.update_layout(height=450, margin=dict(t=40, b=0))
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")
    # HDI 2023 bar chart
    st.subheader("📊 HDI 2023 — All States Ranked")
    hdi_2023 = hdi_df[["state_ut", "2023"]].rename(columns={"2023": "hdi_2023"}).sort_values("hdi_2023")
    fig2 = px.bar(hdi_2023, x="hdi_2023", y="state_ut", orientation="h",
                  color="hdi_2023", color_continuous_scale="RdYlGn",
                  labels={"hdi_2023": "HDI 2023", "state_ut": "State/UT"},
                  text="hdi_2023")
    fig2.update_traces(texttemplate="%{text:.3f}", textposition="outside")
    fig2.update_layout(height=560, coloraxis_showscale=False,
                       margin=dict(l=0, r=30, t=10, b=0))
    st.plotly_chart(fig2, use_container_width=True)

    # MPI vs HDI scatter with regression line
    st.subheader("🔗 MPI Headcount vs HDI 2019 — Correlation")
    corr = merged["hdi_2019"].corr(merged["headcount_2019_21"])
    st.metric("Pearson Correlation (HDI 2019 vs MPI Headcount 2019-21)", f"{corr:.3f}",
              help="Strong negative → higher HDI means lower poverty")

    fig3 = px.scatter(merged, x="hdi_2019", y="headcount_2019_21",
                      text="state_ut", trendline="ols",
                      labels={"hdi_2019": "HDI 2019", "headcount_2019_21": "MPI Headcount 2019-21 (%)"},
                      color="headcount_2019_21", color_continuous_scale="RdYlGn_r",
                      size="headcount_2019_21", size_max=35)
    fig3.update_traces(textfont_size=8, textposition="top center")
    fig3.update_layout(height=500, coloraxis_showscale=False,
                       margin=dict(t=10, b=0))
    st.plotly_chart(fig3, use_container_width=True)

    # Correlation heatmap
    st.subheader("🧮 Correlation Heatmap — MPI & HDI Indicators")
    num_df = merged[["headcount_2019_21", "change_pct", "hdi_2019", "hdi_2023"]].copy()
    num_df.columns = ["MPI_2019-21", "MPI_Change", "HDI_2019", "HDI_2023"]
    corr_mat = num_df.corr().round(2)
    fig4 = px.imshow(corr_mat, text_auto=True, color_continuous_scale="RdYlGn",
                     zmin=-1, zmax=1, aspect="auto")
    fig4.update_layout(height=380, margin=dict(t=10, b=0))
    st.plotly_chart(fig4, use_container_width=True)


# ─────────────────────────────────────────────
# PAGE 4 — ML ANALYSIS
# ─────────────────────────────────────────────
elif page == "🔬 ML Analysis":
    st.markdown("## 🔬 Machine Learning Analysis")

    tab1, tab2, tab3 = st.tabs(["🤖 Logistic Regression", "🗃️ K-Means Clustering", "🏅 TOPSIS Ranking"])

    with tab1:
        st.markdown("### Logistic Regression — High vs Low Poverty Classification")
        st.markdown(f"Median poverty threshold: **{median_pov:.2f}%** · AUC-ROC: **{auc_score:.4f}**")

        col1, col2 = st.columns(2)
        with col1:
            st.markdown("**Confusion Matrix**")
            cm_df = pd.DataFrame(cm,
                                 index=["Actual Low", "Actual High"],
                                 columns=["Pred Low", "Pred High"])
            fig_cm = px.imshow(cm_df, text_auto=True, color_continuous_scale="Blues",
                               aspect="auto")
            fig_cm.update_layout(height=320, margin=dict(t=10, b=0))
            st.plotly_chart(fig_cm, use_container_width=True)

        with col2:
            st.markdown("**Classification Report**")
            report_df = pd.DataFrame(lr_report).T.round(3)
            st.dataframe(report_df.style.background_gradient(cmap="Blues", axis=None),
                         use_container_width=True)

        st.markdown("**Feature Coefficients**")
        coef_df = pd.DataFrame({
            "Feature":     ["HDI 2019", "HDI 2023", "MPI Change (pp)"],
            "Coefficient": lr_model.coef_[0],
        }).sort_values("Coefficient")
        fig_coef = px.bar(coef_df, x="Coefficient", y="Feature", orientation="h",
                          color="Coefficient", color_continuous_scale="RdYlGn",
                          labels={"Coefficient": "Logistic Reg Coefficient"})
        fig_coef.add_vline(x=0, line_color="black", line_width=1)
        fig_coef.update_layout(height=280, coloraxis_showscale=False,
                                margin=dict(t=10, b=0))
        st.plotly_chart(fig_coef, use_container_width=True)

    with tab2:
        st.markdown("### K-Means Clustering — State Development Segments")
        st.markdown("**Cluster Summary**")
        st.dataframe(cluster_summary.style.background_gradient(cmap="RdYlGn_r"),
                     use_container_width=True)

        color_map = {"Low Risk": "#2ecc71", "Medium Risk": "#f39c12", "High Risk": "#e74c3c"}
        fig_cl = px.scatter(
            fml_df, x="hdi_2019", y="headcount_2019_21",
            color="RiskSegment", symbol="RiskSegment",
            color_discrete_map=color_map,
            hover_name="state_ut", size="headcount_2019_21", size_max=35,
            labels={"hdi_2019": "HDI 2019", "headcount_2019_21": "MPI Headcount (%)"},
            title="K-Means Clusters — State Development Segments",
        )
        fig_cl.update_layout(height=460, margin=dict(t=40, b=0))
        st.plotly_chart(fig_cl, use_container_width=True)

        seg_cnt = fml_df["RiskSegment"].value_counts().reset_index()
        seg_cnt.columns = ["Segment", "Count"]
        fig_seg = px.pie(seg_cnt, names="Segment", values="Count",
                         color="Segment", color_discrete_map=color_map, hole=0.4)
        fig_seg.update_layout(height=320, margin=dict(t=10, b=0))
        st.plotly_chart(fig_seg, use_container_width=True)

    with tab3:
        st.markdown("### TOPSIS Multi-Criteria Development Ranking")
        st.markdown("Weights: **HDI 2023 → 40%**, **MPI Headcount → 35%**, **MPI Change → 25%**")

        topsis_sorted = fml_df.sort_values("TOPSIS_Score", ascending=True)
        bar_cols = ["#2ecc71" if v >= 0.6 else "#f39c12" if v >= 0.4 else "#e74c3c"
                    for v in topsis_sorted["TOPSIS_Score"]]
        fig_t = go.Figure(go.Bar(
            x=topsis_sorted["TOPSIS_Score"], y=topsis_sorted["state_ut"],
            orientation="h", marker_color=bar_cols,
            hovertemplate="%{y}: %{x:.3f}<extra></extra>",
        ))
        fig_t.add_vline(x=0.5, line_dash="dash", line_color="black")
        fig_t.update_layout(height=600, xaxis_title="TOPSIS Score (higher = better developed)",
                             margin=dict(l=0, r=20, t=10, b=0))
        st.plotly_chart(fig_t, use_container_width=True)

        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown("**Top 5 Best Developed**")
            st.dataframe(
                fml_df.nlargest(5, "TOPSIS_Score")[
                    ["state_ut", "hdi_2023", "headcount_2019_21", "TOPSIS_Score"]
                ].rename(columns={"state_ut": "State", "hdi_2023": "HDI 2023",
                                  "headcount_2019_21": "MPI (%)", "TOPSIS_Score": "Score"})
                .reset_index(drop=True),
                use_container_width=True,
            )
        with col_b:
            st.markdown("**Bottom 5 Least Developed**")
            st.dataframe(
                fml_df.nsmallest(5, "TOPSIS_Score")[
                    ["state_ut", "hdi_2023", "headcount_2019_21", "TOPSIS_Score"]
                ].rename(columns={"state_ut": "State", "hdi_2023": "HDI 2023",
                                  "headcount_2019_21": "MPI (%)", "TOPSIS_Score": "Score"})
                .reset_index(drop=True),
                use_container_width=True,
            )


# ─────────────────────────────────────────────
# PAGE 5 — MPI PREDICTOR
# ─────────────────────────────────────────────
elif page == "🔮 MPI Predictor":
    st.markdown("## 🔮 MPI Poverty Category Predictor")
    st.markdown("Use the trained Logistic Regression model to classify a hypothetical state.")

    col1, col2, col3 = st.columns(3)
    with col1:
        inp_hdi_2019 = st.slider("HDI 2019", 0.50, 0.90, 0.70, step=0.005)
    with col2:
        inp_hdi_2023 = st.slider("HDI 2023", 0.55, 0.95, 0.75, step=0.005)
    with col3:
        inp_change   = st.slider("MPI Change 2015–2021 (pp)", -25.0, 5.0, -8.0, step=0.5,
                                 help="Negative values mean poverty reduction")

    if st.button("🔍 Predict Poverty Category", type="primary"):
        X_inp     = np.array([[inp_hdi_2019, inp_hdi_2023, inp_change]])
        X_sc_inp  = scaler_obj.transform(X_inp)
        pred      = lr_model.predict(X_sc_inp)[0]
        prob      = lr_model.predict_proba(X_sc_inp)[0]
        label     = "🔴 High Poverty" if pred == 1 else "🟢 Low Poverty"
        confidence = max(prob) * 100

        col_r, col_p = st.columns(2)
        col_r.metric("Prediction", label)
        col_p.metric("Model Confidence", f"{confidence:.1f}%")

        st.markdown("---")
        st.markdown("**Probability Breakdown**")
        prob_df = pd.DataFrame({
            "Category":    ["Low Poverty",  "High Poverty"],
            "Probability": [prob[0] * 100, prob[1] * 100],
        })
        fig_prob = px.bar(prob_df, x="Category", y="Probability",
                          color="Category",
                          color_discrete_map={"Low Poverty": "#2ecc71", "High Poverty": "#e74c3c"},
                          text="Probability", range_y=[0, 110])
        fig_prob.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        fig_prob.update_layout(showlegend=False, height=320,
                                margin=dict(t=10, b=0))
        st.plotly_chart(fig_prob, use_container_width=True)

        # Compare with similar states
        st.markdown("**📍 Where does this profile sit vs real states?**")
        fig_s = px.scatter(
            ml_df, x="hdi_2019", y="headcount_2019_21",
            color="RiskSegment",
            color_discrete_map={"Low Risk": "#2ecc71", "Medium Risk": "#f39c12", "High Risk": "#e74c3c"},
            hover_name="state_ut", size="headcount_2019_21", size_max=30,
            labels={"hdi_2019": "HDI 2019", "headcount_2019_21": "MPI Headcount (%)"},
        )
        fig_s.add_trace(go.Scatter(
            x=[inp_hdi_2019], y=[0],   # MPI unknown for hypothetical
            mode="markers+text",
            marker=dict(size=20, color="navy", symbol="star"),
            text=["Your Input"],
            textposition="top right",
            name="Input Profile",
        ))
        fig_s.update_layout(height=420, margin=dict(t=10, b=0))
        st.plotly_chart(fig_s, use_container_width=True)


# ─────────────────────────────────────────────
# PAGE 6 — DATA TABLE
# ─────────────────────────────────────────────
elif page == "📋 Data Table":
    st.markdown("## 📋 Full Data Table")

    tab_mpi, tab_hdi, tab_ml = st.tabs(["🏚️ MPI Data", "📊 HDI Data", "🤖 ML Results"])

    with tab_mpi:
        st.dataframe(
            fmpi.drop(columns=["source", "source_url"], errors="ignore")
                .rename(columns={
                    "state_ut": "State/UT",
                    "headcount_2019_21": "MPI 2019-21 (%)",
                    "headcount_2015_16": "MPI 2015-16 (%)",
                    "change_pct":        "Change (pp)",
                    "poverty_category":  "Category",
                    "improvement_rate":  "Improvement (%)",
                })
                .sort_values("MPI 2019-21 (%)", ascending=False)
                .reset_index(drop=True)
                .style.background_gradient(subset=["MPI 2019-21 (%)"], cmap="Reds"),
            use_container_width=True, height=600,
        )
        csv = fmpi.to_csv(index=False).encode("utf-8")
        st.download_button("⬇️ Download MPI Data (CSV)", csv, "mpi_data.csv", "text/csv")

    with tab_hdi:
        st.dataframe(
            hdi_df.drop(columns=["source", "source_url"], errors="ignore")
                  .reset_index(drop=True)
                  .style.background_gradient(subset=["2019", "2023"], cmap="Greens"),
            use_container_width=True, height=600,
        )
        csv2 = hdi_df.to_csv(index=False).encode("utf-8")
        st.download_button("⬇️ Download HDI Data (CSV)", csv2, "hdi_data.csv", "text/csv")

    with tab_ml:
        display_ml = fml_df[[
            "state_ut", "headcount_2019_21", "hdi_2019", "hdi_2023",
            "change_pct", "RiskSegment", "TOPSIS_Score",
        ]].rename(columns={
            "state_ut":         "State/UT",
            "headcount_2019_21": "MPI (%)",
            "hdi_2019":         "HDI 2019",
            "hdi_2023":         "HDI 2023",
            "change_pct":       "Change (pp)",
            "RiskSegment":      "Risk Segment",
            "TOPSIS_Score":     "TOPSIS Score",
        }).sort_values("TOPSIS Score", ascending=False).reset_index(drop=True)

        st.dataframe(
            display_ml.style.background_gradient(subset=["TOPSIS Score"], cmap="Greens"),
            use_container_width=True, height=600,
        )
        csv3 = fml_df.to_csv(index=False).encode("utf-8")
        st.download_button("⬇️ Download ML Results (CSV)", csv3, "ml_results.csv", "text/csv")
