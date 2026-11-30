import datetime as dt
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# =========================================================
# 1. Page configuration
# =========================================================
st.set_page_config(
    page_title="Babcock Campus Meal Demand | Analytics & Planner",
    page_icon="🍽️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# =========================================================
# 2. Custom UI theme (matching BU-CSC325 dark executive style)
# =========================================================
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');

    :root {
        --bg: #0b1120;
        --panel: #111b2e;
        --panel-soft: #152238;
        --border: rgba(148, 163, 184, .16);
        --muted: #91a1b8;
        --text: #edf4ff;
        --teal: #2dd4bf;
        --blue: #60a5fa;
    }

    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
    }
    .stApp {
        background:
            radial-gradient(circle at 82% 0%, rgba(45, 212, 191, .08), transparent 28%),
            linear-gradient(135deg, #0b1120 0%, #0d1628 55%, #0b1120 100%);
        color: var(--text);
    }
    [data-testid="stHeader"] {
        background: rgba(11, 17, 32, .75);
    }
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #101a2b 0%, #0d1727 100%);
        border-right: 1px solid var(--border);
    }
    [data-testid="stSidebar"] > div:first-child {
        padding-top: 1.5rem;
    }
    h1, h2, h3 {
        color: #f3f7ff !important;
        letter-spacing: -.03em;
    }
    [data-testid="stMetric"] {
        background: linear-gradient(145deg, rgba(21, 34, 56, .96), rgba(17, 27, 46, .96));
        border: 1px solid var(--border);
        border-radius: 16px;
        padding: 18px 20px;
        box-shadow: 0 12px 30px rgba(0, 0, 0, .12);
        min-height: 112px;
    }
    [data-testid="stMetricLabel"] {
        color: #9fb0c8 !important;
        font-size: .84rem !important;
        font-weight: 600 !important;
    }
    [data-testid="stMetricValue"] {
        color: #f4f8ff !important;
        font-weight: 750 !important;
    }
    div[data-baseweb="tab-list"] {
        gap: 8px;
        border-bottom: 1px solid var(--border);
    }
    button[data-baseweb="tab"] {
        background: transparent;
        border-radius: 10px 10px 0 0;
        color: #aebbd0;
        font-weight: 650;
        padding: 12px 16px;
    }
    button[data-baseweb="tab"][aria-selected="true"] {
        color: #5eead4;
        border-bottom: 2px solid #2dd4bf;
    }
    .hero {
        padding: 24px 26px;
        border: 1px solid rgba(45, 212, 191, .20);
        border-radius: 20px;
        background:
            radial-gradient(circle at 90% 15%, rgba(45, 212, 191, .15), transparent 30%),
            linear-gradient(120deg, rgba(21, 34, 56, .98), rgba(16, 31, 49, .95));
        margin-bottom: 22px;
    }
    .hero-kicker {
        color: #5eead4;
        font-size: .75rem;
        font-weight: 800;
        letter-spacing: .14em;
        text-transform: uppercase;
        margin-bottom: 8px;
    }
    .hero-title {
        color: #f5f8ff;
        font-size: clamp(1.9rem, 2.8vw, 2.6rem);
        font-weight: 800;
        letter-spacing: -.04em;
        margin: 0 0 7px 0;
    }
    .hero-copy {
        color: #aebbd0;
        font-size: .95rem;
        margin: 0;
    }
    .section-eyebrow {
        color: #5eead4;
        font-size: .72rem;
        font-weight: 800;
        letter-spacing: .13em;
        text-transform: uppercase;
        margin-bottom: 4px;
    }
    .caf-card {
        background: linear-gradient(145deg, rgba(21, 34, 56, .96), rgba(17, 27, 46, .96));
        border: 1px solid var(--border);
        border-radius: 15px;
        padding: 16px 18px;
        margin-bottom: 10px;
    }
    .caf-name {
        color: #eaf2ff;
        font-size: .95rem;
        font-weight: 700;
        margin-bottom: 6px;
    }
    .caf-number {
        color: #5eead4;
        font-size: 1.65rem;
        font-weight: 800;
        line-height: 1.1;
    }
    .caf-caption {
        color: #91a1b8;
        font-size: .80rem;
        margin-top: 5px;
        line-height: 1.45;
    }
    .result-card {
        background: linear-gradient(145deg, rgba(13, 75, 69, .55), rgba(17, 34, 54, .95));
        border: 1px solid rgba(45, 212, 191, .28);
        border-radius: 15px;
        padding: 16px;
        margin-top: 8px;
    }
    .result-label {
        color: #5eead4;
        font-size: .72rem;
        font-weight: 800;
        letter-spacing: .1em;
        text-transform: uppercase;
    }
    .result-name {
        color: #f3fffd;
        font-size: 1.45rem;
        font-weight: 800;
        margin: 6px 0 4px 0;
    }
    .result-copy {
        color: #b6c8d8;
        font-size: .85rem;
        line-height: 1.5;
    }
    .small-note {
        color: #91a1b8;
        font-size: .82rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# =========================================================
# 3. Load exported data & model bundle
# =========================================================
ROOT = Path(__file__).resolve().parent.parent


@st.cache_data
def load_data():
    pred_path = ROOT / "data" / "meal_demand_predictions.csv"
    raw_path = ROOT / "data" / "babcock_campus_meal_demand.csv"
    path = pred_path if pred_path.is_file() else raw_path
    data = pd.read_csv(path, parse_dates=["date"])
    return data


@st.cache_resource
def load_bundle():
    model_path = ROOT / "export" / "models" / "meal_demand_model.joblib"
    return joblib.load(model_path)


df = load_data()
bundle = load_bundle()

CAFETERIA_ORDER = [
    "Main Cafeteria (BUSA)",
    "Bethel/Welch Cafeteria",
    "Iperu Campus Cafeteria",
]
MEAL_ORDER = ["Breakfast", "Lunch", "Supper"]
PHASE_ORDER = ["Resumption Week", "Regular Lectures", "Exam Week"]
WEATHER_OPTIONS = ["Sunny", "Cloudy", "Rainy", "Harmattan Haze"]

MEAL_COLORS = {
    "Breakfast": "#60a5fa",
    "Lunch": "#2dd4bf",
    "Supper": "#f59e0b",
}
CAF_COLORS = {
    "Main Cafeteria (BUSA)": "#2dd4bf",
    "Bethel/Welch Cafeteria": "#818cf8",
    "Iperu Campus Cafeteria": "#f59e0b",
}

# =========================================================
# 4. Sidebar: Live Kitchen Demand Planner
# =========================================================
st.sidebar.markdown("## 🎯 Live Kitchen Planner")
st.sidebar.markdown(
    '<p class="small-note">Configure the upcoming service day to forecast meal demand and safe cooking quantities.</p>',
    unsafe_allow_html=True,
)
st.sidebar.markdown("---")

selected_date = st.sidebar.date_input(
    "Service date",
    value=dt.date(2026, 5, 4),
    help="Determines day of week, weekend/Sabbath status, and default weekly menu.",
)
day_ts = pd.Timestamp(selected_date)
dow = day_ts.day_name()
is_weekend = int(dow in ["Saturday", "Sunday"])
is_sabbath = int(dow == "Saturday")

selected_semester = st.sidebar.selectbox(
    "Semester",
    options=["First Semester", "Second Semester"],
    index=1 if selected_date.month <= 6 else 0,
)
selected_phase = st.sidebar.selectbox(
    "Academic phase",
    options=PHASE_ORDER,
    index=1,
    help="Automatically matches assigned student headcounts to the chosen phase.",
)
selected_weather = st.sidebar.selectbox(
    "Expected weather",
    options=WEATHER_OPTIONS,
    index=0,
)

default_temp = float(bundle["weather_temp_lookup"].get(selected_weather, 28.4))
selected_temp = st.sidebar.slider(
    "Expected temperature (°C)",
    min_value=20.0,
    max_value=36.0,
    value=default_temp,
    step=0.5,
    help=f"Auto-matched to historical {selected_weather} average ({default_temp:.1f}°C).",
)

enrollment_adj = st.sidebar.slider(
    "Enrollment adjustment (%)",
    min_value=-15,
    max_value=15,
    value=0,
    step=1,
    help="Simulate student population growth or temporary campus departures.",
)

st.sidebar.markdown("---")
policy_mode = st.sidebar.radio(
    "Cooking safety policy",
    options=[
        "Calibrated Buffer (+7%)",
        "90th-Percentile Quantile Model",
        "Custom Buffer (%)",
    ],
    index=0,
)
if policy_mode == "Custom Buffer (%)":
    buffer_pct = st.sidebar.slider("Custom safety buffer (%)", 0, 15, 7, 1)
else:
    buffer_pct = float(bundle.get("default_buffer_pct", 7.0))

# Build 9-row forecast frame (3 cafeterias x 3 meals)
plan_rows = []
for caf in CAFETERIA_ORDER:
    base_students = bundle["student_headcount_lookup"][(caf, selected_phase)]
    adj_students = int(round(base_students * (1.0 + enrollment_adj / 100.0)))
    capacity = int(bundle["capacity_lookup"][caf])
    for meal in MEAL_ORDER:
        plan_rows.append(
            {
                "day_of_week": dow,
                "is_weekend": is_weekend,
                "is_sabbath": is_sabbath,
                "semester": selected_semester,
                "academic_phase": selected_phase,
                "cafeteria_name": caf,
                "registered_students_assigned": adj_students,
                "cafeteria_capacity": capacity,
                "meal_period": meal,
                "menu_item": bundle["menu_lookup"][(dow, meal)],
                "weather_condition": selected_weather,
                "temperature_c": selected_temp,
            }
        )

plan_df = pd.DataFrame(plan_rows)
features = bundle["features"]
pred_rates = bundle["mean_model"].predict(plan_df[features])
q90_rates = bundle["quantile_model"].predict(plan_df[features])

plan_df["Expected Meals"] = (pred_rates * plan_df["registered_students_assigned"]).round().astype(int)
plan_df["Turnout (%)"] = (pred_rates * 100).round(1)
plan_df["Cook (Buffer)"] = (np.ceil(plan_df["Expected Meals"] * (1.0 + buffer_pct / 100.0) / 10.0) * 10).astype(int)
plan_df["Cook (Quantile q90)"] = (np.ceil(q90_rates * plan_df["registered_students_assigned"] / 10.0) * 10).astype(int)

if policy_mode == "90th-Percentile Quantile Model":
    plan_df["Recommended Cook"] = plan_df["Cook (Quantile q90)"]
    policy_caption = "90th-percentile quantile upper bound (rounded up to nearest 10)"
else:
    plan_df["Recommended Cook"] = plan_df["Cook (Buffer)"]
    policy_caption = f"+{buffer_pct:.0f}% calibrated safety buffer (rounded up to nearest 10)"

plan_df["Safety Margin"] = plan_df["Recommended Cook"] - plan_df["Expected Meals"]
plan_df["Capacity Util. (%)"] = (100.0 * plan_df["Expected Meals"] / plan_df["cafeteria_capacity"]).round(1)

total_expected = int(plan_df["Expected Meals"].sum())
total_cook = int(plan_df["Recommended Cook"].sum())
total_margin = total_cook - total_expected

st.sidebar.markdown("---")
st.sidebar.markdown("### Daily campus forecast")
st.sidebar.markdown(
    f"""
    <div class="result-card">
        <div class="result-label">{dow} · {selected_date.strftime('%d %b %Y')}</div>
        <div class="result-name">{total_cook:,} portions</div>
        <div class="result-copy">
            Expected demand: <b>{total_expected:,}</b> meals<br>
            Safety buffer: <b>+{total_margin:,}</b> portions ({100*total_margin/max(total_expected,1):.1f}%)
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)
if is_sabbath:
    st.sidebar.info("Sabbath day detected: historical attendance dips ~11% on Saturdays.")
elif selected_phase == "Exam Week":
    st.sidebar.warning("Exam Week: peak assigned student population active across all cafeterias.")
st.sidebar.caption(policy_caption)

# =========================================================
# 5. Main dashboard header & KPIs
# =========================================================
metrics = bundle["metrics"]
st.markdown(
    f"""
    <div class="hero">
        <div class="hero-kicker">BU-CSC325 · Supervised Machine Learning</div>
        <div class="hero-title">Babcock Campus Meal Demand Dashboard</div>
        <p class="hero-copy">
            Attendance-rate Gradient Boosting forecast across Main (BUSA), Bethel/Welch, and Iperu cafeterias —
            calibrating daily cooking portions to cut food waste without increasing student stockouts.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

k1, k2, k3, k4 = st.columns(4)
k1.metric(
    "Historical sessions",
    f"{len(df):,}",
    delta=f"{df['date'].nunique()} service days",
)
k2.metric(
    "Hold-out forecast error",
    f"{metrics['holdout_wape_pct']:.2f}% WAPE",
    delta=f"MAE {metrics['holdout_mae']:.1f} meals · R² {metrics['holdout_r2']:.4f}",
)
k3.metric(
    "Annual historical waste",
    f"{df['estimated_food_waste_kg'].sum()/1000:.1f} tonnes",
    delta=f"~{bundle['kg_per_surplus_portion']:.2f} kg per surplus portion",
    delta_color="off",
)
k4.metric(
    "Planned cook today",
    f"{total_cook:,} meals",
    delta=f"{dow} · {selected_phase}",
)

st.markdown("")
st.markdown('<div class="section-eyebrow">Forecasting & Operations Console</div>', unsafe_allow_html=True)

# Shared Plotly theme
plotly_layout = dict(
    template="plotly_dark",
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family="DM Sans, sans-serif", color="#cbd5e1"),
    title_font=dict(size=16, color="#f1f5f9"),
    legend=dict(
        bgcolor="rgba(17,27,46,.72)",
        bordercolor="rgba(148,163,184,.14)",
        borderwidth=1,
        font=dict(size=11),
    ),
    margin=dict(l=20, r=20, t=55, b=25),
)

# =========================================================
# 6. Tabs
# =========================================================
tab1, tab2, tab3 = st.tabs(
    [
        "🍽️  Daily kitchen plan",
        "📈  Model validation & waste impact",
        "🗂️  Historical demand explorer",
    ]
)

with tab1:
    st.subheader(f"Kitchen Portion Plan — {dow}, {selected_date.strftime('%B %d, %Y')}")
    st.caption(
        f"{selected_semester} · {selected_phase} · {selected_weather} ({selected_temp:.1f}°C) · Policy: {policy_caption}"
    )

    # Top cafeteria summary cards
    caf_cols = st.columns(3)
    for idx, caf in enumerate(CAFETERIA_ORDER):
        sub = plan_df[plan_df["cafeteria_name"] == caf]
        caf_exp = int(sub["Expected Meals"].sum())
        caf_cook = int(sub["Recommended Cook"].sum())
        caf_stu = int(sub["registered_students_assigned"].iloc[0])
        lunch_util = float(sub.loc[sub["meal_period"] == "Lunch", "Capacity Util. (%)"].iloc[0])
        wave_note = "⚠️ Wave serving needed at Lunch" if lunch_util > 95 else "Within seated capacity"
        with caf_cols[idx]:
            st.markdown(
                f"""
                <div class="caf-card">
                    <div class="caf-name">{caf}</div>
                    <div class="caf-number">{caf_cook:,}</div>
                    <div class="caf-caption">
                        Total portions to cook (Expected: <b>{caf_exp:,}</b>)<br>
                        Assigned students: {caf_stu:,} · Lunch load: {lunch_util:.0f}% ({wave_note})
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    left, right = st.columns([1.45, 1])
    with left:
        fig_plan = px.bar(
            plan_df,
            x="cafeteria_name",
            y="Recommended Cook",
            color="meal_period",
            barmode="group",
            text="Recommended Cook",
            color_discrete_map=MEAL_COLORS,
            category_orders={"cafeteria_name": CAFETERIA_ORDER, "meal_period": MEAL_ORDER},
            hover_data={
                "menu_item": True,
                "Expected Meals": ":,",
                "Safety Margin": ":+,",
                "Turnout (%)": ":.1f",
            },
            title="Recommended Portions to Cook by Cafeteria & Meal Period",
            labels={"cafeteria_name": "", "Recommended Cook": "Portions to Cook", "meal_period": "Meal"},
        )
        fig_plan.update_traces(texttemplate="%{text:,}", textposition="outside")
        fig_plan.update_layout(
            **plotly_layout,
            height=450,
            yaxis=dict(gridcolor="rgba(148,163,184,.13)", range=[0, plan_df["Recommended Cook"].max() * 1.16]),
            xaxis=dict(gridcolor="rgba(148,163,184,.08)"),
        )
        st.plotly_chart(fig_plan, use_container_width=True)

    with right:
        fig_rate = px.bar(
            plan_df.groupby("meal_period", as_index=False)["Turnout (%)"].mean(),
            x="meal_period",
            y="Turnout (%)",
            color="meal_period",
            text="Turnout (%)",
            color_discrete_map=MEAL_COLORS,
            category_orders={"meal_period": MEAL_ORDER},
            title="Predicted Student Turnout Rate (%)",
            labels={"meal_period": "Meal Period", "Turnout (%)": "Attendance Rate (%)"},
        )
        fig_rate.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        fig_rate.update_layout(
            **plotly_layout,
            height=450,
            showlegend=False,
            yaxis=dict(gridcolor="rgba(148,163,184,.13)", range=[0, 105]),
        )
        st.plotly_chart(fig_rate, use_container_width=True)

    display_cols = [
        "cafeteria_name",
        "meal_period",
        "menu_item",
        "registered_students_assigned",
        "Turnout (%)",
        "Expected Meals",
        "Recommended Cook",
        "Safety Margin",
        "Capacity Util. (%)",
    ]
    st.markdown("#### Full Portion Schedule")
    st.dataframe(
        plan_df[display_cols].rename(
            columns={
                "cafeteria_name": "Cafeteria",
                "meal_period": "Meal Period",
                "menu_item": "Menu Item",
                "registered_students_assigned": "Assigned Students",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )

    st.download_button(
        "⬇️ Download daily kitchen plan (CSV)",
        data=plan_df[display_cols].to_csv(index=False).encode("utf-8"),
        file_name=f"babcock_kitchen_plan_{selected_date.isoformat()}.csv",
        mime="text/csv",
    )

with tab2:
    st.subheader("Model Benchmarks & Operational Waste-vs-Stockout Analysis")
    st.caption(
        f"Evaluated strictly out-of-sample on the unseen chronological test window (dates ≥ {metrics['cutoff_date']}, 369 sessions) and 5-fold TimeSeriesSplit CV."
    )

    comp_df = pd.DataFrame(bundle["model_comparison"]).sort_values("MAE", ascending=True)
    policy_df = pd.DataFrame(bundle["policy_comparison"])
    imp_df = pd.DataFrame(bundle["feature_importances"]).sort_values("importance_mae", ascending=True)

    c1, c2 = st.columns(2)
    with c1:
        fig_comp = go.Figure()
        fig_comp.add_trace(
            go.Bar(
                y=comp_df["Model"],
                x=comp_df["MAE"],
                name="Hold-out Test MAE",
                orientation="h",
                marker_color="#2dd4bf",
            )
        )
        fig_comp.add_trace(
            go.Bar(
                y=comp_df["Model"],
                x=comp_df["TS_CV_MAE"],
                name="5-Fold TimeSeriesSplit MAE",
                orientation="h",
                marker_color="#60a5fa",
            )
        )
        fig_comp.update_layout(
            **plotly_layout,
            barmode="group",
            height=430,
            title="Model Comparison: MAE (Meals — Lower is Better)",
            xaxis=dict(title="Mean Absolute Error (meals)", gridcolor="rgba(148,163,184,.13)"),
            yaxis=dict(autorange="reversed"),
        )
        st.plotly_chart(fig_comp, use_container_width=True)

    with c2:
        # Operational Pareto chart
        fig_pareto = px.scatter(
            policy_df,
            x="Est_Waste_kg",
            y="Stockout_Rate_%",
            text="Policy",
            color="Policy",
            title="Operational Trade-Off: Waste (kg) vs. Stockout Rate (%) on Test Set",
            labels={
                "Est_Waste_kg": "Estimated Food Waste over 41 Test Days (kg)",
                "Stockout_Rate_%": "Session Stockout Rate (%)",
            },
        )
        fig_pareto.update_traces(marker=dict(size=13, line=dict(width=1.2, color="#0b1120")), textposition="top center", textfont=dict(size=9))
        fig_pareto.update_layout(
            **plotly_layout,
            height=430,
            showlegend=False,
            xaxis=dict(gridcolor="rgba(148,163,184,.13)"),
            yaxis=dict(gridcolor="rgba(148,163,184,.13)"),
        )
        st.plotly_chart(fig_pareto, use_container_width=True)

    c3, c4 = st.columns(2)
    with c3:
        test_only = df[df["split"] == "Test"] if "split" in df.columns else df
        if "predicted_demand" in test_only.columns:
            top_v = float(max(test_only["total_meals_demanded"].max(), test_only["predicted_demand"].max()))
            fig_avp = px.scatter(
                test_only,
                x="total_meals_demanded",
                y="predicted_demand",
                color="cafeteria_name",
                color_discrete_map=CAF_COLORS,
                hover_data=["date", "meal_period", "academic_phase", "residual"],
                title="Unseen Test Set: Actual vs. Predicted Meals",
                labels={
                    "total_meals_demanded": "Actual Meals Demanded",
                    "predicted_demand": "Predicted Meals",
                    "cafeteria_name": "Cafeteria",
                },
            )
            fig_avp.add_trace(
                go.Scatter(
                    x=[0, top_v],
                    y=[0, top_v],
                    mode="lines",
                    line=dict(color="#f43f5e", dash="dash", width=2),
                    name="Perfect forecast (y = x)",
                )
            )
            fig_avp.update_layout(
                **plotly_layout,
                height=420,
                xaxis=dict(gridcolor="rgba(148,163,184,.13)"),
                yaxis=dict(gridcolor="rgba(148,163,184,.13)"),
            )
            st.plotly_chart(fig_avp, use_container_width=True)

    with c4:
        fig_imp = px.bar(
            imp_df,
            x=imp_df["importance_mae"] * 100,
            y="feature",
            orientation="h",
            title="Permutation Feature Importance (Test Attendance Rate)",
            labels={"x": "MAE Increase When Shuffled (percentage points)", "feature": "Feature"},
            color_discrete_sequence=["#2dd4bf"],
        )
        fig_imp.update_layout(
            **plotly_layout,
            height=420,
            xaxis=dict(gridcolor="rgba(148,163,184,.13)"),
        )
        st.plotly_chart(fig_imp, use_container_width=True)

    st.markdown("#### Cooking Policy Simulation Table (41-Day Hold-Out Test Window)")
    st.dataframe(policy_df.round(1), use_container_width=True, hide_index=True)

with tab3:
    st.subheader("Historical Demand & Food Waste Explorer")
    st.caption("Filter historical cafeteria sessions, compare actual vs. predicted demand over time, and export records.")

    f1, f2, f3, f4 = st.columns(4)
    sel_cafs = f1.multiselect("Cafeterias", CAFETERIA_ORDER, default=CAFETERIA_ORDER)
    sel_meals = f2.multiselect("Meal periods", MEAL_ORDER, default=MEAL_ORDER)
    sel_phases = f3.multiselect("Academic phases", PHASE_ORDER, default=PHASE_ORDER)
    sel_split = f4.selectbox("Dataset split", ["All", "Train", "Test"], index=0)

    filtered = df[
        df["cafeteria_name"].isin(sel_cafs)
        & df["meal_period"].isin(sel_meals)
        & df["academic_phase"].isin(sel_phases)
    ].copy()
    if sel_split != "All" and "split" in filtered.columns:
        filtered = filtered[filtered["split"] == sel_split]

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Matching sessions", f"{len(filtered):,}")
    m2.metric("Mean demand / session", f"{filtered['total_meals_demanded'].mean():,.0f}" if not filtered.empty else "0")
    m3.metric("Total food waste", f"{filtered['estimated_food_waste_kg'].sum():,.0f} kg" if not filtered.empty else "0 kg")
    m4.metric(
        "Historical stockout rate",
        f"{(filtered['unmet_demand_portions'] > 0).mean()*100:.1f}%" if not filtered.empty else "0.0%",
    )

    if not filtered.empty:
        daily_ts = filtered.groupby("date", as_index=False).agg(
            Actual=("total_meals_demanded", "sum"),
            Predicted=("predicted_demand", "sum") if "predicted_demand" in filtered.columns else ("total_meals_demanded", "sum"),
            Waste_kg=("estimated_food_waste_kg", "sum"),
        )
        fig_ts = go.Figure()
        fig_ts.add_trace(go.Scatter(x=daily_ts["date"], y=daily_ts["Actual"], name="Actual Demand", line=dict(color="#2dd4bf", width=2)))
        if "predicted_demand" in filtered.columns:
            fig_ts.add_trace(go.Scatter(x=daily_ts["date"], y=daily_ts["Predicted"], name="Model Prediction", line=dict(color="#f59e0b", width=1.8, dash="dot")))
        fig_ts.update_layout(
            **plotly_layout,
            height=380,
            title="Daily Total Meals Demanded vs. Model Forecast",
            xaxis=dict(title="Date", gridcolor="rgba(148,163,184,.10)"),
            yaxis=dict(title="Daily Meals (Filtered)", gridcolor="rgba(148,163,184,.13)"),
        )
        st.plotly_chart(fig_ts, use_container_width=True)

    st.dataframe(filtered, use_container_width=True, hide_index=True, height=380)
    st.download_button(
        "⬇️ Download filtered historical data (CSV)",
        data=filtered.to_csv(index=False).encode("utf-8"),
        file_name="babcock_meal_demand_filtered.csv",
        mime="text/csv",
    )

    st.markdown("---")
    st.subheader("Operational Playbook by Academic Phase")
    playbooks = {
        "Resumption Week": "Assigned student counts start ~12–14% below Regular Lectures while students return gradually. Avoid carrying over previous Exam Week batch sizes—use phase-matched headcounts to prevent severe early-semester food waste.",
        "Regular Lectures": "Stable baseline turnout (~32% Breakfast, ~82% Lunch, ~59% Supper). Applying the +7% calibrated buffer trims surplus waste ~18–20% while keeping stockouts below historical norms.",
        "Exam Week": "Peak headcounts exceed seated capacity at Main Cafeteria during Lunch. Use the Attendance Rate model (which extrapolates cleanly with headcount growth) or the 90th-percentile Quantile mode to prevent exam-day shortages, and stagger serving waves.",
        "Sabbath (Saturday)": "Campus-wide attendance drops ~11% on Saturdays. Scaling down batch prep automatically on Sabbath yields some of the highest weekly waste savings.",
    }
    for title, text in playbooks.items():
        with st.expander(title):
            st.write(text)

# =========================================================
# 7. Footer
# =========================================================
st.markdown("---")
st.markdown(
    """
    <div style="text-align:center;color:#718198;font-size:.78rem;padding:8px 0 18px">
        Babcock Campus Meal Demand · Attendance-Rate Gradient Boosting Forecaster
        <br>BU-CSC325 (Introduction to Machine Learning) · Data-driven kitchen planning to reduce food waste & stockouts.
    </div>
    """,
    unsafe_allow_html=True,
)
