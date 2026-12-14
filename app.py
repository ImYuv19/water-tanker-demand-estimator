import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Municipal Water Tanker Demand Estimator",
    page_icon="🚰",
    layout="centered",
)

st.title("Municipal Water Tanker Demand Estimator")
st.caption("Case Study No. 128 — Daily Ward Water Tanker Planning Tool")


@st.cache_resource
def load_model():
    return joblib.load("tanker_model.pkl")


model = load_model()

st.sidebar.header("Ward Parameters")

population = st.sidebar.slider(
    "Population",
    min_value=5000,
    max_value=50000,
    value=25000,
    step=500,
)

# Update default households sensibly when population changes
default_households = int(round(population / 4.3))
if "last_population" not in st.session_state:
    st.session_state["last_population"] = population
    st.session_state["households_input"] = default_households
elif st.session_state["last_population"] != population:
    st.session_state["last_population"] = population
    st.session_state["households_input"] = default_households

households = st.sidebar.number_input(
    "Number of Households",
    min_value=500,
    max_value=20000,
    step=50,
    key="households_input",
    help="Defaults to ~1 household per 4.3 residents; adjust if ward census differs.",
)

supply_hours = st.sidebar.slider(
    "Supply Hours per Day",
    min_value=1.0,
    max_value=8.0,
    value=4.0,
    step=0.5,
)

is_summer = st.sidebar.checkbox("Summer Season", value=False)
summer_flag = 1 if is_summer else 0

# Predict demand for the entered ward parameters
input_df = pd.DataFrame(
    [
        {
            "population": population,
            "households": households,
            "supply_hours": supply_hours,
            "summer_flag": summer_flag,
        }
    ]
)
raw_pred = float(model.predict(input_df)[0])
estimated_tankers = max(0, int(round(raw_pred)))

col1, col2, col3 = st.columns(3)
col1.metric("Estimated Daily Tankers", f"{estimated_tankers} tankers")
col2.metric("Supply Hours / Day", f"{supply_hours:.1f} hrs")
col3.metric("Season", "Summer" if summer_flag == 1 else "Non-Summer")

# Line plot across supply_hours from 1.0 to 8.0 for the current ward
hours_range = np.linspace(1.0, 8.0, 50)
curve_df = pd.DataFrame(
    {
        "population": population,
        "households": households,
        "supply_hours": hours_range,
        "summer_flag": summer_flag,
    }
)
curve_preds = np.clip(model.predict(curve_df), 0, None)
selected_pred = max(0.0, raw_pred)

fig, ax = plt.subplots(figsize=(7.5, 4.0))
ax.plot(hours_range, curve_preds, color="#1f78b4", linewidth=2.5, label="Predicted Demand Curve")
ax.scatter(
    [supply_hours],
    [selected_pred],
    color="#d95f02",
    s=90,
    zorder=5,
    label=f"Selected ({supply_hours:.1f} hrs → {estimated_tankers} tankers)",
)
ax.axvline(supply_hours, color="#d95f02", linestyle=":", alpha=0.6)
ax.set_title("Predicted Tanker Demand vs. Daily Piped Supply Hours")
ax.set_xlabel("Supply Hours per Day")
ax.set_ylabel("Estimated Daily Tankers")
ax.set_xlim(1.0, 8.0)
ax.set_ylim(bottom=0)
ax.grid(True, linestyle="--", alpha=0.5)
ax.legend()
fig.tight_layout()

st.pyplot(fig)
plt.close(fig)

st.info(
    "**Operational Note:** Always cross-check this baseline estimate against daily "
    "**ward complaint logs** before finalizing tanker dispatch. Historical averages and "
    "scheduled supply hours cannot anticipate sudden pipeline bursts, localized pressure "
    "drops, unrecorded leaks, or emergency contamination shutdowns."
)
