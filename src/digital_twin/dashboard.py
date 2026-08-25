import os
from pathlib import Path

import pandas as pd
import streamlit as st
import plotly.graph_objects as go

# ==========================================================
# PAGE CONFIGURATION
# ==========================================================

st.set_page_config(

    page_title="Digital Twin BLDC",

    page_icon="⚙️",

    layout="wide",

    initial_sidebar_state="expanded"

)

# ==========================================================
# PATH
# ==========================================================

OUTPUT = Path("output")

THERMAL_FILE = OUTPUT / "thermal" / "thermal_prediction.csv"

VALIDATION_FILE = OUTPUT / "validation" / "validation_result.csv"

TWIN_FILE = OUTPUT / "digital_twin" / "hybrid_simulation.csv"

SENSITIVITY_FILE = OUTPUT / "sensitivity" / "sensitivity_analysis.csv"

# ==========================================================
# TITLE
# ==========================================================

st.title("⚙️ Digital Twin Motor BLDC")

st.markdown(

"""
Dashboard Digital Twin

Prototype Pendinginan Motor BLDC 48V 10kW

Hybrid Thermal Model + Machine Learning
"""

)

st.divider()

# ==========================================================
# LOAD CSV
# ==========================================================

@st.cache_data
def load_csv(filename):

    if os.path.exists(filename):

        return pd.read_csv(filename)

    return None


thermal = load_csv(

    THERMAL_FILE

)

validation = load_csv(

    VALIDATION_FILE

)

twin = load_csv(

    TWIN_FILE

)

sensitivity = load_csv(

    SENSITIVITY_FILE

)

# ==========================================================
# CHECK DATA
# ==========================================================

if twin is None:

    st.error(

        "File Digital Twin belum tersedia."

    )

    st.stop()

# ==========================================================
# SIDEBAR
# ==========================================================

st.sidebar.title("Dashboard")

refresh = st.sidebar.checkbox(

    "Auto Refresh",

    value=False

)

forecast_horizon = st.sidebar.slider(

    "Prediction Horizon (second)",

    10,

    300,

    60

)

selected_sample = st.sidebar.slider(

    "Sample",

    0,

    len(twin)-1,

    len(twin)-1

)

# ==========================================================
# CURRENT DATA
# ==========================================================

current = twin.iloc[selected_sample]

temperature = float(

    current["Temperature"]

)

rpm = float(

    current["RPM"]

)

fan_rpm = float(

    current["FanRPM"]

)

# ==========================================================
# HEALTH INFORMATION
# ==========================================================

health_index = None
risk_level = "UNKNOWN"
remaining_capacity = None
time_to_warning = None
time_to_critical = None

# ==========================================================
# Membaca informasi Health jika tersedia
# ==========================================================

for column in twin.columns:

    name = column.lower()

    if "healthindex" == name:

        health_index = float(current[column])

    elif "risklevel" == name:

        risk_level = str(current[column])

    elif "remainingcapacity" == name:

        remaining_capacity = float(current[column])

    elif "timetowarning" == name:

        time_to_warning = float(current[column])

    elif "timetocritical" == name:

        time_to_critical = float(current[column])

# ==========================================================
# KPI CARDS
# ==========================================================

st.subheader("Realtime Motor Condition")

col1, col2, col3 = st.columns(3)

with col1:

    st.metric(

        label="🌡️ Motor Temperature",

        value=f"{temperature:.2f} °C"

    )

with col2:

    st.metric(

        label="⚙️ Motor RPM",

        value=f"{rpm:.0f}"

    )

with col3:

    st.metric(

        label="🌀 Fan RPM",

        value=f"{fan_rpm:.0f}"

    )

st.write("")

col4, col5, col6 = st.columns(3)

with col4:

    if health_index is not None:

        st.metric(

            label="❤️ Health Index",

            value=f"{health_index:.2f} %"

        )

    else:

        st.metric(

            label="❤️ Health Index",

            value="-"

        )

with col5:

    st.metric(

        label="⚠️ Risk Level",

        value=risk_level

    )

with col6:

    if remaining_capacity is not None:

        st.metric(

            label="🔋 Remaining Capacity",

            value=f"{remaining_capacity:.2f} %"

        )

    else:

        st.metric(

            label="🔋 Remaining Capacity",

            value="-"

        )

# ==========================================================
# EXTRA INFORMATION
# ==========================================================

st.write("")

info1, info2 = st.columns(2)

with info1:

    if time_to_warning is not None:

        st.info(

            f"⏳ Time to Warning : {time_to_warning:.1f} s"

        )

    else:

        st.info(

            "⏳ Time to Warning : -"

        )

with info2:

    if time_to_critical is not None:

        st.error(

            f"🔥 Time to Critical : {time_to_critical:.1f} s"

        )

    else:

        st.error(

            "🔥 Time to Critical : -"

        )

st.divider()

# ==========================================================
# TEMPERATURE GRAPH
# ==========================================================

st.subheader("Temperature Monitoring")

fig_temp = go.Figure()

if thermal is not None:

    fig_temp.add_trace(

        go.Scatter(

            x=thermal["Time_s"],

            y=thermal["Temperatur"],

            mode="lines",

            name="Actual Temperature"

        )

    )

    fig_temp.add_trace(

        go.Scatter(

            x=thermal["Time_s"],

            y=thermal["PredictedTemperature"],

            mode="lines",

            name="Predicted Temperature"

        )

    )

fig_temp.update_layout(

    title="Motor Temperature",

    xaxis_title="Time (s)",

    yaxis_title="Temperature (°C)",

    height=420

)

st.plotly_chart(

    fig_temp,

    use_container_width=True

)

# ==========================================================
# RPM GRAPH
# ==========================================================

st.subheader("Motor and Fan RPM")

fig_rpm = go.Figure()

fig_rpm.add_trace(

    go.Scatter(

        x=twin.index,

        y=twin["RPM"],

        mode="lines",

        name="Motor RPM"

    )

)

fig_rpm.add_trace(

    go.Scatter(

        x=twin.index,

        y=twin["FanRPM"],

        mode="lines",

        name="Fan RPM"

    )

)

fig_rpm.update_layout(

    title="Motor Speed",

    xaxis_title="Sample",

    yaxis_title="RPM",

    height=420

)

st.plotly_chart(

    fig_rpm,

    use_container_width=True

)

# ==========================================================
# FUTURE TEMPERATURE
# ==========================================================

st.subheader("Future Temperature Prediction")

if thermal is not None:

    start = selected_sample

    stop = min(

        start + forecast_horizon,

        len(thermal)

    )

    forecast = thermal.iloc[start:stop]

    fig_future = go.Figure()

    fig_future.add_trace(

        go.Scatter(

            x=forecast["Time_s"],

            y=forecast["PredictedTemperature"],

            mode="lines",

            name="Forecast"

        )

    )

    fig_future.update_layout(

        title="Temperature Prediction",

        xaxis_title="Time (s)",

        yaxis_title="Temperature (°C)",

        height=420

    )

    st.plotly_chart(

        fig_future,

        use_container_width=True

    )
# ==========================================================
# HEALTH GAUGE
# ==========================================================

st.subheader("Motor Health")

if health_index is not None:

    fig_health = go.Figure(

        go.Indicator(

            mode="gauge+number",

            value=health_index,

            number={

                "suffix": "%"

            },

            title={

                "text": "Health Index"

            },

            gauge={

                "axis": {

                    "range": [0,100]

                },

                "bar": {

                    "color":"darkblue"

                },

                "steps":[

                    {

                        "range":[0,40],

                        "color":"red"

                    },

                    {

                        "range":[40,70],

                        "color":"yellow"

                    },

                    {

                        "range":[70,100],

                        "color":"green"

                    }

                ]

            }

        )

    )

    fig_health.update_layout(

        height=350

    )

    st.plotly_chart(

        fig_health,

        use_container_width=True

    )

# ==========================================================
# RISK LEVEL
# ==========================================================

st.subheader("Risk Assessment")

risk = str(risk_level).upper()

if risk == "NORMAL":

    st.success(

        "🟢 NORMAL"

    )

elif risk == "WARNING":

    st.warning(

        "🟡 WARNING"

    )

elif risk == "CRITICAL":

    st.error(

        "🔴 CRITICAL"

    )

else:

    st.info(

        risk

    )
# ==========================================================
# OUTPUT PWM (HYBRID CONTROLLER)
# ==========================================================

if "MotorPWM" in twin.columns and "FanPWM" in twin.columns:

    st.divider()

    st.subheader("Output PWM (Hybrid Controller)")

    pwm1, pwm2 = st.columns(2)

    with pwm1:

        st.metric(
            label="🔧 Motor PWM (Sample Terpilih)",
            value=f"{current['MotorPWM']:.2f}",
        )

    with pwm2:

        st.metric(
            label="🌀 Fan PWM (Sample Terpilih)",
            value=f"{current['FanPWM']:.2f}",
        )

    fig_pwm = go.Figure()

    fig_pwm.add_trace(

        go.Scatter(
            x=twin.index,
            y=twin["MotorPWM"],
            mode="lines",
            name="Motor PWM"
        )

    )

    fig_pwm.add_trace(

        go.Scatter(
            x=twin.index,
            y=twin["FanPWM"],
            mode="lines",
            name="Fan PWM"
        )

    )

    fig_pwm.update_layout(
        title="Output PWM per Sample",
        xaxis_title="Sample",
        yaxis_title="PWM (0-255)",
        height=420
    )

    st.plotly_chart(

        fig_pwm,
        use_container_width=True

    )

    if "MotorMethod" in twin.columns and "FanMethod" in twin.columns:

        st.markdown("**Kontribusi Metode Kontrol (Fuzzy vs Machine Learning)**")

        method1, method2 = st.columns(2)

        with method1:

            st.bar_chart(
                twin["MotorMethod"].value_counts()
            )

            st.caption("Motor PWM")

        with method2:

            st.bar_chart(
                twin["FanMethod"].value_counts()
            )

            st.caption("Fan PWM")

# ==========================================================
# EXPORT
# ==========================================================

st.subheader("Export Result")

csv = twin.to_csv(

    index=False

).encode(

    "utf-8"

)

st.download_button(

    label="📥 Download Hybrid Simulation Result",

    data=csv,

    file_name="hybrid_simulation.csv",

    mime="text/csv"

)
# ==========================================================
# AUTO REFRESH
# ==========================================================

if refresh:

    import time

    time.sleep(1)

    st.rerun()