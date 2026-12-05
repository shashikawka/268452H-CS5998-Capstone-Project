import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from pathlib import Path

# --------------------------------------------------
# 1. Page configuration
# --------------------------------------------------

st.set_page_config(
    page_title="Railway APU Anomaly Detection",
    page_icon="🚆",
    layout="wide"
)

# --------------------------------------------------
# 2. Load saved evaluation results
# --------------------------------------------------

DATA_DIR = Path(__file__).resolve().parent / "data"


@st.cache_data
def load_results():

    window_results = pd.read_csv(
        DATA_DIR / "model_comparison_windows.csv"
    )

    failure_results = pd.read_csv(
        DATA_DIR / "if_ae_failure_comparison.csv"
    )

    three_method_results = pd.read_csv(
        DATA_DIR / "three_method_failure_comparison.csv"
    )

    return (
        window_results,
        failure_results,
        three_method_results
    )

@st.cache_data
def load_sensor_data():

    sensor_df = pd.read_csv(
        DATA_DIR / "sensor_analysis.csv"
    )

    date_columns = [
        "timestamp",
        "failure_start",
        "failure_end"
    ]

    for column in date_columns:
        sensor_df[column] = pd.to_datetime(
            sensor_df[column],
            format="mixed"
        )

    return sensor_df


try:
    (
        window_results,
        failure_results,
        three_method_results
    ) = load_results()

except (FileNotFoundError, pd.errors.EmptyDataError) as error:
    st.error(f"Unable to load dashboard data: {error}")
    st.stop()

# --------------------------------------------------
# 3. Dashboard title
# --------------------------------------------------

st.title("Railway APU Anomaly Detection Dashboard")

st.write(
    "Anomaly Detection for Predictive Maintenance "
    "of Railway Air Production Units Using "
    "Multivariate Sensor Data"
)

st.caption(
    "Dataset: MetroPT-3 | "
    "Models: Isolation Forest and Autoencoder"
)

st.divider()

# --------------------------------------------------
# 4. Sidebar navigation
# --------------------------------------------------

st.sidebar.title("Dashboard Navigation")

page = st.sidebar.radio(
    "Select Section",
    [
        "Overview",
        "Model Comparison",
        "Anomaly Timeline",
        "Failure Analysis",
        "Sensor Analysis"
    ]
)


# --------------------------------------------------
# 5. Dynamic evaluation summary
# --------------------------------------------------

# Total evaluation windows
total_windows = len(window_results)

# Separate windows inside and outside documented failures
inside_failure_df = window_results[
    window_results["failure_period"] == 1
]

outside_failure_df = window_results[
    window_results["failure_period"] == 0
]

# Window counts
inside_failure_windows = len(inside_failure_df)
outside_failure_windows = len(outside_failure_df)

# Total flagged windows
if_anomalies = int(window_results["if_anomaly"].sum())
ae_anomalies = int(window_results["ae_anomaly"].sum())

# Helper function to calculate percentages
def calculate_rate(count, total):
    return round((count / total) * 100, 2) if total > 0 else 0.0

# Overall anomaly flagging rates
if_anomaly_rate = calculate_rate(
    if_anomalies, total_windows
)

ae_anomaly_rate = calculate_rate(
    ae_anomalies, total_windows
)

# Inside-failure flagging rates
if_failure_rate = calculate_rate(
    inside_failure_df["if_anomaly"].sum(),
    inside_failure_windows
)

ae_failure_rate = calculate_rate(
    inside_failure_df["ae_anomaly"].sum(),
    inside_failure_windows
)

# Outside-failure flagging rates
if_outside_rate = calculate_rate(
    outside_failure_df["if_anomaly"].sum(),
    outside_failure_windows
)

ae_outside_rate = calculate_rate(
    outside_failure_df["ae_anomaly"].sum(),
    outside_failure_windows
)


# --------------------------------------------------
# 6. Overview
# --------------------------------------------------

if page == "Overview":

    st.header("Project Overview")

    st.write(
        "This project investigates anomaly detection "
        "in railway Air Production Units using "
        "multivariate sensor measurements."
    )

    st.write(
        "Two unsupervised machine learning models "
        "are evaluated: Isolation Forest and "
        "a reconstruction-based Autoencoder."
    )

    # --------------------------------------------------
    # Evaluation summary
    # --------------------------------------------------

    st.subheader("Evaluation Summary")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Evaluation Windows",
        f"{total_windows:,}"
    )

    col2.metric(
        "Total windows within failure periods",
        f"{inside_failure_windows:,}"
    )

    col3.metric(
        "Isolation Forest Flags (Evaluation anomaly count)",
        f"{if_anomalies:,}"
    )

    col4.metric(
        "Autoencoder Flags (Evaluation anomaly count)",
        f"{ae_anomalies:,}"
    )

    st.caption(
        f"Overall flagging rates: "
        f"Isolation Forest: {if_anomaly_rate:.2f}% | "
        f"Autoencoder: {ae_anomaly_rate:.2f}%"
    )

    st.divider()

    # --------------------------------------------------
    # Evaluation data distribution
    # --------------------------------------------------

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("Evaluation Windows Distribution")

        distribution_fig = go.Figure(
            data=[
                go.Pie(
                    labels=[
                        "Outside Documented Failures",
                        "Inside Documented Failures"
                    ],
                    values=[
                        outside_failure_windows,
                        inside_failure_windows
                    ],
                    hole=0.55,
                    marker=dict(
                        colors=["steelblue", "orange"]
                    ),
                    textinfo="percent",
                    hovertemplate=(
                        "%{label}<br>"
                        "Windows: %{value:,}<br>"
                        "Percentage: %{percent}"
                        "<extra></extra>"
                    )
                )
            ]
        )

        distribution_fig.update_layout(
            height=350,
            margin=dict(l=10, r=10, t=20, b=10),
            legend=dict(
                orientation="h",
                y=-0.15
            ),
            annotations=[
                dict(
                    text=f"{total_windows:,}",
                    x=0.5,
                    y=0.5,
                    font_size=20,
                    showarrow=False
                )
            ]
        )

        st.plotly_chart(
            distribution_fig,
            use_container_width=True
        )

    # --------------------------------------------------
    # Inside-failure model comparison
    # --------------------------------------------------

    with col2:

        st.subheader("Detection Inside Documented Failures")

        detection_fig = go.Figure(
            data=[
                go.Bar(
                    x=[
                        "Isolation Forest",
                        "Autoencoder"
                    ],
                    y=[
                        if_failure_rate,
                        ae_failure_rate
                    ],
                    marker_color=[
                        "steelblue",
                        "seagreen"
                    ],
                    text=[
                        f"{if_failure_rate:.2f}%",
                        f"{ae_failure_rate:.2f}%"
                    ],
                    textposition="outside"
                )
            ]
        )

        detection_fig.update_layout(
            height=350,
            yaxis_title="Flagging Rate (%)",
            yaxis=dict(range=[0, 110]),
            margin=dict(l=10, r=10, t=20, b=10),
            showlegend=False
        )

        st.plotly_chart(
            detection_fig,
            use_container_width=True
        )

    st.divider()

    # --------------------------------------------------
    # Key findings
    # --------------------------------------------------

    st.subheader("Key Findings")

    rate_difference = ae_failure_rate - if_failure_rate

    st.write(
        f"The Autoencoder achieved an inside-failure "
        f"flagging rate of {ae_failure_rate:.2f}%, "
        f"compared to {if_failure_rate:.2f}% "
        f"for Isolation Forest."
    )

    st.write(
        f"The difference between the two models "
        f"is {rate_difference:.2f} percentage points."
    )

    st.write(
        f"Outside documented failure periods, "
        f"Isolation Forest flagged {if_outside_rate:.2f}% "
        f"of windows, while the Autoencoder flagged "
        f"{ae_outside_rate:.2f}%."
    )

    st.warning(
        "Although the Autoencoder achieved higher "
        "overall coverage during documented failures, "
        "it failed to detect Failure 4."
    )

    st.info(
        "Results are based on 60-observation windows "
        "with a stride of 10 observations. "
        "The dashboard presents historical evaluation "
        "results and does not perform real-time "
        "failure prediction."
    )


# --------------------------------------------------
# 7. Model Comparison
# --------------------------------------------------

elif page == "Model Comparison":

    st.header("Model Comparison")

    st.write(
        "Comparison of Isolation Forest, Original "
        "Autoencoder and Sensor-Aware Autoencoder scoring."
    )

    # Separate documented failures from outside periods
    failure_df = three_method_results[
        three_method_results["Period"]
        != "Outside documented failures"
    ]

    outside_df = three_method_results[
        three_method_results["Period"]
        == "Outside documented failures"
    ]

    # Calculate sensor-aware scoring results
    sensor_aware_anomalies = int(
        three_method_results[
            "Sensor-Aware AE Anomalies"
        ].sum()
    )

    sensor_aware_failure_rate = calculate_rate(
        failure_df["Sensor-Aware AE Anomalies"].sum(),
        failure_df["Windows"].sum()
    )

    sensor_aware_outside_rate = calculate_rate(
        outside_df["Sensor-Aware AE Anomalies"].sum(),
        outside_df["Windows"].sum()
    )

    # Create comparison table
    comparison_df = pd.DataFrame({
        "Scoring Method": [
            "Isolation Forest",
            "Original Autoencoder",
            "Sensor-Aware Autoencoder"
        ],
        "Flagged Windows (as anomalies)": [
            if_anomalies,
            ae_anomalies,
            sensor_aware_anomalies
        ],
        "Inside-Failure Rate (%)": [
            if_failure_rate,
            ae_failure_rate,
            sensor_aware_failure_rate
        ],
        "Outside-Failure Rate (%)": [
            if_outside_rate,
            ae_outside_rate,
            sensor_aware_outside_rate
        ]
    })

    st.dataframe(
        comparison_df,
        use_container_width=True,
        hide_index=True
    )


    # Model comparison chart
    st.subheader(
        "Flagging Rate During Documented Failures"
    )

    fig = go.Figure(
        data=[
            go.Bar(
                y=comparison_df["Scoring Method"],
                x=comparison_df["Inside-Failure Rate (%)"],
                orientation="h",
                marker_color=[
                    "steelblue",
                    "seagreen",
                    "mediumpurple"
                ],
                text=[
                    f"{rate:.2f}%"
                    for rate in comparison_df[
                        "Inside-Failure Rate (%)"
                    ]
                ],
                textposition="outside",
                width=0.5
            )
        ]
    )

    fig.update_layout(
        xaxis_title="Flagging Rate (%)",
        xaxis=dict(
            range=[0, 110],
            dtick=20,
            ticksuffix="%"
        ),
        yaxis=dict(
            autorange="reversed",
            title=None,
            automargin=True
        ),
        height=300,
        margin=dict(
            l=20,
            r=40,
            t=15,
            b=40
        ),
        showlegend=False
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )


# --------------------------------------------------
# 8. Interactive Anomaly Timeline
# --------------------------------------------------

elif page == "Anomaly Timeline":

    st.header("Interactive Anomaly Timeline")

    timeline_df = window_results.copy()

    timeline_df["timestamp"] = pd.to_datetime(
        timeline_df["timestamp"]
    )

    # Model and period selection
    filter_col1, filter_col2 = st.columns(2)

    with filter_col1:

        selected_model = st.selectbox(
            "Select Model",
            ["Isolation Forest", "Autoencoder"]
        )

    with filter_col2:

        selected_period = st.selectbox(
            "Select Time Period",
            [
                "All Evaluation Data",
                "Inside Documented Failures",
                "Outside Documented Failures"
            ]
        )

    # Model-specific scores and thresholds
    if selected_model == "Isolation Forest":

        score_col = "if_score"
        anomaly_col = "if_anomaly"
        threshold = 0.700428

    else:

        score_col = "ae_score"
        anomaly_col = "ae_anomaly"
        threshold = 0.937345

    # Filter evaluation windows
    if selected_period == "Inside Documented Failures":

        timeline_df = timeline_df[
            timeline_df["failure_period"] == 1
        ]

    elif selected_period == "Outside Documented Failures":

        timeline_df = timeline_df[
            timeline_df["failure_period"] == 0
        ]

    timeline_df = timeline_df.sort_values("timestamp")

    # Summary metrics
    total = len(timeline_df)

    anomalies = int(
        timeline_df[anomaly_col].sum()
    )

    anomaly_rate = calculate_rate(
        anomalies, total
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Total Windows",
        f"{total:,}"
    )

    col2.metric(
        "Flagged Windows",
        f"{anomalies:,}"
    )

    col3.metric(
        "Flagging Rate",
        f"{anomaly_rate:.2f}%"
    )

    # Create anomaly timeline
    fig = go.Figure()

    # Break the line at recording segment boundaries
    plot_df = timeline_df.copy()

    segment_change = (
        plot_df["segment_id"]
        != plot_df["segment_id"].shift()
    )

    # Also break lines when filtering removes windows
    original_positions = pd.Series(
        range(len(window_results)),
        index=window_results.index
    )

    position_change = (
        original_positions.loc[plot_df.index]
        .diff()
        .ne(1)
    )

    plot_df.loc[
        segment_change | position_change,
        score_col
    ] = float("nan")

    # Anomaly score line
    fig.add_trace(
        go.Scattergl(
            x=plot_df["timestamp"],
            y=plot_df[score_col],
            mode="lines",
            name="Anomaly Score",
            connectgaps=False,
            line=dict(
                color="steelblue",
                width=1
            )
        )
    )

    # Flagged windows
    anomalous_df = timeline_df[
        timeline_df[anomaly_col] == True
    ]

    fig.add_trace(
        go.Scattergl(
            x=anomalous_df["timestamp"],
            y=anomalous_df[score_col],
            mode="markers",
            name="Flagged Windows",
            marker=dict(
                color="red",
                size=4
            )
        )
    )

    # Validation-based anomaly threshold
    fig.add_hline(
        y=threshold,
        line_dash="dash",
        line_color="orange",
        line_width=2,
        annotation_text=f"Threshold: {threshold:.6f}",
        annotation_position="top left"
    )

    # Chart layout
    fig.update_layout(
        title=f"{selected_model} Anomaly Scores",
        xaxis_title="Timestamp",
        yaxis_title="Anomaly Score",
        hovermode="closest",
        height=450,
        margin=dict(
            l=20,
            r=20,
            t=50,
            b=20
        ),
        legend=dict(
            orientation="h",
            y=-0.2
        )
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.caption(
        "Red markers represent flagged windows. "
        "The orange dashed line represents the "
        "validation-based anomaly threshold. "
        "Flagged windows are not necessarily "
        "confirmed failures."
    )


# --------------------------------------------------
# 9. Failure Analysis
# --------------------------------------------------

elif page == "Failure Analysis":

    st.header("Failure Period Analysis")

    st.write(
        "Comparison of anomaly flagging performance "
        "across the documented failure periods."
    )

    # Select documented failure periods only
    failure_df = three_method_results[
        three_method_results["Period"]
        != "Outside documented failures"
    ].copy()

    # Summary metrics
    col1, col2 = st.columns(2)

    col1.metric(
        "Documented Failure Periods",
        len(failure_df)
    )

    col2.metric(
        "Failure Windows 3",
        f"{failure_df['Windows'].sum():,}"
    )

    # Failure comparison table
    st.subheader("Failure Period Comparison")

    display_df = failure_df[
        [
            "Period",
            "Windows",
            "IF Rate (%)",
            "Original AE Rate (%)",
            "Sensor-Aware AE Rate (%)"
        ]
    ]

    st.dataframe(
        display_df,
        use_container_width=True,
        hide_index=True
    )

    # Grouped bar chart
    st.subheader(
        "Anomaly Flagging Rate by Failure Period"
    )

    fig = go.Figure()

    fig.add_trace(
        go.Bar(
            x=failure_df["Period"],
            y=failure_df["IF Rate (%)"],
            name="Isolation Forest",
            marker_color="steelblue"
        )
    )

    fig.add_trace(
        go.Bar(
            x=failure_df["Period"],
            y=failure_df["Original AE Rate (%)"],
            name="Original Autoencoder",
            marker_color="seagreen"
        )
    )

    fig.add_trace(
        go.Bar(
            x=failure_df["Period"],
            y=failure_df["Sensor-Aware AE Rate (%)"],
            name="Sensor-Aware Autoencoder",
            marker_color="mediumpurple"
        )
    )

    fig.update_layout(
        barmode="group",
        xaxis_title="Documented Failure Period",
        yaxis_title="Flagging Rate (%)",
        yaxis=dict(
            range=[0, 110],
            dtick=20,
            ticksuffix="%"
        ),
        height=400,
        margin=dict(
            l=20,
            r=20,
            t=20,
            b=40
        ),
        legend=dict(
            orientation="h",
            y=-0.2
        )
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    # Interpretation of experimental results
    st.subheader("Key Findings")

    st.write(
        "The Original Autoencoder achieved higher "
        "flagging rates than Isolation Forest during "
        "the first three documented failures."
    )

    st.warning(
        "Both Autoencoder scoring methods failed to "
        "flag any windows during Failure 4, while "
        "Isolation Forest detected some abnormal windows. "
        "This highlights a limitation of the "
        "reconstruction-based approach."
    )

    st.caption(
        "These results describe anomaly flagging "
        "during documented failure intervals and "
        "do not establish early failure prediction."
    )


# --------------------------------------------------
# 10. Sensor Analysis
# --------------------------------------------------

elif page == "Sensor Analysis":

    st.header("Sensor Analysis")

    st.write(
        "Explore original sensor readings during "
        "documented failure periods and surrounding "
        "observations."
    )

    # Load sensor data
    try:
        sensor_df = load_sensor_data()

    except (FileNotFoundError, pd.errors.EmptyDataError):
        st.error("Sensor analysis dataset is unavailable.")
        st.stop()

    # Continuous sensor variables
    sensor_columns = [
        "TP2",
        "TP3",
        "H1",
        "DV_pressure",
        "Reservoirs",
        "Oil_temperature",
        "Motor_current"
    ]

    # Selection filters
    filter_col1, filter_col2 = st.columns(2)

    with filter_col1:

        selected_sensor = st.selectbox(
            "Select Sensor",
            sensor_columns
        )

    with filter_col2:

        selected_failure = st.selectbox(
            "Select Failure Period",
            sorted(sensor_df["failure_name"].unique())
        )

    # Filter selected failure
    selected_df = sensor_df[
        sensor_df["failure_name"] == selected_failure
    ].copy()

    selected_df = selected_df.sort_values("timestamp")

    failure_start = selected_df["failure_start"].iloc[0]
    failure_end = selected_df["failure_end"].iloc[0]

    # Summary metrics
    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Total Readings",
        f"{len(selected_df):,}"
    )

    col2.metric(
        "Minimum Value",
        f"{selected_df[selected_sensor].min():.2f}"
    )

    col3.metric(
        "Maximum Value",
        f"{selected_df[selected_sensor].max():.2f}"
    )

    # Sensor behaviour chart
    st.subheader("Sensor Behaviour Over Time")

    fig = go.Figure()

    fig.add_trace(
        go.Scattergl(
            x=selected_df["timestamp"],
            y=selected_df[selected_sensor],
            mode="markers",
            name=selected_sensor,
            marker=dict(
                color="steelblue",
                size=3
            )
        )
    )

    # Highlight documented failure interval
    fig.add_vrect(
        x0=failure_start,
        x1=failure_end,
        fillcolor="orange",
        opacity=0.15,
        line_width=0,
        annotation_text="Documented Failure",
        annotation_position="top left"
    )

    fig.update_layout(
        title=f"{selected_sensor} — {selected_failure}",
        xaxis_title="Timestamp",
        yaxis_title=selected_sensor,
        hovermode="closest",
        height=450,
        margin=dict(
            l=20,
            r=20,
            t=50,
            b=40
        ),
        showlegend=False
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    # Display documented failure interval
    st.info(
        f"Documented failure interval: "
        f"{failure_start:%Y-%m-%d %H:%M} to "
        f"{failure_end:%Y-%m-%d %H:%M}"
    )

    st.caption(
        "The shaded area represents the documented "
        "failure interval. Sensor values are original, "
        "unstandardized measurements. Observations "
        "outside the interval are included for comparison."
    )

    st.caption(
        "These results describe anomaly flagging "
        "during documented failure intervals and "
        "do not establish early failure prediction."
    )

# --------------------------------------------------
# 11. Footer
# --------------------------------------------------

st.divider()

st.caption(
    "CS5998 Capstone Project | "
    "Master of Data Science and AI"
)
