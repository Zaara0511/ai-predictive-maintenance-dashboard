
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import datetime
import warnings
import pickle
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

warnings.filterwarnings("ignore")

# ---------------- PAGE CONFIG ---------------- #
st.set_page_config(
    page_title="AI Predictive Maintenance Dashboard",
    page_icon="📊",
    layout="wide"
)

# ---------------- CUSTOM CSS ---------------- #
st.markdown(
    """
    <style>
    div.block-container {
        padding-top: 1rem;
    }

    .main-title {
        text-align:center;
        color:#4CAF50;
        font-size:40px;
        font-weight:bold;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# ---------------- TITLE ---------------- #
st.markdown(
    """
    <h1 class='main-title'>
    AI-Based Predictive Maintenance Monitoring System
    </h1>
    """,
    unsafe_allow_html=True
)

# ---------------- DATE ---------------- #
col1, col2 = st.columns([0.2, 0.8])

with col1:
    current_date = datetime.datetime.now().strftime("%d %B %Y")
    st.info(f"Last Updated:\n{current_date}")

with col2:
    st.success(
        "Interactive dashboard for monitoring machine health, "
        "equipment analytics, and predictive maintenance insights."
    )

st.divider()

# ---------------- LOAD DATA ---------------- #
df = pd.read_csv("dataset.csv")

# ---------------- DATASET PREVIEW ---------------- #
st.subheader("Dataset Preview")
st.write(df.head())

st.divider()

# ---------------- DATASET INFO ---------------- #
st.subheader("Dataset Information")

info_col1, info_col2 = st.columns(2)

with info_col1:
    st.write("Shape of Dataset:")
    st.write(df.shape)

with info_col2:
    st.write("Columns:")
    st.write(df.columns.tolist())

st.divider()

# ---------------- SIDEBAR FILTERS ---------------- #
st.sidebar.header("Dashboard Filters")

numeric_cols = df.select_dtypes(include='number').columns.tolist()

selected_metric = st.sidebar.selectbox(
    "Select Metric",
    numeric_cols
)

# Machine Type Filter
if "Type" in df.columns:
    machine_type = st.sidebar.multiselect(
        "Select Machine Type",
        df["Type"].unique()
    )

    if machine_type:
        df = df[df["Type"].isin(machine_type)]

# ---------------- KPI SECTION ---------------- #
st.subheader("Key Performance Indicators")

kpi1, kpi2, kpi3, kpi4 = st.columns(4)

with kpi1:
    st.metric("Total Records", len(df))

with kpi2:
    avg_metric = round(df[selected_metric].mean(), 2)
    st.metric(f"Avg {selected_metric}", avg_metric)

with kpi3:
    max_metric = round(df[selected_metric].max(), 2)
    st.metric(f"Max {selected_metric}", max_metric)

failure_cols = [col for col in df.columns if "failure" in col.lower()]

with kpi4:
    if failure_cols:
        failure_count = int(df[failure_cols[0]].sum())
        st.metric("Failures Detected", failure_count)
    else:
        st.metric("Failures Detected", "N/A")

# ---------------- ALERT SECTION ---------------- #
if avg_metric > df[selected_metric].mean() * 1.1:
    st.error("Warning: High operational metric detected!")
else:
    st.success("System operating within normal range.")

st.divider()

# ---------------- CHARTS ---------------- #
col3, col4 = st.columns(2)

with col3:
    st.subheader("Metric Distribution")

    fig_bar = px.bar(
        df,
        x=df.index,
        y=selected_metric,
        color=selected_metric,
        title=f"{selected_metric} Distribution",
        template="plotly_dark",
        height=500
    )

    st.plotly_chart(fig_bar, use_container_width=True)

with col4:
    st.subheader("Trend Analysis")

    fig_line = px.line(
        df,
        x=df.index,
        y=selected_metric,
        title=f"{selected_metric} Trend Analysis",
        template="plotly_dark"
    )

    st.plotly_chart(fig_line, use_container_width=True)

st.divider()

# ---------------- HISTOGRAM + BOXPLOT ---------------- #
col5, col6 = st.columns(2)

with col5:
    st.subheader("Histogram Analysis")

    fig_hist = px.histogram(
        df,
        x=selected_metric,
        nbins=30,
        title=f"{selected_metric} Histogram",
        template="plotly_dark"
    )

    st.plotly_chart(fig_hist, use_container_width=True)

with col6:
    st.subheader("Box Plot Analysis")

    fig_box = px.box(
        df,
        y=selected_metric,
        title=f"{selected_metric} Box Plot",
        template="plotly_dark"
    )

    st.plotly_chart(fig_box, use_container_width=True)

st.divider()

# ---------------- CORRELATION HEATMAP ---------------- #
st.subheader("Feature Correlation Heatmap")

corr = df[numeric_cols].corr()

fig_heatmap = px.imshow(
    corr,
    text_auto=True,
    aspect="auto",
    color_continuous_scale="Viridis",
    title="Correlation Matrix"
)

st.plotly_chart(fig_heatmap, use_container_width=True)

st.divider()

# ---------------- FAILURE DISTRIBUTION ---------------- #
if failure_cols:

    failure_col = failure_cols[0]

    st.subheader("Failure Distribution")

    failure_data = df[failure_col].value_counts().reset_index()
    failure_data.columns = ["Failure Status", "Count"]

    fig_pie = px.pie(
        failure_data,
        values="Count",
        names="Failure Status",
        title="Machine Failure Analysis",
        template="plotly_dark"
    )

    st.plotly_chart(fig_pie, use_container_width=True)

st.divider()

# ---------------- MACHINE LEARNING MODEL ---------------- #
st.subheader("AI Failure Prediction System")

if "failure" in df.columns:

    feature_cols = [
        col for col in numeric_cols
        if col != "failure"
    ]

    X = df[feature_cols]
    y = df["failure"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = RandomForestClassifier()
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)

    st.success(f"Model Accuracy: {round(accuracy * 100, 2)}%")

    # Save Model
    with open("models/model.pkl", "wb") as file:
        pickle.dump(model, file)

    st.subheader("Predict Machine Failure")

    input_data = []

    cols = st.columns(3)

    for i, feature in enumerate(feature_cols):
        with cols[i % 3]:
            value = st.number_input(
                feature,
                float(df[feature].min()),
                float(df[feature].max()),
                float(df[feature].mean())
            )
            input_data.append(value)

    if st.button("Predict Failure"):

        prediction = model.predict([input_data])[0]

        if prediction == 1:
            st.error("High Risk: Machine Failure Predicted")
        else:
            st.success("Machine Operating Normally")

st.divider()

# ---------------- RAW DATA ---------------- #
with st.expander("View Raw Dataset"):
    st.write(df)

# ---------------- DOWNLOAD BUTTON ---------------- #
csv = df.to_csv(index=False).encode('utf-8')

st.download_button(
    label="Download Dataset",
    data=csv,
    file_name="predictive_maintenance_data.csv",
    mime="text/csv"
)
