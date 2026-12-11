import streamlit as st
from modules.descriptive_statistic import Descriptive_statistics
import pandas as pd
import plotly.express as px


def DataOverView():

    # ==========================================
    # GET DATASET FROM SESSION STATE
    # ==========================================

    datasets = st.session_state.get("dataset", [])

    if not datasets:
        st.warning("No dataset loaded yet. Go to Load Data first.")
        return

    idx = st.selectbox(
        "Choose the DataSet",
        options=range(len(datasets)),
        format_func=lambda i: f"Dataset {i+1}: {datasets[i]['filename']}",
        key="datasetOption"
    )

    df = datasets[idx]["data"]

    # ==========================================
    # CUSTOM COLORS AND STYLE
    # ==========================================

    COLORS = ["#880e4f", "#d81b60", "#f48fb1", "#ffe4ec"]

    st.markdown("""
    <style>
    [data-testid='stMetric'] {
        background: #ffe4ec;
        border-radius: 15px;
        padding: 12px;
        color: #880e4f;
        font-weight: bold;
    }

    [data-testid="stMetric"] * {
        color: #880e4f !important;
        font-weight: bold !important;
    }

    [data-baseweb="tag"] {
        background-color: #880e4f !important;
        color: white !important;
    }

    [data-baseweb="tag"] span {
        color: white !important;
    }
    </style>
    """, unsafe_allow_html=True)

    # ==========================================
    # DESCRIPTIVE STATISTICS
    # ==========================================

    st.subheader("Descriptive Statistics")

    Descriptive_statistics(df, idx)

    # ==========================================
    # DATASET INFORMATION
    # ==========================================

    rows = df.shape[0]
    columns = df.shape[1]
    duplicates = int(df.duplicated().sum())
    missing = int(df.isna().sum().sum())

    memory = df.memory_usage(deep=True).sum() / (1024 ** 2)

    numerical = len(df.select_dtypes(include="number").columns)

    categorical = len(
        df.select_dtypes(include=["object", "category"]).columns
    )

    datetime = len(df.select_dtypes(include="datetime").columns)

    unique_rows = len(df.drop_duplicates())

    # ==========================================
    # SECTION 1: GENERAL INFORMATION
    # ==========================================

    st.subheader("Dataset Overview")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Rows", f"{rows:,}")
    c2.metric("Columns", f"{columns:,}")
    c3.metric("Total Cells", f"{df.size:,}")
    c4.metric("Memory Usage", f"{memory:.2f} MB")

    # ==========================================
    # SECTION 2: DATA COMPOSITION
    # ==========================================

    st.subheader("Data Composition")

    c1, c2, c3 = st.columns(3)

    c1.metric("Numerical Features", numerical)
    c2.metric("Categorical Features", categorical)
    c3.metric("Datetime Features", datetime)

    # ==========================================
    # SECTION 3: DATA QUALITY
    # ==========================================

    st.subheader("Data Quality")

    c1, c2, c3 = st.columns(3)

    c1.metric("Missing Cells", f"{missing:,}")
    c2.metric("Duplicate Rows", f"{duplicates:,}")
    c3.metric("Unique Rows", f"{unique_rows:,}")

    # ==========================================
    # COLUMN INFORMATION
    # ==========================================

    st.subheader("Column Information")

    info = pd.DataFrame({
        "Type": df.dtypes.astype(str),
        "Non-null": df.notna().sum(),
        "Missing": df.isna().sum(),
        "Missing %": (df.isna().mean() * 100).round(2),
        "Unique": df.nunique()
    })

    with st.expander("View Column Information"):
        st.dataframe(info, width='stretch')

    # ==========================================
    # COMMON CHART STYLE
    # ==========================================

    def style_chart(fig):

        fig.update_layout(
            template="plotly_white",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",

            font=dict(
                family="Arial",
                color="#880e4f"
            ),

            title_font=dict(
                size=17,
                color="#880e4f"
            ),

            margin=dict(l=20, r=20, t=55, b=20)
        )

        return fig

    # ==========================================
    # CHART 1: DATA COMPOSITION
    # ==========================================

    st.subheader("Dataset Visual Analysis")

    num_cols = df.select_dtypes(include="number").columns

    date_cols = df.select_dtypes(include="datetime").columns

    bool_cols = df.select_dtypes(include="bool").columns

    cat_cols = df.select_dtypes(
        include=["object", "category"]
    ).columns

    type_data = pd.DataFrame({
        "Data Type": [
            "Numerical",
            "Categorical",
            "Datetime",
            "Boolean"
        ],

        "Count": [
            len(num_cols),
            len(cat_cols),
            len(date_cols),
            len(bool_cols)
        ]
    })

    type_data = type_data[type_data["Count"] > 0]

    fig1 = px.pie(
        type_data,
        names="Data Type",
        values="Count",
        hole=0.55,
        color_discrete_sequence=COLORS,
        title="Distribution of Feature Types"
    )

    fig1.update_traces(
        textposition="inside",
        textinfo="percent+label",
        marker=dict(line=dict(color="white", width=2))
    )

    style_chart(fig1)

    # ==========================================
    # CHART 2: DATA QUALITY
    # ==========================================

    total_cells = df.size
    missing_cells = int(df.isna().sum().sum())
    complete_cells = total_cells - missing_cells

    quality_data = pd.DataFrame({
        "Status": ["Complete Cells", "Missing Cells"],
        "Count": [complete_cells, missing_cells]
    })

    fig2 = px.pie(
        quality_data,
        names="Status",
        values="Count",
        hole=0.60,
        color="Status",
        color_discrete_map={
            "Complete Cells": "#880e4f",
            "Missing Cells": "#f48fb1"
        },
        title="Dataset Completeness"
    )

    fig2.update_traces(
        textposition="inside",
        textinfo="percent+label",
        marker=dict(line=dict(color="white", width=2))
    )

    style_chart(fig2)

    # ==========================================
    # CHART 3: MISSING VALUES PER COLUMN
    # ==========================================

    missing_data = pd.DataFrame({
        "Column": df.columns,
        "Missing Percentage": df.isna().mean().values * 100
    })

    missing_data = missing_data.sort_values(
        "Missing Percentage",
        ascending=True
    )

    fig3 = px.bar(
        missing_data,
        x="Missing Percentage",
        y="Column",
        orientation="h",
        color="Missing Percentage",
        color_continuous_scale=[
            "#ffe4ec",
            "#f48fb1",
            "#d81b60",
            "#880e4f"
        ],
        title="Missing Values by Column",
        text="Missing Percentage"
    )

    fig3.update_traces(
        texttemplate="%{text:.1f}%",
        textposition="outside"
    )

    fig3.update_layout(
        coloraxis_showscale=False,
        xaxis_title="Missing Values (%)",
        yaxis_title="Columns"
    )

    style_chart(fig3)

    # ==========================================
    # CHART 4: NUMERICAL FEATURE DISTRIBUTION
    # ==========================================

    if len(num_cols) > 0:

        selected_column = st.selectbox(
            "Select a numerical feature",
            options=list(num_cols),
            key=f"distribution_column_{idx}"
        )

        fig4 = px.histogram(
            df,
            x=selected_column,
            marginal="box",
            nbins=30,
            color_discrete_sequence=["#d81b60"],
            title=f"Distribution of {selected_column}"
        )

        fig4.update_traces(
            marker_line_color="#880e4f",
            marker_line_width=0.7,
            opacity=0.85
        )

        fig4.update_layout(
            xaxis_title=selected_column,
            yaxis_title="Frequency",
            bargap=0.08
        )

        style_chart(fig4)

    # ==========================================
    # DISPLAY CHARTS IN 2x2 LAYOUT
    # ==========================================

    col1, col2 = st.columns(2)

    with col1:
        st.plotly_chart(fig1, width='stretch')

    with col2:
        st.plotly_chart(fig2, width='stretch')

    col3, col4 = st.columns(2)

    with col3:
        st.plotly_chart(fig3, width='stretch')

    with col4:

        if len(num_cols) > 0:
            st.plotly_chart(fig4, width='stretch')

        else:
            st.info("No numerical columns available.")
