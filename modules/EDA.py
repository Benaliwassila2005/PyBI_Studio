import streamlit as st
import pandas as pd
import plotly.express as px


def EDA():

    # =====================================================
    # 1. GET DATASET FROM SESSION STATE
    # =====================================================

    datasets = st.session_state.get("dataset", [])

    if not datasets:
        st.session_state["graphs"] = {}
        st.warning("No dataset loaded yet. Go to Load Data first.")
        return

    # Select dataset
    idx = st.selectbox(
        "Choose the Dataset",
        options=range(len(datasets)),
        format_func=lambda i: f"Dataset {i+1}: {datasets[i]['filename']}",
        key="eda_dataset"
    )

    # Get selected dataset
    df = datasets[idx]["data"]

    # Dictionary to store generated Plotly charts
    graphs = {}

    if df.empty:
        st.session_state["graphs"] = {}
        st.warning("The selected dataset is empty.")
        return

    # =====================================================
    # 2. BRAND COLORS AND STYLE
    # =====================================================

    COLORS = [
        "#880e4f",
        "#d81b60",
        "#f48fb1",
        "#ffe4ec",
        "#ad1457"
    ]

    st.markdown("""
    <style>

    [data-testid="stMetric"] {
        background-color: #ffe4ec;
        border-radius: 12px;
        padding: 12px;
        color: #880e4f;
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

    # =====================================================
    # 3. PAGE TITLE
    # =====================================================

    st.title("Exploratory Data Analysis")

    st.write(
        "Explore your dataset, discover patterns, "
        "analyze relationships and understand your variables."
    )

    # =====================================================
    # 4. IDENTIFY COLUMN TYPES
    # =====================================================

    # Numerical columns (excluding Boolean)
    numerical_cols = df.select_dtypes(
        include="number"
    ).columns.tolist()

    numerical_cols = [
        col for col in numerical_cols
        if not pd.api.types.is_bool_dtype(df[col])
    ]

    # Categorical columns
    categorical_cols = df.select_dtypes(
        include=["object", "category", "bool", "string"]
    ).columns.tolist()

    # Datetime columns
    datetime_cols = df.select_dtypes(
        include="datetime"
    ).columns.tolist()

    # =====================================================
    # 5. GENERAL STATISTICS
    # =====================================================

    st.subheader("Dataset Summary")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Rows", f"{df.shape[0]:,}")
    c2.metric("Columns", f"{df.shape[1]:,}")
    c3.metric("Numerical Features", len(numerical_cols))
    c4.metric("Categorical Features", len(categorical_cols))

    st.divider()

    # =====================================================
    # 6. CREATE ANALYSIS TABS
    # =====================================================

    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "Univariate Analysis",
        "Bivariate Analysis",
        "Multivariate Analysis",
        "Time Series Analysis",
        "Statistical Summary"
    ])

    # =====================================================
    # TAB 1: UNIVARIATE ANALYSIS
    # =====================================================

    with tab1:

        st.header("Univariate Analysis")

        st.write(
            "Univariate analysis studies one variable "
            "at a time to understand its distribution."
        )

        # -------------------------------------------------
        # A. NUMERICAL FEATURE ANALYSIS
        # -------------------------------------------------

        st.subheader("Numerical Feature Distribution")

        if numerical_cols:

            selected_num = st.selectbox(
                "Select a numerical feature",
                numerical_cols,
                key=f"univariate_num_{idx}"
            )

            # Calculate basic statistics
            mean_value = df[selected_num].mean()
            median_value = df[selected_num].median()
            std_value = df[selected_num].std()

            c1, c2, c3 = st.columns(3)

            c1.metric(
                "Mean",
                f"{mean_value:.2f}"
                if pd.notna(mean_value) else "N/A"
            )

            c2.metric(
                "Median",
                f"{median_value:.2f}"
                if pd.notna(median_value) else "N/A"
            )

            c3.metric(
                "Standard Deviation",
                f"{std_value:.2f}"
                if pd.notna(std_value) else "N/A"
            )

            # Choose visualization
            chart_type = st.selectbox(
                "Choose a visualization",
                ["Histogram", "Box Plot", "Violin Plot"],
                key=f"univariate_chart_{idx}"
            )

            if chart_type == "Histogram":

                fig = px.histogram(
                    df,
                    x=selected_num,
                    nbins=30,
                    marginal="box",
                    color_discrete_sequence=["#d81b60"],
                    title=f"Distribution of {selected_num}"
                )

            elif chart_type == "Box Plot":

                fig = px.box(
                    df,
                    y=selected_num,
                    color_discrete_sequence=["#880e4f"],
                    title=f"Box Plot of {selected_num}"
                )

            else:

                fig = px.violin(
                    df,
                    y=selected_num,
                    box=True,
                    points="outliers",
                    color_discrete_sequence=["#d81b60"],
                    title=f"Violin Plot of {selected_num}"
                )

            fig.update_layout(template="plotly_white")

            graphs["numerical_distribution"] = fig

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        else:

            st.info("No numerical columns available.")

        st.divider()

        # -------------------------------------------------
        # B. CATEGORICAL FEATURE ANALYSIS
        # -------------------------------------------------

        st.subheader("Categorical Feature Distribution")

        if categorical_cols:

            selected_cat = st.selectbox(
                "Select a categorical feature",
                categorical_cols,
                key=f"univariate_cat_{idx}"
            )

            # Count the frequency of each category
            category_counts = (
                df[selected_cat]
                .fillna("Missing")
                .astype(str)
                .value_counts()
                .head(15)
                .reset_index()
            )

            category_counts.columns = [
                "Category",
                "Frequency"
            ]

            fig = px.bar(
                category_counts,
                x="Category",
                y="Frequency",
                color="Frequency",
                color_continuous_scale=[
                    "#ffe4ec",
                    "#d81b60",
                    "#880e4f"
                ],
                title=f"Frequency Distribution of {selected_cat}"
            )

            fig.update_layout(
                template="plotly_white",
                coloraxis_showscale=False
            )

            graphs["categorical_distribution"] = fig

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        else:

            st.info("No categorical columns available.")

    # =====================================================
    # TAB 2: BIVARIATE ANALYSIS
    # =====================================================

    with tab2:

        st.header("Bivariate Analysis")

        st.write(
            "Bivariate analysis explores the relationship "
            "between two variables."
        )

        analysis_type = st.selectbox(
            "Choose Analysis Type",
            [
                "Numerical vs Numerical",
                "Numerical vs Categorical"
            ],
            key=f"bivariate_type_{idx}"
        )

        # -------------------------------------------------
        # A. NUMERICAL VS NUMERICAL
        # -------------------------------------------------

        if analysis_type == "Numerical vs Numerical":

            if len(numerical_cols) >= 2:

                c1, c2 = st.columns(2)

                with c1:

                    x_col = st.selectbox(
                        "Select X variable",
                        numerical_cols,
                        key=f"biv_x_{idx}"
                    )

                with c2:

                    y_options = [
                        col for col in numerical_cols
                        if col != x_col
                    ]

                    y_col = st.selectbox(
                        "Select Y variable",
                        y_options,
                        key=f"biv_y_{idx}"
                    )

                # Optional color grouping
                color_col = st.selectbox(
                    "Color by (optional)",
                    ["None"] + categorical_cols,
                    key=f"biv_color_{idx}"
                )

                fig = px.scatter(
                    df,
                    x=x_col,
                    y=y_col,
                    color=None if color_col == "None" else color_col,
                    trendline="ols",
                    opacity=0.75,
                    title=f"{x_col} vs {y_col}",
                    color_discrete_sequence=COLORS
                )

                fig.update_layout(
                    template="plotly_white"
                )

                graphs["numerical_scatter"] = fig

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

                # Calculate correlation
                correlation = df[x_col].corr(df[y_col])

                st.metric(
                    "Pearson Correlation",
                    f"{correlation:.3f}"
                    if pd.notna(correlation) else "N/A"
                )

                st.caption(
                    "Correlation measures the strength and direction "
                    "of a linear relationship. It does not prove causation."
                )

            else:

                st.info(
                    "At least two numerical columns are required."
                )

        # -------------------------------------------------
        # B. NUMERICAL VS CATEGORICAL
        # -------------------------------------------------

        else:

            if numerical_cols and categorical_cols:

                c1, c2 = st.columns(2)

                with c1:

                    num_col = st.selectbox(
                        "Select numerical variable",
                        numerical_cols,
                        key=f"biv_num_{idx}"
                    )

                with c2:

                    cat_col = st.selectbox(
                        "Select categorical variable",
                        categorical_cols,
                        key=f"biv_cat_{idx}"
                    )

                # Compare numerical values across categories
                fig = px.box(
                    df,
                    x=cat_col,
                    y=num_col,
                    color=cat_col,
                    title=f"{num_col} Distribution by {cat_col}"
                )

                fig.update_layout(
                    template="plotly_white",
                    showlegend=False
                )

                graphs["numerical_categorical_boxplot"] = fig

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

            else:

                st.info(
                    "You need at least one numerical and "
                    "one categorical column."
                )

    # =====================================================
    # TAB 3: MULTIVARIATE ANALYSIS
    # =====================================================

    with tab3:

        st.header("Multivariate Analysis")

        st.write(
            "Multivariate analysis studies several variables "
            "together to discover complex relationships."
        )

        if len(numerical_cols) >= 2:

            # -------------------------------------------------
            # A. CORRELATION HEATMAP
            # -------------------------------------------------

            st.subheader("Correlation Heatmap")

            corr_method = st.selectbox(
                "Select Correlation Method",
                ["pearson", "spearman", "kendall"],
                key=f"eda_corr_{idx}"
            )

            corr = df[numerical_cols].corr(
                method=corr_method
            )

            fig = px.imshow(
                corr,
                text_auto=".2f",
                color_continuous_scale=[
                    "#880e4f",
                    "#f48fb1",
                    "#ffffff",
                    "#d81b60"
                ],
                zmin=-1,
                zmax=1,
                aspect="auto",
                title=f"{corr_method.capitalize()} Correlation Matrix"
            )

            fig.update_layout(
                template="plotly_white"
            )

            graphs["correlation_heatmap"] = fig

            st.plotly_chart(
                fig,
                use_container_width=True
            )

            st.caption(
                "Values close to +1 indicate positive correlation, "
                "values close to -1 indicate negative correlation, "
                "and values near 0 indicate weak linear association "
                "for Pearson correlation."
            )

            st.divider()

            # -------------------------------------------------
            # B. SCATTER MATRIX
            # -------------------------------------------------

            st.subheader("Scatter Matrix")

            selected_features = st.multiselect(
                "Choose numerical features",
                numerical_cols,
                default=numerical_cols[:min(4, len(numerical_cols))],
                key=f"scatter_features_{idx}"
            )

            if len(selected_features) >= 2:

                # Use a sample for large datasets
                sample_df = df[selected_features].dropna()

                if len(sample_df) > 1000:

                    sample_df = sample_df.sample(
                        1000,
                        random_state=42
                    )

                fig = px.scatter_matrix(
                    sample_df,
                    dimensions=selected_features,
                    color_discrete_sequence=["#880e4f"],
                    title="Relationships Between Numerical Features"
                )

                fig.update_layout(
                    template="plotly_white",
                    height=750
                )

                graphs["scatter_matrix"] = fig

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

            else:

                st.info(
                    "Select at least two numerical features."
                )

        else:

            st.info(
                "At least two numerical features are required."
            )

    # =====================================================
    # TAB 4: TIME SERIES ANALYSIS
    # =====================================================

    with tab4:

        st.header("Time Series Analysis")

        st.write(
            "Analyze how numerical values change over time."
        )

        if datetime_cols and numerical_cols:

            date_col = st.selectbox(
                "Select Date Column",
                datetime_cols,
                key=f"eda_date_{idx}"
            )

            value_col = st.selectbox(
                "Select Numerical Variable",
                numerical_cols,
                key=f"eda_time_value_{idx}"
            )

            # Create a temporary dataframe
            time_df = df[[date_col, value_col]].copy()

            # Remove missing dates and numerical values
            time_df = time_df.dropna()

            # Group observations by date
            time_df = (
                time_df.groupby(date_col)[value_col]
                .mean()
                .reset_index()
                .sort_values(date_col)
            )

            if not time_df.empty:

                fig = px.line(
                    time_df,
                    x=date_col,
                    y=value_col,
                    markers=True,
                    color_discrete_sequence=["#880e4f"],
                    title=f"{value_col} Over Time"
                )

                fig.update_layout(
                    template="plotly_white",
                    xaxis_title="Date",
                    yaxis_title=value_col
                )

                graphs["time_series"] = fig

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

                st.subheader("Time Series Statistics")

                c1, c2, c3 = st.columns(3)

                c1.metric(
                    "Minimum",
                    f"{time_df[value_col].min():.2f}"
                )

                c2.metric(
                    "Maximum",
                    f"{time_df[value_col].max():.2f}"
                )

                c3.metric(
                    "Average",
                    f"{time_df[value_col].mean():.2f}"
                )

            else:

                st.info("No valid date and numerical values found.")

        else:

            st.info(
                "Time Series Analysis requires at least one "
                "datetime column and one numerical column. "
                "Convert date columns in Data Cleaning first."
            )

    # =====================================================
    # TAB 5: STATISTICAL SUMMARY
    # =====================================================

    with tab5:

        st.header("Statistical Summary")

        # -------------------------------------------------
        # A. NUMERICAL STATISTICS
        # -------------------------------------------------

        st.subheader("Numerical Features")

        if numerical_cols:

            numerical_stats = df[numerical_cols].describe().T

            # Add median
            numerical_stats["median"] = (
                df[numerical_cols].median()
            )

            # Add missing values
            numerical_stats["missing"] = (
                df[numerical_cols].isna().sum()
            )

            st.dataframe(
                numerical_stats.round(2),
                use_container_width=True
            )

        else:

            st.info("No numerical features available.")

        st.divider()

        # -------------------------------------------------
        # B. CATEGORICAL STATISTICS
        # -------------------------------------------------

        st.subheader("Categorical Features")

        if categorical_cols:

            categorical_stats = df[categorical_cols].describe().T

            st.dataframe(
                categorical_stats,
                use_container_width=True
            )

        else:

            st.info("No categorical features available.")

        st.divider()

        # -------------------------------------------------
        # C. DOWNLOAD STATISTICAL REPORT
        # -------------------------------------------------

        st.subheader("Download EDA Report")

        # Export numerical statistics
        if numerical_cols:

            report = numerical_stats.to_csv().encode("utf-8")

            st.download_button(
                label="Download Numerical Statistics",
                data=report,
                file_name="EDA_statistics.csv",
                mime="text/csv"
            )

        else:

            st.info(
                "No numerical statistics available for export."
            )

    # =====================================================
    # 7. SAVE GENERATED GRAPHS
    # =====================================================

    st.session_state["graphs"] = graphs