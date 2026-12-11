
import streamlit as st
import pandas as pd
import numpy as np


# ==========================================
# FEATURE ENGINEERING FUNCTION
# ==========================================

def FeatureEngineering():

    st.title("Feature Engineering")
    st.write("Create, transform, and select features for Machine Learning.")

    # Get uploaded datasets
    datasets = st.session_state.get("dataset", [])

    if len(datasets) == 0:
        st.warning("Please upload a dataset first.")
        return

    # Select dataset
    selected_dataset = st.selectbox(
        "Choose your dataset",
        range(len(datasets)),
        format_func=lambda i: datasets[i]["filename"],
        key="fe_dataset"
    )

    # Original dataset
    original_df = datasets[selected_dataset]["data"]

    if original_df.empty:
        st.warning("The dataset is empty.")
        return

    # Create a working copy
    # This prevents changes to the original dataset
    working_key = f"feature_df_{selected_dataset}"

    if working_key not in st.session_state:
        st.session_state[working_key] = original_df.copy()

    df = st.session_state[working_key]

    # Identify numerical and categorical columns
    numerical_columns = df.select_dtypes(
        include=np.number
    ).columns.tolist()

    categorical_columns = df.select_dtypes(
        include=["object", "category", "bool"]
    ).columns.tolist()

    # Project colors
    st.markdown("""
        <style>
        div[data-testid="stMetric"] {
            background-color: #ffe4ec;
            border: 1px solid #d81b60;
            padding: 12px;
            border-radius: 10px;
        }
        </style>
    """, unsafe_allow_html=True)

    # ==========================================
    # DATASET SUMMARY
    # ==========================================

    st.subheader("Dataset Summary")

    col1, col2, col3 = st.columns(3)

    col1.metric("Rows", df.shape[0])
    col2.metric("Columns", df.shape[1])
    col3.metric("Numerical Features", len(numerical_columns))

    st.divider()

    # ==========================================
    # FEATURE ENGINEERING TABS
    # ==========================================

    tab1, tab2, tab3, tab4, tab5, tab6, tab7, tab8 = st.tabs([
        "Feature Creation",
        "Math Transformations",
        "Date & Time",
        "Encoding",
        "Scaling",
        "Binning",
        "Text Features",
        "Feature Selection"
    ])

    # ==========================================
    # TAB 1: FEATURE CREATION
    # ==========================================

    with tab1:

        st.subheader("Create New Features")

        st.write(
            "Combine two numerical columns to create a new feature."
        )

        if len(numerical_columns) >= 2:

            col1, col2 = st.columns(2)

            with col1:
                first_column = st.selectbox(
                    "First feature",
                    numerical_columns,
                    key="fe_first"
                )

            with col2:
                second_column = st.selectbox(
                    "Second feature",
                    numerical_columns,
                    key="fe_second"
                )

            operation = st.selectbox(
                "Choose operation",
                [
                    "Addition",
                    "Subtraction",
                    "Multiplication",
                    "Division"
                ]
            )

            new_name = st.text_input(
                "New feature name",
                value="New_Feature"
            )

            if st.button("Create Feature"):

                new_name = new_name.strip()

                if not new_name:
                    st.error("Please enter a feature name.")

                elif new_name in df.columns:
                    st.error("This feature already exists.")

                else:

                    # Apply selected operation
                    if operation == "Addition":

                        df[new_name] = (
                            df[first_column] + df[second_column]
                        )

                    elif operation == "Subtraction":

                        df[new_name] = (
                            df[first_column] - df[second_column]
                        )

                    elif operation == "Multiplication":

                        df[new_name] = (
                            df[first_column] * df[second_column]
                        )

                    elif operation == "Division":

                        # Avoid division by zero
                        denominator = df[second_column].replace(
                            0, np.nan
                        )

                        df[new_name] = (
                            df[first_column] / denominator
                        )

                    st.success(f"{new_name} created successfully!")

                    st.rerun()

        else:
            st.info("You need at least two numerical features.")

        st.divider()

        # Create a feature using a constant value
        st.subheader("Create Feature Using a Constant")

        selected_column = st.selectbox(
            "Select numerical feature",
            numerical_columns,
            key="fe_constant_column"
        ) if numerical_columns else None

        if selected_column is not None:

            constant = st.number_input(
                "Enter a constant value",
                value=1.0
            )

            operation = st.selectbox(
                "Choose operation",
                ["Add", "Multiply"],
                key="fe_constant_operation"
            )

            constant_name = st.text_input(
                "New feature name",
                value="Adjusted_Feature"
            )

            if st.button("Apply Constant"):

                constant_name = constant_name.strip()

                if not constant_name:
                    st.error("Please enter a feature name.")

                elif constant_name in df.columns:
                    st.error("This feature already exists.")

                else:

                    if operation == "Add":

                        df[constant_name] = (
                            df[selected_column] + constant
                        )

                    else:

                        df[constant_name] = (
                            df[selected_column] * constant
                        )

                    st.success("New feature created!")
                    st.rerun()

    # ==========================================
    # TAB 2: MATHEMATICAL TRANSFORMATIONS
    # ==========================================

    with tab2:

        st.subheader("Mathematical Transformations")

        st.write(
            "Transform numerical features to change their distribution."
        )

        if numerical_columns:

            selected_column = st.selectbox(
                "Select feature",
                numerical_columns,
                key="fe_math_column"
            )

            transformation = st.selectbox(
                "Choose transformation",
                [
                    "Log Transformation",
                    "Square Root",
                    "Square",
                    "Absolute Value"
                ]
            )

            new_name = st.text_input(
                "New feature name",
                value=f"{selected_column}_Transformed",
                key="fe_math_name"
            )

            if st.button("Apply Transformation"):

                new_name = new_name.strip()

                if not new_name:
                    st.error("Please enter a feature name.")

                elif new_name in df.columns:
                    st.error("This feature already exists.")

                else:

                    values = df[selected_column]

                    if transformation == "Log Transformation":

                        # Log requires positive values
                        if (values.dropna() <= 0).any():
                            st.error(
                                "Log transformation requires positive values."
                            )
                        else:
                            df[new_name] = np.log1p(values)

                    elif transformation == "Square Root":

                        # Square root requires non-negative values
                        if (values.dropna() < 0).any():
                            st.error(
                                "Square root requires non-negative values."
                            )
                        else:
                            df[new_name] = np.sqrt(values)

                    elif transformation == "Square":

                        df[new_name] = values ** 2

                    else:

                        df[new_name] = values.abs()

                    if new_name in df.columns:
                        st.success("Transformation completed!")
                        st.rerun()

        else:
            st.info("No numerical features found.")

    # ==========================================
    # TAB 3: DATE AND TIME FEATURES
    # ==========================================

    with tab3:

        st.subheader("Extract Date and Time Features")

        st.write(
            "Extract useful information from dates, such as year, month, and weekday."
        )

        if len(df.columns) > 0:

            date_column = st.selectbox(
                "Select date column",
                df.columns,
                key="fe_date_column"
            )

            if st.button("Convert to DateTime"):

                df[date_column] = pd.to_datetime(
                    df[date_column],
                    errors="coerce"
                )

                st.success("Date conversion completed!")
                st.rerun()

            # Only continue if the column is datetime
            if pd.api.types.is_datetime64_any_dtype(df[date_column]):

                features = st.multiselect(
                    "Select date features to extract",
                    [
                        "Year",
                        "Month",
                        "Day",
                        "Day of Week",
                        "Quarter",
                        "Week of Year",
                        "Is Weekend"
                    ],
                    default=["Year", "Month", "Day"]
                )

                if st.button("Extract Date Features"):

                    for feature in features:

                        new_name = f"{date_column}_{feature.replace(' ', '_')}"

                        if new_name in df.columns:
                            st.warning(f"{new_name} already exists.")
                            continue

                        if feature == "Year":
                            df[new_name] = df[date_column].dt.year

                        elif feature == "Month":
                            df[new_name] = df[date_column].dt.month

                        elif feature == "Day":
                            df[new_name] = df[date_column].dt.day

                        elif feature == "Day of Week":
                            df[new_name] = df[date_column].dt.dayofweek

                        elif feature == "Quarter":
                            df[new_name] = df[date_column].dt.quarter

                        elif feature == "Week of Year":
                            df[new_name] = (
                                df[date_column].dt.isocalendar().week
                            )

                        elif feature == "Is Weekend":
                            df[new_name] = (
                                df[date_column].dt.dayofweek >= 5
                            )

                    st.success("Date features extracted!")
                    st.rerun()

        else:
            st.info("No columns available.")

    # ==========================================
    # TAB 4: CATEGORICAL ENCODING
    # ==========================================

    with tab4:

        st.subheader("Categorical Encoding")

        st.write(
            "Convert categorical values into numerical values for Machine Learning."
        )

        if categorical_columns:

            selected_column = st.selectbox(
                "Select categorical feature",
                categorical_columns,
                key="fe_encoding_column"
            )

            encoding_method = st.selectbox(
                "Choose encoding method",
                [
                    "One-Hot Encoding",
                    "Label Encoding",
                    "Frequency Encoding"
                ]
            )

            if encoding_method == "Label Encoding":

                st.info(
                    "Each category receives a numerical code. "
                    "Use this mainly when categories have an order."
                )

            elif encoding_method == "One-Hot Encoding":

                st.info(
                    "Creates a separate 0/1 column for each category."
                )

            else:

                st.info(
                    "Replaces each category with its frequency."
                )

            if st.button("Apply Encoding"):

                if encoding_method == "One-Hot Encoding":

                    encoded = pd.get_dummies(
                        df[selected_column],
                        prefix=selected_column,
                        dtype=int
                    )

                    # Avoid overwriting existing columns
                    new_columns = [
                        col for col in encoded.columns
                        if col not in df.columns
                    ]

                    if len(new_columns) == 0:
                        st.warning("These encoded columns already exist.")
                    else:
                        df = pd.concat(
                            [df, encoded[new_columns]],
                            axis=1
                        )

                        st.session_state[working_key] = df

                elif encoding_method == "Label Encoding":

                    # Give each category a numerical code
                    codes, categories = pd.factorize(
                        df[selected_column],
                        sort=True
                    )

                    new_name = f"{selected_column}_Encoded"

                    if new_name in df.columns:
                        st.warning("Encoded feature already exists.")
                    else:
                        df[new_name] = codes

                else:

                    # Calculate category frequency
                    frequencies = (
                        df[selected_column]
                        .map(df[selected_column].value_counts(normalize=True))
                    )

                    new_name = f"{selected_column}_Frequency"

                    if new_name in df.columns:
                        st.warning("Encoded feature already exists.")
                    else:
                        df[new_name] = frequencies

                st.session_state[working_key] = df
                st.success("Encoding completed!")
                st.rerun()

        else:
            st.info("No categorical features found.")

    # ==========================================
    # TAB 5: FEATURE SCALING
    # ==========================================

    with tab5:

        st.subheader("Feature Scaling")

        st.write(
            "Put numerical features on comparable scales."
        )

        if numerical_columns:

            selected_columns = st.multiselect(
                "Select numerical features",
                numerical_columns
            )

            scaling_method = st.selectbox(
                "Scaling method",
                [
                    "Standardization",
                    "Min-Max Scaling",
                    "Robust Scaling"
                ]
            )

            if st.button("Scale Features"):

                if not selected_columns:

                    st.warning("Select at least one feature.")

                else:

                    for column in selected_columns:

                        values = df[column]

                        if scaling_method == "Standardization":

                            # Mean = 0 and standard deviation = 1
                            mean = values.mean()
                            std = values.std(ddof=0)

                            if pd.notna(std) and std != 0:
                                df[column] = (values - mean) / std

                        elif scaling_method == "Min-Max Scaling":

                            # Transform values between 0 and 1
                            minimum = values.min()
                            maximum = values.max()

                            if maximum != minimum:
                                df[column] = (
                                    (values - minimum)
                                    / (maximum - minimum)
                                )

                        else:

                            # Use median and interquartile range
                            median = values.median()
                            Q1 = values.quantile(0.25)
                            Q3 = values.quantile(0.75)

                            IQR = Q3 - Q1

                            if pd.notna(IQR) and IQR != 0:
                                df[column] = (
                                    (values - median) / IQR
                                )

                    st.success("Scaling completed!")
                    st.rerun()

        else:
            st.info("No numerical features found.")

    # ==========================================
    # TAB 6: BINNING
    # ==========================================

    with tab6:

        st.subheader("Feature Binning")

        st.write(
            "Convert numerical values into groups or intervals."
        )

        if numerical_columns:

            selected_column = st.selectbox(
                "Select numerical feature",
                numerical_columns,
                key="fe_binning_column"
            )

            binning_method = st.selectbox(
                "Binning method",
                [
                    "Equal Width Binning",
                    "Quantile Binning"
                ]
            )

            number_bins = st.slider(
                "Number of bins",
                min_value=2,
                max_value=20,
                value=4
            )

            new_name = st.text_input(
                "New feature name",
                value=f"{selected_column}_Group"
            )

            if st.button("Create Bins"):

                new_name = new_name.strip()

                if not new_name:
                    st.error("Please enter a feature name.")

                elif new_name in df.columns:
                    st.error("This feature already exists.")

                elif df[selected_column].nunique() < 2:
                    st.error("The feature needs at least two unique values.")

                else:

                    if binning_method == "Equal Width Binning":

                        df[new_name] = pd.cut(
                            df[selected_column],
                            bins=number_bins,
                            labels=False
                        )

                    else:

                        df[new_name] = pd.qcut(
                            df[selected_column],
                            q=number_bins,
                            labels=False,
                            duplicates="drop"
                        )

                    st.success("Binning completed!")
                    st.rerun()

        else:
            st.info("No numerical features found.")

    # ==========================================
    # TAB 7: TEXT FEATURE ENGINEERING
    # ==========================================

    with tab7:

        st.subheader("Text Feature Engineering")

        st.write(
            "Extract useful information from text columns."
        )

        if categorical_columns:

            selected_column = st.selectbox(
                "Select text column",
                categorical_columns,
                key="fe_text_column"
            )

            text_operation = st.selectbox(
                "Choose operation",
                [
                    "Text Length",
                    "Word Count",
                    "Lowercase",
                    "Uppercase",
                    "Remove Extra Spaces"
                ]
            )

            new_name = st.text_input(
                "New feature name",
                value=f"{selected_column}_Text_Feature"
            )

            if st.button("Apply Text Operation"):

                new_name = new_name.strip()

                if not new_name:
                    st.error("Please enter a feature name.")

                elif new_name in df.columns:
                    st.error("This feature already exists.")

                else:

                    # Replace missing values temporarily
                    text = df[selected_column].fillna("").astype(str)

                    if text_operation == "Text Length":

                        df[new_name] = text.str.len()

                    elif text_operation == "Word Count":

                        df[new_name] = text.str.split().str.len()

                    elif text_operation == "Lowercase":

                        df[new_name] = text.str.lower()

                    elif text_operation == "Uppercase":

                        df[new_name] = text.str.upper()

                    else:

                        df[new_name] = text.str.strip().str.replace(
                            r"\s+",
                            " ",
                            regex=True
                        )

                    st.success("Text feature created!")
                    st.rerun()

        else:
            st.info("No text or categorical features found.")

    # ==========================================
    # TAB 8: FEATURE SELECTION
    # ==========================================

    with tab8:

        st.subheader("Feature Selection")

        st.write(
            "Identify numerical features that may be unnecessary."
        )

        if numerical_columns:

            # ----------------------------------
            # Variance Analysis
            # ----------------------------------

            st.write("1. Variance Analysis")

            st.write(
                "Low variance means that a feature has almost "
                "the same value in every row."
            )

            variance = df[numerical_columns].var()

            variance_df = variance.reset_index()
            variance_df.columns = ["Feature", "Variance"]

            st.dataframe(
                variance_df,
                use_container_width=True
            )

            threshold = st.number_input(
                "Variance threshold",
                min_value=0.0,
                value=0.01,
                step=0.01
            )

            low_variance = variance[variance <= threshold].index.tolist()

            st.write("Low variance features:", low_variance)

            # ----------------------------------
            # Correlation Analysis
            # ----------------------------------

            st.divider()

            st.write("2. Highly Correlated Features")

            st.write(
                "Highly correlated features may contain similar information."
            )

            correlation_threshold = st.slider(
                "Correlation threshold",
                min_value=0.50,
                max_value=1.00,
                value=0.90
            )

            correlation = df[numerical_columns].corr().abs()

            # Keep only the upper triangle
            upper_triangle = correlation.where(
                np.triu(
                    np.ones(correlation.shape),
                    k=1
                ).astype(bool)
            )

            high_correlation = []

            for column in upper_triangle.columns:

                for row in upper_triangle.index:

                    if (
                        pd.notna(upper_triangle.loc[row, column])
                        and upper_triangle.loc[row, column]
                        > correlation_threshold
                    ):

                        high_correlation.append(
                            (row, column)
                        )

            if high_correlation:

                st.write("Highly correlated pairs:")

                for first, second in high_correlation:
                    st.write(
                        f"{first} and {second}"
                    )

            else:

                st.success("No highly correlated pairs found.")

            st.warning(
                "This section only identifies potentially unnecessary "
                "features. It does not delete anything automatically."
            )

        else:
            st.info("At least one numerical feature is required.")

    # ==========================================
    # FINAL PREVIEW AND SAVE
    # ==========================================

    st.divider()

    st.subheader("Engineered Dataset Preview")

    st.dataframe(
        df.head(10),
        use_container_width=True
    )

    col1, col2 = st.columns(2)

    col1.metric("Original Columns", original_df.shape[1])
    col2.metric("Current Columns", df.shape[1])

    st.write("Feature Information")

    feature_info = pd.DataFrame({
        "Feature": df.columns,
        "Data Type": df.dtypes.astype(str).values,
        "Missing Values": df.isnull().sum().values,
        "Unique Values": df.nunique().values
    })

    st.dataframe(
        feature_info,
        use_container_width=True
    )

    col1, col2 = st.columns(2)

    with col1:

        if st.button("Save Engineered Dataset", type="primary"):

            # Save changes to the selected dataset
            datasets[selected_dataset]["data"] = df.copy()

            st.success("Dataset saved successfully!")

    with col2:

        if st.button("Reset Changes"):

            # Restore the last saved version
            st.session_state[working_key] = (
                datasets[selected_dataset]["data"].copy()
            )

            st.success("Changes reset successfully!")
            st.rerun()
