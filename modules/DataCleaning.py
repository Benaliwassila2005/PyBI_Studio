
import streamlit as st
import pandas as pd
import plotly.express as px


def DataCleaning():

    # =====================================================
    # 1. GET DATASET FROM SESSION STATE
    # =====================================================

    datasets = st.session_state.get("dataset", [])

    if not datasets:
        st.warning("No dataset loaded yet. Go to Load Data first.")
        return

    # Select the dataset to clean
    idx = st.selectbox(
        "Choose the Dataset",
        options=range(len(datasets)),
        format_func=lambda i: f"Dataset {i+1}: {datasets[i]['filename']}",
        key="cleaning_dataset"
    )

    # Get original dataset
    original_df = datasets[idx]["data"]

    # Create a temporary copy for cleaning
    # Each dataset has its own working copy
    work_key = f"cleaning_df_{idx}"

    if work_key not in st.session_state:
        st.session_state[work_key] = original_df.copy()

    df = st.session_state[work_key]

    # =====================================================
    # 2. CUSTOM COLORS
    # =====================================================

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

    st.title("Data Cleaning")

    st.write(
        "Inspect, clean and transform your dataset "
        "before starting the analysis and model training."
    )

    # =====================================================
    # 4. DATASET OVERVIEW
    # =====================================================

    st.subheader("Dataset Overview")

    rows = df.shape[0]
    columns = df.shape[1]

    missing = int(df.isna().sum().sum())

    duplicates = int(df.duplicated().sum())

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Rows", f"{rows:,}")

    c2.metric("Columns", f"{columns:,}")

    c3.metric("Missing Values", f"{missing:,}")

    c4.metric("Duplicates", f"{duplicates:,}")

    st.divider()

    # =====================================================
    # 5. CREATE CLEANING SECTIONS
    # =====================================================

    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "Data Inspection",
        "Missing Values",
        "Duplicates & Outliers",
        "Data Transformation",
        "Preview & Save"
    ])

    # =====================================================
    # TAB 1: DATA INSPECTION
    # =====================================================

    with tab1:

        st.subheader("Data Inspection")

        st.write(
            "Explore the structure and identify potential "
            "problems in your dataset."
        )

        # Show dataset information
        info = pd.DataFrame({
            "Data Type": df.dtypes.astype(str),
            "Missing Values": df.isna().sum(),
            "Missing %": (df.isna().mean() * 100).round(2),
            "Unique Values": df.nunique()
        })

        st.markdown("**Column Information**")

        st.dataframe(
            info,
            use_container_width=True
        )

        # Show missing values chart
        st.markdown("**Missing Values Distribution**")

        missing_data = pd.DataFrame({
            "Column": df.columns,
            "Missing": df.isna().sum().values
        })

        missing_data = missing_data[
            missing_data["Missing"] > 0
        ]

        if not missing_data.empty:

            fig = px.bar(
                missing_data,
                x="Column",
                y="Missing",
                color="Missing",
                color_continuous_scale=[
                    "#ffe4ec",
                    "#d81b60",
                    "#880e4f"
                ],
                title="Missing Values per Column"
            )

            fig.update_layout(
                template="plotly_white",
                coloraxis_showscale=False
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        else:

            st.success("No missing values detected!")

        # Show first rows
        st.markdown("**Dataset Preview**")

        st.dataframe(
            df.head(10),
            use_container_width=True
        )

    # =====================================================
    # TAB 2: MISSING VALUES
    # =====================================================

    with tab2:

        st.subheader("Missing Values Treatment")

        st.write(
            "Choose how you want to handle missing values "
            "in your dataset."
        )

        # Identify columns containing missing values
        missing_cols = df.columns[
            df.isna().any()
        ].tolist()

        if missing_cols:

            # Select columns to clean
            selected_cols = st.multiselect(
                "Select columns",
                options=missing_cols,
                default=missing_cols,
                key=f"missing_cols_{idx}"
            )

            # Choose treatment method
            method = st.selectbox(
                "Choose a treatment method",
                [
                    "Drop Rows",
                    "Drop Columns",
                    "Fill with Mean",
                    "Fill with Median",
                    "Fill with Mode",
                    "Fill with Constant"
                ],
                key=f"missing_method_{idx}"
            )

            # Constant value
            constant = st.text_input(
                "Constant value",
                value="Unknown",
                key=f"missing_constant_{idx}"
            )

            # Apply missing value treatment
            if st.button(
                "Apply Missing Values Treatment",
                key=f"apply_missing_{idx}"
            ):

                if not selected_cols:

                    st.warning("Please select at least one column.")

                else:

                    cleaned_df = df.copy()

                    if method == "Drop Rows":

                        cleaned_df = cleaned_df.dropna(
                            subset=selected_cols
                        )

                    elif method == "Drop Columns":

                        cleaned_df = cleaned_df.drop(
                            columns=selected_cols
                        )

                    elif method == "Fill with Mean":

                        for col in selected_cols:

                            if pd.api.types.is_numeric_dtype(
                                cleaned_df[col]
                            ):

                                value = cleaned_df[col].mean()

                                cleaned_df[col] = (
                                    cleaned_df[col].fillna(value)
                                )

                        st.info(
                            "Mean filling was applied to "
                            "selected numerical columns."
                        )

                    elif method == "Fill with Median":

                        for col in selected_cols:

                            if pd.api.types.is_numeric_dtype(
                                cleaned_df[col]
                            ):

                                value = cleaned_df[col].median()

                                cleaned_df[col] = (
                                    cleaned_df[col].fillna(value)
                                )

                        st.info(
                            "Median filling was applied to "
                            "selected numerical columns."
                        )

                    elif method == "Fill with Mode":

                        for col in selected_cols:

                            modes = cleaned_df[col].mode()

                            if not modes.empty:

                                cleaned_df[col] = (
                                    cleaned_df[col].fillna(modes[0])
                                )

                    elif method == "Fill with Constant":

                        for col in selected_cols:

                            cleaned_df[col] = (
                                cleaned_df[col].fillna(constant)
                            )

                    # Update temporary dataset
                    st.session_state[work_key] = cleaned_df

                    st.success("Missing values treatment applied!")

                    st.rerun()

        else:

            st.success("Your dataset has no missing values!")

    # =====================================================
    # TAB 3: DUPLICATES AND OUTLIERS
    # =====================================================

    with tab3:

        # -------------------------------------------------
        # A. DUPLICATE REMOVAL
        # -------------------------------------------------

        st.subheader("Duplicate Values")

        duplicate_count = int(df.duplicated().sum())

        st.metric("Detected Duplicate Rows", duplicate_count)

        if duplicate_count > 0:

            if st.button(
                "Remove Duplicate Rows",
                key=f"remove_duplicates_{idx}"
            ):

                cleaned_df = df.drop_duplicates()

                st.session_state[work_key] = cleaned_df

                st.success("Duplicate rows removed!")

                st.rerun()

        else:

            st.success("No duplicate rows detected.")

        st.divider()

        # -------------------------------------------------
        # B. OUTLIER DETECTION
        # -------------------------------------------------

        st.subheader("Outlier Detection")

        numerical_cols = df.select_dtypes(
            include="number"
        ).columns.tolist()

        if numerical_cols:

            selected_outlier_col = st.selectbox(
                "Select a numerical column",
                numerical_cols,
                key=f"outlier_column_{idx}"
            )

            # Calculate Q1, Q3 and IQR
            Q1 = df[selected_outlier_col].quantile(0.25)

            Q3 = df[selected_outlier_col].quantile(0.75)

            IQR = Q3 - Q1

            lower_limit = Q1 - 1.5 * IQR

            upper_limit = Q3 + 1.5 * IQR

            # Identify potential outliers
            outliers = df[
                (df[selected_outlier_col] < lower_limit) |
                (df[selected_outlier_col] > upper_limit)
            ]

            st.metric(
                "Potential Outliers",
                len(outliers)
            )

            st.write(f"Lower limit: {lower_limit:.2f}")

            st.write(f"Upper limit: {upper_limit:.2f}")

            # Choose treatment
            outlier_method = st.selectbox(
                "Choose an outlier treatment",
                [
                    "Cap Outliers",
                    "Remove Outlier Rows"
                ],
                key=f"outlier_method_{idx}"
            )

            if st.button(
                "Apply Outlier Treatment",
                key=f"apply_outlier_{idx}"
            ):

                if outlier_method == "Cap Outliers":

                    # Replace extreme values with IQR limits
                    cleaned_df = df.copy()

                    cleaned_df[selected_outlier_col] = (
                        cleaned_df[selected_outlier_col].clip(
                            lower=lower_limit,
                            upper=upper_limit
                        )
                    )

                else:

                    # Remove rows containing outliers
                    cleaned_df = df[
                        (df[selected_outlier_col] >= lower_limit) &
                        (df[selected_outlier_col] <= upper_limit)
                    ].copy()

                st.session_state[work_key] = cleaned_df

                st.success("Outlier treatment applied!")

                st.rerun()

            # Display box plot
            fig = px.box(
                df,
                y=selected_outlier_col,
                color_discrete_sequence=["#880e4f"],
                title=f"Outlier Analysis: {selected_outlier_col}"
            )

            fig.update_layout(
                template="plotly_white"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        else:

            st.info("No numerical columns available.")

    # =====================================================
    # TAB 4: DATA TRANSFORMATION
    # =====================================================

    with tab4:

        st.subheader("Data Type Conversion")

        st.write(
            "Convert columns to the appropriate data type."
        )

        selected_column = st.selectbox(
            "Select a column",
            df.columns.tolist(),
            key=f"conversion_column_{idx}"
        )

        conversion_type = st.selectbox(
            "Convert to",
            [
                "Numeric",
                "Datetime",
                "Text",
                "Category"
            ],
            key=f"conversion_type_{idx}"
        )

        if st.button(
            "Convert Data Type",
            key=f"convert_type_{idx}"
        ):

            cleaned_df = df.copy()

            try:

                if conversion_type == "Numeric":

                    cleaned_df[selected_column] = pd.to_numeric(
                        cleaned_df[selected_column],
                        errors="coerce"
                    )

                elif conversion_type == "Datetime":

                    cleaned_df[selected_column] = pd.to_datetime(
                        cleaned_df[selected_column],
                        errors="coerce"
                    )

                elif conversion_type == "Text":

                    cleaned_df[selected_column] = (
                        cleaned_df[selected_column].astype("string")
                    )

                elif conversion_type == "Category":

                    cleaned_df[selected_column] = (
                        cleaned_df[selected_column].astype("category")
                    )

                st.session_state[work_key] = cleaned_df

                st.success(
                    f"{selected_column} converted successfully!"
                )

                st.rerun()

            except Exception as e:

                st.error(f"Conversion failed: {e}")

        st.divider()

        # -------------------------------------------------
        # TEXT CLEANING
        # -------------------------------------------------

        st.subheader("Text Cleaning")

        text_cols = df.select_dtypes(
            include=["object", "string"]
        ).columns.tolist()

        if text_cols:

            selected_text_cols = st.multiselect(
                "Select text columns",
                text_cols,
                key=f"text_columns_{idx}"
            )

            # Remove extra spaces
            remove_spaces = st.checkbox(
                "Remove leading and trailing spaces",
                value=True,
                key=f"remove_spaces_{idx}"
            )

            # Select text format
            text_format = st.selectbox(
                "Text format",
                [
                    "Keep Original",
                    "Lowercase",
                    "Uppercase",
                    "Title Case"
                ],
                key=f"text_format_{idx}"
            )

            if st.button(
                "Clean Text",
                key=f"clean_text_{idx}"
            ):

                if selected_text_cols:

                    cleaned_df = df.copy()

                    for col in selected_text_cols:

                        # Remove leading and trailing spaces
                        if remove_spaces:

                            cleaned_df[col] = (
                                cleaned_df[col].str.strip()
                            )

                        # Change text format
                        if text_format == "Lowercase":

                            cleaned_df[col] = (
                                cleaned_df[col].str.lower()
                            )

                        elif text_format == "Uppercase":

                            cleaned_df[col] = (
                                cleaned_df[col].str.upper()
                            )

                        elif text_format == "Title Case":

                            cleaned_df[col] = (
                                cleaned_df[col].str.title()
                            )

                    st.session_state[work_key] = cleaned_df

                    st.success("Text cleaning completed!")

                    st.rerun()

                else:

                    st.warning("Please select at least one text column.")

        else:

            st.info("No text columns available.")

        st.divider()

        # -------------------------------------------------
        # REMOVE UNNECESSARY COLUMNS
        # -------------------------------------------------

        st.subheader("Remove Unnecessary Columns")

        columns_to_remove = st.multiselect(
            "Select columns to remove",
            df.columns.tolist(),
            key=f"remove_columns_{idx}"
        )

        if st.button(
            "Remove Selected Columns",
            key=f"drop_columns_{idx}"
        ):

            if columns_to_remove:

                cleaned_df = df.drop(
                    columns=columns_to_remove
                )

                st.session_state[work_key] = cleaned_df

                st.success("Selected columns removed!")

                st.rerun()

            else:

                st.warning("Please select columns first.")

    # =====================================================
    # TAB 5: PREVIEW AND SAVE
    # =====================================================

    with tab5:

        st.subheader("Cleaned Dataset Preview")

        # Refresh working dataframe
        df = st.session_state[work_key]

        # Show current dataset
        st.dataframe(
            df.head(20),
            use_container_width=True
        )

        st.divider()

        # Show changes
        st.subheader("Cleaning Summary")

        original_rows = original_df.shape[0]

        current_rows = df.shape[0]

        original_missing = int(
            original_df.isna().sum().sum()
        )

        current_missing = int(
            df.isna().sum().sum()
        )

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Original Rows",
            original_rows
        )

        c2.metric(
            "Current Rows",
            current_rows,
            delta=current_rows - original_rows
        )

        c3.metric(
            "Remaining Missing Values",
            current_missing,
            delta=current_missing - original_missing,
            delta_color="inverse"
        )

        st.divider()

        # Save cleaned dataset
        if st.button(
            "Save Cleaned Dataset",
            type="primary",
            use_container_width=True,
            key=f"save_cleaned_{idx}"
        ):

            # Update the selected dataset
            datasets[idx]["data"] = df.copy()

            st.session_state["dataset"] = datasets

            st.success(
                "Your cleaned dataset has been saved successfully!"
            )

        # Reset unsaved modifications
        if st.button(
            "Reset Unsaved Changes",
            use_container_width=True,
            key=f"reset_cleaning_{idx}"
        ):

            st.session_state[work_key] = (
                datasets[idx]["data"].copy()
            )

            st.success("Working dataset reset!")

            st.rerun()
