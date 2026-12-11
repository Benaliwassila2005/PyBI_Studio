import math

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.model_selection import train_test_split


# ==========================================
# DATA SPLITTING FUNCTION
# ==========================================

def DataSplitting():

    st.title("Data Splitting")

    # Custom style for metric boxes
    st.markdown("""
        <style>
        div[data-testid="stMetric"] {
            background-color: #ffe4ec;
            border: 1px solid #d81b60;
            padding: 15px;
            border-radius: 12px;
            text-align: center;
        }

        div[data-testid="stMetric"] label {
            color: #880e4f;
            font-weight: bold;
        }

        div[data-testid="stMetric"] [data-testid="stMetricValue"] {
            color: #880e4f;
            font-weight: bold;
        }
        </style>
    """, unsafe_allow_html=True)

    st.write(
        "Divide your dataset into training, validation, "
        "and testing sets for Machine Learning."
    )

    # ==========================================
    # 1. GET DATASET
    # ==========================================

    datasets = st.session_state.get("dataset", [])

    if len(datasets) == 0:
        st.warning("Please upload a dataset first.")
        return

    selected_dataset = st.selectbox(
        "Choose your dataset",
        range(len(datasets)),
        format_func=lambda i: datasets[i]["filename"],
        key="split_dataset"
    )

    dataset_name = datasets[selected_dataset]["filename"]
    df = datasets[selected_dataset]["data"]

    if df.empty:
        st.warning("The selected dataset is empty.")
        return

    if len(df) < 3:
        st.warning("You need at least 3 rows to split your dataset.")
        return

    # ==========================================
    # 2. DATASET INFORMATION
    # ==========================================

    st.divider()
    st.subheader("Dataset Information")

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Rows", df.shape[0])
    col2.metric("Total Features", df.shape[1])
    col3.metric("Missing Values", int(df.isnull().sum().sum()))

    st.write("Dataset Preview")
    st.dataframe(df.head(5), use_container_width=True)

    st.divider()

    # ==========================================
    # 3. SPLITTING CONFIGURATION
    # ==========================================

    st.subheader("Splitting Configuration")

    splitting_method = st.selectbox(
        "Choose Splitting Method",
        [
            "Random Split",
            "Stratified Split",
            "Time-Based Split"
        ]
    )

    target_options = ["No Target (Unsupervised)"] + list(df.columns)

    target_choice = st.selectbox(
        "Select Target Column",
        target_options,
        help="Choose the column you want to predict. "
             "For unsupervised learning, select No Target."
    )

    if target_choice == "No Target (Unsupervised)":
        target_column = None
    else:
        target_column = target_choice

    # ==========================================
    # 4. SPLIT RATIOS
    # ==========================================

    st.subheader("Split Ratios")

    col1, col2 = st.columns(2)

    with col1:
        test_size = st.slider(
            "Test Set (%)",
            min_value=10,
            max_value=40,
            value=20,
            step=5
        )

    with col2:
        validation_size = st.slider(
            "Validation Set (%)",
            min_value=0,
            max_value=30,
            value=10,
            step=5
        )

    train_size = 100 - test_size - validation_size

    if train_size <= 0:
        st.error("Training percentage must be greater than 0.")

    else:
        st.write("Dataset Distribution")

        col1, col2, col3 = st.columns(3)

        col1.metric("Training", f"{train_size}%")
        col2.metric("Validation", f"{validation_size}%")
        col3.metric("Testing", f"{test_size}%")

        ratio_data = pd.DataFrame({
            "Dataset": ["Training", "Validation", "Testing"],
            "Percentage": [train_size, validation_size, test_size]
        })

        fig = px.pie(
            ratio_data,
            names="Dataset",
            values="Percentage",
            title="Dataset Split Distribution",
            color_discrete_sequence=["#880e4f", "#d81b60", "#f48fb1"],
            hole=0.4
        )

        st.plotly_chart(fig, use_container_width=True)

    st.divider()

    # ==========================================
    # 5. ADVANCED OPTIONS
    # ==========================================

    st.subheader("Advanced Options")

    col1, col2 = st.columns(2)

    with col1:
        random_state = st.number_input(
            "Random State",
            min_value=0,
            max_value=999999,
            value=42,
            help="Use the same random state to reproduce the same split."
        )

    with col2:
        if splitting_method == "Random Split":
            shuffle = st.checkbox(
                "Shuffle Data",
                value=True,
                help="Randomly change the order of rows before splitting."
            )
        else:
            shuffle = False
            st.info(
                "Shuffling is not used for stratified or time-based "
                "splitting in this implementation."
            )

    if splitting_method == "Stratified Split":
        if target_column is None:
            st.warning("Select a target column to use stratified splitting.")
        else:
            st.info(
                "Stratified splitting preserves approximately the same "
                "class proportions in each subset."
            )

    if splitting_method == "Time-Based Split":
        date_column = st.selectbox(
            "Select Date Column",
            df.columns,
            key="split_date_column"
        )
        st.info(
            "Rows will be sorted chronologically. Older observations "
            "go to training, followed by validation and testing."
        )
    else:
        date_column = None

    st.divider()

    # ==========================================
    # 6. PERFORM DATA SPLITTING
    # ==========================================

    if st.button("Split Dataset", type="primary", use_container_width=True):

        if train_size <= 0:
            st.error("Invalid split percentages.")

        elif splitting_method == "Stratified Split" and target_column is None:
            st.error("Please select a target column.")

        else:
            try:
                working_df = df.copy()

                # Remove rows with missing target values
                if target_column is not None:
                    working_df = working_df.dropna(subset=[target_column])

                if len(working_df) < 3:
                    st.error(
                        "Not enough valid rows after removing "
                        "missing target values."
                    )
                    return

                # ----------------------------------
                # RANDOM OR STRATIFIED SPLIT
                # ----------------------------------

                if splitting_method in ["Random Split", "Stratified Split"]:

                    is_stratified = splitting_method == "Stratified Split"

                    stratify_values = (
                        working_df[target_column] if is_stratified else None
                    )

                    temporary_size = (test_size + validation_size) / 100

                    train_df, temporary_df = train_test_split(
                        working_df,
                        test_size=temporary_size,
                        random_state=int(random_state),
                        shuffle=True if is_stratified else shuffle,
                        stratify=stratify_values
                    )

                    if validation_size > 0:

                        test_ratio = test_size / (test_size + validation_size)

                        temporary_stratify = (
                            temporary_df[target_column]
                            if is_stratified else None
                        )

                        validation_df, test_df = train_test_split(
                            temporary_df,
                            test_size=test_ratio,
                            random_state=int(random_state),
                            # Stratification requires shuffling
                            shuffle=True if is_stratified else shuffle,
                            stratify=temporary_stratify
                        )

                    else:
                        validation_df = pd.DataFrame(columns=working_df.columns)
                        test_df = temporary_df

                # ----------------------------------
                # TIME-BASED SPLIT
                # ----------------------------------

                else:

                    working_df[date_column] = pd.to_datetime(
                        working_df[date_column],
                        errors="coerce"
                    )

                    invalid_dates = working_df[date_column].isnull().sum()

                    if invalid_dates > 0:
                        st.error(
                            f"{invalid_dates} invalid or missing dates "
                            "were found. Please clean the date column first."
                        )
                        return

                    working_df = working_df.sort_values(by=date_column)

                    total_rows = len(working_df)

                    test_rows = math.ceil(total_rows * test_size / 100)
                    validation_rows = math.ceil(
                        total_rows * validation_size / 100
                    )
                    train_rows = total_rows - test_rows - validation_rows

                    if train_rows < 1:
                        st.error(
                            "Not enough training rows. "
                            "Reduce the test or validation percentage."
                        )
                        return

                    train_df = working_df.iloc[:train_rows].copy()

                    validation_df = working_df.iloc[
                        train_rows:train_rows + validation_rows
                    ].copy()

                    test_df = working_df.iloc[
                        train_rows + validation_rows:
                    ].copy()

                # ----------------------------------
                # SEPARATE FEATURES AND TARGET
                # ----------------------------------

                if target_column is not None:

                    X_train = train_df.drop(columns=[target_column])
                    y_train = train_df[target_column]

                    X_test = test_df.drop(columns=[target_column])
                    y_test = test_df[target_column]

                    if validation_size > 0:
                        X_validation = validation_df.drop(
                            columns=[target_column]
                        )
                        y_validation = validation_df[target_column]
                    else:
                        X_validation = None
                        y_validation = None

                else:
                    X_train = train_df.copy()
                    X_test = test_df.copy()
                    y_train = None
                    y_test = None

                    if validation_size > 0:
                        X_validation = validation_df.copy()
                    else:
                        X_validation = None
                    y_validation = None

                # ----------------------------------
                # SAVE SPLIT RESULTS
                # ----------------------------------

                st.session_state["split_data"] = {
                    "dataset_name": dataset_name,
                    "method": splitting_method,
                    "target": target_column,
                    "train": train_df,
                    "validation": validation_df,
                    "test": test_df,
                    "X_train": X_train,
                    "X_validation": X_validation,
                    "X_test": X_test,
                    "y_train": y_train,
                    "y_validation": y_validation,
                    "y_test": y_test,
                    "random_state": int(random_state)
                }

                st.success("Dataset split successfully!")

            except ValueError as error:
                st.error(
                    "Splitting failed. Check your split percentages "
                    "and target class distribution."
                )
                st.write(str(error))

            except Exception as error:
                st.error("An unexpected error occurred.")
                st.write(str(error))

    # ==========================================
    # 7. DISPLAY SPLIT RESULTS
    # ==========================================

    results = st.session_state.get("split_data")

    # Only show results that belong to the currently selected dataset
    if results is not None and results.get("dataset_name") == dataset_name:

        st.divider()
        st.subheader("Splitting Results")

        train_df = results["train"]
        validation_df = results["validation"]
        test_df = results["test"]

        col1, col2, col3 = st.columns(3)

        col1.metric("Training Rows", len(train_df))
        col2.metric("Validation Rows", len(validation_df))
        col3.metric("Testing Rows", len(test_df))

        total_split_rows = (
            len(train_df) + len(validation_df) + len(test_df)
        )

        result_summary = pd.DataFrame({
            "Dataset": ["Training", "Validation", "Testing"],
            "Rows": [
                len(train_df),
                len(validation_df),
                len(test_df)
            ],
            "Percentage": [
                round(len(train_df) / total_split_rows * 100, 2),
                round(len(validation_df) / total_split_rows * 100, 2),
                round(len(test_df) / total_split_rows * 100, 2)
            ]
        })

        st.dataframe(result_summary, use_container_width=True)

        # ----------------------------------
        # Preview each split
        # ----------------------------------

        st.subheader("Split Preview")

        result_tabs = st.tabs([
            "Training Data",
            "Validation Data",
            "Testing Data"
        ])

        with result_tabs[0]:
            st.write("Training dataset")
            st.dataframe(train_df.head(10), use_container_width=True)

        with result_tabs[1]:
            st.write("Validation dataset")
            if len(validation_df) > 0:
                st.dataframe(validation_df.head(10), use_container_width=True)
            else:
                st.info("No validation set was created.")

        with result_tabs[2]:
            st.write("Testing dataset")
            st.dataframe(test_df.head(10), use_container_width=True)

        # ----------------------------------
        # Target distribution
        # ----------------------------------

        if results["target"] is not None:

            st.divider()
            st.subheader("Target Distribution")

            target = results["target"]

            st.write("Compare the target classes in the different datasets.")

            distribution = []

            for name, data in [
                ("Training", train_df),
                ("Validation", validation_df),
                ("Testing", test_df)
            ]:
                if len(data) > 0:
                    counts = data[target].value_counts(normalize=True) * 100

                    for category, percentage in counts.items():
                        distribution.append({
                            "Dataset": name,
                            "Class": str(category),
                            "Percentage": round(percentage, 2)
                        })

            if distribution:
                distribution_df = pd.DataFrame(distribution)

                fig = px.bar(
                    distribution_df,
                    x="Class",
                    y="Percentage",
                    color="Dataset",
                    barmode="group",
                    title="Target Class Distribution",
                    color_discrete_sequence=["#880e4f", "#d81b60", "#f48fb1"]
                )

                st.plotly_chart(fig, use_container_width=True)

        # ----------------------------------
        # Download datasets
        # ----------------------------------

        st.divider()
        st.subheader("Download Split Datasets")

        col1, col2, col3 = st.columns(3)

        with col1:
            st.download_button(
                "Download Training CSV",
                data=train_df.to_csv(index=False).encode("utf-8"),
                file_name="training_data.csv",
                mime="text/csv"
            )

        with col2:
            if len(validation_df) > 0:
                st.download_button(
                    "Download Validation CSV",
                    data=validation_df.to_csv(index=False).encode("utf-8"),
                    file_name="validation_data.csv",
                    mime="text/csv"
                )

        with col3:
            st.download_button(
                "Download Testing CSV",
                data=test_df.to_csv(index=False).encode("utf-8"),
                file_name="testing_data.csv",
                mime="text/csv"
            )

        # ----------------------------------
        # Reset split
        # ----------------------------------

        if st.button("Clear Split Results"):
            del st.session_state["split_data"]
            st.success("Split results cleared!")
            st.rerun()