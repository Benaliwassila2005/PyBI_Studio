# ============================================================
# PYBI STUDIO - MODEL TRAINING
# File: modules/modelTraining.py
# ============================================================
#
# Main idea:
# 1. Retrieve the model selected in Model Selection.
# 2. Retrieve X_train and y_train from Data Splitting.
# 3. Reuse the SAME pipeline that was validated in Model Selection
#    (cleaning + preprocessing + model).
# 4. Train the pipeline on the training set only.
# 5. Save the fitted pipeline for Model Evaluation and Predictions.
#
# The test set is NOT used during training.
# ============================================================

import time

import pandas as pd
import streamlit as st
from sklearn.base import clone


# ------------------------------------------------------------
# PIPELINE
# ------------------------------------------------------------

def get_pipeline(selected):
    """
    Return an UNFITTED pipeline for the selected model.

    Model Selection already saves the complete pipeline
    (cleaning -> preprocessing -> model). Using it guarantees that
    training uses exactly what was cross-validated.
    """

    pipeline = selected.get("pipeline")

    if pipeline is not None:
        return clone(pipeline)

    # Fallback: older saved selections that only contain the estimator.
    estimator = selected.get("estimator")

    if estimator is None:
        raise ValueError(
            "The selected model is incomplete. "
            "Please run Model Selection again."
        )

    try:
        from modules.modelSelection import build_pipeline
    except ImportError:
        from modelSelection import build_pipeline

    return build_pipeline(estimator, selected.get("model_name", ""))


# ------------------------------------------------------------
# GET DATA
# ------------------------------------------------------------

def get_training_data():

    split_data = st.session_state.get("split_data")

    if not split_data:
        raise ValueError("Please create your dataset split first.")

    X_train = split_data.get("X_train")
    y_train = split_data.get("y_train")

    if X_train is None or y_train is None:
        raise ValueError(
            "Training features or target are missing. "
            "Please create a supervised split."
        )

    X_train = pd.DataFrame(X_train).copy()
    y_train = pd.Series(y_train).copy()

    if len(X_train) != len(y_train):
        raise ValueError("Features and target row counts do not match.")

    # Remove rows with missing target (positional mask, so it is safe
    # even if the indexes contain duplicates).
    valid_rows = y_train.notna().to_numpy()

    X_train = X_train.loc[valid_rows].reset_index(drop=True)
    y_train = y_train.loc[valid_rows].reset_index(drop=True)

    if X_train.empty or X_train.shape[1] == 0:
        raise ValueError("There are no usable training features.")

    return X_train, y_train


def check_features_match(selected, X_train):
    """
    Make sure the training columns are the ones Model Selection used.
    Returns (errors, warnings).
    """

    errors = []
    warnings_list = []

    expected = selected.get("feature_columns")

    if expected:

        missing = [c for c in expected if c not in X_train.columns]
        extra = [c for c in X_train.columns if c not in expected]

        if missing:
            errors.append(
                "These columns were used in Model Selection but are "
                f"missing from the training data: {missing}. "
                "Run Model Selection again after your latest split."
            )

        if extra:
            warnings_list.append(
                "The training data has columns that Model Selection did "
                f"not use: {extra}. They will be ignored only if cleaning "
                "removes them; consider re-running Model Selection."
            )

    split_data = st.session_state.get("split_data", {})

    selected_dataset = selected.get("dataset_name")
    split_dataset = split_data.get("dataset_name")

    if (
        selected_dataset
        and split_dataset
        and selected_dataset != split_dataset
    ):
        warnings_list.append(
            f"The selected model was compared on '{selected_dataset}' "
            f"but the current split is from '{split_dataset}'."
        )

    selected_target = selected.get("target")
    split_target = split_data.get("target")

    if selected_target and split_target and selected_target != split_target:
        errors.append(
            f"The model was selected for target '{selected_target}' but "
            f"the current split uses target '{split_target}'. "
            "Run Model Selection again."
        )

    return errors, warnings_list


# ------------------------------------------------------------
# MAIN MODEL TRAINING
# ------------------------------------------------------------

def ModelTraining():

    st.title("🚀 Model Training")

    st.write(
        "Train the best candidate selected in the Model Selection section."
    )

    selected = st.session_state.get("selected_model")

    if not selected:
        st.warning(
            "No model has been selected yet. "
            "Please go to Model Selection and compare algorithms first."
        )
        return

    task_type = selected.get("task_type")

    st.subheader("Selected Algorithm")

    col1, col2, col3 = st.columns(3)

    col1.metric("Model", selected.get("model_name", "Unknown"))
    col2.metric("Task", task_type or "Unknown")
    col3.metric("Selection Metric", selected.get("metric_name", "N/A"))

    st.info(
        "The selected algorithm will be trained using the training "
        "data. The test data remains untouched."
    )

    # --------------------------------------------------------
    # TRAINING DATA INFORMATION
    # --------------------------------------------------------

    try:
        X_train, y_train = get_training_data()
    except Exception as error:
        st.error(str(error))
        return

    st.subheader("Training Information")

    col1, col2, col3 = st.columns(3)

    col1.metric("Training Rows", len(X_train))
    col2.metric("Features", X_train.shape[1])
    col3.metric("Target", str(selected.get("target")))

    # --------------------------------------------------------
    # VALIDATION
    # --------------------------------------------------------

    errors, warnings_list = check_features_match(selected, X_train)

    for message in warnings_list:
        st.warning(message)

    if errors:
        for message in errors:
            st.error(message)
        return

    if task_type == "Classification":

        if y_train.nunique() < 2:
            st.error(
                "Classification needs at least two classes "
                "in the training data."
            )
            return

    elif task_type == "Regression":

        if not pd.api.types.is_numeric_dtype(y_train):

            converted = pd.to_numeric(y_train, errors="coerce")

            if converted.isna().any():
                st.error(
                    "Regression requires a numerical target. "
                    "Please return to Model Selection."
                )
                return

            y_train = converted

        if y_train.nunique() < 2:
            st.warning(
                "The regression target is constant. "
                "The model may have limited predictive value."
            )

    else:
        st.error("Unsupported supervised learning task.")
        return

    # --------------------------------------------------------
    # TRAIN MODEL
    # --------------------------------------------------------

    if st.button(
        "Train Selected Model",
        type="primary",
        use_container_width=True
    ):

        progress = st.progress(0)
        status = st.empty()

        try:

            status.write("Preparing the pipeline...")
            progress.progress(20)

            # Same cleaning + preprocessing + model as Model Selection.
            pipeline = get_pipeline(selected)

            status.write("Training the model...")
            progress.progress(40)

            start = time.time()

            # Fit only on training data.
            pipeline.fit(X_train, y_train)

            duration = time.time() - start

            progress.progress(90)
            status.write("Checking the trained model...")

            # Score on the TRAINING data only (a sanity check,
            # not a performance estimate).
            try:
                training_score = float(pipeline.score(X_train, y_train))
            except Exception:
                training_score = None

            progress.progress(100)
            status.write("Training completed!")

            # Save the complete fitted pipeline.
            st.session_state["trained_model"] = pipeline

            st.session_state["training_results"] = {
                "model_name": selected.get("model_name"),
                "task_type": task_type,
                "target": selected.get("target"),
                "training_rows": len(X_train),
                "features": list(X_train.columns),
                "selection_metric": selected.get("metric_name"),
                "cv_score": selected.get("cv_score"),
                "cv_folds": selected.get("cv_folds"),
                "random_state": selected.get("random_state"),
                "training_score": training_score,
                "training_seconds": round(duration, 2),
            }

            # Clear previous evaluation results.
            st.session_state.pop("evaluation_results", None)

            st.success("Your model has been trained successfully!")

            st.write(
                "Your fitted pipeline includes cleaning, preprocessing "
                "and the trained algorithm, so it accepts the raw "
                "X_test columns directly."
            )

            st.write("You can now go to Model Evaluation.")

        except Exception as error:

            st.error(f"Training failed: {error}")

        finally:
            progress.empty()
            status.empty()

    # --------------------------------------------------------
    # DISPLAY TRAINING STATUS
    # --------------------------------------------------------

    training_info = st.session_state.get("training_results")

    if training_info:

        st.divider()
        st.subheader("Training Summary")

        st.write(f"**Trained Model:** {training_info['model_name']}")
        st.write(f"**Task:** {training_info['task_type']}")
        st.write(f"**Training Rows:** {training_info['training_rows']}")
        st.write(
            f"**Number of Features:** {len(training_info['features'])}"
        )

        if training_info.get("cv_score") is not None:
            st.write(
                f"**Cross-validation score "
                f"({training_info.get('selection_metric')}):** "
                f"{training_info['cv_score']:.4f}"
            )

        if training_info.get("training_score") is not None:
            st.write(
                f"**Training score:** "
                f"{training_info['training_score']:.4f}"
            )
            st.caption(
                "The training score is computed on data the model has "
                "already seen, so it is optimistic. Use Model Evaluation "
                "on the test set for a realistic estimate."
            )

        st.write(f"**Training time:** {training_info['training_seconds']} s")

        st.success("A trained pipeline is available.")

    # --------------------------------------------------------
    # RESET
    # --------------------------------------------------------

    if st.button("Clear Trained Model"):

        st.session_state.pop("trained_model", None)
        st.session_state.pop("training_results", None)
        st.session_state.pop("evaluation_results", None)

        st.success("Trained model and evaluation results cleared.")
        st.rerun()