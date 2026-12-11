
# ============================================================
# PYBI STUDIO - AUTOMATIC PROJECT REPORT
# File: modules/reports.py
#
# Exports: PDF, HTML, Excel, Markdown and JSON.
# Automatically collects saved outputs from the PyBI Studio workflow.
#
# Install:
#   pip install streamlit pandas numpy plotly reportlab openpyxl matplotlib
# Optional (higher-quality Plotly PDF charts):
#   pip install kaleido
#
# This version DOES NOT call Figure.full_copy().
# ============================================================

import io
import re
import json
import html
import platform
from datetime import datetime

import numpy as np
import pandas as pd
import streamlit as st

try:
    import plotly.express as px
    import plotly.graph_objects as go
except Exception:
    px = go = None


PINK = ["#880e4f", "#d81b60", "#f48fb1", "#ad1457",
        "#ec407a", "#f8bbd0", "#c2185b", "#6a1b3d"]

CORE_KEYS = [
    "dataset", "split_data", "selected_model", "model_selection_results",
    "training_results", "trained_model", "evaluation_results",
    "evaluation_importance", "evaluation_importance_scoring",
    "evaluation_learning_curve", "prediction_history",
    "last_batch_predictions",
]

EXTRA_KEYS = [
    "cleaning_results", "cleaning_info", "data_cleaning_results",
    "overview_results", "eda_results", "eda_summary",
    "feature_engineering_results", "feature_engineering_info",
    "selected_features", "feature_names", "target_column",
    "data_split_info", "split_info", "model_selection",
    "model_results", "training_info", "prediction_results",
    "prediction_data", "recommendations", "project_name",
    "project_info", "dataset_info", "report_data",
]

PDF_REPLACEMENTS = {
    "→": "->", "≈": "~", "−": "-", "–": "-", "—": "-",
    "’": "'", "‘": "'", "“": '"', "”": '"', "…": "...",
    "≥": ">=", "≤": "<=", "×": "x", "²": "^2",
    "✅": "", "⬜": "", "📊": "", "📈": "", "📉": "",
    "🔍": "", "🎯": "", "⚙️": "", "🚀": "", "💡": "",
    "🧠": "", "📁": "", "🧹": "", "🔬": "", "📦": "",
}


# ============================================================
# 1. DATA CONVERSION HELPERS
# ============================================================

def json_safe(value, depth=0):
    """Convert pandas/numpy/model values into JSON-compatible values."""
    if depth > 12:
        return repr(value)

    if value is None or isinstance(value, (str, int, bool)):
        return value
    if isinstance(value, float):
        return value if np.isfinite(value) else None
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (datetime, pd.Timestamp)):
        return value.isoformat()
    if isinstance(value, np.ndarray):
        return [json_safe(x, depth + 1) for x in value.tolist()]
    if isinstance(value, (pd.Series, pd.Index)):
        return [json_safe(x, depth + 1) for x in value.tolist()]
    if isinstance(value, pd.DataFrame):
        return {
            "columns": [str(c) for c in value.columns],
            "row_count": int(len(value)),
            "data": [
                {str(k): json_safe(v, depth + 1) for k, v in row.items()}
                for row in value.to_dict(orient="records")
            ],
        }
    if isinstance(value, dict):
        return {str(k): json_safe(v, depth + 1)
                for k, v in value.items() if not str(k).startswith("_")}
    if isinstance(value, (list, tuple, set)):
        return [json_safe(x, depth + 1) for x in value]
    if hasattr(value, "get_params"):
        try:
            return {"object_type": type(value).__name__,
                    "parameters": json_safe(value.get_params(deep=False), depth + 1)}
        except Exception:
            pass
    if hasattr(value, "to_dict"):
        try:
            return json_safe(value.to_dict(), depth + 1)
        except Exception:
            pass
    return repr(value)


def display_value(value):
    if value is None:
        return "N/A"
    try:
        if pd.isna(value):
            return "N/A"
    except (TypeError, ValueError):
        pass
    if isinstance(value, (dict, list, tuple, np.ndarray)):
        return json.dumps(json_safe(value), ensure_ascii=False, default=str)
    if isinstance(value, (float, np.floating)):
        return f"{value:.6g}" if np.isfinite(value) else "N/A"
    return str(value)


def as_dataframe(value):
    if isinstance(value, pd.DataFrame):
        return value.copy()
    if isinstance(value, pd.Series):
        return value.to_frame()
    if isinstance(value, list) and value and isinstance(value[0], dict):
        try:
            return pd.DataFrame(value)
        except Exception:
            return None
    return None


def collect_project_state():
    """Read all known workflow outputs and other report-related session keys."""
    state = {}
    for key in CORE_KEYS + EXTRA_KEYS:
        if key in st.session_state:
            state[key] = st.session_state.get(key)

    # Also collect custom keys used by other PyBI Studio workflow modules.
    keywords = ("clean", "eda", "feature", "split", "model", "train",
                "evaluat", "predict", "recommend", "dataset", "report")
    for key in list(st.session_state.keys()):
        if key not in state and any(word in str(key).lower() for word in keywords):
            if not str(key).startswith("FormSubmitter"):
                state[key] = st.session_state.get(key)
    return state


def get_dataset_frames(dataset):
    """Find DataFrames in common dataset storage structures."""
    result = {}

    def visit(obj, name="Dataset", depth=0):
        if obj is None or depth > 4:
            return
        if isinstance(obj, pd.DataFrame):
            result[name] = obj.copy()
        elif isinstance(obj, pd.Series):
            result[name] = obj.to_frame()
        elif isinstance(obj, dict):
            for key, value in obj.items():
                if isinstance(value, (pd.DataFrame, pd.Series, dict)):
                    visit(value, str(key), depth + 1)
        elif isinstance(obj, (list, tuple)):
            for i, value in enumerate(obj):
                if isinstance(value, (pd.DataFrame, pd.Series)):
                    visit(value, f"Dataset {i + 1}", depth + 1)
                elif isinstance(value, dict):
                    label = value.get("name") or value.get("filename") or f"Dataset {i + 1}"
                    candidate = value.get("df", value.get("dataframe", value.get("data")))
                    if isinstance(candidate, (pd.DataFrame, pd.Series)):
                        visit(candidate, str(label), depth + 1)
                    else:
                        visit(value, str(label), depth + 1)

    visit(dataset)
    return result


def dataset_statistics(df):
    numeric = df.select_dtypes(include=np.number)
    missing = int(df.isna().sum().sum())
    return {
        "Rows": len(df),
        "Columns": df.shape[1],
        "Duplicate rows": int(df.duplicated().sum()),
        "Missing cells": missing,
        "Missing percentage": round(missing / max(df.size, 1) * 100, 3),
        "Numeric columns": len(numeric.columns),
        "Categorical / other columns": df.shape[1] - len(numeric.columns),
        "Memory usage (MB)": round(df.memory_usage(deep=True).sum() / 1024**2, 3),
    }


def add_text(blocks, text):
    if text is not None and str(text).strip():
        blocks.append(("text", str(text)))


def add_metrics(blocks, metrics, heading="Metrics"):
    if not isinstance(metrics, dict) or not metrics:
        return
    clean = {}
    for key, value in metrics.items():
        if value is None or isinstance(value, (str, int, float, np.number, bool)):
            clean[str(key)] = value
    if clean:
        blocks.append(("subheading", heading))
        blocks.append(("metrics", clean))


def add_table(blocks, heading, value):
    df = as_dataframe(value)
    if df is not None and not df.empty:
        blocks.append(("table", heading, df))


def as_dict_or_empty(value):
    """Return a dictionary only when the saved workflow value is a dict.

    DataFrames, Series, arrays and other objects must never be evaluated
    with ``if value`` or ``value or {}``, because pandas raises an
    ambiguous-truth-value ValueError.
    """
    return value if isinstance(value, dict) else {}


def project_metadata(state):
    training = as_dict_or_empty(state.get("training_results"))
    selection = as_dict_or_empty(state.get("model_selection_results"))
    evaluation = as_dict_or_empty(state.get("evaluation_results"))
    return {
        "Project": state.get("project_name", "PyBI Studio ML Project"),
        "Generated at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "Model": training.get("model_name") or selection.get("model_name")
                 or state.get("selected_model") or "Not available",
        "Task": training.get("task_type") or evaluation.get("task_type") or "Not available",
        "Target": training.get("target") or state.get("target_column") or "Not available",
        "Training rows": training.get("training_rows", "Not available"),
        "Test rows": evaluation.get("n_test", "Not available"),
        "Features": evaluation.get("n_features", "Not available"),
        "Python": platform.python_version(),
        "Platform": platform.platform(),
        "Pandas": pd.__version__,
        "NumPy": np.__version__,
    }


# ============================================================
# 2. EVALUATION CHARTS
# ============================================================

def make_evaluation_charts(ev, importance=None, learning_curve=None):
    charts = []
    if not isinstance(ev, dict) or px is None or go is None:
        return charts

    if ev.get("task_type") == "Classification" and ev.get("confusion_matrix") is not None:
        try:
            labels = [str(x) for x in ev.get("labels", [])]
            fig = px.imshow(
                np.asarray(ev["confusion_matrix"]),
                x=labels, y=labels, text_auto=True,
                color_continuous_scale=["#fff0f5", "#f48fb1", "#880e4f"],
                labels={"x": "Predicted", "y": "Actual", "color": "Count"},
                title="Confusion Matrix")
            charts.append(("Confusion Matrix", fig))
        except Exception:
            pass

    # ROC and Precision-Recall curves for classification models with scores.
    if ev.get("task_type") == "Classification" and ev.get("y_score") is not None:
        try:
            from sklearn.metrics import roc_curve, auc, precision_recall_curve, average_precision_score
            y_true = np.asarray(ev.get("y_test"), dtype=object)
            scores = np.asarray(ev.get("y_score"), dtype=float)
            classes = list(ev.get("classes", []))
            if len(classes) >= 2 and scores.ndim == 2:
                roc_fig = go.Figure()
                pr_fig = go.Figure()
                indices = [1] if len(classes) == 2 else list(range(len(classes)))
                for i in indices:
                    binary = (y_true == classes[i]).astype(int)
                    if binary.sum() == 0 or binary.sum() == len(binary):
                        continue
                    fpr, tpr, _ = roc_curve(binary, scores[:, i])
                    roc_fig.add_trace(go.Scatter(
                        x=fpr, y=tpr, mode="lines",
                        name=f"{classes[i]} (AUC {auc(fpr, tpr):.3f})"))
                    precision, recall, _ = precision_recall_curve(binary, scores[:, i])
                    ap = average_precision_score(binary, scores[:, i])
                    pr_fig.add_trace(go.Scatter(
                        x=recall, y=precision, mode="lines",
                        name=f"{classes[i]} (AP {ap:.3f})"))
                roc_fig.add_trace(go.Scatter(
                    x=[0, 1], y=[0, 1], mode="lines", name="Random",
                    line={"color": "grey", "dash": "dash"}))
                roc_fig.update_layout(title="ROC Curve",
                                      xaxis_title="False Positive Rate",
                                      yaxis_title="True Positive Rate")
                pr_fig.update_layout(title="Precision-Recall Curve",
                                     xaxis_title="Recall", yaxis_title="Precision")
                if len(roc_fig.data) > 1:
                    charts.append(("ROC Curve", roc_fig))
                if len(pr_fig.data):
                    charts.append(("Precision-Recall Curve", pr_fig))
        except Exception:
            pass

    per_class = ev.get("per_class")
    if ev.get("task_type") == "Classification" and isinstance(per_class, pd.DataFrame):
        try:
            cols = [c for c in ("Precision", "Recall (Sensitivity)", "F1")
                    if c in per_class.columns]
            if cols:
                melted = per_class.melt(id_vars="Class", value_vars=cols,
                                        var_name="Metric", value_name="Score")
                fig = px.bar(melted, x="Class", y="Score", color="Metric",
                             barmode="group", range_y=[0, 1.05],
                             title="Classification Scores per Class",
                             color_discrete_sequence=PINK)
                charts.append(("Per-Class Performance", fig))
        except Exception:
            pass

    metrics = as_dict_or_empty(ev.get("metrics"))
    train_metrics = as_dict_or_empty(ev.get("train_metrics"))
    if isinstance(metrics, dict) and isinstance(train_metrics, dict):
        common = [k for k in train_metrics if k in metrics
                  and isinstance(train_metrics[k], (int, float, np.number))
                  and isinstance(metrics[k], (int, float, np.number))]
        if common:
            try:
                comp = pd.DataFrame([
                    {"Metric": k, "Training": train_metrics[k], "Test": metrics[k]}
                    for k in common])
                melted = comp.melt(id_vars="Metric", var_name="Set", value_name="Score")
                fig = px.bar(melted, x="Metric", y="Score", color="Set",
                             barmode="group", title="Training vs Test Performance",
                             color_discrete_map={"Training": PINK[2], "Test": PINK[0]})
                charts.append(("Training vs Test", fig))
            except Exception:
                pass

    if ev.get("task_type") == "Regression":
        try:
            actual = np.asarray(ev.get("y_test", []), dtype=float)
            predicted = np.asarray(ev.get("y_pred", []), dtype=float)
            if len(actual) and len(actual) == len(predicted):
                df = pd.DataFrame({"Actual": actual, "Predicted": predicted})
                low = float(min(actual.min(), predicted.min()))
                high = float(max(actual.max(), predicted.max()))
                fig = px.scatter(df, x="Actual", y="Predicted",
                                 title="Actual vs Predicted",
                                 color_discrete_sequence=[PINK[1]])
                fig.add_trace(go.Scatter(x=[low, high], y=[low, high],
                                         mode="lines", name="Perfect prediction",
                                         line={"color": "grey", "dash": "dash"}))
                charts.append(("Actual vs Predicted", fig))
                df["Residual"] = df["Predicted"] - df["Actual"]
                fig2 = px.scatter(df, x="Predicted", y="Residual",
                                  title="Residuals vs Predicted",
                                  color_discrete_sequence=[PINK[1]])
                fig2.add_hline(y=0, line_dash="dash", line_color="grey")
                charts.append(("Residuals vs Predicted", fig2))
        except Exception:
            pass

    importance_df = as_dataframe(importance)
    if importance_df is not None and not importance_df.empty:
        try:
            feature = "Feature" if "Feature" in importance_df else importance_df.columns[0]
            score = "Importance" if "Importance" in importance_df else importance_df.columns[1]
            top = importance_df.head(20).iloc[::-1]
            fig = px.bar(top, x=score, y=feature, orientation="h",
                         title="Top Feature Importance",
                         color_discrete_sequence=[PINK[1]])
            charts.append(("Feature Importance", fig))
        except Exception:
            pass

    if isinstance(learning_curve, dict):
        try:
            sizes = learning_curve.get("sizes")
            train = learning_curve.get("train_mean")
            valid = learning_curve.get("val_mean")
            if sizes is not None and train is not None and valid is not None:
                fig = go.Figure()
                fig.add_trace(go.Scatter(x=sizes, y=train, mode="lines+markers",
                                         name="Training score"))
                fig.add_trace(go.Scatter(x=sizes, y=valid, mode="lines+markers",
                                         name="Validation score"))
                fig.update_layout(title="Learning Curve",
                                  xaxis_title="Training rows",
                                  yaxis_title=learning_curve.get("scoring", "Score"))
                charts.append(("Learning Curve", fig))
        except Exception:
            pass

    return charts


# ============================================================
# 3. COMPLETE REPORT ASSEMBLY
# ============================================================

def build_report(state=None):
    """Build report sections using the saved outputs from all workflow pages."""
    state = state or collect_project_state()
    sections = []

    # Project summary
    blocks = []
    add_metrics(blocks, project_metadata(state), "Project Information")
    add_text(blocks, "Automatically generated from the information saved in the PyBI Studio workflow.")
    sections.append(("Project Summary", blocks))

    # Dataset overview
    blocks = []
    frames = get_dataset_frames(state.get("dataset"))
    if frames:
        for name, df in frames.items():
            blocks.append(("subheading", name))
            add_metrics(blocks, dataset_statistics(df), "Dataset Statistics")
            column_info = pd.DataFrame({
                "Column": [str(c) for c in df.columns],
                "Data Type": [str(x) for x in df.dtypes],
                "Missing Values": [int(x) for x in df.isna().sum()],
                "Missing (%)": [round(float(df[c].isna().mean() * 100), 3) for c in df.columns],
                "Unique Values": [int(df[c].nunique(dropna=True)) for c in df.columns],
            })
            add_table(blocks, "Column Information", column_info)
            add_table(blocks, "First 10 Rows", df.head(10))
    else:
        add_text(blocks, "No DataFrame was found in session_state['dataset'].")
    sections.append(("Dataset Overview", blocks))

    # Cleaning, EDA and feature engineering: collect all related saved keys.
    groups = [
        ("Data Cleaning", ("clean", "missing", "duplicate")),
        ("Exploratory Data Analysis", ("eda", "overview_results")),
        ("Feature Engineering", ("feature",)),
    ]
    for heading, tokens in groups:
        blocks = []
        keys = [k for k in state if any(token in k.lower() for token in tokens)]
        if keys:
            for key in keys:
                value = state[key]
                add_text(blocks, f"Saved output: {key}")
                df = as_dataframe(value)
                if df is not None:
                    add_table(blocks, key, df)
                else:
                    add_text(blocks, display_value(value)[:15000])
        else:
            add_text(blocks, f"No separate {heading.lower()} output was saved.")
        sections.append((heading, blocks))

    # Data splitting
    blocks = []
    split = state.get("split_data")
    if isinstance(split, dict):
        summary = {}
        for key, value in split.items():
            if key.startswith(("X_", "y_")):
                try:
                    summary[key] = {
                        "Rows": len(value),
                        "Columns": value.shape[1] if len(value.shape) > 1 else 1,
                    }
                except Exception:
                    summary[key] = display_value(value)
            elif isinstance(value, (str, int, float, bool, np.number)):
                summary[key] = value
        add_text(blocks, json.dumps(json_safe(summary), indent=2, ensure_ascii=False))
    else:
        add_text(blocks, "No split_data object was found.")
    for key in ("data_split_info", "split_info"):
        if key in state:
            add_text(blocks, f"{key}: {display_value(state[key])[:10000]}")
    sections.append(("Data Splitting", blocks))

    # Model selection
    blocks = []
    add_text(blocks, f"Selected model: {display_value(state.get('selected_model'))}")
    selection = state.get("model_selection_results")
    if selection is not None:
        df = as_dataframe(selection)
        if df is not None:
            add_table(blocks, "Model Selection Results", df)
        elif isinstance(selection, dict):
            add_metrics(blocks, selection, "Model Selection Information")
            add_text(blocks, json.dumps(json_safe(selection), indent=2, ensure_ascii=False)[:20000])
        else:
            add_text(blocks, display_value(selection)[:20000])
    else:
        add_text(blocks, "No model-selection results were saved.")
    sections.append(("Model Selection", blocks))

    # Training
    blocks = []
    training = state.get("training_results")
    if isinstance(training, dict):
        add_metrics(blocks, training, "Training Information")
        for key, value in training.items():
            if key not in ("model", "pipeline", "estimator"):
                if isinstance(value, (dict, list, tuple, pd.DataFrame)):
                    add_text(blocks, f"{key}: {display_value(value)[:12000]}")
    elif training is not None:
        add_text(blocks, display_value(training)[:20000])
    else:
        add_text(blocks, "No training_results were saved.")
    model = state.get("trained_model")
    if model is not None:
        add_text(blocks, f"Trained estimator: {type(model).__name__}")
        if hasattr(model, "get_params"):
            try:
                add_text(blocks, "Model parameters:")
                add_text(blocks, json.dumps(json_safe(model.get_params(deep=False)),
                                            indent=2, ensure_ascii=False)[:20000])
            except Exception:
                pass
    sections.append(("Model Training", blocks))

    # Evaluation: all metrics, diagnosis, baseline, class report, confusion matrix.
    ev = state.get("evaluation_results")
    blocks = []
    if isinstance(ev, dict) and ev:
        add_metrics(blocks, ev.get("metrics", {}), "Test Evaluation Metrics")
        add_metrics(blocks, ev.get("train_metrics", {}), "Training Metrics")
        add_metrics(blocks, {
            "Task": ev.get("task_type"),
            "Model": ev.get("model_name"),
            "Evaluated at": ev.get("evaluated_at"),
            "Test rows": ev.get("n_test"),
            "Features": ev.get("n_features"),
        }, "Evaluation Details")

        diagnosis = ev.get("diagnosis")
        if isinstance(diagnosis, dict):
            blocks.append(("subheading", "Underfitting / Overfitting Diagnosis"))
            blocks.append(("callout", diagnosis.get("level", "info"),
                           f"**{diagnosis.get('status', 'Diagnosis')}**: {diagnosis.get('summary', '')}"))
            if diagnosis.get("evidence"):
                add_table(blocks, "Diagnosis Evidence",
                          pd.DataFrame(diagnosis["evidence"], columns=["Check", "Value"]))
            for tip in diagnosis.get("suggestions", []):
                add_text(blocks, f"- {tip}")

        if ev.get("insights"):
            blocks.append(("subheading", "Automatic Insights"))
            for item in ev["insights"]:
                if isinstance(item, (tuple, list)) and len(item) >= 2:
                    blocks.append(("callout", item[0], item[1]))
                else:
                    add_text(blocks, display_value(item))

        add_table(blocks, "Per-Class Results", ev.get("per_class"))

        # Full sklearn classification report (class precision, recall, F1, support).
        if isinstance(ev.get("report"), dict) and ev.get("report"):
            try:
                class_report = pd.DataFrame(ev["report"]).T.reset_index()
                class_report = class_report.rename(columns={"index": "Class / Average"})
                add_table(blocks, "Classification Report", class_report)
            except Exception:
                add_text(blocks, "Classification report: " +
                         json.dumps(json_safe(ev["report"]), ensure_ascii=False))

        # Include all test-set predictions and probability/decision scores.
        if ev.get("y_test") is not None and ev.get("y_pred") is not None:
            try:
                evaluated_predictions = pd.DataFrame({
                    "Actual": ev["y_test"],
                    "Predicted": ev["y_pred"],
                })
                if ev.get("task_type") == "Classification":
                    evaluated_predictions["Correct"] = (
                        evaluated_predictions["Actual"] == evaluated_predictions["Predicted"])
                    scores_for_report = ev.get("y_score")
                    if scores_for_report is not None:
                        score_array = np.asarray(scores_for_report)
                        for score_index, class_name in enumerate(ev.get("classes", [])):
                            evaluated_predictions[f"Score_{class_name}"] = score_array[:, score_index]
                        if ev.get("score_kind") == "probability":
                            evaluated_predictions["Confidence"] = score_array.max(axis=1)
                else:
                    evaluated_predictions["Error"] = (
                        evaluated_predictions["Predicted"] - evaluated_predictions["Actual"])
                    evaluated_predictions["Absolute Error"] = evaluated_predictions["Error"].abs()

                split = state.get("split_data")
                X_test_saved = split.get("X_test") if isinstance(split, dict) else None
                if X_test_saved is not None and len(X_test_saved) == len(evaluated_predictions):
                    features_df = pd.DataFrame(X_test_saved).reset_index(drop=True)
                    evaluated_predictions = pd.concat([evaluated_predictions, features_df], axis=1)
                add_table(blocks, "All Test-Set Predictions", evaluated_predictions)
            except Exception as prediction_error:
                add_text(blocks, f"Could not assemble test prediction table: {prediction_error}")
        if ev.get("confusion_matrix") is not None:
            try:
                labels = [str(x) for x in ev.get("labels", [])]
                matrix = pd.DataFrame(ev["confusion_matrix"], index=labels, columns=labels)
                matrix.index.name = "Actual"
                add_table(blocks, "Confusion Matrix", matrix.reset_index())
            except Exception:
                pass

        if ev.get("baseline_accuracy") is not None:
            add_metrics(blocks, {
                "Baseline accuracy": ev.get("baseline_accuracy"),
                "Baseline class": ev.get("baseline_class"),
                "Training baseline accuracy": ev.get("baseline_train_accuracy"),
            }, "Majority-Class Baseline")
        if ev.get("baseline_rmse") is not None:
            add_metrics(blocks, {"Baseline RMSE": ev.get("baseline_rmse")},
                        "Regression Baseline")

        excluded = {"metrics", "train_metrics", "diagnosis", "insights",
                    "per_class", "confusion_matrix", "y_test", "y_pred",
                    "y_score", "report"}
        extras = {k: v for k, v in ev.items() if k not in excluded}
        if extras:
            blocks.append(("subheading", "Other Evaluation Details"))
            add_text(blocks, json.dumps(json_safe(extras), indent=2, ensure_ascii=False)[:30000])
    else:
        add_text(blocks, "Model evaluation has not been run yet.")
    sections.append(("Model Evaluation", blocks))

    # Evaluation charts
    blocks = []
    charts = make_evaluation_charts(
        ev if isinstance(ev, dict) else {},
        state.get("evaluation_importance"),
        state.get("evaluation_learning_curve"))
    for chart_title, fig in charts:
        blocks.append(("chart", chart_title, fig))
    if not charts:
        add_text(blocks, "No evaluation charts could be built from saved outputs.")
    sections.append(("Evaluation Charts", blocks))

    # Predictions
    blocks = []
    for key in ("prediction_history", "last_batch_predictions",
                "prediction_results", "prediction_data"):
        if key in state and state[key] is not None:
            add_text(blocks, f"Prediction output: {key}")
            df = as_dataframe(state[key])
            if df is not None:
                add_table(blocks, key, df)
            else:
                add_text(blocks, display_value(state[key])[:25000])
    if not blocks:
        add_text(blocks, "No prediction history was found.")
    sections.append(("Predictions", blocks))

    # Evaluation importance
    blocks = []
    add_table(blocks, "Permutation Feature Importance",
              state.get("evaluation_importance"))
    if state.get("evaluation_importance") is None:
        add_text(blocks, "Feature importance has not been calculated.")
    else:
        add_text(blocks, f"Scoring method: {display_value(state.get('evaluation_importance_scoring'))}")
    sections.append(("Feature Importance", blocks))

    # Learning curve
    blocks = []
    lc = state.get("evaluation_learning_curve")
    if isinstance(lc, dict):
        sizes = lc.get("sizes", [])
        rows = []
        for i, size in enumerate(sizes):
            rows.append({
                "Training rows": json_safe(size),
                "Training mean": json_safe(lc.get("train_mean", [])[i]) if i < len(lc.get("train_mean", [])) else None,
                "Training std": json_safe(lc.get("train_std", [])[i]) if i < len(lc.get("train_std", [])) else None,
                "Validation mean": json_safe(lc.get("val_mean", [])[i]) if i < len(lc.get("val_mean", [])) else None,
                "Validation std": json_safe(lc.get("val_std", [])[i]) if i < len(lc.get("val_std", [])) else None,
            })
        add_table(blocks, "Learning Curve Values", pd.DataFrame(rows))
        add_text(blocks, f"Scoring: {display_value(lc.get('scoring'))}")
    else:
        add_text(blocks, "Learning curve has not been calculated.")
    sections.append(("Learning Curve", blocks))

    # Recommendations
    blocks = []
    recommendations = state.get("recommendations")
    if recommendations is not None:
        df = as_dataframe(recommendations)
        if df is not None:
            add_table(blocks, "Recommendations", df)
        else:
            add_text(blocks, display_value(recommendations)[:20000])
    elif isinstance(ev, dict) and ev.get("diagnosis"):
        for tip in ev["diagnosis"].get("suggestions", []):
            add_text(blocks, f"- {tip}")
        for item in ev.get("insights", []):
            if isinstance(item, (tuple, list)) and len(item) >= 2:
                add_text(blocks, f"- {item[1]}")
    else:
        add_text(blocks, "No automatic recommendations are currently available.")
    sections.append(("Recommendations", blocks))

    # Environment and workflow inventory
    blocks = []
    add_metrics(blocks, project_metadata(state), "Environment and Project Metadata")
    add_text(blocks, "Saved workflow keys:")
    add_text(blocks, ", ".join(sorted(state.keys())))
    sections.append(("Environment and Workflow Inventory", blocks))

    return sections


# ============================================================
# 4. PDF EXPORT - NO full_copy() CALL
# ============================================================

def pdf_safe(value):
    text = str(value)
    for old, new in PDF_REPLACEMENTS.items():
        text = text.replace(old, new)
    return text.encode("cp1252", "replace").decode("cp1252")


def pdf_markup(value):
    text = html.escape(pdf_safe(value))
    text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
    text = re.sub(r"(?<!\*)\*(?!\*)(.+?)(?<!\*)\*(?!\*)", r"<i>\1</i>", text)
    return text


def chart_to_png(fig):
    """Render a Plotly figure directly. Do not call fig.full_copy()."""
    if fig is None:
        return None
    try:
        # Kaleido export operates on the original figure.
        return fig.to_image(format="png", width=1200, height=650, scale=1.3)
    except Exception:
        pass
    try:
        return chart_to_png_matplotlib(fig)
    except Exception:
        return None


def chart_to_png_matplotlib(fig):
    """Fallback renderer for common Plotly traces."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    figure, ax = plt.subplots(figsize=(10, 5.5), dpi=120)
    traces = list(fig.data)
    kinds = {getattr(t, "type", "") for t in traces}

    def arr(value):
        return None if value is None else np.asarray(value)

    if "heatmap" in kinds:
        trace = next(t for t in traces if t.type == "heatmap")
        z = np.asarray(trace.z, dtype=float)
        cmap = LinearSegmentedColormap.from_list(
            "pybi_pink", ["#fff0f5", "#f48fb1", "#880e4f"])
        image = ax.imshow(z, cmap=cmap, aspect="auto")
        figure.colorbar(image, ax=ax)
        if trace.x is not None:
            ax.set_xticks(range(len(trace.x)))
            ax.set_xticklabels([str(x) for x in trace.x], rotation=35, ha="right")
        if trace.y is not None:
            ax.set_yticks(range(len(trace.y)))
            ax.set_yticklabels([str(y) for y in trace.y])
        if z.size <= 225:
            for row in range(z.shape[0]):
                for col in range(z.shape[1]):
                    ax.text(col, row, f"{z[row, col]:g}", ha="center", va="center")
    else:
        bars = [t for t in traces if t.type == "bar"]
        bar_index = 0
        for i, trace in enumerate(traces):
            color = PINK[i % len(PINK)]
            label = getattr(trace, "name", None)
            if trace.type == "bar":
                horizontal = getattr(trace, "orientation", None) == "h"
                categories = arr(trace.y if horizontal else trace.x)
                values = np.asarray(trace.x if horizontal else trace.y, dtype=float)
                positions = np.arange(len(categories))
                width = 0.8 / max(len(bars), 1)
                offset = (bar_index - (len(bars) - 1) / 2) * width
                bar_index += 1
                if horizontal:
                    ax.barh(positions + offset, values, height=width, color=color, label=label)
                    ax.set_yticks(positions)
                    ax.set_yticklabels([str(x) for x in categories])
                else:
                    ax.bar(positions + offset, values, width=width, color=color, label=label)
                    ax.set_xticks(positions)
                    ax.set_xticklabels([str(x) for x in categories],
                                       rotation=40 if len(categories) > 7 else 0,
                                       ha="right" if len(categories) > 7 else "center")
            elif trace.type == "histogram":
                ax.hist(np.asarray(trace.x, dtype=float),
                        bins=getattr(trace, "nbinsx", None) or 30,
                        color=color, alpha=0.8, label=label)
            elif trace.type == "scatter":
                x, y = arr(trace.x), arr(trace.y)
                mode = getattr(trace, "mode", None) or "lines"
                dash = getattr(getattr(trace, "line", None), "dash", None)
                if "lines" in mode:
                    ax.plot(x, y, color="grey" if dash else color,
                            linestyle="--" if dash else "-",
                            marker="o" if "markers" in mode else None,
                            label=label)
                else:
                    ax.scatter(x, y, color=color, alpha=0.65, s=15, label=label)

        for shape in (fig.layout.shapes or []):
            if getattr(shape, "type", None) == "line":
                if shape.x0 == shape.x1:
                    ax.axvline(shape.x0, color="grey", linestyle="--")
                elif shape.y0 == shape.y1:
                    ax.axhline(shape.y0, color="grey", linestyle="--")
        if any(getattr(t, "name", None) for t in traces):
            ax.legend(fontsize=8)
        ax.grid(alpha=0.2)

    try:
        title = fig.layout.title.text or ""
        if fig.layout.xaxis.title.text:
            ax.set_xlabel(pdf_safe(fig.layout.xaxis.title.text))
        if fig.layout.yaxis.title.text:
            ax.set_ylabel(pdf_safe(fig.layout.yaxis.title.text))
    except Exception:
        title = ""
    ax.set_title(pdf_safe(title), color="#880e4f", fontsize=13, fontweight="bold")
    figure.tight_layout()
    output = io.BytesIO()
    figure.savefig(output, format="png", bbox_inches="tight")
    plt.close(figure)
    return output.getvalue()


def to_pdf(report, title="PyBI Studio Project Report"):
    try:
        from reportlab.lib import colors
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
        from reportlab.lib.units import cm
        from reportlab.platypus import (
            Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle,
            KeepTogether,
        )
    except ImportError as exc:
        raise ImportError("Install PDF support with: pip install reportlab") from exc

    output = io.BytesIO()
    doc = SimpleDocTemplate(
        output, pagesize=A4, title=pdf_safe(title),
        leftMargin=1.35 * cm, rightMargin=1.35 * cm,
        topMargin=1.4 * cm, bottomMargin=1.7 * cm)

    pink = colors.HexColor("#880e4f")
    light = colors.HexColor("#fff0f5")
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle("PyBITitle", parent=styles["Title"],
                              textColor=pink, fontSize=21, spaceAfter=8))
    styles.add(ParagraphStyle("PyBISection", parent=styles["Heading1"],
                              textColor=pink, fontSize=15, spaceBefore=14, spaceAfter=7))
    styles.add(ParagraphStyle("PyBISub", parent=styles["Heading2"],
                              textColor=colors.HexColor("#ad1457"),
                              fontSize=10, spaceBefore=7, spaceAfter=4))
    styles.add(ParagraphStyle("PyBICell", parent=styles["BodyText"],
                              fontSize=7, leading=8.5, wordWrap="CJK"))
    styles.add(ParagraphStyle("PyBIHead", parent=styles["BodyText"],
                              fontSize=7, leading=8.5, textColor=colors.white,
                              fontName="Helvetica-Bold"))

    page_width = A4[0] - 2.7 * cm
    story = [
        Paragraph(html.escape(pdf_safe(title)), styles["PyBITitle"]),
        Paragraph("Automatically generated by PyBI Studio", styles["BodyText"]),
        Paragraph(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
                  styles["BodyText"]),
        Spacer(1, 12),
    ]

    def make_table(data, widths):
        table = Table(data, colWidths=widths, repeatRows=1, hAlign="LEFT")
        table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), pink),
            ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#d9a5bb")),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, light]),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("LEFTPADDING", (0, 0), (-1, -1), 4),
            ("RIGHTPADDING", (0, 0), (-1, -1), 4),
            ("TOPPADDING", (0, 0), (-1, -1), 3),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ]))
        return table

    for section_title, blocks in report:
        story.append(Paragraph(html.escape(pdf_safe(section_title)), styles["PyBISection"]))
        for block in blocks:
            kind = block[0]
            if kind == "text":
                story.append(Paragraph(pdf_markup(block[1]), styles["BodyText"]))
                story.append(Spacer(1, 4))
            elif kind == "subheading":
                story.append(Paragraph(html.escape(pdf_safe(block[1])), styles["PyBISub"]))
            elif kind == "callout":
                bg, edge = {
                    "success": ("#e8f5e9", "#2e7d32"),
                    "warning": ("#fff8e1", "#f9a825"),
                    "error": ("#ffebee", "#c62828"),
                    "info": ("#e3f2fd", "#1565c0"),
                }.get(block[1], ("#f5f5f5", "#777777"))
                box = Table([[Paragraph(pdf_markup(block[2]), styles["BodyText"])]],
                            colWidths=[page_width])
                box.setStyle(TableStyle([
                    ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(bg)),
                    ("LINEBEFORE", (0, 0), (0, -1), 3, colors.HexColor(edge)),
                    ("PADDING", (0, 0), (-1, -1), 7),
                ]))
                story.extend([box, Spacer(1, 6)])
            elif kind == "metrics":
                data = [[Paragraph("Metric", styles["PyBIHead"]),
                         Paragraph("Value", styles["PyBIHead"])]]
                for key, value in block[1].items():
                    data.append([
                        Paragraph(html.escape(pdf_safe(key)), styles["PyBICell"]),
                        Paragraph(html.escape(pdf_safe(display_value(value))), styles["PyBICell"]),
                    ])
                story.append(make_table(data, [page_width * .43, page_width * .57]))
                story.append(Spacer(1, 7))
            elif kind == "table":
                df = block[2]
                if not isinstance(df, pd.DataFrame) or df.empty:
                    continue
                story.append(Paragraph(html.escape(pdf_safe(block[1])), styles["PyBISub"]))
                cols = [str(c) for c in df.columns]
                count = max(len(cols), 1)
                data = [[Paragraph(html.escape(pdf_safe(c)), styles["PyBIHead"]) for c in cols]]
                # Include every row in the PDF; ReportLab paginates long tables.
                for row in df.itertuples(index=False, name=None):
                    data.append([Paragraph(html.escape(pdf_safe(display_value(v))),
                                            styles["PyBICell"]) for v in row])
                story.append(make_table(data, [page_width / count] * count))
                story.append(Spacer(1, 8))
            elif kind == "chart":
                story.append(Paragraph(html.escape(pdf_safe(block[1])), styles["PyBISub"]))
                png = chart_to_png(block[2])
                if png:
                    story.append(KeepTogether([
                        Image(io.BytesIO(png), width=16.8 * cm, height=9.0 * cm),
                        Spacer(1, 7)]))
                else:
                    story.append(Paragraph("Chart could not be rendered as an image.",
                                           styles["PyBICell"]))

    def footer(canvas, document):
        canvas.saveState()
        canvas.setFont("Helvetica", 7)
        canvas.setFillColor(colors.grey)
        canvas.drawString(1.35 * cm, .9 * cm,
                          "PyBI Studio - Machine Learning Project Report")
        canvas.drawRightString(A4[0] - 1.35 * cm, .9 * cm,
                               f"Page {document.page}")
        canvas.restoreState()

    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    return output.getvalue()


# ============================================================
# 5. OTHER EXPORT FORMATS
# ============================================================

def to_markdown(report, title="PyBI Studio Project Report"):
    lines = [f"# {title}", "",
             f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", ""]
    for section, blocks in report:
        lines.extend([f"## {section}", ""])
        for block in blocks:
            kind = block[0]
            if kind == "text":
                lines.extend([str(block[1]), ""])
            elif kind == "subheading":
                lines.extend([f"### {block[1]}", ""])
            elif kind == "callout":
                lines.extend([f"> **{block[1]}**: {block[2]}", ""])
            elif kind == "metrics":
                lines.extend(["| Metric | Value |", "|---|---|"])
                for key, value in block[1].items():
                    lines.append(f"| {key} | {display_value(value)} |")
                lines.append("")
            elif kind == "table":
                lines.extend([f"### {block[1]}", ""])
                try:
                    lines.extend([block[2].to_markdown(index=False), ""])
                except Exception:
                    lines.extend(["```text", block[2].to_string(index=False), "```", ""])
    return "\n".join(lines)


def to_html(report, title="PyBI Studio Project Report"):
    parts = [
        '<html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">',
        f"<title>{html.escape(title)}</title>",
        """<style>
        body{font-family:Arial,sans-serif;margin:30px;color:#29212a}
        h1,h2,h3{color:#880e4f}h2{border-bottom:2px solid #f8bbd0;padding-bottom:7px;margin-top:30px}
        table{border-collapse:collapse;width:100%;margin:12px 0;font-size:13px}
        th{background:#880e4f;color:white}td,th{border:1px solid #e5b8ca;padding:7px;text-align:left}
        tr:nth-child(even){background:#fff0f5}.callout{padding:12px;margin:10px 0;border-left:5px solid #ad1457;background:#fff0f5}
        </style></head><body>""",
        f"<h1>{html.escape(title)}</h1>",
        f"<p>Automatically generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>",
    ]
    for section, blocks in report:
        parts.append(f"<h2>{html.escape(section)}</h2>")
        for block in blocks:
            kind = block[0]
            if kind == "text":
                parts.append(f"<p>{html.escape(str(block[1])).replace(chr(10), '<br>')}</p>")
            elif kind == "subheading":
                parts.append(f"<h3>{html.escape(str(block[1]))}</h3>")
            elif kind == "callout":
                parts.append(f'<div class="callout"><b>{html.escape(str(block[1]))}</b> {html.escape(str(block[2]))}</div>')
            elif kind == "metrics":
                df = pd.DataFrame(list(block[1].items()), columns=["Metric", "Value"])
                parts.append(df.to_html(index=False, escape=True))
            elif kind == "table":
                parts.append(f"<h3>{html.escape(str(block[1]))}</h3>")
                parts.append(block[2].to_html(index=False, escape=True))
            elif kind == "chart":
                try:
                    parts.append(block[2].to_html(full_html=False, include_plotlyjs="cdn"))
                except Exception:
                    parts.append(f"<p>{html.escape(str(block[1]))}: chart unavailable</p>")
    parts.append("</body></html>")
    return "\n".join(parts)


def to_json(state, report):
    payload = {
        "generated_at": datetime.now().isoformat(),
        "project_metadata": project_metadata(state),
        "workflow_state": json_safe(state),
        "report_sections": [
            {
                "section": title,
                "blocks": [
                    {
                        "type": block[0],
                        "heading": block[1] if len(block) > 1 else None,
                        "content": json_safe(block[2]) if block[0] == "table"
                                   else json_safe(block[1]) if len(block) > 1 else None,
                    }
                    for block in blocks if block[0] != "chart"
                ],
            }
            for title, blocks in report
        ],
    }
    return json.dumps(payload, indent=2, ensure_ascii=False, default=str).encode("utf-8")


def to_excel(state):
    try:
        import openpyxl  # noqa: F401
    except ImportError as exc:
        raise ImportError("Excel export requires openpyxl: pip install openpyxl") from exc

    output = io.BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        used = set()

        def write_sheet(name, df):
            if not isinstance(df, pd.DataFrame) or df.empty:
                return
            base = re.sub(r"[\[\]:*?/\\]", "_", str(name))[:25] or "Sheet"
            sheet = base
            number = 1
            while sheet in used:
                sheet = f"{base[:25]}_{number}"
                number += 1
            used.add(sheet)
            df.to_excel(writer, sheet_name=sheet, index=False)

        for name, df in get_dataset_frames(state.get("dataset")).items():
            write_sheet(f"Dataset_{name}", df)

        ev = state.get("evaluation_results")
        if isinstance(ev, dict):
            for key, sheet in (("metrics", "Test_Metrics"),
                               ("train_metrics", "Train_Metrics")):
                if isinstance(ev.get(key), dict):
                    write_sheet(sheet, pd.DataFrame(
                        list(ev[key].items()), columns=["Metric", "Value"]))
            write_sheet("Per_Class", as_dataframe(ev.get("per_class")))

            if ev.get("confusion_matrix") is not None:
                try:
                    labels = [str(x) for x in ev.get("labels", [])]
                    matrix = pd.DataFrame(ev["confusion_matrix"],
                                          index=labels, columns=labels)
                    matrix.index.name = "Actual"
                    write_sheet("Confusion_Matrix", matrix.reset_index())
                except Exception:
                    pass

            if ev.get("y_test") is not None and ev.get("y_pred") is not None:
                pred = pd.DataFrame({"Actual": ev["y_test"], "Predicted": ev["y_pred"]})
                split = state.get("split_data")
                X_test_saved = split.get("X_test") if isinstance(split, dict) else None
                if X_test_saved is not None and len(X_test_saved) == len(pred):
                    features_df = pd.DataFrame(X_test_saved).reset_index(drop=True)
                    pred = pd.concat([pred, features_df], axis=1)
                if ev.get("task_type") == "Classification":
                    pred["Correct"] = pred["Actual"] == pred["Predicted"]
                else:
                    pred["Error"] = pred["Predicted"] - pred["Actual"]
                    pred["Absolute Error"] = pred["Error"].abs()
                if ev.get("y_score") is not None:
                    scores = np.asarray(ev["y_score"])
                    for i, cls in enumerate(ev.get("classes", [])):
                        pred[f"Score_{cls}"] = scores[:, i]
                write_sheet("Evaluation_Predictions", pred)

        write_sheet("Feature_Importance", as_dataframe(state.get("evaluation_importance")))
        write_sheet("Prediction_History", as_dataframe(state.get("prediction_history")))
        write_sheet("Last_Batch_Predictions", as_dataframe(state.get("last_batch_predictions")))

        lc = state.get("evaluation_learning_curve")
        if isinstance(lc, dict):
            try:
                write_sheet("Learning_Curve", pd.DataFrame({
                    "Training_Rows": lc.get("sizes"),
                    "Training_Mean": lc.get("train_mean"),
                    "Training_Std": lc.get("train_std"),
                    "Validation_Mean": lc.get("val_mean"),
                    "Validation_Std": lc.get("val_std"),
                }))
            except Exception:
                pass

        write_sheet("Project_Info", pd.DataFrame(
            list(project_metadata(state).items()), columns=["Item", "Value"]))
        if not used:
            pd.DataFrame({"Information": ["No tabular outputs were saved."]}).to_excel(
                writer, sheet_name="Project_Info", index=False)

    output.seek(0)
    return output.getvalue()


# ============================================================
# 6. STREAMLIT REPORTS PAGE
# ============================================================

def Reports():
    st.title("📄 Project Reports")
    st.write(
        "Automatically generate a complete report from the outputs saved "
        "throughout PyBI Studio: dataset, cleaning, EDA, feature engineering, "
        "splitting, model selection, training, evaluation, predictions and diagnostics."
    )

    state = collect_project_state()
    report = build_report(state)
    title = "PyBI Studio - Machine Learning Project Report"
    evaluation = state.get("evaluation_results")
    datasets = get_dataset_frames(state.get("dataset"))

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Datasets detected", len(datasets))
    c2.metric("Trained model", "Yes" if state.get("trained_model") is not None else "No")
    c3.metric("Evaluation", "Available" if isinstance(evaluation, dict) and evaluation else "Not run")
    c4.metric("Saved workflow items", len(state))

    with st.expander("Report contents", expanded=True):
        for section, blocks in report:
            st.markdown(f"- **{section}** ({len(blocks)} report items)")

    st.divider()
    st.subheader("Export report")

    left, right = st.columns(2)
    with left:
        if st.button("Generate PDF Report", type="primary", use_container_width=True):
            try:
                with st.spinner("Generating PDF report..."):
                    st.session_state["pybi_report_pdf"] = to_pdf(report, title)
                st.success("PDF generated successfully.")
            except Exception as error:
                st.error(f"PDF generation failed: {error}")

        if st.session_state.get("pybi_report_pdf"):
            st.download_button(
                "⬇️ Download PDF",
                data=st.session_state["pybi_report_pdf"],
                file_name="PyBI_Studio_Project_Report.pdf",
                mime="application/pdf",
                use_container_width=True)

    with right:
        if st.button("Generate Excel Workbook", use_container_width=True):
            try:
                with st.spinner("Preparing Excel workbook..."):
                    st.session_state["pybi_report_excel"] = to_excel(state)
                st.success("Excel workbook generated successfully.")
            except Exception as error:
                st.error(f"Excel generation failed: {error}")

        if st.session_state.get("pybi_report_excel"):
            st.download_button(
                "⬇️ Download Excel",
                data=st.session_state["pybi_report_excel"],
                file_name="PyBI_Studio_Project_Report.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                use_container_width=True)

    col1, col2, col3 = st.columns(3)
    with col1:
        st.download_button(
            "Download HTML",
            data=to_html(report, title).encode("utf-8"),
            file_name="PyBI_Studio_Project_Report.html",
            mime="text/html",
            use_container_width=True)
    with col2:
        st.download_button(
            "Download Markdown",
            data=to_markdown(report, title).encode("utf-8"),
            file_name="PyBI_Studio_Project_Report.md",
            mime="text/markdown",
            use_container_width=True)
    with col3:
        st.download_button(
            "Download JSON",
            data=to_json(state, report),
            file_name="PyBI_Studio_Project_Report.json",
            mime="application/json",
            use_container_width=True)

    st.divider()
    st.subheader("Report preview")
    for section, blocks in report:
        with st.expander(section):
            for block in blocks:
                kind = block[0]
                if kind == "text":
                    st.markdown(str(block[1]))
                elif kind == "subheading":
                    st.markdown(f"**{block[1]}**")
                elif kind == "callout":
                    level = block[1] if block[1] in ("success", "warning", "error", "info") else "info"
                    getattr(st, level)(block[2])
                elif kind == "metrics":
                    items = list(block[1].items())
                    for start in range(0, len(items), 4):
                        cols = st.columns(4)
                        for col, (name, value) in zip(cols, items[start:start + 4]):
                            col.metric(name, display_value(value))
                elif kind == "table":
                    st.markdown(f"**{block[1]}**")
                    st.dataframe(block[2], use_container_width=True)
                elif kind == "chart":
                    st.markdown(f"**{block[1]}**")
                    st.plotly_chart(block[2], use_container_width=True)

    if st.button("Clear Generated Report Files"):
        st.session_state.pop("pybi_report_pdf", None)
        st.session_state.pop("pybi_report_excel", None)
        st.rerun()


# Keep compatibility if another page imports report_page().
def report_page():
    return Reports()
