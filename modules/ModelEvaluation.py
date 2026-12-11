# ============================================================
# PYBI STUDIO - MODEL EVALUATION (ADVANCED)
# File: modules/modelEvaluation.py
# ============================================================
#
# Main idea:
# 1. Retrieve the trained pipeline from Model Training.
# 2. Retrieve the unseen test set from Data Splitting.
# 3. Generate predictions (and probabilities when available).
# 4. Calculate a complete set of metrics.
# 5. Show charts, diagnostics, error analysis and insights.
# 6. Export predictions, metrics and a written report.
#
# The test set is used ONLY here for the final evaluation.
# ============================================================

import io
import json
from datetime import datetime

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from sklearn.calibration import calibration_curve
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.model_selection import learning_curve
from sklearn.metrics import (
    accuracy_score,
    auc,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
    explained_variance_score,
    f1_score,
    log_loss,
    matthews_corrcoef,
    max_error,
    mean_absolute_error,
    mean_squared_error,
    median_absolute_error,
    precision_recall_curve,
    precision_recall_fscore_support,
    precision_score,
    r2_score,
    recall_score,
    roc_curve,
)


# ------------------------------------------------------------
# THEME
# ------------------------------------------------------------

PINK = [
    "#880e4f", "#d81b60", "#f48fb1", "#ad1457",
    "#ec407a", "#f8bbd0", "#c2185b", "#6a1b3d",
]

PINK_SCALE = [[0.0, "#fff0f5"], [0.5, "#f48fb1"], [1.0, "#880e4f"]]


METRIC_HELP = {
    "Accuracy": "Share of all predictions that are correct.",
    "Balanced Accuracy": "Average recall over classes. Fair on imbalanced data.",
    "Precision": "Of the items predicted as a class, how many really are.",
    "Recall": "Of the items that really belong to a class, how many were found.",
    "F1": "Harmonic mean of precision and recall.",
    "Weighted": "Average over classes, weighted by class size.",
    "Macro": "Plain average over classes. Every class counts equally.",
    "Matthews Corr. Coef.": "Correlation between predictions and truth (-1 to 1). "
                            "Robust on imbalanced data. 0 = random.",
    "Cohen's Kappa": "Agreement beyond chance (-1 to 1). 0 = chance level.",
    "ROC AUC": "Ability to rank positives above negatives (0.5 = random, 1 = perfect).",
    "PR AUC": "Average precision. More informative than ROC AUC on rare classes.",
    "Log Loss": "Penalises confident wrong probabilities. Lower is better.",
    "Brier Score": "Mean squared error of probabilities. Lower is better.",
    "MAE": "Average absolute error, in the units of the target.",
    "MSE": "Average squared error. Penalises large errors strongly.",
    "RMSE": "Square root of MSE, in the units of the target.",
    "R²": "Share of variance explained. 1 = perfect, 0 = as good as predicting the mean, "
          "negative = worse than the mean.",
    "Adjusted R²": "R² corrected for the number of features.",
    "Explained Variance": "Like R², but ignores a constant bias in the predictions.",
    "Median AE": "Median absolute error. Robust to outliers.",
    "Max Error": "Worst single prediction.",
    "MAPE": "Mean absolute percentage error (rows where actual = 0 are excluded).",
    "Mean Error (Bias)": "Average of (predicted - actual). Positive = over-predicts.",
}


# ============================================================
# 1. SMALL HELPERS
# ============================================================

def fmt(value, digits=4):

    if value is None:
        return "N/A"

    try:
        if np.isnan(value):
            return "N/A"
    except TypeError:
        return str(value)

    return f"{value:.{digits}f}"


def show(fig, key):

    fig.update_layout(
        template="plotly_white",
        margin=dict(l=20, r=20, t=60, b=20),
    )

    st.plotly_chart(fig, use_container_width=True, key=key)


def metric_cards(metrics, per_row=4):

    items = list(metrics.items())

    for start in range(0, len(items), per_row):

        chunk = items[start:start + per_row]
        columns = st.columns(per_row)

        for column, (name, value) in zip(columns, chunk):
            column.metric(name, fmt(value))


def binarize(y, cls):

    return (np.asarray(y, dtype=object) == cls).astype(int)


# ============================================================
# 2. GET DATA
# ============================================================

def _get_split_part(prefix):

    split_data = st.session_state.get("split_data")

    if not split_data:
        raise ValueError("No split data found. Please use Data Splitting first.")

    X = split_data.get(f"X_{prefix}")
    y = split_data.get(f"y_{prefix}")

    if X is None or y is None:
        raise ValueError(
            f"The {prefix} features or target are missing. "
            "Please create a supervised split."
        )

    X = pd.DataFrame(X).copy()
    y = pd.Series(y).copy()

    if len(X) != len(y):
        raise ValueError(f"{prefix} features and target have different sizes.")

    valid = y.notna().to_numpy()

    X = X.loc[valid].reset_index(drop=True)
    y = y.loc[valid].reset_index(drop=True)

    if X.empty:
        raise ValueError(f"The {prefix} dataset is empty.")

    return X, y


def get_test_data():
    return _get_split_part("test")


def get_train_data():
    return _get_split_part("train")


# ============================================================
# 3. PREDICTION HELPERS
# ============================================================

def get_scores(model, X, n_classes):
    """
    Return (scores, kind). Scores have one column per class.
    kind is 'probability', 'decision' or None.
    """

    if hasattr(model, "predict_proba"):
        try:
            proba = np.asarray(model.predict_proba(X))
            if proba.ndim == 2 and proba.shape[1] == n_classes:
                return proba, "probability"
        except Exception:
            pass

    if hasattr(model, "decision_function"):
        try:
            decision = np.asarray(model.decision_function(X))
            if decision.ndim == 1:
                decision = np.column_stack([-decision, decision])
            if decision.ndim == 2 and decision.shape[1] == n_classes:
                return decision, "decision"
        except Exception:
            pass

    return None, None


# ============================================================
# 4. CLASSIFICATION METRICS
# ============================================================

def _safe(function, *args, **kwargs):

    try:
        value = function(*args, **kwargs)
        return None if value is None else float(value)
    except Exception:
        return None


def curve_data(y_true, scores, classes):
    """ROC and PR curves (one-vs-rest). Returns dicts keyed by class."""

    roc, pr = {}, {}

    targets = [1] if len(classes) == 2 else range(len(classes))

    for i in targets:

        y_bin = binarize(y_true, classes[i])

        if y_bin.sum() == 0 or y_bin.sum() == len(y_bin):
            continue

        fpr, tpr, _ = roc_curve(y_bin, scores[:, i])
        precision, recall, _ = precision_recall_curve(y_bin, scores[:, i])

        roc[classes[i]] = (fpr, tpr, auc(fpr, tpr))
        pr[classes[i]] = (
            precision,
            recall,
            average_precision_score(y_bin, scores[:, i]),
            y_bin.mean(),
        )

    return roc, pr


def classification_metrics(y_true, y_pred, labels, classes, scores, kind):

    metrics = {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Balanced Accuracy": balanced_accuracy_score(y_true, y_pred),
        "Precision (Weighted)": precision_score(
            y_true, y_pred, average="weighted", zero_division=0),
        "Recall (Weighted)": recall_score(
            y_true, y_pred, average="weighted", zero_division=0),
        "F1 (Weighted)": f1_score(
            y_true, y_pred, average="weighted", zero_division=0),
        "Precision (Macro)": precision_score(
            y_true, y_pred, average="macro", zero_division=0),
        "Recall (Macro)": recall_score(
            y_true, y_pred, average="macro", zero_division=0),
        "F1 (Macro)": f1_score(
            y_true, y_pred, average="macro", zero_division=0),
        "Matthews Corr. Coef.": _safe(matthews_corrcoef, y_true, y_pred),
        "Cohen's Kappa": _safe(cohen_kappa_score, y_true, y_pred),
    }

    if scores is not None:

        roc, pr = curve_data(y_true, scores, classes)

        if roc:
            metrics["ROC AUC"] = float(np.mean([v[2] for v in roc.values()]))
            metrics["PR AUC"] = float(np.mean([v[2] for v in pr.values()]))

        if kind == "probability":

            metrics["Log Loss"] = _safe(
                log_loss, y_true, scores, labels=classes)

            if len(classes) == 2:
                metrics["Brier Score"] = _safe(
                    brier_score_loss, binarize(y_true, classes[1]), scores[:, 1])

    return metrics


def per_class_table(y_true, y_pred, labels, classes, scores):

    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0)

    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    total = matrix.sum()

    rows = []

    for i, label in enumerate(labels):

        tp = matrix[i, i]
        fp = matrix[:, i].sum() - tp
        fn = matrix[i, :].sum() - tp
        tn = total - tp - fp - fn

        row = {
            "Class": str(label),
            "Precision": precision[i],
            "Recall (Sensitivity)": recall[i],
            "Specificity": tn / (tn + fp) if (tn + fp) else np.nan,
            "F1": f1[i],
            "Support": int(support[i]),
            "True Pos": int(tp),
            "False Pos": int(fp),
            "False Neg": int(fn),
            "True Neg": int(tn),
        }

        if scores is not None and label in classes:
            y_bin = binarize(y_true, label)
            if 0 < y_bin.sum() < len(y_bin):
                row["ROC AUC"] = _safe(
                    lambda: auc(*roc_curve(
                        y_bin, scores[:, classes.index(label)])[:2]))

        rows.append(row)

    return pd.DataFrame(rows)


# ============================================================
# 5. REGRESSION METRICS
# ============================================================

def regression_metrics(y_true, y_pred, n_features):

    n = len(y_true)
    mse = mean_squared_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)

    adjusted = None
    if n - n_features - 1 > 0:
        adjusted = 1 - (1 - r2) * (n - 1) / (n - n_features - 1)

    nonzero = y_true != 0
    mape = None
    if nonzero.any():
        mape = float(np.mean(
            np.abs((y_true[nonzero] - y_pred[nonzero]) / y_true[nonzero])
        ) * 100)

    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "MSE": mse,
        "RMSE": float(np.sqrt(mse)),
        "R²": r2,
        "Adjusted R²": adjusted,
        "Explained Variance": explained_variance_score(y_true, y_pred),
        "Median AE": median_absolute_error(y_true, y_pred),
        "Max Error": max_error(y_true, y_pred),
        "MAPE": mape,
        "Mean Error (Bias)": float(np.mean(y_pred - y_true)),
    }


# ============================================================
# 6. RUN THE FULL EVALUATION
# ============================================================

def run_evaluation(model, training_info, X_test, y_test):

    task_type = training_info["task_type"]

    expected = training_info.get("features")

    if expected:
        missing = [c for c in expected if c not in X_test.columns]
        if missing:
            raise ValueError(
                f"The test data is missing columns used in training: {missing}"
            )

    evaluation = {
        "task_type": task_type,
        "model_name": training_info.get("model_name"),
        "evaluated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "n_test": len(X_test),
        "n_features": X_test.shape[1],
    }

    # Optional: training-set comparison for the overfitting check.
    try:
        X_train, y_train = get_train_data()
    except Exception:
        X_train, y_train = None, None

    # ---------------- CLASSIFICATION ----------------
    if task_type == "Classification":

        y_pred = np.asarray(model.predict(X_test))

        raw_classes = getattr(model, "classes_", None)

        if raw_classes is not None:
            classes = np.asarray(raw_classes).tolist()
        else:
            classes = sorted(pd.unique(y_test).tolist(), key=str)

        extra = [
            v for v in pd.unique(np.concatenate([y_test.to_numpy(), y_pred]))
            if v not in classes
        ]

        labels = classes + extra

        scores, kind = get_scores(model, X_test, len(classes))

        metrics = classification_metrics(
            y_test, y_pred, labels, classes, scores, kind)

        report = classification_report(
            y_test, y_pred, labels=labels, zero_division=0, output_dict=True)

        evaluation.update({
            "metrics": metrics,
            "report": report,
            "per_class": per_class_table(
                y_test, y_pred, labels, classes, scores),
            "confusion_matrix": confusion_matrix(y_test, y_pred, labels=labels),
            "classes": classes,
            "labels": labels,
            "y_test": y_test.tolist(),
            "y_pred": y_pred.tolist(),
            "y_score": scores,
            "score_kind": kind,
        })

        # Baseline: always predict the most frequent training class.
        if y_train is not None:
            majority = y_train.mode().iloc[0]
            evaluation["baseline_accuracy"] = float(
                (y_test == majority).mean())
            evaluation["baseline_class"] = majority
            evaluation["baseline_train_accuracy"] = float(
                (y_train == majority).mean())

            train_pred = np.asarray(model.predict(X_train))
            evaluation["train_metrics"] = {
                "Accuracy": accuracy_score(y_train, train_pred),
                "F1 (Weighted)": f1_score(
                    y_train, train_pred, average="weighted", zero_division=0),
                "Balanced Accuracy": balanced_accuracy_score(
                    y_train, train_pred),
            }

    # ---------------- REGRESSION ----------------
    elif task_type == "Regression":

        y_true = pd.to_numeric(y_test, errors="coerce").to_numpy(dtype=float)

        y_pred = np.asarray(model.predict(X_test), dtype=float).ravel()

        valid = np.isfinite(y_true) & np.isfinite(y_pred)

        if valid.sum() < 2:
            raise ValueError("Not enough valid numerical predictions.")

        y_true, y_pred = y_true[valid], y_pred[valid]

        evaluation.update({
            "metrics": regression_metrics(
                y_true, y_pred, X_test.shape[1]),
            "y_test": y_true.tolist(),
            "y_pred": y_pred.tolist(),
            "valid_index": np.flatnonzero(valid).tolist(),
        })

        if y_train is not None:

            y_train_num = pd.to_numeric(y_train, errors="coerce")
            baseline = float(y_train_num.mean())

            evaluation["baseline_rmse"] = float(
                np.sqrt(np.mean((y_true - baseline) ** 2)))

            train_pred = np.asarray(model.predict(X_train), dtype=float).ravel()
            ok = y_train_num.notna().to_numpy() & np.isfinite(train_pred)

            evaluation["train_metrics"] = {
                "R²": r2_score(y_train_num[ok], train_pred[ok]),
                "RMSE": float(np.sqrt(mean_squared_error(
                    y_train_num[ok], train_pred[ok]))),
                "MAE": mean_absolute_error(y_train_num[ok], train_pred[ok]),
            }

    else:
        raise ValueError("Unsupported evaluation task.")

    evaluation["diagnosis"] = diagnose_fit(evaluation)
    evaluation["insights"] = build_insights(evaluation, training_info)

    return evaluation


# ============================================================
# 7a. FIT DIAGNOSIS (UNDERFITTING / OVERFITTING)
# ============================================================

def diagnose_fit(ev):
    """
    Underfitting  = the model is poor even on the data it was trained on
                    (high bias).
    Overfitting   = the model is great on training data but much worse on
                    unseen data (high variance).
    """

    train = ev.get("train_metrics")
    m = ev["metrics"]

    if not train:
        return {
            "status": "Unknown",
            "level": "info",
            "summary": "Training metrics were not available, so the fit "
                       "could not be diagnosed.",
            "evidence": [],
            "suggestions": [],
        }

    if ev["task_type"] == "Classification":

        classes = ev["classes"]
        train_main, test_main = train["Accuracy"], m["Accuracy"]
        base_train = ev.get("baseline_train_accuracy")
        chance = 1.0 / max(len(classes), 2)
        train_bal = train["Balanced Accuracy"]
        gap = train_main - test_main
        lift = None if base_train is None else train_main - base_train

        evidence = [
            ("Training accuracy", train_main),
            ("Test accuracy", test_main),
            ("Gap (training - test)", gap),
            ("Baseline accuracy (most common class)", base_train),
            ("Training lift over baseline", lift),
            ("Training balanced accuracy", train_bal),
            ("Chance level (balanced accuracy)", chance),
        ]

        strong_under = (
            (lift is not None and lift < 0.05) or train_bal < chance + 0.10
        )
        mild_under = (
            train_main < 0.70 and gap < 0.05
            and (lift is None or lift < 0.15)
        )
        over = gap > 0.10
        severe_over = gap > 0.25

        train_text = f"{train_main:.1%}"
        test_text = f"{test_main:.1%}"
        gap_text = f"{gap:.1%}"

    else:

        train_main, test_main = train["R²"], m["R²"]
        gap = train_main - test_main

        evidence = [
            ("Training R²", train_main),
            ("Test R²", test_main),
            ("Gap (training - test)", gap),
            ("Training RMSE", train.get("RMSE")),
            ("Test RMSE", m.get("RMSE")),
        ]

        strong_under = train_main < 0.10
        mild_under = train_main < 0.50 and gap < 0.10
        over = gap > 0.15
        severe_over = gap > 0.35

        train_text = f"{train_main:.3f}"
        test_text = f"{test_main:.3f}"
        gap_text = f"{gap:.3f}"

    under_tips = [
        "Try a more flexible model (for example Random Forest, Gradient "
        "Boosting or a neural network).",
        "Add or engineer more informative features (interactions, "
        "ratios, dates, aggregations).",
        "Reduce regularisation (higher C, lower alpha) or allow deeper "
        "trees / more estimators.",
        "Check the data: is the target really related to the features? "
        "Noisy labels or missing key columns limit every model.",
    ]

    over_tips = [
        "Collect more training data, or use a simpler model.",
        "Increase regularisation, limit tree depth or the number of "
        "features.",
        "Remove noisy or ID-like columns and use feature selection.",
        "Use cross-validation to tune hyperparameters.",
    ]

    if strong_under:
        return {
            "status": "Underfitting",
            "level": "error",
            "summary": f"The model performs poorly even on its own training "
                       f"data (training score {train_text}). It is too "
                       "simple, or the features carry little signal "
                       "(high bias).",
            "evidence": evidence,
            "suggestions": under_tips,
        }

    if over:
        return {
            "status": "Severe overfitting" if severe_over else "Overfitting",
            "level": "error" if severe_over else "warning",
            "summary": f"Training score {train_text} but test score "
                       f"{test_text} (gap {gap_text}). The model memorised "
                       "the training data and does not generalise "
                       "(high variance).",
            "evidence": evidence,
            "suggestions": over_tips,
        }

    if mild_under:
        return {
            "status": "Possible underfitting",
            "level": "warning",
            "summary": f"Training ({train_text}) and test ({test_text}) "
                       "scores are close but both modest. The model may be "
                       "too simple, or the data may limit what any model "
                       "can achieve.",
            "evidence": evidence,
            "suggestions": under_tips,
        }

    return {
        "status": "Good fit",
        "level": "success",
        "summary": f"Training ({train_text}) and test ({test_text}) scores "
                   "are both solid and close to each other. The model "
                   "learns well and generalises.",
        "evidence": evidence,
        "suggestions": [],
    }


# ============================================================
# 7. AUTOMATIC INSIGHTS
# ============================================================

def build_insights(ev, training_info):

    insights = []
    m = ev["metrics"]

    if ev["task_type"] == "Classification":

        accuracy = m["Accuracy"]
        base = ev.get("baseline_accuracy")

        if base is not None:
            gain = accuracy - base
            if gain > 0.05:
                insights.append(("success",
                    f"The model reaches {accuracy:.1%} accuracy, "
                    f"{gain:+.1%} better than always predicting the most "
                    f"common class ({base:.1%})."))
            else:
                insights.append(("warning",
                    f"Accuracy ({accuracy:.1%}) is barely better than "
                    f"always predicting the most common class ({base:.1%}). "
                    "The model adds little value."))

        if m["F1 (Macro)"] < m["F1 (Weighted)"] - 0.10:
            insights.append(("warning",
                "Macro F1 is much lower than weighted F1: the model "
                "struggles with the smaller classes."))

        table = ev["per_class"]
        table = table[table["Support"] > 0]

        if len(table) > 1:
            worst = table.sort_values("F1").iloc[0]
            insights.append(("info",
                f"Weakest class: '{worst['Class']}' "
                f"(F1 {worst['F1']:.2f}, recall {worst['Recall (Sensitivity)']:.2f}, "
                f"{int(worst['Support'])} test examples)."))

        roc = m.get("ROC AUC")
        if roc is not None:
            quality = (
                "excellent" if roc >= 0.9 else
                "good" if roc >= 0.8 else
                "fair" if roc >= 0.7 else "poor"
            )
            insights.append(("info",
                f"ROC AUC of {roc:.3f} indicates {quality} class separation."))

    else:

        r2 = m["R²"]
        rmse = m["RMSE"]
        y_true = np.asarray(ev["y_test"])
        y_pred = np.asarray(ev["y_pred"])

        if r2 >= 0.75:
            insights.append(("success",
                f"R² = {r2:.3f}: the model explains {r2:.1%} of the variance."))
        elif r2 > 0.3:
            insights.append(("info",
                f"R² = {r2:.3f}: the model explains a moderate share "
                f"({r2:.1%}) of the variance."))
        else:
            insights.append(("warning",
                f"R² = {r2:.3f}: the model explains little of the variance "
                "(negative means worse than predicting the mean)."))

        base = ev.get("baseline_rmse")
        if base:
            insights.append(("info",
                f"RMSE is {rmse:.4g} compared with {base:.4g} for a model "
                f"that always predicts the training mean "
                f"({1 - rmse / base:+.1%} improvement)."))

        residuals = y_pred - y_true
        mae = m["MAE"]

        if mae > 0 and abs(m["Mean Error (Bias)"]) > 0.25 * mae:
            direction = "over-predicts" if m["Mean Error (Bias)"] > 0 else "under-predicts"
            insights.append(("warning",
                f"The model systematically {direction} "
                f"(mean error {m['Mean Error (Bias)']:.4g})."))

        if len(residuals) > 5 and np.std(y_pred) > 0:
            corr = pd.Series(np.abs(residuals)).corr(
                pd.Series(y_pred), method="spearman")
            if corr is not None and abs(corr) > 0.3:
                insights.append(("warning",
                    "Errors grow or shrink with the predicted value "
                    "(heteroscedasticity). See the residual plot."))

    return insights


# ============================================================
# 8. CLASSIFICATION TABS
# ============================================================

def render_confusion_matrix(ev):

    st.markdown(
        "Rows are the **actual** classes and columns are the **predicted** "
        "classes. The diagonal shows correct predictions."
    )

    matrix = np.array(ev["confusion_matrix"], dtype=float)
    labels = [str(v) for v in ev["labels"]]

    mode = st.radio(
        "Show values as",
        ["Counts", "% of each actual class (recall)",
         "% of each predicted class (precision)"],
        horizontal=True,
        key="cm_mode",
    )

    if mode == "Counts":
        data, text = matrix, ".0f"
    elif mode.startswith("% of each actual"):
        data = matrix / np.maximum(matrix.sum(axis=1, keepdims=True), 1)
        text = ".1%"
    else:
        data = matrix / np.maximum(matrix.sum(axis=0, keepdims=True), 1)
        text = ".1%"

    fig = px.imshow(
        data, x=labels, y=labels, text_auto=text,
        color_continuous_scale=PINK_SCALE,
        labels=dict(x="Predicted", y="Actual", color="Value"),
        title="Confusion Matrix",
        aspect="auto",
    )

    fig.update_xaxes(type="category", side="bottom")
    fig.update_yaxes(type="category")

    show(fig, "cm_chart")

    # Most frequent confusions.
    pairs = []

    for i, actual in enumerate(labels):
        for j, predicted in enumerate(labels):
            if i != j and matrix[i, j] > 0:
                pairs.append({
                    "Actual": actual,
                    "Predicted as": predicted,
                    "Count": int(matrix[i, j]),
                    "% of actual class": matrix[i, j] / max(matrix[i].sum(), 1),
                })

    st.markdown("**Most frequent confusions**")

    if pairs:
        confusions = pd.DataFrame(pairs).sort_values(
            "Count", ascending=False).head(15)
        st.dataframe(
            confusions.style.format({"% of actual class": "{:.1%}"}),
            use_container_width=True, hide_index=True)
    else:
        st.success("No misclassifications: every test row was predicted correctly.")


def render_per_class(ev):

    table = ev["per_class"]

    st.dataframe(
        table.style.format({
            "Precision": "{:.3f}", "Recall (Sensitivity)": "{:.3f}",
            "Specificity": "{:.3f}", "F1": "{:.3f}", "ROC AUC": "{:.3f}",
        }, na_rep="N/A"),
        use_container_width=True, hide_index=True)

    melted = table.melt(
        id_vars="Class",
        value_vars=["Precision", "Recall (Sensitivity)", "F1"],
        var_name="Metric", value_name="Score")

    fig = px.bar(
        melted, x="Class", y="Score", color="Metric", barmode="group",
        title="Precision, Recall and F1 per Class",
        color_discrete_sequence=PINK, range_y=[0, 1.05])

    show(fig, "per_class_chart")

    left, right = st.columns(2)

    with left:
        fig = px.bar(
            table, x="Class", y="Support", title="Test Set Class Support",
            color_discrete_sequence=[PINK[1]])
        show(fig, "support_chart")

    with right:
        counts = pd.DataFrame({
            "Class": [str(v) for v in ev["labels"]] * 2,
            "Type": ["Actual"] * len(ev["labels"]) + ["Predicted"] * len(ev["labels"]),
            "Count": (
                [int(sum(1 for v in ev["y_test"] if v == c)) for c in ev["labels"]]
                + [int(sum(1 for v in ev["y_pred"] if v == c)) for c in ev["labels"]]
            ),
        })
        fig = px.bar(
            counts, x="Class", y="Count", color="Type", barmode="group",
            title="Actual vs Predicted Class Counts",
            color_discrete_sequence=[PINK[0], PINK[2]])
        show(fig, "actual_pred_counts")


def render_roc_pr(ev):

    scores = ev.get("y_score")

    if scores is None:
        st.info(
            "This model does not provide probabilities or decision scores, "
            "so ROC and Precision-Recall curves are not available."
        )
        return

    if ev["score_kind"] == "decision":
        st.caption(
            "This model provides decision scores rather than probabilities. "
            "Ranking curves are valid, but calibration is not available."
        )

    roc, pr = curve_data(ev["y_test"], scores, ev["classes"])

    if not roc:
        st.warning("The test set does not contain enough class variety for these curves.")
        return

    left, right = st.columns(2)

    with left:
        fig = go.Figure()
        for index, (cls, (fpr, tpr, area)) in enumerate(roc.items()):
            fig.add_trace(go.Scatter(
                x=fpr, y=tpr, mode="lines",
                name=f"{cls} (AUC {area:.3f})",
                line=dict(color=PINK[index % len(PINK)], width=3)))
        fig.add_trace(go.Scatter(
            x=[0, 1], y=[0, 1], mode="lines", name="Random",
            line=dict(color="grey", dash="dash")))
        fig.update_layout(
            title="ROC Curve" + (" (one-vs-rest)" if len(roc) > 1 else ""),
            xaxis_title="False Positive Rate",
            yaxis_title="True Positive Rate")
        show(fig, "roc_chart")

    with right:
        fig = go.Figure()
        for index, (cls, (precision, recall, ap, prevalence)) in enumerate(pr.items()):
            fig.add_trace(go.Scatter(
                x=recall, y=precision, mode="lines",
                name=f"{cls} (AP {ap:.3f})",
                line=dict(color=PINK[index % len(PINK)], width=3)))
        if len(pr) == 1:
            prevalence = list(pr.values())[0][3]
            fig.add_hline(
                y=prevalence, line_dash="dash", line_color="grey",
                annotation_text=f"Baseline {prevalence:.2f}")
        fig.update_layout(
            title="Precision-Recall Curve",
            xaxis_title="Recall", yaxis_title="Precision",
            yaxis_range=[0, 1.05])
        show(fig, "pr_chart")

    st.caption(
        "The closer a ROC curve is to the top-left corner (and a PR curve to "
        "the top-right), the better. Use PR curves when classes are imbalanced."
    )


def render_probabilities(ev):

    scores = ev.get("y_score")

    if scores is None or ev["score_kind"] != "probability":
        st.info("Probability analysis needs a model that provides probabilities.")
        return

    classes = ev["classes"]
    y_true = np.asarray(ev["y_test"], dtype=object)
    y_pred = np.asarray(ev["y_pred"], dtype=object)

    confidence = scores.max(axis=1)
    correct = y_true == y_pred

    df = pd.DataFrame({
        "Confidence": confidence,
        "Result": np.where(correct, "Correct", "Wrong"),
    })

    fig = px.histogram(
        df, x="Confidence", color="Result", nbins=25, barmode="overlay",
        opacity=0.75, title="Prediction Confidence: Correct vs Wrong",
        color_discrete_map={"Correct": PINK[2], "Wrong": PINK[0]})
    show(fig, "confidence_hist")

    st.caption(
        "A reliable model is confident when it is right and unsure when it "
        "is wrong. Wrong predictions with high confidence are the most dangerous."
    )

    if len(classes) == 2:

        n_bins = int(min(10, max(3, len(y_true) // 15)))

        frac_pos, mean_pred = calibration_curve(
            binarize(y_true, classes[1]), scores[:, 1],
            n_bins=n_bins, strategy="quantile")

        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=mean_pred, y=frac_pos, mode="lines+markers", name="Model",
            line=dict(color=PINK[1], width=3)))
        fig.add_trace(go.Scatter(
            x=[0, 1], y=[0, 1], mode="lines", name="Perfectly calibrated",
            line=dict(color="grey", dash="dash")))
        fig.update_layout(
            title=f"Calibration Curve (positive class: {classes[1]})",
            xaxis_title="Mean predicted probability",
            yaxis_title="Fraction of actual positives")
        show(fig, "calibration_chart")

        st.caption(
            "Points on the dashed line mean the predicted probabilities can be "
            "trusted as real probabilities. Below the line = over-confident."
        )


def render_threshold(ev):

    scores = ev.get("y_score")
    classes = ev["classes"]

    if len(classes) != 2:
        st.info("Threshold analysis is available for binary classification only.")
        return

    if scores is None or ev["score_kind"] != "probability":
        st.info("Threshold analysis needs a model that provides probabilities.")
        return

    positive = st.selectbox(
        "Positive class", classes, index=1, key="threshold_positive")

    p = scores[:, classes.index(positive)]
    y_bin = binarize(ev["y_test"], positive)

    thresholds = np.linspace(0.01, 0.99, 99)

    rows = []

    for t in thresholds:
        pred = (p >= t).astype(int)
        tp = int(((pred == 1) & (y_bin == 1)).sum())
        fp = int(((pred == 1) & (y_bin == 0)).sum())
        fn = int(((pred == 0) & (y_bin == 1)).sum())
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * precision * recall / (precision + recall)
              if (precision + recall) else 0.0)
        rows.append({
            "Threshold": t, "Precision": precision, "Recall": recall,
            "F1": f1, "Accuracy": float((pred == y_bin).mean()),
        })

    curve = pd.DataFrame(rows)

    best = curve.loc[curve["F1"].idxmax()]

    melted = curve.melt(id_vars="Threshold", var_name="Metric", value_name="Value")

    fig = px.line(
        melted, x="Threshold", y="Value", color="Metric",
        title="Metrics vs Decision Threshold",
        color_discrete_sequence=PINK)

    fig.add_vline(
        x=best["Threshold"], line_dash="dash", line_color="grey",
        annotation_text=f"Best F1 at {best['Threshold']:.2f}")

    show(fig, "threshold_curve")

    chosen = st.slider(
        "Decision threshold", 0.01, 0.99, 0.50, 0.01, key="threshold_slider")

    pred = (p >= chosen).astype(int)
    tp = int(((pred == 1) & (y_bin == 1)).sum())
    fp = int(((pred == 1) & (y_bin == 0)).sum())
    fn = int(((pred == 0) & (y_bin == 1)).sum())
    tn = int(((pred == 0) & (y_bin == 0)).sum())

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0

    metric_cards({
        "Accuracy": (tp + tn) / len(y_bin),
        "Precision": precision,
        "Recall": recall,
        "F1": f1,
    })

    fig = px.imshow(
        [[tn, fp], [fn, tp]],
        x=["Predicted negative", "Predicted positive"],
        y=["Actual negative", "Actual positive"],
        text_auto=True, color_continuous_scale=PINK_SCALE,
        title=f"Confusion Matrix at threshold {chosen:.2f}")
    show(fig, "threshold_cm")

    st.caption(
        "Lower the threshold to catch more positives (higher recall, more "
        "false alarms). Raise it for fewer false alarms (higher precision)."
    )


def render_errors(ev, X_test):

    y_true = np.asarray(ev["y_test"], dtype=object)
    y_pred = np.asarray(ev["y_pred"], dtype=object)

    errors = X_test.copy()
    errors.insert(0, "Predicted", y_pred)
    errors.insert(0, "Actual", y_true)

    scores = ev.get("y_score")

    if scores is not None and ev["score_kind"] == "probability":
        errors.insert(2, "Confidence", scores.max(axis=1))

    wrong = errors[y_true != y_pred].copy()

    c1, c2, c3 = st.columns(3)
    c1.metric("Correct predictions", int((y_true == y_pred).sum()))
    c2.metric("Wrong predictions", len(wrong))
    c3.metric("Error rate", f"{len(wrong) / len(errors):.1%}")

    if wrong.empty:
        st.success("No misclassified rows.")
        return

    choice = st.selectbox(
        "Filter by actual class",
        ["All"] + [str(c) for c in ev["labels"]],
        key="error_filter")

    if choice != "All":
        wrong = wrong[wrong["Actual"].astype(str) == choice]

    if "Confidence" in wrong.columns:
        wrong = wrong.sort_values("Confidence", ascending=False)
        st.caption("Sorted by confidence: the most confident mistakes come first.")

    st.dataframe(wrong.head(300), use_container_width=True)


# ============================================================
# 9. REGRESSION TABS
# ============================================================

def regression_frame(ev, X_test):

    y_true = np.asarray(ev["y_test"], dtype=float)
    y_pred = np.asarray(ev["y_pred"], dtype=float)

    df = pd.DataFrame({
        "Actual": y_true,
        "Predicted": y_pred,
    })

    df["Error"] = df["Predicted"] - df["Actual"]
    df["Absolute Error"] = df["Error"].abs()
    df["% Error"] = np.where(
        df["Actual"] != 0, df["Error"] / df["Actual"] * 100, np.nan)

    idx = ev.get("valid_index")
    if idx is not None and len(idx) == len(df):
        df.index = idx

    return df


def render_regression_fit(ev, df):

    left, right = st.columns(2)

    with left:
        low = min(df["Actual"].min(), df["Predicted"].min())
        high = max(df["Actual"].max(), df["Predicted"].max())

        fig = px.scatter(
            df, x="Actual", y="Predicted", opacity=0.6,
            title="Actual vs Predicted",
            color_discrete_sequence=[PINK[1]])
        fig.add_trace(go.Scatter(
            x=[low, high], y=[low, high], mode="lines", name="Perfect",
            line=dict(color="grey", dash="dash")))
        show(fig, "avp_chart")

    with right:
        fig = px.scatter(
            df, x="Predicted", y="Error", opacity=0.6,
            title="Residuals vs Predicted",
            color_discrete_sequence=[PINK[1]])
        fig.add_hline(y=0, line_dash="dash", line_color="grey")
        show(fig, "resid_chart")

    st.caption(
        "Good residual plots look like a random cloud around zero. "
        "Curves suggest missing non-linear patterns; a funnel shape means "
        "errors depend on the size of the prediction."
    )

    # Sequence view.
    sample = df.head(200).reset_index(drop=True)
    sample["Row"] = sample.index

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=sample["Row"], y=sample["Actual"], mode="lines", name="Actual",
        line=dict(color=PINK[0])))
    fig.add_trace(go.Scatter(
        x=sample["Row"], y=sample["Predicted"], mode="lines", name="Predicted",
        line=dict(color=PINK[2])))
    fig.update_layout(
        title="Actual vs Predicted by Row (first 200 test rows)",
        xaxis_title="Test row", yaxis_title="Value")
    show(fig, "sequence_chart")


def render_residuals(ev, df):

    residuals = df["Error"]

    left, right = st.columns(2)

    with left:
        fig = px.histogram(
            df, x="Error", nbins=30, marginal="box",
            title="Distribution of Prediction Errors",
            color_discrete_sequence=[PINK[1]])
        fig.add_vline(x=0, line_dash="dash", line_color="grey")
        show(fig, "error_hist")

    with right:
        ordered = np.sort(residuals.to_numpy())
        n = len(ordered)
        probs = (np.arange(1, n + 1) - 0.5) / n

        try:
            from scipy.stats import norm
            theoretical = norm.ppf(probs)
        except Exception:
            from statistics import NormalDist
            dist = NormalDist()
            theoretical = np.array([dist.inv_cdf(p) for p in probs])

        std = ordered.std() or 1.0
        line = ordered.mean() + std * theoretical

        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=theoretical, y=ordered, mode="markers", name="Residuals",
            marker=dict(color=PINK[1], opacity=0.6)))
        fig.add_trace(go.Scatter(
            x=theoretical, y=line, mode="lines", name="Normal reference",
            line=dict(color="grey", dash="dash")))
        fig.update_layout(
            title="Q-Q Plot of Residuals",
            xaxis_title="Theoretical quantiles",
            yaxis_title="Sample quantiles")
        show(fig, "qq_chart")

    stats = {
        "Mean error": residuals.mean(),
        "Std of errors": residuals.std(),
        "Skewness": residuals.skew(),
        "Kurtosis": residuals.kurt(),
    }

    try:
        from scipy.stats import shapiro
        sample = residuals.sample(min(len(residuals), 5000), random_state=0)
        stats["Shapiro-Wilk p-value"] = float(shapiro(sample)[1])
    except Exception:
        pass

    metric_cards(stats)

    if "Shapiro-Wilk p-value" in stats:
        if stats["Shapiro-Wilk p-value"] < 0.05:
            st.caption("Residuals are significantly non-normal (p < 0.05).")
        else:
            st.caption("Residuals are consistent with a normal distribution (p ≥ 0.05).")

    st.markdown("**How large are the errors?**")

    percentiles = [50, 75, 90, 95, 99]
    table = pd.DataFrame({
        "Share of predictions": [f"{p}%" for p in percentiles],
        "Absolute error at most": [
            np.percentile(df["Absolute Error"], p) for p in percentiles],
    })
    st.dataframe(
        table.style.format({"Absolute error at most": "{:.4g}"}),
        use_container_width=True, hide_index=True)


def render_regression_segments(ev, df):

    st.markdown("**Error by range of the actual value**")

    try:
        df = df.copy()
        df["Range"] = pd.qcut(df["Actual"], q=10, duplicates="drop")
    except ValueError:
        st.info("Not enough distinct values to split into ranges.")
        return

    grouped = df.groupby("Range", observed=True).agg(
        Rows=("Actual", "size"),
        MAE=("Absolute Error", "mean"),
        Bias=("Error", "mean"),
    ).reset_index()

    grouped["Range"] = grouped["Range"].astype(str)

    left, right = st.columns(2)

    with left:
        fig = px.bar(
            grouped, x="Range", y="MAE", title="MAE per Value Range",
            color_discrete_sequence=[PINK[1]])
        show(fig, "range_mae")

    with right:
        fig = px.bar(
            grouped, x="Range", y="Bias",
            title="Bias per Value Range (predicted - actual)",
            color_discrete_sequence=[PINK[0]])
        fig.add_hline(y=0, line_dash="dash", line_color="grey")
        show(fig, "range_bias")

    st.dataframe(grouped, use_container_width=True, hide_index=True)


def render_worst(ev, df, X_test):

    count = st.slider("Number of rows", 5, 50, 15, key="worst_count")

    worst = df.sort_values("Absolute Error", ascending=False).head(count)

    joined = worst.join(X_test, how="left")

    st.dataframe(joined, use_container_width=True)

    st.caption("These are the predictions with the largest absolute error.")


# ============================================================
# 10. FEATURE IMPORTANCE (PERMUTATION)
# ============================================================

def render_importance(model, X_test, y_test, task_type):

    st.write(
        "Permutation importance shuffles one input column at a time and "
        "measures how much the score drops. A large drop means the model "
        "relies on that column. It works for every model and uses the "
        "original columns."
    )

    repeats = st.slider("Repeats", 3, 15, 5, key="perm_repeats")

    if st.button("Calculate feature importance", key="perm_button"):

        with st.spinner("Calculating permutation importance..."):

            try:
                if len(X_test) > 1500:
                    sample = X_test.sample(1500, random_state=0)
                    y_sample = y_test.loc[sample.index]
                else:
                    sample, y_sample = X_test, y_test

                scoring = "f1_weighted" if task_type == "Classification" else "r2"

                result = permutation_importance(
                    model, sample, y_sample, scoring=scoring,
                    n_repeats=repeats, random_state=42, n_jobs=1)

                st.session_state["evaluation_importance"] = pd.DataFrame({
                    "Feature": sample.columns,
                    "Importance": result.importances_mean,
                    "Std": result.importances_std,
                }).sort_values("Importance", ascending=False)

                st.session_state["evaluation_importance_scoring"] = scoring

            except Exception as error:
                st.error(f"Feature importance failed: {error}")

    importance = st.session_state.get("evaluation_importance")

    if importance is None:
        return

    top = importance.head(20).iloc[::-1]

    fig = px.bar(
        top, x="Importance", y="Feature", orientation="h",
        error_x="Std", title="Top Features (drop in score when shuffled)",
        color_discrete_sequence=[PINK[1]])

    show(fig, "importance_chart")

    st.dataframe(importance, use_container_width=True, hide_index=True)

    st.caption(
        f"Score used: {st.session_state.get('evaluation_importance_scoring')}. "
        "Values near zero (or negative) mean the column does not help the model."
    )


# ============================================================
# 11. TRAIN VS TEST
# ============================================================

def render_fit_diagnosis(ev):

    diagnosis = ev.get("diagnosis")

    if not diagnosis:
        return

    st.subheader("Fit Diagnosis: Underfitting vs Overfitting")

    headline = f"**{diagnosis['status']}**: {diagnosis['summary']}"

    if diagnosis["level"] == "success":
        st.success(headline)
    elif diagnosis["level"] == "warning":
        st.warning(headline)
    elif diagnosis["level"] == "error":
        st.error(headline)
    else:
        st.info(headline)

    if diagnosis["evidence"]:

        left, right = st.columns([1, 1])

        with left:
            rows = [
                {"Check": name, "Value": fmt(value)}
                for name, value in diagnosis["evidence"]
            ]
            st.dataframe(
                pd.DataFrame(rows), use_container_width=True, hide_index=True)

        with right:
            train = ev["train_metrics"]
            main = "Accuracy" if ev["task_type"] == "Classification" else "R²"

            fig = go.Figure(go.Bar(
                x=["Training", "Test"],
                y=[train[main], ev["metrics"][main]],
                marker_color=[PINK[2], PINK[0]],
                text=[fmt(train[main], 3), fmt(ev["metrics"][main], 3)],
                textposition="outside",
            ))
            fig.update_layout(title=f"{main}: Training vs Test")
            show(fig, "fit_diag_chart")

    with st.expander("How to read this diagnosis"):
        st.markdown(
            "- **Underfitting (high bias):** the model is poor even on the "
            "data it learned from. Training and test scores are both low "
            "and close together.\n"
            "- **Overfitting (high variance):** the model is excellent on "
            "training data but much worse on unseen data. The gap between "
            "training and test is large.\n"
            "- **Good fit:** both scores are solid and close.\n\n"
            "The thresholds are rules of thumb: a gap above 10 points "
            "(classification) or 0.15 R² (regression) signals overfitting; "
            "a training score near the baseline signals underfitting."
        )

    if diagnosis["suggestions"]:
        with st.expander("What can I do about it?"):
            for tip in diagnosis["suggestions"]:
                st.markdown(f"- {tip}")


def render_learning_curve(model, training_info, ev):

    st.subheader("Learning Curve")

    st.write(
        "Trains the model on growing portions of the TRAINING data and "
        "validates it with cross-validation. It confirms the diagnosis: "
        "two low curves that meet = underfitting, a large permanent gap = "
        "overfitting. The test set is not used."
    )

    folds = st.selectbox("Cross-validation folds", [3, 5], key="lc_folds")

    if st.button("Calculate learning curve", key="lc_button"):

        with st.spinner("Training the model on several data sizes..."):

            try:
                X_train, y_train = get_train_data()

                if len(X_train) > 3000:
                    sample = X_train.sample(3000, random_state=0)
                    X_train, y_train = sample, y_train.loc[sample.index]

                scoring = (
                    "accuracy" if ev["task_type"] == "Classification" else "r2")

                sizes, train_scores, val_scores = learning_curve(
                    clone(model), X_train, y_train,
                    train_sizes=np.linspace(0.2, 1.0, 5),
                    cv=folds, scoring=scoring, shuffle=True,
                    random_state=42, n_jobs=1)

                st.session_state["evaluation_learning_curve"] = {
                    "sizes": sizes,
                    "train_mean": train_scores.mean(axis=1),
                    "train_std": train_scores.std(axis=1),
                    "val_mean": val_scores.mean(axis=1),
                    "val_std": val_scores.std(axis=1),
                    "scoring": scoring,
                }

            except Exception as error:
                st.error(f"Learning curve failed: {error}")

    lc = st.session_state.get("evaluation_learning_curve")

    if not lc:
        return

    fig = go.Figure()

    for name, mean, std, color in [
        ("Training score", lc["train_mean"], lc["train_std"], PINK[0]),
        ("Validation score", lc["val_mean"], lc["val_std"], PINK[2]),
    ]:
        fig.add_trace(go.Scatter(
            x=lc["sizes"], y=mean + std, mode="lines",
            line=dict(width=0), showlegend=False, hoverinfo="skip"))
        fig.add_trace(go.Scatter(
            x=lc["sizes"], y=mean - std, mode="lines", fill="tonexty",
            line=dict(width=0), showlegend=False, hoverinfo="skip",
            fillcolor="rgba(216, 27, 96, 0.12)"))
        fig.add_trace(go.Scatter(
            x=lc["sizes"], y=mean, mode="lines+markers", name=name,
            line=dict(color=color, width=3)))

    fig.update_layout(
        title="Learning Curve",
        xaxis_title="Number of training rows",
        yaxis_title=lc["scoring"])

    show(fig, "learning_curve_chart")

    final_gap = lc["train_mean"][-1] - lc["val_mean"][-1]
    val_trend = lc["val_mean"][-1] - lc["val_mean"][-2]
    val_final = lc["val_mean"][-1]

    classification = lc["scoring"] == "accuracy"
    low = val_final < (0.70 if classification else 0.50)
    big_gap = final_gap > (0.10 if classification else 0.15)

    if big_gap:
        st.warning(
            f"The curves stay far apart (gap {final_gap:.3f}): this points "
            "to overfitting."
            + (" The validation score is still rising, so more data "
               "should help." if val_trend > 0.01 else "")
        )
    elif low:
        st.error(
            f"Both curves are close and low (validation {val_final:.3f}): "
            "this points to underfitting. More data will not help; use a "
            "more flexible model or better features."
        )
    else:
        st.success(
            "The curves are close and high: the model fits well."
            + (" The validation score is still rising, so more data could "
               "improve it slightly." if val_trend > 0.01 else "")
        )


def render_overview(model, ev, training_info):

    render_fit_diagnosis(ev)

    st.subheader("Key Insights")

    for level, text in ev.get("insights", []):
        getattr(st, level)(text)

    st.subheader("Performance Metrics")

    metric_cards(ev["metrics"])

    with st.expander("What do these metrics mean?"):
        for name, text in METRIC_HELP.items():
            st.markdown(f"**{name}**: {text}")

    train = ev.get("train_metrics")

    if train:

        st.subheader("Training vs Test (overfitting check)")

        rows = []

        for name, train_value in train.items():
            test_value = ev["metrics"].get(name)
            rows.append({
                "Metric": name,
                "Training": train_value,
                "Test": test_value,
                "Difference": (
                    train_value - test_value if test_value is not None else None),
            })

        comparison = pd.DataFrame(rows)

        left, right = st.columns([1, 1])

        with left:
            st.dataframe(
                comparison.style.format(
                    {"Training": "{:.4f}", "Test": "{:.4f}", "Difference": "{:+.4f}"},
                    na_rep="N/A"),
                use_container_width=True, hide_index=True)

            cv = training_info.get("cv_score")
            if cv is not None:
                st.caption(
                    f"Cross-validation score from Model Selection "
                    f"({training_info.get('selection_metric')}): {cv:.4f}")

        with right:
            melted = comparison.melt(
                id_vars="Metric", value_vars=["Training", "Test"],
                var_name="Set", value_name="Value")

            fig = px.bar(
                melted, x="Metric", y="Value", color="Set", barmode="group",
                title="Training vs Test",
                color_discrete_map={"Training": PINK[2], "Test": PINK[0]})
            show(fig, "train_test_chart")

    baseline = ev.get("baseline_accuracy")

    if baseline is not None:
        st.caption(
            f"Baseline (always predicting '{ev.get('baseline_class')}'): "
            f"{baseline:.1%} accuracy.")

    st.divider()
    render_learning_curve(model, training_info, ev)


# ============================================================
# 12. DOWNLOADS
# ============================================================

def build_report(ev, training_info):

    lines = [
        "# Model Evaluation Report",
        "",
        f"- **Model:** {ev.get('model_name')}",
        f"- **Task:** {ev['task_type']}",
        f"- **Target:** {training_info.get('target')}",
        f"- **Evaluated at:** {ev.get('evaluated_at')}",
        f"- **Training rows:** {training_info.get('training_rows')}",
        f"- **Test rows:** {ev.get('n_test')}",
        f"- **Features:** {ev.get('n_features')}",
        "",
        "## Metrics",
        "",
        "| Metric | Value |",
        "|---|---|",
    ]

    for name, value in ev["metrics"].items():
        lines.append(f"| {name} | {fmt(value)} |")

    if ev.get("train_metrics"):
        lines += ["", "## Training metrics", "", "| Metric | Value |", "|---|---|"]
        for name, value in ev["train_metrics"].items():
            lines.append(f"| {name} | {fmt(value)} |")

    diagnosis = ev.get("diagnosis")

    if diagnosis:
        lines += [
            "", "## Fit diagnosis", "",
            f"**{diagnosis['status']}**: {diagnosis['summary']}",
        ]
        for tip in diagnosis.get("suggestions", []):
            lines.append(f"- {tip}")

    lines += ["", "## Insights", ""]

    for _, text in ev.get("insights", []):
        lines.append(f"- {text}")

    if ev["task_type"] == "Classification":
        lines += ["", "## Per-class results", ""]
        lines.append(ev["per_class"].to_markdown(index=False)
                     if _has_tabulate() else ev["per_class"].to_string(index=False))

    return "\n".join(lines)


def _has_tabulate():

    try:
        import tabulate  # noqa: F401
        return True
    except ImportError:
        return False


def render_downloads(ev, model, training_info, X_test):

    metrics_df = pd.DataFrame(
        [(k, v) for k, v in ev["metrics"].items()],
        columns=["Metric", "Value"])

    predictions = X_test.copy()

    if ev["task_type"] == "Classification":

        predictions.insert(0, "Predicted", ev["y_pred"])
        predictions.insert(0, "Actual", ev["y_test"])
        predictions["Correct"] = predictions["Actual"] == predictions["Predicted"]

        if ev.get("y_score") is not None:
            for i, cls in enumerate(ev["classes"]):
                predictions[f"Score_{cls}"] = ev["y_score"][:, i]

    else:

        df = regression_frame(ev, X_test)
        predictions = predictions.loc[df.index].copy() if set(df.index) <= set(predictions.index) else predictions.iloc[: len(df)].copy()
        predictions.insert(0, "Error", df["Error"].to_numpy())
        predictions.insert(0, "Predicted", df["Predicted"].to_numpy())
        predictions.insert(0, "Actual", df["Actual"].to_numpy())

    c1, c2, c3 = st.columns(3)

    c1.download_button(
        "Download predictions (CSV)",
        predictions.to_csv(index=False).encode("utf-8"),
        "model_predictions.csv", "text/csv")

    c2.download_button(
        "Download metrics (CSV)",
        metrics_df.to_csv(index=False).encode("utf-8"),
        "evaluation_metrics.csv", "text/csv")

    c3.download_button(
        "Download report (Markdown)",
        build_report(ev, training_info).encode("utf-8"),
        "evaluation_report.md", "text/markdown")

    if ev["task_type"] == "Classification":
        st.download_button(
            "Download per-class results (CSV)",
            ev["per_class"].to_csv(index=False).encode("utf-8"),
            "per_class_results.csv", "text/csv")

    st.divider()
    st.markdown("**Trained model**")

    if st.button("Prepare model file (.joblib)", key="prepare_model"):
        try:
            import joblib
            buffer = io.BytesIO()
            joblib.dump(model, buffer)
            st.session_state["model_file_bytes"] = buffer.getvalue()
        except Exception as error:
            st.error(f"Could not save the model: {error}")

    if st.session_state.get("model_file_bytes"):
        st.download_button(
            "Download trained model (.joblib)",
            st.session_state["model_file_bytes"],
            "trained_model.joblib", "application/octet-stream")
        st.caption(
            "Load it later with joblib.load(). The custom cleaning step lives "
            "in modelSelection.py, so that module must be importable."
        )


# ============================================================
# 13. MAIN MODEL EVALUATION
# ============================================================

def ModelEvaluation():

    st.title("📊 Model Evaluation")

    st.write(
        "A complete evaluation of your trained model on unseen test data: "
        "metrics, charts, diagnostics and error analysis."
    )

    st.markdown("""
    <style>
    div[data-testid="stMetric"] {
        background-color: #ffe4ec;
        border: 1px solid #d81b60;
        padding: 12px;
        border-radius: 12px;
    }
    div[data-testid="stMetric"] label,
    div[data-testid="stMetric"] [data-testid="stMetricValue"] {
        color: #880e4f;
        font-weight: bold;
    }
    </style>
    """, unsafe_allow_html=True)

    model = st.session_state.get("trained_model")
    training_info = st.session_state.get("training_results")

    if model is None or training_info is None:
        st.warning(
            "No trained model found. "
            "Please complete Model Selection and Model Training first."
        )
        return

    # ---------------- Trained model ----------------

    st.subheader("Trained Model")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Model", training_info["model_name"])
    c2.metric("Task", training_info["task_type"])
    c3.metric("Training Rows", training_info["training_rows"])
    c4.metric("Target", str(training_info.get("target")))

    # ---------------- Test data ----------------

    try:
        X_test, y_test = get_test_data()
    except Exception as error:
        st.error(str(error))
        return

    st.subheader("Test Data Information")

    c1, c2, c3 = st.columns(3)

    c1.metric("Test Rows", len(X_test))
    c2.metric("Features", X_test.shape[1])
    c3.metric("Unseen by model", "Yes")

    if training_info["task_type"] == "Classification":
        distribution = y_test.value_counts().rename_axis("Class").reset_index(name="Rows")
        with st.expander("Test set class distribution"):
            st.dataframe(distribution, use_container_width=True, hide_index=True)

    # ---------------- Run ----------------

    if st.button("Evaluate Model", type="primary", use_container_width=True):

        with st.spinner("Evaluating the model..."):

            try:
                st.session_state["evaluation_results"] = run_evaluation(
                    model, training_info, X_test, y_test)

                st.session_state.pop("evaluation_importance", None)
                st.session_state.pop("evaluation_learning_curve", None)

                st.success("Evaluation completed successfully!")

            except Exception as error:
                st.error(f"Evaluation failed: {error}")
                return

    ev = st.session_state.get("evaluation_results")

    if not ev:
        st.info("Click Evaluate Model to calculate all metrics and charts.")
        return

    st.divider()

    is_classification = ev["task_type"] == "Classification"

    if is_classification:
        tab_names = [
            "Overview", "Confusion Matrix", "Per-Class", "ROC & PR Curves",
            "Probabilities", "Threshold", "Errors", "Feature Importance",
            "Downloads",
        ]
    else:
        tab_names = [
            "Overview", "Fit", "Residuals", "Error Segments",
            "Worst Predictions", "Feature Importance", "Downloads",
        ]

    tabs = dict(zip(tab_names, st.tabs(tab_names)))

    with tabs["Overview"]:
        render_overview(model, ev, training_info)

    if is_classification:

        with tabs["Confusion Matrix"]:
            render_confusion_matrix(ev)

        with tabs["Per-Class"]:
            render_per_class(ev)

        with tabs["ROC & PR Curves"]:
            render_roc_pr(ev)

        with tabs["Probabilities"]:
            render_probabilities(ev)

        with tabs["Threshold"]:
            render_threshold(ev)

        with tabs["Errors"]:
            render_errors(ev, X_test)

    else:

        df = regression_frame(ev, X_test)

        with tabs["Fit"]:
            render_regression_fit(ev, df)

        with tabs["Residuals"]:
            render_residuals(ev, df)

        with tabs["Error Segments"]:
            render_regression_segments(ev, df)

        with tabs["Worst Predictions"]:
            render_worst(ev, df, X_test)

    with tabs["Feature Importance"]:
        render_importance(model, X_test, y_test, ev["task_type"])

    with tabs["Downloads"]:
        render_downloads(ev, model, training_info, X_test)

    # ---------------- Reset ----------------

    st.divider()

    if st.button("Clear Evaluation Results"):

        for key in [
            "evaluation_results", "evaluation_importance",
            "evaluation_importance_scoring", "model_file_bytes",
            "evaluation_learning_curve",
        ]:
            st.session_state.pop(key, None)

        st.rerun()