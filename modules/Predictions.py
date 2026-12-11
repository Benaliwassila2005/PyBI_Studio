# ============================================================
# PYBI STUDIO - PREDICTIONS
# File: modules/predictions.py
# ============================================================
#
# Use the trained model to predict NEW data.
#
#   Tab 1  Single prediction : fill a form, get one prediction
#   Tab 2  Batch prediction  : upload a file, predict every row
#   Tab 3  What-if analysis  : change one input, see the effect
#   Tab 4  History           : every prediction made in this session
#
# The trained model is a full pipeline (cleaning + preprocessing +
# model), so it accepts RAW columns: no manual preprocessing needed.
# ============================================================

import io
import json
from datetime import datetime

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


PINK = ["#880e4f", "#d81b60", "#f48fb1", "#ad1457", "#ec407a", "#f8bbd0"]


# ============================================================
# 1. SMALL HELPERS
# ============================================================

def show(fig, key):
    """Display a Plotly chart with the app theme."""
    fig.update_layout(template="plotly_white", margin=dict(l=20, r=20, t=60, b=20))
    st.plotly_chart(fig, use_container_width=True, key=key)


def read_uploaded_file(file):
    """Read a CSV or Excel file into a DataFrame."""

    name = file.name.lower()

    if name.endswith(".csv"):
        try:
            return pd.read_csv(file, sep=None, engine="python")
        except UnicodeDecodeError:
            file.seek(0)
            return pd.read_csv(file, sep=None, engine="python", encoding="latin-1")

    return pd.read_excel(file)


def to_excel_bytes(df):
    """Return the DataFrame as an .xlsx file (None if no Excel engine)."""

    try:
        buffer = io.BytesIO()
        df.to_excel(buffer, index=False)
        return buffer.getvalue()
    except Exception:
        return None


def get_scores(model, X):
    """
    Return (scores, kind, classes).
    kind = 'probability', 'decision' or None.
    """

    classes = list(getattr(model, "classes_", []))

    if not classes:
        return None, None, []

    if hasattr(model, "predict_proba"):
        try:
            proba = np.asarray(model.predict_proba(X))
            if proba.shape[1] == len(classes):
                return proba, "probability", classes
        except Exception:
            pass

    if hasattr(model, "decision_function"):
        try:
            decision = np.asarray(model.decision_function(X))
            if decision.ndim == 1:
                decision = np.column_stack([-decision, decision])
            if decision.shape[1] == len(classes):
                return decision, "decision", classes
        except Exception:
            pass

    return None, None, classes


def get_error_spread():
    """
    Typical size of the model error on the test set (regression).
    Used to draw an approximate 95% prediction range.
    """

    evaluation = st.session_state.get("evaluation_results")

    if not evaluation or evaluation.get("task_type") != "Regression":
        return None

    errors = np.asarray(evaluation["y_pred"]) - np.asarray(evaluation["y_test"])

    return float(1.96 * np.std(errors))


# ============================================================
# 2. THE CORE FUNCTION: PREDICT A TABLE OF ROWS
# ============================================================

def make_predictions(model, X, task, features):
    """
    Predict every row of X.
    Returns a DataFrame: prediction columns first, then the inputs.
    """

    X = X[features].copy()

    out = pd.DataFrame(index=X.index)

    if task == "Classification":

        out["Prediction"] = model.predict(X)

        scores, kind, classes = get_scores(model, X)

        if scores is not None:

            if kind == "probability":
                out["Confidence"] = scores.max(axis=1)

            prefix = "P" if kind == "probability" else "Score"

            for i, cls in enumerate(classes):
                out[f"{prefix}({cls})"] = scores[:, i]

    else:

        values = np.asarray(model.predict(X), dtype=float).ravel()

        out["Prediction"] = values

        spread = get_error_spread()

        if spread is not None:
            out["Lower (95%)"] = values - spread
            out["Upper (95%)"] = values + spread

    return out.join(X)


def add_history(kind, rows, summary, details=""):
    """Save a prediction event so it appears in History and Reports."""

    history = st.session_state.setdefault("prediction_history", [])

    history.append({
        "Time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "Type": kind,
        "Rows": rows,
        "Summary": summary,
        "Details": details,
    })


# ============================================================
# 3. SINGLE PREDICTION: AUTOMATIC FORM
# ============================================================

def input_widget(column, series):
    """Create the right input widget for a column. Returns its value."""

    key = f"pred_input_{column}"
    clean = series.dropna()

    # ---- Boolean
    if pd.api.types.is_bool_dtype(series):
        default = bool(clean.mode().iloc[0]) if len(clean) else True
        return st.selectbox(column, [True, False],
                            index=0 if default else 1, key=key)

    # ---- Date
    if pd.api.types.is_datetime64_any_dtype(series):
        default = pd.Timestamp(clean.median()).date() if len(clean) else datetime.today().date()
        return pd.Timestamp(st.date_input(column, value=default, key=key))

    # ---- Number
    if pd.api.types.is_numeric_dtype(series):

        low = float(clean.min()) if len(clean) else 0.0
        high = float(clean.max()) if len(clean) else 1.0
        median = float(clean.median()) if len(clean) else 0.0
        help_text = f"Training range: {low:g} to {high:g}"

        if pd.api.types.is_integer_dtype(series):
            return st.number_input(column, value=int(round(median)), step=1,
                                   key=key, help=help_text)

        span = high - low
        step = 10 ** np.floor(np.log10(span / 1000)) if span > 0 else 0.01
        return st.number_input(column, value=median, step=float(step),
                               key=key, help=help_text)

    # ---- Text / category
    text = clean.astype(str)
    default = text.mode().iloc[0] if len(text) else ""

    if text.nunique() <= 50:
        options = sorted(text.unique().tolist()) + ["(missing)"]
        choice = st.selectbox(column, options,
                              index=options.index(default) if default in options else 0,
                              key=key)
        return np.nan if choice == "(missing)" else choice

    return st.text_input(column, value=default, key=key)


def load_random_example(features, reference):
    """Button callback: fill the form with a random training row."""

    row = reference.sample(1).iloc[0]

    for column in features:

        value = row[column]

        if pd.isna(value):
            continue

        key = f"pred_input_{column}"
        series = reference[column]

        if pd.api.types.is_datetime64_any_dtype(series):
            st.session_state[key] = pd.Timestamp(value).date()
        elif pd.api.types.is_bool_dtype(series):
            st.session_state[key] = bool(value)
        elif pd.api.types.is_integer_dtype(series):
            st.session_state[key] = int(value)
        elif pd.api.types.is_numeric_dtype(series):
            st.session_state[key] = float(value)
        else:
            st.session_state[key] = str(value)


def show_single_result(result, task, reference_target):
    """Display the saved result of a single prediction."""

    row = result.iloc[0]

    st.divider()
    st.subheader("Result")

    if task == "Classification":

        c1, c2 = st.columns(2)
        c1.metric("Predicted class", str(row["Prediction"]))

        if "Confidence" in result.columns:
            c2.metric("Confidence", f"{row['Confidence']:.1%}")

        score_columns = [c for c in result.columns
                         if c.startswith("P(") or c.startswith("Score(")]

        if score_columns:
            scores = pd.DataFrame({
                "Class": [c[c.index("(") + 1:-1] for c in score_columns],
                "Value": [row[c] for c in score_columns],
            }).sort_values("Value")

            fig = px.bar(scores, x="Value", y="Class", orientation="h",
                         title="Probability of each class" if score_columns[0].startswith("P(")
                         else "Model score of each class",
                         color_discrete_sequence=[PINK[1]])
            show(fig, "single_scores")

            if "Confidence" in result.columns and row["Confidence"] < 0.6:
                st.warning("Low confidence: the model is unsure about this "
                           "case. Treat the prediction with care.")

    else:

        c1, c2, c3 = st.columns(3)
        c1.metric("Predicted value", f"{row['Prediction']:,.4g}")

        if "Lower (95%)" in result.columns:
            c2.metric("Lower (≈95%)", f"{row['Lower (95%)']:,.4g}")
            c3.metric("Upper (≈95%)", f"{row['Upper (95%)']:,.4g}")
            st.caption("The range is approximate and based on the model's "
                       "errors on the test set.")

        if reference_target is not None:
            fig = px.histogram(reference_target, nbins=30,
                               title="Where this prediction sits among training values",
                               color_discrete_sequence=[PINK[2]])
            fig.add_vline(x=row["Prediction"], line_color=PINK[0], line_width=3,
                          annotation_text="Prediction")
            fig.update_layout(showlegend=False, xaxis_title="Target value")
            show(fig, "single_context")


def single_tab(model, info, reference, target_values):

    task, features = info["task_type"], info["features"]

    if reference is None:
        st.info("The training data is needed to build the input form. "
                "Run Data Splitting again, or use the Batch tab.")
        return

    st.write("Enter the values of a new case. Defaults are typical values "
             "from the training data.")

    st.button("🎲 Load a random training example",
              on_click=load_random_example, args=(features, reference))

    # Build the form (3 columns).
    values = {}
    columns = st.columns(3)

    for i, feature in enumerate(features):
        with columns[i % 3]:
            values[feature] = input_widget(feature, reference[feature])

    # Remember the inputs for the What-if tab.
    st.session_state["pred_base_row"] = values

    if st.button("Predict", type="primary", use_container_width=True, key="single_go"):

        try:
            row = pd.DataFrame([values])
            result = make_predictions(model, row, task, features)

            st.session_state["single_result"] = result

            add_history(
                "Single", 1, str(result.iloc[0]["Prediction"]),
                json.dumps({k: str(v) for k, v in values.items()}))

        except Exception as error:
            st.error(f"Prediction failed: {error}")

    if "single_result" in st.session_state:
        show_single_result(st.session_state["single_result"], task, target_values)


# ============================================================
# 4. BATCH PREDICTION
# ============================================================

def batch_tab(model, info, split):

    task, features = info["task_type"], info["features"]
    target = info.get("target")

    st.write("Predict many rows at once. The file must contain these "
             "columns (extra columns are kept but ignored):")
    st.code(", ".join(features))

    # ---- Choose the data source
    sources = ["Upload a file (CSV / Excel)"]

    if st.session_state.get("dataset"):
        sources.append("Use an uploaded dataset")

    if split and split.get("X_test") is not None:
        sources.append("Use the test set")

    source = st.radio("Data source", sources, horizontal=True, key="batch_source")

    data = None

    if source.startswith("Upload"):
        file = st.file_uploader("Choose a file", type=["csv", "xlsx", "xls"],
                                key="batch_file")
        if file is not None:
            try:
                data = read_uploaded_file(file)
            except Exception as error:
                st.error(f"Could not read the file: {error}")

    elif source.startswith("Use an uploaded"):
        datasets = st.session_state["dataset"]
        index = st.selectbox("Dataset", range(len(datasets)),
                             format_func=lambda i: datasets[i]["filename"],
                             key="batch_dataset")
        data = datasets[index]["data"].copy()

    else:
        data = pd.DataFrame(split["X_test"]).copy()
        if split.get("y_test") is not None and target:
            data[target] = pd.Series(split["y_test"]).to_numpy()

    if data is None:
        return

    st.write(f"**{len(data):,} rows**, {data.shape[1]} columns")
    st.dataframe(data.head(5), use_container_width=True)

    # ---- Check columns
    missing = [c for c in features if c not in data.columns]

    if missing:
        st.error(f"These required columns are missing: {missing}")
        return

    if st.button("Run batch prediction", type="primary",
                 use_container_width=True, key="batch_go"):

        with st.spinner("Predicting..."):
            try:
                result = make_predictions(model, data, task, features)

                # Keep the actual target (if the file has it) for comparison.
                if target and target in data.columns:
                    result["Actual"] = data[target].to_numpy()

                st.session_state["batch_result"] = result
                st.session_state["last_batch_predictions"] = result.head(5000)

                add_history("Batch", len(result),
                            f"{len(result)} rows predicted ({source})")

            except Exception as error:
                st.error(f"Prediction failed: {error}")
                return

    result = st.session_state.get("batch_result")

    if result is None:
        return

    show_batch_result(result, task, target)


def show_batch_result(result, task, target):

    st.divider()
    st.subheader("Batch Results")

    c1, c2, c3 = st.columns(3)
    c1.metric("Rows predicted", f"{len(result):,}")

    # ---------- Classification
    if task == "Classification":

        c2.metric("Different classes predicted", result["Prediction"].nunique())

        if "Confidence" in result.columns:
            c3.metric("Average confidence", f"{result['Confidence'].mean():.1%}")

        counts = result["Prediction"].astype(str).value_counts().reset_index()
        counts.columns = ["Class", "Rows"]

        fig = px.bar(counts, x="Class", y="Rows", title="Predicted class distribution",
                     color_discrete_sequence=[PINK[1]])
        show(fig, "batch_dist")

        if "Confidence" in result.columns:
            threshold = st.slider("Flag rows with confidence below", 0.0, 1.0, 0.6, 0.05,
                                  key="batch_conf")
            weak = result[result["Confidence"] < threshold]
            st.write(f"**{len(weak)} rows** need a review "
                     f"({len(weak) / len(result):.1%}).")
            if len(weak):
                st.dataframe(weak.sort_values("Confidence").head(200),
                             use_container_width=True)

    # ---------- Regression
    else:

        c2.metric("Average prediction", f"{result['Prediction'].mean():,.4g}")
        c3.metric("Min to max", f"{result['Prediction'].min():,.3g} to "
                                f"{result['Prediction'].max():,.3g}")

        fig = px.histogram(result, x="Prediction", nbins=30,
                           title="Distribution of predictions",
                           color_discrete_sequence=[PINK[1]])
        show(fig, "batch_hist")

    # ---------- Compare with the real values if available
    if "Actual" in result.columns:
        show_comparison(result, task)

    st.subheader("Predictions")
    st.dataframe(result.head(500), use_container_width=True)

    d1, d2 = st.columns(2)

    d1.download_button("Download predictions (CSV)",
                       result.to_csv(index=False).encode("utf-8"),
                       "predictions.csv", "text/csv")

    excel = to_excel_bytes(result)

    if excel:
        d2.download_button("Download predictions (Excel)", excel, "predictions.xlsx",
                           "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")


def show_comparison(result, task):
    """The file contained the real target: show how good the model was."""

    st.subheader("Comparison with actual values")

    valid = result.dropna(subset=["Actual"])

    if valid.empty:
        return

    if task == "Classification":
        accuracy = (valid["Actual"].astype(str) == valid["Prediction"].astype(str)).mean()
        st.metric("Accuracy on this file", f"{accuracy:.1%}")
    else:
        actual = pd.to_numeric(valid["Actual"], errors="coerce")
        error = valid["Prediction"] - actual
        c1, c2, c3 = st.columns(3)
        c1.metric("MAE", f"{error.abs().mean():,.4g}")
        c2.metric("RMSE", f"{np.sqrt((error ** 2).mean()):,.4g}")
        ss_res, ss_tot = (error ** 2).sum(), ((actual - actual.mean()) ** 2).sum()
        c3.metric("R²", f"{1 - ss_res / ss_tot:.3f}" if ss_tot else "N/A")

        fig = px.scatter(x=actual, y=valid["Prediction"], opacity=0.6,
                         labels={"x": "Actual", "y": "Predicted"},
                         title="Actual vs Predicted",
                         color_discrete_sequence=[PINK[1]])
        low, high = min(actual.min(), valid["Prediction"].min()), max(actual.max(), valid["Prediction"].max())
        fig.add_trace(go.Scatter(x=[low, high], y=[low, high], mode="lines",
                                 line=dict(color="grey", dash="dash"), name="Perfect"))
        show(fig, "batch_avp")


# ============================================================
# 5. WHAT-IF ANALYSIS
# ============================================================

def whatif_tab(model, info, reference):

    task, features = info["task_type"], info["features"]
    base = st.session_state.get("pred_base_row")

    if reference is None or base is None:
        st.info("Open the Single prediction tab first so a base case exists.")
        return

    st.write("Change ONE input and keep all the others as in the Single "
             "prediction form. See how the prediction reacts.")

    feature = st.selectbox("Input to vary", features, key="whatif_feature")
    series = reference[feature].dropna()

    # ---- Values to try
    if pd.api.types.is_datetime64_any_dtype(series):
        grid = list(pd.date_range(series.min(), series.max(), periods=25))
    elif pd.api.types.is_bool_dtype(series):
        grid = [True, False]
    elif pd.api.types.is_numeric_dtype(series):
        grid = np.linspace(series.min(), series.max(), 30)
        if pd.api.types.is_integer_dtype(series):
            grid = np.unique(np.round(grid).astype(int))
    else:
        grid = series.astype(str).value_counts().head(25).index.tolist()

    rows = []
    for value in grid:
        row = dict(base)
        row[feature] = value
        rows.append(row)

    try:
        result = make_predictions(model, pd.DataFrame(rows), task, features)
    except Exception as error:
        st.error(f"What-if analysis failed: {error}")
        return

    plot = pd.DataFrame({feature: [str(v) if not isinstance(v, (int, float, np.number, pd.Timestamp)) else v
                                   for v in grid]})

    # ---- Choose what to plot
    if task == "Classification":

        probability_columns = [c for c in result.columns if c.startswith("P(")]

        if probability_columns:
            tracked = st.selectbox("Class to track", probability_columns, key="whatif_class")
            plot["Value"] = result[tracked].to_numpy()
            y_title = f"Probability {tracked[1:]}"
        else:
            codes = pd.factorize(result["Prediction"])[0]
            plot["Value"] = codes
            y_title = "Predicted class (code)"
            st.caption("This model has no probabilities; showing predicted class codes.")

    else:
        plot["Value"] = result["Prediction"].to_numpy()
        y_title = "Predicted value"

    # ---- Chart
    if pd.api.types.is_numeric_dtype(series) or pd.api.types.is_datetime64_any_dtype(series):
        fig = px.line(plot, x=feature, y="Value", markers=True,
                      color_discrete_sequence=[PINK[1]])
        if base.get(feature) is not None and pd.notna(base.get(feature)):
            fig.add_vline(x=base[feature], line_dash="dash", line_color="grey",
                          annotation_text="Current value")
    else:
        fig = px.bar(plot, x=feature, y="Value", color_discrete_sequence=[PINK[1]])

    fig.update_layout(title=f"Effect of '{feature}' on the prediction",
                      yaxis_title=y_title)
    show(fig, "whatif_chart")

    st.dataframe(result[["Prediction"] + [c for c in result.columns if c.startswith("P(")][:6]
                        + [feature]].head(50), use_container_width=True)


# ============================================================
# 6. HISTORY
# ============================================================

def history_tab():

    history = st.session_state.get("prediction_history", [])

    if not history:
        st.info("No predictions yet in this session.")
        return

    table = pd.DataFrame(history)

    c1, c2, c3 = st.columns(3)
    c1.metric("Prediction runs", len(table))
    c2.metric("Rows predicted", int(table["Rows"].sum()))
    c3.metric("Single predictions", int((table["Type"] == "Single").sum()))

    st.dataframe(table.iloc[::-1], use_container_width=True, hide_index=True)

    st.download_button("Download history (CSV)",
                       table.to_csv(index=False).encode("utf-8"),
                       "prediction_history.csv", "text/csv")

    if st.button("Clear history"):
        for key in ["prediction_history", "single_result", "batch_result",
                    "last_batch_predictions"]:
            st.session_state.pop(key, None)
        st.rerun()


# ============================================================
# 7. MAIN PAGE
# ============================================================

def Predictions():

    st.title(" Predictions")

    st.write("Use your trained model to predict new data: one case at a "
             "time, a whole file, or explore what-if scenarios.")

    st.markdown("""
    <style>
    div[data-testid="stMetric"] {
        background-color: #ffe4ec; border: 1px solid #d81b60;
        padding: 12px; border-radius: 12px;
    }
    div[data-testid="stMetric"] label,
    div[data-testid="stMetric"] [data-testid="stMetricValue"] {
        color: #880e4f; font-weight: bold;
    }
    </style>
    """, unsafe_allow_html=True)

    model = st.session_state.get("trained_model")
    info = st.session_state.get("training_results")

    if model is None or info is None:
        st.warning("No trained model found. Please complete Model Selection "
                   "and Model Training first.")
        return

    split = st.session_state.get("split_data")

    # Reference data = training rows (used for form defaults and ranges).
    reference, target_values = None, None

    if split and split.get("X_train") is not None:
        reference = pd.DataFrame(split["X_train"])
        reference = reference[[c for c in info["features"] if c in reference.columns]]
        if split.get("y_train") is not None and info["task_type"] == "Regression":
            target_values = pd.to_numeric(pd.Series(split["y_train"]), errors="coerce").dropna()

    c1, c2, c3 = st.columns(3)
    c1.metric("Model", info["model_name"])
    c2.metric("Task", info["task_type"])
    c3.metric("Target", str(info.get("target")))

    tabs = st.tabs(["Single prediction", "Batch prediction", "What-if analysis", "History"])

    with tabs[0]:
        single_tab(model, info, reference, target_values)

    with tabs[1]:
        batch_tab(model, info, split)

    with tabs[2]:
        whatif_tab(model, info, reference)

    with tabs[3]:
        history_tab()