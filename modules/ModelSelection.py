# ============================================================
# PYBI STUDIO - MODEL SELECTION
# File: modules/modelSelection.py
# ============================================================
#
# MAIN IDEA:
# 1. Choose a dataset (or use the Data Splitting training set).
# 2. Choose a Machine Learning category.
# 3. Select algorithms.
# 4. Compare supervised models using Cross-Validation.
# 5. Identify the best model.
# 6. Save the selected model for Model Training.
#
# IMPORTANT:
# - Supervised model selection uses training data only.
# - The test set must remain unseen until Model Evaluation.
# - Cleaning + preprocessing are fitted separately inside each CV
#   fold (they are part of the pipeline), so there is no leakage.
# - The saved pipeline accepts RAW feature columns (X_train / X_test
#   exactly as produced by Data Splitting), so Model Training and
#   Model Evaluation do not need to repeat any preprocessing.
# ============================================================

import importlib.util
import warnings

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, StandardScaler

from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)

# Modules are imported (not individual classes) so that a class removed
# or renamed in a future scikit-learn version cannot crash the whole page.
import sklearn.cluster as skcluster
import sklearn.cross_decomposition as skpls
import sklearn.covariance as skcov
import sklearn.decomposition as skdecomp
import sklearn.discriminant_analysis as skda
import sklearn.dummy as skdummy
import sklearn.ensemble as skens
import sklearn.kernel_ridge as skkr
import sklearn.linear_model as sklin
import sklearn.manifold as skmanifold
import sklearn.mixture as skmix
import sklearn.naive_bayes as sknb
import sklearn.neighbors as skneigh
import sklearn.neural_network as sknn
import sklearn.svm as sksvm
import sklearn.tree as sktree


# Models that cannot accept negative inputs (StandardScaler creates them).
NON_NEGATIVE_MODELS = {
    "Multinomial Naive Bayes",
    "Complement Naive Bayes",
}


# ============================================================
# 1. OPTIONAL LIBRARIES
# ============================================================

def optional_model_status():

    libraries = {
        "XGBoost": "xgboost",
        "LightGBM": "lightgbm",
        "CatBoost": "catboost",
        "UMAP": "umap",
        "HDBSCAN": "hdbscan",
    }

    return {
        name: importlib.util.find_spec(package) is not None
        for name, package in libraries.items()
    }


def _build(factories):
    """Create every model whose class exists in this environment."""

    models = {}

    for name, factory in factories.items():
        try:
            models[name] = factory()
        except Exception:
            # Missing optional package or class removed in this version.
            pass

    return models


# ============================================================
# 2. FEATURE CLEANING + PREPROCESSING
# ============================================================

class FeatureCleaner(BaseEstimator, TransformerMixin):
    """
    Turns any raw DataFrame into clean numeric + categorical columns.

    It learns the column types during fit() (training folds only) and
    applies exactly the same rules during transform(). It handles:
      - datetime columns        -> year, month, day, weekday, timestamp
      - boolean / timedelta     -> numbers
      - text that looks numeric -> numbers
      - high-cardinality text   -> dropped (IDs, names, free text)
      - empty columns           -> dropped
      - mixed types / pd.NA     -> consistent strings / NaN
    """

    def __init__(self, max_categories=50):
        self.max_categories = max_categories

    def fit(self, X, y=None):

        X = pd.DataFrame(X)

        self.input_columns_ = list(X.columns)
        self.numeric_cols_ = []
        self.datetime_cols_ = []
        self.categorical_cols_ = []
        self.dropped_cols_ = []

        for col in X.columns:

            s = X[col]

            if s.notna().sum() == 0:
                self.dropped_cols_.append(col)

            elif pd.api.types.is_bool_dtype(s):
                self.numeric_cols_.append(col)

            elif pd.api.types.is_datetime64_any_dtype(s):
                self.datetime_cols_.append(col)

            elif pd.api.types.is_timedelta64_dtype(s):
                self.numeric_cols_.append(col)

            elif pd.api.types.is_numeric_dtype(s):
                self.numeric_cols_.append(col)

            else:
                non_null = s.dropna()

                converted = pd.to_numeric(non_null, errors="coerce")

                if converted.notna().mean() >= 0.95:
                    # Text that is really numbers, e.g. "12", "3.5".
                    self.numeric_cols_.append(col)

                elif non_null.astype(str).nunique() > self.max_categories:
                    self.dropped_cols_.append(col)

                else:
                    self.categorical_cols_.append(col)

        if not (
            self.numeric_cols_
            or self.datetime_cols_
            or self.categorical_cols_
        ):
            raise ValueError(
                "No usable feature columns remain after cleaning. "
                "All columns were empty or had too many unique text values "
                "(IDs, names, free text)."
            )

        return self

    @staticmethod
    def _as_number(s):

        if pd.api.types.is_bool_dtype(s):
            return s.astype("float64")

        if pd.api.types.is_timedelta64_dtype(s):
            return s.dt.total_seconds().astype("float64")

        return pd.to_numeric(s, errors="coerce").astype("float64")

    def transform(self, X):

        X = pd.DataFrame(X)

        def get(col):
            if col in X.columns:
                return X[col]
            return pd.Series(np.nan, index=X.index)

        out = {}

        for col in self.numeric_cols_:
            out[str(col)] = self._as_number(get(col))

        for col in self.datetime_cols_:

            s = pd.to_datetime(get(col), errors="coerce")

            try:
                s = s.dt.tz_localize(None)
            except (TypeError, AttributeError):
                pass

            out[f"{col}__year"] = s.dt.year.astype("float64")
            out[f"{col}__month"] = s.dt.month.astype("float64")
            out[f"{col}__day"] = s.dt.day.astype("float64")
            out[f"{col}__weekday"] = s.dt.dayofweek.astype("float64")
            out[f"{col}__timestamp"] = (
                (s - pd.Timestamp("1970-01-01")).dt.total_seconds()
            ).astype("float64")

        for col in self.categorical_cols_:

            s = get(col).astype(object)

            out[str(col)] = s.map(
                lambda v: v if pd.isna(v) else str(v)
            ).astype(object)

        return pd.DataFrame(out, index=X.index)


def make_one_hot_encoder():

    # Support both new and old scikit-learn versions.
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def build_pipeline(estimator, model_name):
    """
    Full pipeline:  raw columns -> cleaning -> imputing/scaling/encoding
                    -> model.
    Step names are 'cleaning', 'preprocessing' and 'model'.
    """

    if model_name in NON_NEGATIVE_MODELS:
        scaler = MinMaxScaler(clip=True)
    else:
        scaler = StandardScaler()

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", scaler),
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", make_one_hot_encoder()),
    ])

    preprocessing = ColumnTransformer(
        [
            (
                "numeric",
                numeric_pipeline,
                make_column_selector(dtype_include=np.number),
            ),
            (
                "categorical",
                categorical_pipeline,
                make_column_selector(dtype_exclude=np.number),
            ),
        ],
        remainder="drop",
    )

    return Pipeline([
        ("cleaning", FeatureCleaner()),
        ("preprocessing", preprocessing),
        ("model", clone(estimator)),
    ])


# ============================================================
# 3. CLASSIFICATION MODEL LIBRARY
# ============================================================

def classification_registry(seed):

    def xgb():
        from xgboost import XGBClassifier
        return XGBClassifier(
            n_estimators=150, random_state=seed,
            eval_metric="logloss", verbosity=0, n_jobs=1
        )

    def lgbm():
        from lightgbm import LGBMClassifier
        return LGBMClassifier(
            n_estimators=150, random_state=seed, verbosity=-1, n_jobs=1
        )

    def cat():
        from catboost import CatBoostClassifier
        return CatBoostClassifier(
            iterations=150, verbose=False, random_seed=seed, thread_count=1
        )

    return _build({

        "Dummy Classifier": lambda: skdummy.DummyClassifier(
            strategy="most_frequent"),

        "Logistic Regression": lambda: sklin.LogisticRegression(
            max_iter=2000),
        "Ridge Classifier": lambda: sklin.RidgeClassifier(),
        "SGD Classifier": lambda: sklin.SGDClassifier(random_state=seed),
        "Perceptron": lambda: sklin.Perceptron(random_state=seed),
        "Passive Aggressive Classifier":
            lambda: sklin.PassiveAggressiveClassifier(random_state=seed),

        "Linear Discriminant Analysis":
            lambda: skda.LinearDiscriminantAnalysis(),
        "Quadratic Discriminant Analysis":
            lambda: skda.QuadraticDiscriminantAnalysis(),

        "K-Nearest Neighbors": lambda: skneigh.KNeighborsClassifier(),
        "Radius Neighbors": lambda: skneigh.RadiusNeighborsClassifier(
            outlier_label="most_frequent"),
        "Nearest Centroid": lambda: skneigh.NearestCentroid(),

        "Support Vector Classifier (RBF)": lambda: sksvm.SVC(),
        "Linear SVC": lambda: sksvm.LinearSVC(random_state=seed),
        "Nu-SVC": lambda: sksvm.NuSVC(),

        "Gaussian Naive Bayes": lambda: sknb.GaussianNB(),
        "Multinomial Naive Bayes": lambda: sknb.MultinomialNB(),
        "Bernoulli Naive Bayes": lambda: sknb.BernoulliNB(),
        "Complement Naive Bayes": lambda: sknb.ComplementNB(),

        "Decision Tree": lambda: sktree.DecisionTreeClassifier(
            random_state=seed),

        "Random Forest": lambda: skens.RandomForestClassifier(
            n_estimators=150, random_state=seed, n_jobs=1),
        "Extra Trees": lambda: skens.ExtraTreesClassifier(
            n_estimators=150, random_state=seed, n_jobs=1),
        "Bagging": lambda: skens.BaggingClassifier(
            random_state=seed, n_jobs=1),
        "AdaBoost": lambda: skens.AdaBoostClassifier(random_state=seed),
        "Gradient Boosting": lambda: skens.GradientBoostingClassifier(
            random_state=seed),
        "Hist Gradient Boosting": lambda: skens.HistGradientBoostingClassifier(
            random_state=seed),

        "MLP Neural Network": lambda: sknn.MLPClassifier(
            max_iter=500, random_state=seed),

        "XGBoost": xgb,
        "LightGBM": lgbm,
        "CatBoost": cat,
    })


# ============================================================
# 4. REGRESSION MODEL LIBRARY
# ============================================================

def regression_registry(seed):

    def xgb():
        from xgboost import XGBRegressor
        return XGBRegressor(
            n_estimators=150, random_state=seed, verbosity=0, n_jobs=1
        )

    def lgbm():
        from lightgbm import LGBMRegressor
        return LGBMRegressor(
            n_estimators=150, random_state=seed, verbosity=-1, n_jobs=1
        )

    def cat():
        from catboost import CatBoostRegressor
        return CatBoostRegressor(
            iterations=150, verbose=False, random_seed=seed, thread_count=1
        )

    return _build({

        "Dummy Regressor": lambda: skdummy.DummyRegressor(strategy="mean"),

        "Linear Regression": lambda: sklin.LinearRegression(),
        "Ridge": lambda: sklin.Ridge(),
        "Lasso": lambda: sklin.Lasso(),
        "Elastic Net": lambda: sklin.ElasticNet(),
        "LARS": lambda: sklin.Lars(),
        "Lasso LARS": lambda: sklin.LassoLars(),
        "Orthogonal Matching Pursuit":
            lambda: sklin.OrthogonalMatchingPursuit(),
        "Bayesian Ridge": lambda: sklin.BayesianRidge(),
        "ARD Regression": lambda: sklin.ARDRegression(),

        "Huber Regressor": lambda: sklin.HuberRegressor(),
        "RANSAC Regressor": lambda: sklin.RANSACRegressor(
            random_state=seed),
        "Theil-Sen Regressor": lambda: sklin.TheilSenRegressor(),

        "Poisson Regressor": lambda: sklin.PoissonRegressor(),
        "Gamma Regressor": lambda: sklin.GammaRegressor(),
        "Tweedie Regressor": lambda: sklin.TweedieRegressor(),

        "SGD Regressor": lambda: sklin.SGDRegressor(random_state=seed),
        "Passive Aggressive Regressor":
            lambda: sklin.PassiveAggressiveRegressor(random_state=seed),

        "K-Nearest Neighbors": lambda: skneigh.KNeighborsRegressor(),
        "Radius Neighbors": lambda: skneigh.RadiusNeighborsRegressor(),

        "Linear SVR": lambda: sksvm.LinearSVR(random_state=seed),
        "SVR": lambda: sksvm.SVR(),
        "Nu-SVR": lambda: sksvm.NuSVR(),

        "Decision Tree": lambda: sktree.DecisionTreeRegressor(
            random_state=seed),

        "Random Forest": lambda: skens.RandomForestRegressor(
            n_estimators=150, random_state=seed, n_jobs=1),
        "Extra Trees": lambda: skens.ExtraTreesRegressor(
            n_estimators=150, random_state=seed, n_jobs=1),
        "Bagging": lambda: skens.BaggingRegressor(
            random_state=seed, n_jobs=1),
        "AdaBoost": lambda: skens.AdaBoostRegressor(random_state=seed),
        "Gradient Boosting": lambda: skens.GradientBoostingRegressor(
            random_state=seed),
        "Hist Gradient Boosting": lambda: skens.HistGradientBoostingRegressor(
            random_state=seed),

        "Kernel Ridge": lambda: skkr.KernelRidge(),
        "PLS Regression": lambda: skpls.PLSRegression(),

        "MLP Neural Network": lambda: sknn.MLPRegressor(
            max_iter=500, random_state=seed),

        "XGBoost": xgb,
        "LightGBM": lgbm,
        "CatBoost": cat,
    })


# ============================================================
# 5. CLUSTERING MODELS
# ============================================================

def clustering_registry(seed):

    return _build({
        "K-Means": lambda: skcluster.KMeans(
            n_clusters=3, random_state=seed, n_init=10),
        "Mini-Batch K-Means": lambda: skcluster.MiniBatchKMeans(
            n_clusters=3, random_state=seed, n_init=10),
        "Agglomerative Clustering": lambda: skcluster.AgglomerativeClustering(
            n_clusters=3),
        "DBSCAN": lambda: skcluster.DBSCAN(),
        "OPTICS": lambda: skcluster.OPTICS(),
        "Mean Shift": lambda: skcluster.MeanShift(),
        "Spectral Clustering": lambda: skcluster.SpectralClustering(
            n_clusters=3, random_state=seed, assign_labels="kmeans"),
        "Affinity Propagation": lambda: skcluster.AffinityPropagation(
            random_state=seed),
        "BIRCH": lambda: skcluster.Birch(n_clusters=3),
        "Gaussian Mixture": lambda: skmix.GaussianMixture(
            n_components=3, random_state=seed),
        "Bayesian Gaussian Mixture": lambda: skmix.BayesianGaussianMixture(
            n_components=3, random_state=seed),
    })


# ============================================================
# 6. ANOMALY DETECTION MODELS
# ============================================================

def anomaly_registry(seed):

    return _build({
        "Isolation Forest": lambda: skens.IsolationForest(
            random_state=seed, contamination="auto"),
        # novelty must be False to use fit_predict().
        "Local Outlier Factor": lambda: skneigh.LocalOutlierFactor(
            novelty=False),
        "One-Class SVM": lambda: sksvm.OneClassSVM(),
        "Elliptic Envelope": lambda: skcov.EllipticEnvelope(
            random_state=seed),
    })


# ============================================================
# 7. DIMENSIONALITY REDUCTION MODELS
# ============================================================

def reduction_registry(seed, n_samples):

    # t-SNE perplexity must be smaller than the number of samples.
    perplexity = min(30, max(1, (n_samples - 1) / 3))

    return _build({
        "PCA": lambda: skdecomp.PCA(n_components=2),
        "Incremental PCA": lambda: skdecomp.IncrementalPCA(n_components=2),
        "Kernel PCA": lambda: skdecomp.KernelPCA(n_components=2),
        "Sparse PCA": lambda: skdecomp.SparsePCA(
            n_components=2, random_state=seed),
        "Truncated SVD": lambda: skdecomp.TruncatedSVD(
            n_components=2, random_state=seed),
        "Factor Analysis": lambda: skdecomp.FactorAnalysis(
            n_components=2, random_state=seed),
        "Fast ICA": lambda: skdecomp.FastICA(
            n_components=2, random_state=seed, max_iter=500),
        "Isomap": lambda: skmanifold.Isomap(n_components=2),
        "Locally Linear Embedding": lambda: skmanifold.LocallyLinearEmbedding(
            n_components=2),
        "Spectral Embedding": lambda: skmanifold.SpectralEmbedding(
            n_components=2, random_state=seed),
        "MDS": lambda: skmanifold.MDS(n_components=2, random_state=seed),
        "t-SNE": lambda: skmanifold.TSNE(
            n_components=2, random_state=seed, init="pca",
            learning_rate="auto", perplexity=perplexity),
    })


# ============================================================
# 8. PREPARE NUMERICAL DATA FOR UNSUPERVISED MODELS
# ============================================================

def prepare_numeric_matrix(X):

    numeric = X.select_dtypes(include=np.number).copy()

    if numeric.shape[1] == 0:
        raise ValueError(
            "This section requires numerical columns. "
            "Encode categorical columns in Feature Engineering first."
        )

    numeric = numeric.replace([np.inf, -np.inf], np.nan)
    numeric = numeric.fillna(numeric.median())
    numeric = numeric.fillna(0)

    scaled = StandardScaler().fit_transform(numeric)

    return pd.DataFrame(scaled, columns=numeric.columns, index=numeric.index)


# ============================================================
# 9. SUPERVISED MODEL COMPARISON
# ============================================================

def run_supervised(X, y, task, chosen, folds, seed, metric):

    # Remove rows with missing target values.
    valid_rows = y.notna()

    X = X.loc[valid_rows].copy()
    y = y.loc[valid_rows].copy()

    if len(X) < 2:
        raise ValueError("Not enough rows to perform cross-validation.")

    if task == "Classification":

        registry = classification_registry(seed)

        class_counts = y.value_counts()

        if class_counts.empty:
            raise ValueError("The target contains no valid classes.")

        min_class_count = int(class_counts.min())

        if min_class_count < 2:
            rare_classes = class_counts[class_counts < 2].to_dict()
            raise ValueError(
                "Stratified cross-validation cannot run because "
                f"these classes have fewer than 2 examples: {rare_classes}. "
                "Add more examples for these classes or review your split."
            )

        actual_folds = min(folds, min_class_count)

        cv = StratifiedKFold(
            n_splits=actual_folds, shuffle=True, random_state=seed
        )

        metric_map = {
            "Accuracy": "accuracy",
            "F1 (weighted)": "f1_weighted",
            "Precision (weighted)": "precision_weighted",
            "Recall (weighted)": "recall_weighted",
        }

    else:

        registry = regression_registry(seed)

        y = pd.to_numeric(y, errors="coerce")

        valid_rows = y.notna()

        X = X.loc[valid_rows].copy()
        y = y.loc[valid_rows].copy()

        if len(X) < 2:
            raise ValueError("Not enough numerical target values.")

        actual_folds = min(folds, len(X))

        cv = KFold(n_splits=actual_folds, shuffle=True, random_state=seed)

        metric_map = {
            "R²": "r2",
            "MAE": "neg_mean_absolute_error",
            "MSE": "neg_mean_squared_error",
            "RMSE": "neg_root_mean_squared_error",
        }

    scoring = metric_map[metric]

    rows = []
    successful_candidates = []

    for name in chosen:

        if name not in registry:
            rows.append({
                "Model": name,
                "Score": np.nan,
                "CV Standard Deviation": np.nan,
                "Successful Folds": 0,
                "Status": "Model is not available in this environment.",
            })
            continue

        estimator = registry[name]

        # Cleaning, preprocessing and model live in ONE pipeline, so
        # everything is re-fitted inside every fold (no leakage).
        pipeline = build_pipeline(estimator, name)

        try:

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")

                # error_score="raise" so the REAL error message is shown
                # instead of a silent NaN and a generic message.
                scores = cross_val_score(
                    pipeline,
                    X,
                    y,
                    cv=cv,
                    scoring=scoring,
                    error_score="raise",
                    n_jobs=1,
                )

            scores = scores[np.isfinite(scores)]

            if len(scores) == 0:
                raise ValueError("All cross-validation scores were invalid.")

            mean_raw = float(np.mean(scores))
            std_raw = float(np.std(scores))

            # sklearn returns negative errors (larger is better).
            display_score = -mean_raw if scoring.startswith("neg_") else mean_raw

            rows.append({
                "Model": name,
                "Score": display_score,
                "CV Standard Deviation": std_raw,
                "Successful Folds": len(scores),
                "Status": "Success",
            })

            successful_candidates.append((name, mean_raw, estimator, pipeline))

        except Exception as exc:

            message = " ".join(str(exc).split())

            rows.append({
                "Model": name,
                "Score": np.nan,
                "CV Standard Deviation": np.nan,
                "Successful Folds": 0,
                "Status": f"{type(exc).__name__}: {message[:300]}",
            })

    # A higher raw sklearn score is always better (also for -MAE, -MSE...).
    best = (
        max(successful_candidates, key=lambda item: item[1])
        if successful_candidates
        else None
    )

    return pd.DataFrame(rows), best, actual_folds


# ============================================================
# 10. MAIN MODEL SELECTION INTERFACE
# ============================================================

def ModelSelection():

    st.title("Model Selection")

    st.write(
        "Explore and compare Machine Learning algorithms "
        "from beginner to advanced levels."
    )

    st.markdown("""
    <style>
    div[data-testid="stMetric"] {
        background-color: #ffe4ec;
        border: 1px solid #d81b60;
        padding: 14px;
        border-radius: 12px;
    }

    div[data-testid="stMetric"] label,
    div[data-testid="stMetric"] [data-testid="stMetricValue"] {
        color: #880e4f;
        font-weight: bold;
    }
    </style>
    """, unsafe_allow_html=True)

    # --------------------------------------------------------
    # DATA SOURCE
    # --------------------------------------------------------

    datasets = st.session_state.get("dataset", [])
    split = st.session_state.get("split_data")

    source_options = []

    if split is not None:
        source_options.append("Use Data Splitting training set")

    if datasets:
        source_options.append("Choose an uploaded dataset")

    if not source_options:
        st.warning("Upload a dataset first or run Data Splitting.")
        return

    source = st.radio("Data source", source_options, horizontal=True)

    dataset_name = None

    # --------------------------------------------------------
    # OPTION 1: TRAINING DATA FROM DATA SPLITTING
    # --------------------------------------------------------

    if source == "Use Data Splitting training set":

        X = split.get("X_train")
        y = split.get("y_train")

        if X is None or y is None:
            st.warning(
                "The saved split does not contain a target. "
                "Use a dataset with a target column for supervised learning."
            )
            return

        X = X.copy()
        y = y.copy()

        target_default = split.get("target")
        dataset_name = split.get("dataset_name")

        st.success(
            "Using the training set from Data Splitting "
            f"(target: {target_default}). The test set is not touched."
        )

    # --------------------------------------------------------
    # OPTION 2: UPLOADED DATASET
    # --------------------------------------------------------

    else:

        selected = st.selectbox(
            "Choose dataset",
            range(len(datasets)),
            format_func=lambda i: datasets[i]["filename"]
        )

        dataset_name = datasets[selected]["filename"]
        df = datasets[selected]["data"].copy()

        if df.empty or df.shape[1] < 1:
            st.warning("The selected dataset is empty.")
            return

        target_choice = st.selectbox(
            "Target column",
            ["None"] + list(df.columns)
        )

        if target_choice == "None":
            X = df.copy()
            y = None
            target_default = None

        else:
            target_default = target_choice

            clean = df.dropna(subset=[target_choice])

            X = clean.drop(columns=[target_choice])
            y = clean[target_choice]

    # --------------------------------------------------------
    # BASIC DATA VALIDATION
    # --------------------------------------------------------

    if X is None or len(X) < 3:
        st.error("At least three feature rows are required.")
        return

    if X.shape[1] == 0:
        st.error(
            "No feature columns are available. "
            "Choose a different target or dataset."
        )
        return

    X = X.dropna(axis=1, how="all")

    if X.shape[1] == 0:
        st.error("All feature columns are empty.")
        return

    # Remove infinite values from numerical columns.
    X = X.replace([np.inf, -np.inf], np.nan)

    # --------------------------------------------------------
    # DATASET INFORMATION
    # --------------------------------------------------------

    c1, c2, c3 = st.columns(3)

    c1.metric("Rows", len(X))
    c2.metric("Features", X.shape[1])
    c3.metric("Target", "Available" if y is not None else "Not required")

    st.caption(
        "Model Selection compares algorithms. "
        "Model Training fits the selected algorithm, "
        "and Model Evaluation tests it on unseen data."
    )

    section = st.selectbox(
        "Choose Machine Learning category",
        [
            "Classification",
            "Regression",
            "Clustering",
            "Anomaly Detection",
            "Dimensionality Reduction",
            "Semi-Supervised Learning",
        ]
    )

    seed = int(
        st.number_input(
            "Random state",
            min_value=0,
            max_value=999999,
            value=42
        )
    )

    st.divider()

    # ========================================================
    # 11. CLASSIFICATION AND REGRESSION
    # ========================================================

    if section in ["Classification", "Regression"]:

        if y is None:
            st.warning(
                "This category requires a target column. "
                "Select a target in the data source settings."
            )
            return

        if y.nunique() < 2:
            st.error("The target must contain at least two different values.")
            return

        if section == "Classification":

            if y.nunique() > 50:
                st.warning(
                    "Your target has many unique values. "
                    "Check whether it is actually a classification target."
                )

            metric = st.selectbox(
                "Evaluation metric",
                [
                    "Accuracy",
                    "F1 (weighted)",
                    "Precision (weighted)",
                    "Recall (weighted)",
                ]
            )

            registry = classification_registry(seed)

        else:

            metric = st.selectbox(
                "Evaluation metric",
                ["R²", "MAE", "MSE", "RMSE"]
            )

            registry = regression_registry(seed)

        level = st.selectbox(
            "Algorithm level",
            ["All levels", "Beginner", "Intermediate", "Advanced"]
        )

        beginner = [
            "Dummy Classifier",
            "Logistic Regression",
            "Decision Tree",
            "K-Nearest Neighbors",
            "Linear Regression",
            "Ridge",
            "Lasso",
            "Dummy Regressor",
        ]

        advanced_terms = [
            "Gradient", "Hist", "XGBoost", "LightGBM", "CatBoost",
            "MLP", "Gaussian Process", "Stacking", "Voting",
            "Bayesian", "ARD",
        ]

        if level == "Beginner":
            names = [n for n in registry if n in beginner]

        elif level == "Advanced":
            names = [
                n for n in registry
                if any(term in n for term in advanced_terms)
            ]

        elif level == "Intermediate":
            names = [
                n for n in registry
                if n not in beginner
                and not any(term in n for term in advanced_terms)
            ]

        else:
            names = list(registry)

        chosen = st.multiselect(
            "Select algorithms to compare",
            names,
            default=names
        )

        folds = st.selectbox(
            "Cross-validation folds",
            [3, 5, 10],
            index=1
        )

        st.info(
            "Cross-validation trains and validates each algorithm "
            "several times using different folds of the training data."
        )

        if section == "Classification":

            st.markdown("**Target class distribution**")

            class_counts = y.value_counts()

            st.dataframe(
                class_counts.rename("Number of examples").to_frame(),
                use_container_width=True
            )

            min_class_count = int(class_counts.min())

            if min_class_count < 2:
                st.error(
                    "At least one class has only one example. "
                    "Stratified cross-validation needs at least two "
                    "examples in every class. Add more examples for "
                    "the rare class or review your train/test split."
                )

            elif min_class_count < folds:
                st.warning(
                    f"You selected {folds} folds, but the smallest "
                    f"class has only {min_class_count} examples. "
                    f"The application will automatically use "
                    f"{min_class_count} folds."
                )

        # ----------------------------------------------------
        # RUN MODEL COMPARISON
        # ----------------------------------------------------

        if st.button(
            "Compare supervised models",
            type="primary",
            use_container_width=True
        ):

            if not chosen:
                st.warning("Select at least one algorithm.")

            elif section == "Classification" and y.value_counts().min() < 2:
                st.error(
                    "Comparison cannot run: at least one class "
                    "has fewer than two examples."
                )

            else:

                for key in [
                    "model_selection_results",
                    "selected_model",
                    "model_selection_task",
                    "trained_model",
                    "training_results",
                    "evaluation_results",
                ]:
                    st.session_state.pop(key, None)

                with st.spinner(
                    "Comparing algorithms. This can take some time..."
                ):

                    try:

                        result, best, actual_folds = run_supervised(
                            X, y, section, chosen, folds, seed, metric
                        )

                        st.session_state["model_selection_results"] = result
                        st.session_state["model_selection_task"] = section
                        st.session_state["model_selection_folds"] = actual_folds

                        if actual_folds < folds:
                            st.warning(
                                f"Cross-validation was automatically "
                                f"reduced from {folds} to {actual_folds} folds."
                            )

                        if best:

                            best_name, best_raw, best_estimator, best_pipeline = best

                            if metric in ("MAE", "MSE", "RMSE"):
                                best_display = -best_raw
                            else:
                                best_display = best_raw

                            # Everything Model Training needs.
                            st.session_state["selected_model"] = {

                                "model_name": best_name,
                                "task_type": section,
                                "target": target_default,

                                # Bare algorithm (no preprocessing).
                                "estimator": clone(best_estimator),

                                # Full pipeline: raw columns in,
                                # predictions out. Recommended.
                                "pipeline": clone(best_pipeline),

                                # Raw feature columns the pipeline expects.
                                "feature_columns": list(X.columns),

                                "metric_name": metric,
                                "cv_score": best_display,
                                "cv_folds": actual_folds,
                                "random_state": seed,
                                "data_source": source,
                                "dataset_name": dataset_name,

                                "selection_only": True,
                            }

                            st.success(f"Best model: {best_name}")

                            st.write(
                                "The selected model is saved. "
                                "You can now open Model Training."
                            )

                        else:

                            st.error(
                                "No model completed successfully. "
                                "The exact error for every model is shown "
                                "in the Status column below."
                            )

                    except Exception as exc:
                        st.error(f"Comparison could not run: {exc}")

    # ========================================================
    # 12. CLUSTERING
    # ========================================================

    elif section == "Clustering":

        st.info(
            "Clustering groups similar observations without requiring a target."
        )

        try:
            numeric_X = prepare_numeric_matrix(X)
        except Exception as exc:
            st.error(str(exc))
            return

        registry = clustering_registry(seed)

        chosen = st.multiselect(
            "Select clustering algorithms",
            list(registry),
            default=[
                n for n in
                ["K-Means", "Agglomerative Clustering", "DBSCAN"]
                if n in registry
            ]
        )

        if st.button(
            "Run clustering comparison",
            type="primary",
            use_container_width=True
        ):

            rows = []
            labels_to_show = {}

            for name in chosen:

                try:

                    model = clone(registry[name])
                    labels = model.fit_predict(numeric_X)

                    unique_labels = set(labels)

                    valid_labels = [v for v in unique_labels if v != -1]

                    if (
                        len(valid_labels) >= 2
                        and len(unique_labels) < len(numeric_X)
                    ):
                        sil = silhouette_score(numeric_X, labels)
                        db = davies_bouldin_score(numeric_X, labels)
                        ch = calinski_harabasz_score(numeric_X, labels)
                    else:
                        sil = np.nan
                        db = np.nan
                        ch = np.nan

                    rows.append({
                        "Model": name,
                        "Clusters (excluding noise)": len(valid_labels),
                        "Silhouette (higher better)": sil,
                        "Davies-Bouldin (lower better)": db,
                        "Calinski-Harabasz (higher better)": ch,
                        "Status": "Success",
                    })

                    labels_to_show[name] = labels

                except Exception as exc:

                    rows.append({
                        "Model": name,
                        "Clusters (excluding noise)": np.nan,
                        "Silhouette (higher better)": np.nan,
                        "Davies-Bouldin (lower better)": np.nan,
                        "Calinski-Harabasz (higher better)": np.nan,
                        "Status": f"{type(exc).__name__}: {str(exc)[:200]}",
                    })

            st.session_state["model_selection_results"] = pd.DataFrame(rows)
            st.session_state["cluster_labels"] = labels_to_show
            st.session_state["cluster_features"] = numeric_X

    # ========================================================
    # 13. ANOMALY DETECTION
    # ========================================================

    elif section == "Anomaly Detection":

        st.info(
            "Anomaly detection identifies unusual observations "
            "that differ from normal data."
        )

        try:
            numeric_X = prepare_numeric_matrix(X)
        except Exception as exc:
            st.error(str(exc))
            return

        registry = anomaly_registry(seed)

        chosen = st.multiselect(
            "Select anomaly detection algorithms",
            list(registry),
            default=list(registry)
        )

        if st.button(
            "Run anomaly detection",
            type="primary",
            use_container_width=True
        ):

            rows = []

            for name in chosen:

                try:

                    model = clone(registry[name])

                    # -1 means anomaly, 1 means normal observation.
                    labels = model.fit_predict(numeric_X)

                    count = int(np.sum(labels == -1))
                    percentage = (count / len(labels)) * 100

                    rows.append({
                        "Model": name,
                        "Anomalies": count,
                        "Anomaly Percentage": round(percentage, 2),
                        "Status": "Success",
                    })

                except Exception as exc:

                    rows.append({
                        "Model": name,
                        "Anomalies": np.nan,
                        "Anomaly Percentage": np.nan,
                        "Status": f"{type(exc).__name__}: {str(exc)[:200]}",
                    })

            st.session_state["model_selection_results"] = pd.DataFrame(rows)

    # ========================================================
    # 14. DIMENSIONALITY REDUCTION
    # ========================================================

    elif section == "Dimensionality Reduction":

        st.info(
            "Dimensionality reduction transforms data into "
            "a smaller number of features."
        )

        try:
            numeric_X = prepare_numeric_matrix(X)
        except Exception as exc:
            st.error(str(exc))
            return

        if numeric_X.shape[1] < 2 or len(numeric_X) < 4:
            st.error(
                "This section needs at least two numerical "
                "columns and four rows."
            )
            return

        registry = reduction_registry(seed, len(numeric_X))

        chosen = st.multiselect(
            "Select dimensionality reduction algorithms",
            list(registry),
            default=[
                n for n in ["PCA", "Truncated SVD", "t-SNE"]
                if n in registry
            ]
        )

        if st.button(
            "Run dimensionality reduction",
            type="primary",
            use_container_width=True
        ):

            rows = []
            projections = {}

            for name in chosen:

                try:

                    model = clone(registry[name])
                    transformed = model.fit_transform(numeric_X)

                    projections[name] = pd.DataFrame(
                        transformed,
                        columns=["Component 1", "Component 2"],
                        index=numeric_X.index
                    )

                    variance = getattr(model, "explained_variance_ratio_", None)

                    explained = (
                        float(np.sum(variance))
                        if variance is not None
                        else np.nan
                    )

                    rows.append({
                        "Model": name,
                        "Output Dimensions": transformed.shape[1],
                        "Explained Variance Ratio": explained,
                        "Status": "Success",
                    })

                except Exception as exc:

                    rows.append({
                        "Model": name,
                        "Output Dimensions": np.nan,
                        "Explained Variance Ratio": np.nan,
                        "Status": f"{type(exc).__name__}: {str(exc)[:200]}",
                    })

            st.session_state["model_selection_results"] = pd.DataFrame(rows)
            st.session_state["reduction_projections"] = projections

    # ========================================================
    # 15. SEMI-SUPERVISED LEARNING
    # ========================================================

    elif section == "Semi-Supervised Learning":

        st.info(
            "Semi-supervised learning uses a combination of "
            "labelled and unlabelled observations."
        )

        st.write("Available scikit-learn algorithms:")

        st.code("""
LabelPropagation()
LabelSpreading()
SelfTrainingClassifier(estimator=...)
        """)

        st.warning(
            "These algorithms need a dedicated labelled/unlabelled "
            "workflow. They are displayed here as a model-library "
            "preview and are not compared using ordinary cross-validation."
        )

    # ========================================================
    # 16. DISPLAY RESULTS
    # ========================================================

    if "model_selection_results" in st.session_state:

        st.divider()
        st.subheader("Model Comparison Results")

        results = st.session_state["model_selection_results"]

        st.dataframe(results, use_container_width=True)

        # Show full error messages for models that failed.
        if "Status" in results.columns:

            failed = results[results["Status"] != "Success"]

            if not failed.empty:
                with st.expander(
                    f"{len(failed)} model(s) failed - see why"
                ):
                    for _, row in failed.iterrows():
                        st.markdown(f"**{row['Model']}**")
                        st.code(row["Status"])

        # Performance chart
        if "Score" in results.columns:

            valid = results.dropna(subset=["Score"])

            if not valid.empty:

                chart = px.bar(
                    valid.sort_values("Score", ascending=False),
                    x="Model",
                    y="Score",
                    color="Model",
                    title="Model Performance Comparison",
                    color_discrete_sequence=[
                        "#880e4f", "#d81b60", "#f48fb1",
                        "#ad1457", "#ec407a",
                    ]
                )

                chart.update_layout(showlegend=False)

                st.plotly_chart(chart, use_container_width=True)

        if "cluster_labels" in st.session_state:
            st.caption(
                "Cluster labels are stored in session state "
                "under cluster_labels."
            )

        if "reduction_projections" in st.session_state:

            projections = st.session_state["reduction_projections"]

            if projections:

                chosen_projection = st.selectbox(
                    "View dimensionality reduction projection",
                    list(projections)
                )

                fig = px.scatter(
                    projections[chosen_projection],
                    x="Component 1",
                    y="Component 2",
                    title=chosen_projection
                )

                st.plotly_chart(fig, use_container_width=True)

        csv = results.to_csv(index=False).encode("utf-8")

        st.download_button(
            "Download comparison results (CSV)",
            csv,
            "model_selection_results.csv",
            "text/csv"
        )

    # ========================================================
    # 17. OPTIONAL LIBRARIES
    # ========================================================

    with st.expander("Optional Machine Learning Libraries"):

        for library, installed in optional_model_status().items():

            if installed:
                st.success(f"{library} is installed.")
            else:
                st.caption(f"{library} is not installed.")

    # ========================================================
    # 18. CLEAR RESULTS
    # ========================================================

    if st.button("Clear Model Selection Results"):

        for key in [
            "model_selection_results",
            "selected_model",
            "model_selection_task",
            "model_selection_folds",
            "cluster_labels",
            "cluster_features",
            "reduction_projections",
            "trained_model",
            "training_results",
            "evaluation_results",
        ]:
            st.session_state.pop(key, None)

        st.rerun()