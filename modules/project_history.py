
# ============================================================
# PYBI STUDIO - PROJECT HISTORY
# File: modules/project_history.py
# ============================================================

import streamlit as st
import copy


# ============================================================
# INITIALIZE PROJECT HISTORY
# ============================================================

def initialize_project_history():

    if "project_history" not in st.session_state:

        st.session_state["project_history"] = []


# ============================================================
# SAVE PROJECT
# ============================================================

def save_project(name, dataset_name):

    initialize_project_history()

    # Get uploaded datasets
    datasets = st.session_state.get("dataset", [])

    # Get generated visualizations
    graphs = st.session_state.get("graphs", {})

    # Create a project snapshot
    project = {

        "name": name,

        "dataset_name": dataset_name,

        # Dataset information
        "dataset": datasets,

        # Data processing results
        "cleaning_results": st.session_state.get(
            "cleaning_results"
        ),

        "eda_results": st.session_state.get(
            "eda_results"
        ),

        "feature_engineering_results": st.session_state.get(
            "feature_engineering_results"
        ),

        "splitting_results": st.session_state.get(
            "splitting_results"
        ),

        # Machine Learning results
        "model_selection_results": st.session_state.get(
            "model_selection_results"
        ),

        "training_results": st.session_state.get(
            "training_results"
        ),

        "evaluation_results": st.session_state.get(
            "evaluation_results"
        ),

        "predictions": st.session_state.get(
            "predictions"
        ),

        # EDA visualizations
        "graphs": graphs

    }

    # Save an independent copy
    st.session_state["project_history"].append(
        copy.deepcopy(project)
    )

