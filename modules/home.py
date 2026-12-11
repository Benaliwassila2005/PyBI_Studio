
# ============================================================
# PYBI STUDIO - HOME PAGE
# File: modules/home.py
# ============================================================

import streamlit as st

from modules.project_history import save_project


def home():

    # ========================================================
    # PAGE HEADER
    # ========================================================

    st.title("Welcome to PyBI Studio")

    st.write(
        "Your Data Science and Business Intelligence workspace. "
        "Manage your projects and review your saved visualizations."
    )

    st.divider()

    # ========================================================
    # SAVE A NEW PROJECT
    # ========================================================

    st.subheader("Save Your Current Project")

    with st.form("save_project_form"):

        project_name = st.text_input(
            "Project Name",
            placeholder="Example: Customer Analysis"
        )

        dataset_name = st.text_input(
            "Dataset Name",
            placeholder="Example: customers.csv"
        )

        save_button = st.form_submit_button(
            "Save Project",
            use_container_width=True
        )

        if save_button:

            datasets = st.session_state.get("dataset", [])

            if not project_name.strip() or not dataset_name.strip():

                st.warning(
                    "Please enter both the project name and dataset name."
                )

            elif not datasets:

                st.warning(
                    "Please upload a dataset before saving your project."
                )

            else:

                save_project(
                    project_name.strip(),
                    dataset_name.strip()
                )

                st.success(
                    f"Project '{project_name.strip()}' saved successfully!"
                )

                st.rerun()

    st.divider()

    # ========================================================
    # GET PROJECT HISTORY
    # ========================================================

    history = st.session_state.get("project_history", [])

    # ========================================================
    # PROJECT OVERVIEW
    # ========================================================

    st.subheader("Project Overview")

    total_projects = len(history)

    total_datasets = len({
        project.get("dataset_name")
        for project in history
        if isinstance(project, dict)
        and project.get("dataset_name")
    })

    total_graphs = sum(
        len(project.get("graphs", {}))
        if isinstance(project.get("graphs", {}), dict)
        else len(project.get("graphs", []))
        if isinstance(project.get("graphs", []), (list, tuple))
        else 0
        for project in history
        if isinstance(project, dict)
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Total Projects",
        total_projects
    )

    col2.metric(
        "Datasets",
        total_datasets
    )

    col3.metric(
        "Saved Visualizations",
        total_graphs
    )

    st.divider()

    # ========================================================
    # PREVIOUS PROJECTS
    # ========================================================

    st.subheader("Previous Projects")

    if not history:

        st.info(
            "No previous projects yet. "
            "Upload a dataset, generate visualizations and save your project."
        )

        st.caption(
            "PyBI Studio | Data Science & Business Intelligence"
        )

        return

    # Display newest projects first
    for index, project in enumerate(reversed(history)):

        if not isinstance(project, dict):
            continue

        project_name = project.get(
            "name",
            "Untitled Project"
        )

        dataset_name = project.get(
            "dataset_name",
            "Unknown Dataset"
        )

        with st.expander(
            f"📁 {project_name} — {dataset_name}",
            expanded=False
        ):

            # =================================================
            # PREVIOUS VISUALIZATIONS ONLY
            # =================================================

            st.markdown("### Previous Visualizations")

            graphs = project.get("graphs", {})

            if isinstance(graphs, dict) and graphs:

                for graph_name, graph in graphs.items():

                    if graph is None:
                        continue

                    st.markdown(
                        f"#### {graph_name.replace('_', ' ').title()}"
                    )

                    try:

                        st.plotly_chart(
                            graph,
                            use_container_width=True,
                            key=f"home_graph_{index}_{graph_name}"
                        )

                    except Exception as error:

                        st.warning(
                            f"Could not display {graph_name}: {error}"
                        )

            elif isinstance(graphs, (list, tuple)) and graphs:

                for graph_index, graph in enumerate(graphs):

                    if graph is None:
                        continue

                    st.markdown(
                        f"#### Visualization {graph_index + 1}"
                    )

                    try:

                        st.plotly_chart(
                            graph,
                            use_container_width=True,
                            key=f"home_graph_{index}_{graph_index}"
                        )

                    except Exception as error:

                        st.warning(
                            f"Could not display visualization "
                            f"{graph_index + 1}: {error}"
                        )

            else:

                st.info(
                    "No visualizations were saved for this project."
                )

    # ========================================================
    # FOOTER
    # ========================================================

    st.divider()

    st.caption(
        "PyBI Studio | Data Science & Business Intelligence"
    )
