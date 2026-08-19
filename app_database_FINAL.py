"""Streamlit front end for the AI Data Center Load Profile Generator.

This file is intentionally written mostly as top-level Streamlit code. Streamlit
reruns the script from top to bottom as widget values change. The engineering
model itself lives in DC_LoadProfileCode11.py; this file builds the UI, collects
user selections, constructs run_config, calls the backend, and displays/exports
the results.
"""

import copy
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from DC_LoadProfileCode11 import (
    get_database_mix_profiles,
    get_database_ui_options,
    simulate_from_config,
    summarize_profile,
)

# ============================================================
# Streamlit page setup
# Presentation only; no modeling calculations occur here.
# ============================================================

st.set_page_config(page_title="AI Data Center Load Generator", layout="wide")
st.title("AI Data Center Load Profile Generator")

# ============================================================
# Load default configuration and resolve the workload database
# The JSON file supplies defaults; UI selections override a run-specific copy
# later without modifying the file on disk.
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
CONFIG_PATH = BASE_DIR / "config_database.json"

with CONFIG_PATH.open("r", encoding="utf-8") as file:
    config = json.load(file)

database_path = BASE_DIR / config["ai_model"]["database_file"]


# ============================================================
# UI helper functions
# These functions format labels and scenario descriptions only.
# They do not change the electrical model.
# ============================================================

def mixed_profile_display_label(profile_row):
    """
    Create the text displayed for a workload in the mixed-workload dropdown.

    Most workloads retain the label already stored in the database. NLR LLM
    training is handled separately because multiple training configurations
    would otherwise appear with nearly identical labels. The endpoint
    configurations are labeled as the 2-node and 16-node cases so the user
    can distinguish them in the Streamlit interface.

    This function affects UI labeling only. It does not modify the selected
    trace, workload waveform, or facility power calculation.
    """
    original = str(profile_row.get("mix_profile_label", "")).strip()

    # Extract the database metadata needed to determine whether this is one
    # of the NLR LLM training configurations requiring a custom label.
    source = str(profile_row.get("source_name", "")).strip()
    application = str(profile_row.get("application_family", "")).strip()
    mode = str(profile_row.get("operating_mode", "")).strip().lower()
    nodes = profile_row.get("measured_node_count")

    # Only customize NLR LLM training choices.
    if source == "NLR" and application == "LLM" and mode == "training":

        # Prefer the measured node count when that metadata exists.
        if nodes is not None and not pd.isna(nodes):
            return f"NLR | LLM Training | {int(nodes)}-node"

        # Some database entries do not expose node count directly.
        # Configuration IDs 4 and 7 correspond to the endpoint NLR
        # training configurations retained by the mixed-workload UI.
        config_id = profile_row.get("configuration_id")
        if config_id is not None and not pd.isna(config_id):
            config_id = int(config_id)

            if config_id == 4:
                return "NLR | LLM Training | 2-node"

            if config_id == 7:
                return "NLR | LLM Training | 16-node"

        # Fallback if neither node count nor recognized configuration ID
        # is available.
        return "NLR | LLM Training"

    # All other workload profiles retain their original database/UI label.
    return original


def selected_profile_caption(profile_row):
    """
    Build a concise description of a selected database workload profile.

    The caption combines available hardware metadata, dataset name, and
    measured trace count. Missing metadata are skipped rather than displayed
    as empty values.

    This function is intended for Streamlit display/diagnostic information
    only and does not affect workload generation.
    """
    dataset_name = str(profile_row.get("dataset_name", "")).strip()

    # Retrieve optional metadata describing the measured configuration.
    nodes = profile_row.get("measured_node_count")
    gpus_per_node = profile_row.get("measured_gpus_per_node")
    config_id = profile_row.get("configuration_id")
    trace_count = profile_row.get("trace_count")

    # Build the caption only from metadata that are actually available.
    details = []

    # Add measured hardware information when node metadata exist.
    if nodes is not None and not pd.isna(nodes):
        if gpus_per_node is not None and not pd.isna(gpus_per_node):
            details.append(
                f"{int(nodes)} node(s) × {int(gpus_per_node)} GPU(s)/node"
            )
        else:
            details.append(f"{int(nodes)} node(s)")

    # Identify the underlying dataset.
    if dataset_name and dataset_name.lower() not in ("nan", "none"):
        details.append(dataset_name)

    # Show how many measured traces are available for this profile.
    if trace_count is not None and not pd.isna(trace_count):
        details.append(f"{int(trace_count)} measured trace(s)")

    # Use the configuration ID as a fallback when no other useful
    # descriptive metadata are available.
    if not details and config_id is not None and not pd.isna(config_id):
        details.append(f"Configuration {int(config_id)}")

    # Join all available descriptors into one Streamlit caption.
    return " | ".join(details)


def mixed_role_name(profile_row):
    """
    Convert database workload metadata into a short human-readable role name.

    Examples include:
        "LLM Training"
        "Offline Inference"
        "Online Inference"

    These role names are used to label mixed-workload GPU-capacity sliders
    and scenario summaries. The function changes display text only.
    """
    mode = str(profile_row.get("operating_mode", "")).strip().lower()
    inference_type = str(profile_row.get("inference_type", "")).strip().lower()
    application = str(profile_row.get("application_family", "")).strip()

    # Training workloads are labeled using their application family.
    if mode == "training":
        return f"{application} Training" if application else "Training"

    # Inference workloads use the more specific inference type when it is
    # available (for example, Offline Inference or Online Inference).
    if mode == "inference":
        if inference_type and inference_type not in ("nan", "none"):
            return f"{inference_type.replace('_', ' ').title()} Inference"

        # Fall back to the application family when inference subtype
        # metadata are unavailable.
        return f"{application} Inference" if application else "Inference"

    # Generic fallback for other operating modes that may be added later.
    if mode:
        return f"{application} {mode.title()}".strip()

    # Final fallback if no operating mode is available.
    return application or "Workload"


def classify_mixed_composition(selected_rows, shares):
    """
    Classify the overall mixed-workload scenario from its GPU-capacity shares.

    The entered shares are first normalized so the classification depends on
    relative composition rather than requiring the sliders to total exactly
    100 percent.

    Classification:
        Training-Heavy  -> training share >= 50% and exceeds inference share
        Inference-Heavy -> inference share >= 50% and exceeds training share
        Balanced / Mixed -> neither category dominates

    This classification is used for the Streamlit scenario label only.
    It does not change the workload shares passed to the simulation model.
    """
    # Convert the user-entered capacity shares to a numeric array and prevent
    # negative values from entering the classification calculation.
    shares = np.asarray(shares, dtype=float)
    shares = np.clip(shares, 0.0, None)

    # A zero total means no valid workload composition has been specified.
    if shares.sum() <= 0:
        return "Undefined"

    # Normalize the shares so they represent fractions of total GPU capacity.
    shares = shares / shares.sum()

    training_share = 0.0
    inference_share = 0.0

    # Accumulate the normalized GPU-capacity share assigned to training
    # and inference workloads.
    for row, share in zip(selected_rows, shares):
        mode = str(row.get("operating_mode", "")).strip().lower()

        if mode == "training":
            training_share += float(share)
        elif mode == "inference":
            inference_share += float(share)

    # A scenario is training-heavy when at least half of the GPU capacity
    # is training and training exceeds the inference allocation.
    if training_share >= 0.50 and training_share > inference_share:
        return "Training-Heavy"

    # Apply the equivalent rule for inference-dominated facilities.
    if inference_share >= 0.50 and inference_share > training_share:
        return "Inference-Heavy"

    # Everything else is treated as a balanced/mixed composition.
    return "Balanced / Mixed"

# ============================================================
# Query workload metadata used to populate the Streamlit controls
# The app stops cleanly if the SQLite database cannot be opened.
# ============================================================

# Temporary debugging: show the exact database file being used
st.sidebar.write("Database path:", str(database_path.resolve()))

try:
    options = get_database_ui_options(database_path)
except Exception as exc:
    st.error(f"Could not open the workload database: {exc}")
    st.stop()

try:
    mix_profiles = get_database_mix_profiles(database_path)
except Exception as exc:
    st.error(f"Could not load mixed-workload database options: {exc}")
    st.stop()

# ============================================================
# Select facility workload mode
# This determines whether the backend uses database_template (single)
# or mixed_database (mixed workload) mode.
# ============================================================

st.sidebar.header("Facility Workload Composition")

facility_mode = st.sidebar.radio(
    "Facility Model",
    ["Single Workload", "Mixed Workloads"],
    index=0,
    help=(
        "Single Workload preserves the original v10/v4 behavior. "
        "Mixed Workloads aggregates independent measured AI workloads "
        "to form the facility GPU load."
    ),
)

# ============================================================
# Initialize shared/default UI state
# Streamlit hides some controls depending on the selected facility mode.
# These defaults ensure all variables still have valid values when run_config
# is assembled later.
# ============================================================

# Defaults used when the corresponding controls are hidden.
source_name = config["ai_model"].get("source_name", "")
application_family = config["ai_model"].get("application_family", "")
operating_mode = config["ai_model"].get("operating_mode", "")
requested_nodes = int(config["clusters"].get("requested_nodes", 16))
requested_gpus_per_node = int(config["clusters"].get("gpus_per_node", 8))
cluster_sync = float(config["clusters"].get("cluster_synchronization", 1.0))

mixed_num_clusters = 16
workload_a = workload_b = workload_c = 0
workload_a_share, workload_b_share, workload_c_share = 50, 30, 20
composition_class = "Single Workload"
selected_mix_rows = []
selected_mix_shares = []

# ============================================================
# Single-workload controls
# The user selects a measured source/application/mode and requested hardware.
# Requested nodes/GPUs affect database reference selection and phase
# aggregation; absolute MW capacity is still set by the facility model.
# ============================================================

if facility_mode == "Single Workload":
    st.sidebar.header("Single Workload Reference")

    sources = options["source_name"].drop_duplicates().tolist()

    default_source = config["ai_model"].get(
        "source_name",
        sources[0]
    )
    source_index = sources.index(default_source) if default_source in sources else 0

    source_name = st.sidebar.selectbox(
        "Dataset Source",
        sources,
        index=source_index
    )

    source_options = options[
        options["source_name"] == source_name
    ]

    applications = (
        source_options["application_family"]
        .drop_duplicates()
        .tolist()
    )

    default_application = config["ai_model"].get(
        "application_family",
        applications[0]
    )
    application_index = (
        applications.index(default_application)
        if default_application in applications
        else 0
    )

    application_family = st.sidebar.selectbox(
        "Application",
        applications,
        index=application_index
    )

    application_options = source_options[
        source_options["application_family"] == application_family
    ]

    modes = (
        application_options["operating_mode"]
        .drop_duplicates()
        .tolist()
    )

    if source_name == "NLR":
        preferred_nlr_modes = ["training", "inference"]
        modes = [
            mode for mode in preferred_nlr_modes
            if mode in modes
        ] + [
            mode for mode in modes
            if mode not in preferred_nlr_modes
        ]

    default_mode = config["ai_model"].get(
        "operating_mode",
        modes[0]
    )
    mode_index = modes.index(default_mode) if default_mode in modes else 0

    operating_mode = st.sidebar.selectbox(
        "Operating Mode",
        modes,
        index=mode_index,
        format_func=lambda value: value.title()
    )

    requested_nodes = st.sidebar.slider(
        "Number of Nodes",
        min_value=1,
        max_value=128,
        value=requested_nodes,
        step=1,
    )

    requested_gpus_per_node = st.sidebar.slider(
        "GPUs per Node",
        min_value=1,
        max_value=16,
        value=requested_gpus_per_node,
        step=1,
    )

    cluster_sync = st.sidebar.slider(
        "Trace Alignment (Sensitivity)",
        min_value=0.0,
        max_value=1.0,
        value=cluster_sync,
        step=0.05,
        help=(
            "Legacy sensitivity control for a single replicated reference workload. "
            "It is not used for mixed-facility modeling."
        ),
    )

else:
    # ============================================================
    # Mixed-workload controls
    # Each workload share is represented as one internally synchronized group.
    # Different groups use independent measured traces/start positions.
    # ============================================================

    st.sidebar.header("Mixed Workload Definition")

    mixed_num_clusters = st.sidebar.slider(
        "Independent Clusters",
        min_value=2,
        max_value=64,
        value=16,
        step=1,
        help=(
            "Number of clusters represented inside the facility. Clusters assigned "
            "to the same workload share remain synchronized as one group."
        ),
    )

    # UI-only filtering: keep only the endpoint NLR LLM training
    # configurations in the mixed-workload menu. This does not remove any
    # records from the SQLite database.
    # Keep only the endpoint NLR LLM training configurations in the
    # mixed-workload menu. Some database rows do not expose measured_node_count,
    # so use the first and last NLR training configuration as the 2-node and
    # 16-node endpoint cases instead of filtering them out.
    nlr_llm_training = (
        (mix_profiles["source_name"] == "NLR")
        & (mix_profiles["application_family"] == "LLM")
        & (mix_profiles["operating_mode"].astype(str).str.lower() == "training")
    )

    nlr_training_rows = mix_profiles[nlr_llm_training].copy()

    if len(nlr_training_rows) > 2:
        # Sort by configuration_id when available so the endpoint cases are stable.
        config_numeric = pd.to_numeric(
            nlr_training_rows["configuration_id"],
            errors="coerce",
        )
        nlr_training_rows = nlr_training_rows.assign(
            _config_sort=config_numeric
        ).sort_values(
            by=["_config_sort", "dataset_id"],
            na_position="last",
        )

        keep_nlr_training_indices = {
            int(nlr_training_rows.index[0]),
            int(nlr_training_rows.index[-1]),
        }

        mix_profiles = mix_profiles[
            (~nlr_llm_training)
            | mix_profiles.index.isin(keep_nlr_training_indices)
        ].reset_index(drop=True)

    mix_labels = [
        mixed_profile_display_label(mix_profiles.iloc[index])
        for index in range(len(mix_profiles))
    ]

    workload_a = st.sidebar.selectbox(
        "Workload 1 Profile",
        range(len(mix_labels)),
        index=0,
        format_func=lambda index: mix_labels[index],
    )
    role_a = mixed_role_name(mix_profiles.iloc[workload_a])
    workload_a_share = st.sidebar.slider(
        f"{role_a} GPU Capacity Share [%]",
        min_value=0,
        max_value=100,
        value=50,
        step=5,
        key="mixed_share_1",
    )

    workload_b = st.sidebar.selectbox(
        "Workload 2 Profile",
        range(len(mix_labels)),
        index=min(1, len(mix_labels) - 1),
        format_func=lambda index: mix_labels[index],
    )
    role_b = mixed_role_name(mix_profiles.iloc[workload_b])
    workload_b_share = st.sidebar.slider(
        f"{role_b} GPU Capacity Share [%]",
        min_value=0,
        max_value=100,
        value=30,
        step=5,
        key="mixed_share_2",
    )

    workload_c = st.sidebar.selectbox(
        "Workload 3 Profile",
        range(len(mix_labels)),
        index=min(2, len(mix_labels) - 1),
        format_func=lambda index: mix_labels[index],
    )
    role_c = mixed_role_name(mix_profiles.iloc[workload_c])
    workload_c_share = st.sidebar.slider(
        f"{role_c} GPU Capacity Share [%]",
        min_value=0,
        max_value=100,
        value=20,
        step=5,
        key="mixed_share_3",
    )

    mixed_share_total = (
        workload_a_share
        + workload_b_share
        + workload_c_share
    )

    selected_mix_rows = [
        mix_profiles.iloc[workload_a],
        mix_profiles.iloc[workload_b],
        mix_profiles.iloc[workload_c],
    ]
    selected_mix_shares = [
        workload_a_share,
        workload_b_share,
        workload_c_share,
    ]

    composition_class = classify_mixed_composition(
        selected_mix_rows,
        selected_mix_shares,
    )

    st.sidebar.markdown("**Scenario Summary**")
    st.sidebar.caption(f"Composition: {composition_class}")

    # Normalize only for the displayed scenario summary here. The backend
    # independently normalizes the shares used in the actual mixed simulation.
    if mixed_share_total > 0:
        normalized = (
            np.asarray(selected_mix_shares, dtype=float)
            / float(mixed_share_total)
            * 100.0
        )

        summary_lines = [
            f"{mixed_role_name(row)}: {share:.1f}%"
            for row, share in zip(selected_mix_rows, normalized)
            if share > 0.0
        ]

        st.sidebar.caption(" | ".join(summary_lines))

    if mixed_share_total == 0:
        st.sidebar.error(
            "At least one mixed-workload capacity share must be greater than zero."
        )
    elif mixed_share_total != 100:
        st.sidebar.caption(
            f"Capacity shares total {mixed_share_total}%. "
            "They will be normalized automatically."
        )

    st.sidebar.caption(
        "Mixed workloads do not use a synchronization slider. Each workload share "
        "is modeled as one synchronized group using one randomly selected measured "
        "trace and timing offset. Different workload groups remain independent."
    )


# ============================================================
# Shared facility controls
# These controls apply to both single- and mixed-workload modes.
# ============================================================

st.sidebar.header("Facility")

facility_mw = st.sidebar.slider(
    "Facility Rating [MW]",
    min_value=10.0,
    max_value=1000.0,
    value=float(config["facility"].get("facility_mw", 460.0)),
    step=10.0,
)

average_utilization = st.sidebar.slider(
    "Average Facility Utilization [pu]",
    min_value=0.10,
    max_value=1.00,
    value=float(config["facility"].get("average_utilization", 1.0)),
    step=0.01,
)

duration_s = st.sidebar.slider(
    "Simulation Duration [s]",
    min_value=5.0,
    max_value=120.0,
    value=float(config["simulation"].get("duration_s", 60.0)),
    step=5.0,
)

plot_window_s = st.sidebar.slider(
    "Plot Window [s]",
    min_value=5.0,
    max_value=float(duration_s),
    value=min(30.0, float(duration_s)),
    step=5.0,
)

# ============================================================
# Advanced waveform controls
# These parameters remap/time-scale the measured normalized waveform.
# Metric Analysis Start affects only the analysis window, not the waveform.
# ============================================================

with st.sidebar.expander("Advanced waveform controls"):
    p_base = st.slider(
        "Normalized Baseline",
        min_value=0.0,
        max_value=0.50,
        value=float(config["ai_model"].get("P_base", 0.05)),
        step=0.01,
    )
    p_amplitude = st.slider(
        "Normalized Dynamic Range",
        min_value=0.0,
        max_value=1.0,
        value=float(config["ai_model"].get("P_amplitude", 0.95)),
        step=0.01,
    )
    frequency_scale = st.slider(
        "Frequency Scale",
        min_value=0.10,
        max_value=5.0,
        value=float(config["ai_model"].get("frequency_scale", 1.0)),
        step=0.10,
    )
    start_time_s = st.slider(
        "Workload Start Time [s]",
        min_value=0.0,
        max_value=5.0,
        value=float(config["ai_model"].get("Tstart_s", 1.0)),
        step=0.05,
    )
    analysis_start_s = st.slider(
        "Metric Analysis Start [s]",
        min_value=0.0,
        max_value=float(duration_s),
        value=min(float(duration_s), float(config["ai_model"].get("Tstart_s", 1.0)) + 1.0),
        step=0.5,
        help=(
            "Metrics before this time are ignored so simulation initialization "
            "does not dominate ramp-rate or variability results."
        ),
    )

# ============================================================
# Execute simulation
# Streamlit rebuilds the page on widget changes, but the backend simulation
# runs only when the Run Simulation button is pressed.
# ============================================================

run = st.button("Run Simulation", type="primary")

if run:
    # Create a run-specific configuration so UI changes do not alter the
    # defaults originally loaded from config_database.json.
    run_config = copy.deepcopy(config)

    run_config["simulation"]["duration_s"] = duration_s
    run_config["facility"]["facility_mw"] = facility_mw
    run_config["facility"]["average_utilization"] = average_utilization

    run_config["clusters"]["num_clusters"] = requested_nodes
    run_config["clusters"]["requested_nodes"] = requested_nodes
    run_config["clusters"]["gpus_per_node"] = requested_gpus_per_node
    run_config["clusters"]["cluster_synchronization"] = cluster_sync

    ai = run_config["ai_model"]

    # Select the backend workload-generation mode and, for mixed mode,
    # package the selected workload profiles and GPU-capacity shares.
    if facility_mode == "Mixed Workloads":
        ai["mode"] = "mixed_database"
        run_config["mixed_facility"] = {
            "num_clusters": int(mixed_num_clusters),
            "components": [
                {
                    "profile_index": int(workload_a),
                    "share_percent": float(workload_a_share),
                },
                {
                    "profile_index": int(workload_b),
                    "share_percent": float(workload_b_share),
                },
                {
                    "profile_index": int(workload_c),
                    "share_percent": float(workload_c_share),
                },
            ],
        }
    else:
        ai["mode"] = "database_template"

    # Apply the active database selection and advanced waveform controls.
    # These values override the corresponding JSON defaults for this run only.
    ai["database_file"] = str(database_path)
    ai["source_name"] = source_name
    ai["application_family"] = application_family
    ai["operating_mode"] = operating_mode
    ai["P_base"] = p_base
    ai["P_amplitude"] = p_amplitude
    ai["frequency_scale"] = frequency_scale
    ai["Tstart_s"] = start_time_s


    # Generate a new seed each time Run Simulation is pressed.
    # This allows random trace selection, startup positions, and/or phase
    # offsets to vary between otherwise identical runs.
    run_config["simulation"]["random_seed"] = int(
        np.random.default_rng().integers(0, 2**32 - 1)
    ) 

    # Main handoff from the Streamlit/controller layer to the engineering
    # backend. The returned DataFrame contains all modeled time-series signals.
    try:
        df, event_log = simulate_from_config(run_config)
    except Exception as exc:
        st.exception(exc)
        st.stop()

    # ============================================================
    # Display workload diagnostics
    # Backend metadata are attached to df.attrs so they do not need to be
    # repeated as columns for every simulation sample.
    # ============================================================

    if facility_mode == "Mixed Workloads":
        mixed_reference = df.attrs.get("mixed_facility_reference", {})
        cluster_records = mixed_reference.get("clusters", [])

        st.subheader("Mixed Facility Workload")
        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            "Composition",
            composition_class,
        )

        c2.metric(
            "Clusters",
            mixed_reference.get("num_clusters", mixed_num_clusters),
        )

        group_count = mixed_reference.get("num_workload_groups", 0)
        c3.metric(
            "Synchronized Workload Groups",
            group_count,
        )

        group_corr = mixed_reference.get(
            "mean_pairwise_group_correlation",
            float("nan"),
        )
        c4.metric(
            "Group Correlation",
            f"{group_corr:.3f}" if np.isfinite(group_corr) else "—",
        )

        counts = mixed_reference.get("allocated_cluster_counts", [])
        capacity_shares = mixed_reference.get("capacity_share_fractions", [])

        if counts:
            composition_parts = []

            role_names = [
                mixed_role_name(row)
                for row in selected_mix_rows
            ]

            for i, count in enumerate(counts):
                if int(count) <= 0:
                    continue

                share_text = ""
                if i < len(capacity_shares):
                    share_text = f", {100.0 * float(capacity_shares[i]):.1f}% GPU capacity"

                role_name = (
                    role_names[i]
                    if i < len(role_names)
                    else f"Workload {i + 1}"
                )

                composition_parts.append(
                    f"{role_name}: {count} cluster(s){share_text}"
                )

            st.caption(
                "Facility composition — " + " | ".join(composition_parts)
            )

        group_records = mixed_reference.get("groups", [])

        if group_records:
            with st.expander("Workload Group Assignments"):
                group_table = pd.DataFrame(group_records)
                columns = [
                    "group_id",
                    "source_name",
                    "application_family",
                    "operating_mode",
                    "inference_type",
                    "dataset_name",
                    "trace_id",
                    "startup_offset_s",
                    "allocated_clusters",
                    "capacity_share_fraction",
                ]
                columns = [
                    column
                    for column in columns
                    if column in group_table.columns
                ]

                st.dataframe(
                    group_table[columns],
                    use_container_width=True,
                    hide_index=True,
                )

        if cluster_records:
            with st.expander("Cluster Membership"):
                cluster_table = pd.DataFrame(cluster_records)
                columns = [
                    "cluster_id",
                    "group_id",
                    "source_name",
                    "operating_mode",
                    "inference_type",
                    "trace_id",
                    "startup_offset_s",
                ]
                columns = [
                    column
                    for column in columns
                    if column in cluster_table.columns
                ]

                st.dataframe(
                    cluster_table[columns],
                    use_container_width=True,
                    hide_index=True,
                )

    else:
        reference = df.attrs.get("database_reference", {})

        st.subheader("Selected Database Reference")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Source", reference.get("source_name", source_name))
        c2.metric("Application", reference.get("application_family", application_family))
        c3.metric("Mode", str(reference.get("operating_mode", operating_mode)).title())
        c4.metric("Representative Trace", reference.get("trace_id", "—"))

        st.caption(
            f"Dataset: {reference.get('dataset_name', '—')} | "
            f"File: {reference.get('file_name', '—')} | "
            f"Measured hardware: "
            f"{reference.get('measured_node_count', 'unknown')} node(s) × "
            f"{reference.get('measured_gpus_per_node', 'unknown')} GPU(s)/node | "
            f"Replicas used for phase aggregation: {reference.get('replica_count', '—')}"
        )

    # ============================================================
    # Plot facility power
    # plot_window_s limits visualization only; the full DataFrame remains
    # available for metrics and CSV export.
    # ============================================================

    plot_df = df[df["time_s"] <= plot_window_s]

    st.subheader("Facility Power")
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(
        plot_df["time_s"],
        plot_df["P_ITE_grid_side_MW"],
        label="IT + UPS",
    )
    ax.plot(
        plot_df["time_s"],
        plot_df["P_cooling_MW"],
        label="Cooling",
    )
    ax.plot(
        plot_df["time_s"],
        plot_df["P_grid_seen_MW"],
        label="Total grid-seen",
        linewidth=2,
    )
    ax.set_xlim(0, plot_window_s)
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Power [MW]")
    ax.grid(True)
    ax.legend()
    st.pyplot(fig)
    plt.close(fig)

    # ============================================================
    # Calculate grid-oriented metrics
    # summarize_profile() provides the primary statistics. Dominant frequency
    # is calculated here from the post-start analysis window using an FFT.
    # ============================================================

    summary = summarize_profile(
        df,
        analysis_start_s=analysis_start_s,
    )
    grid = df["P_grid_seen_MW"].to_numpy()
    time = df["time_s"].to_numpy()

    steady_mask = time >= analysis_start_s
    steady_grid = grid[steady_mask]
    steady_time = time[steady_mask]

    if len(steady_grid) >= 2:
        dt = steady_time[1] - steady_time[0]
        ramps = np.diff(steady_grid) / dt
        centered = steady_grid - steady_grid.mean()
        spectrum = np.fft.rfft(centered)
        frequencies = np.fft.rfftfreq(len(centered), d=dt)
        dominant_frequency = (
            frequencies[1:][np.argmax(np.abs(spectrum[1:]))]
            if len(frequencies) > 1
            else 0.0
        )
        ramp95 = summary["p95_abs_ramp_MW_per_s"]
    else:
        dominant_frequency = float("nan")
        ramp95 = float("nan")

    st.subheader("Grid Load Metrics")
    st.caption(
        f"Operational metrics evaluated from t = {analysis_start_s:.1f} s onward."
    )
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Mean Grid Load", f"{summary['mean_P_MW']:.1f} MW")
    c2.metric("Peak-to-Peak", f"{summary['peak_to_peak_P_MW']:.1f} MW")
    c3.metric("Standard Deviation", f"{summary['std_P_MW']:.2f} MW")
    c4.metric("Dominant Frequency", f"{dominant_frequency:.3f} Hz")

    c1, c2, c3 = st.columns(3)
    c1.metric("Maximum Ramp Up", f"{summary['max_ramp_up_MW_per_s']:.1f} MW/s")
    c2.metric("Maximum Ramp Down", f"{summary['max_ramp_down_MW_per_s']:.1f} MW/s")
    c3.metric("95th-Percentile |Ramp|", f"{ramp95:.1f} MW/s")

    # ============================================================
    # Export per-unit time-series profiles
    # Total facility power is normalized by facility rating; GPU power is
    # normalized by the modeled GPU MW capacity.
    # ============================================================

    st.subheader("Export")

    total_export = df[["time_s", "P_grid_seen_MW"]].copy()
    total_export["power_pu"] = (
        total_export["P_grid_seen_MW"] / run_config["facility"]["facility_mw"]
    )
    total_export = total_export[["time_s", "power_pu"]]

    st.download_button(
        "Download Total Data Center PSS/E CSV",
        total_export.to_csv(index=False, float_format="%.6f"),
        file_name="total_datacenter_grid_load.csv",
        mime="text/csv",
    )

    gpu_export = df[["time_s", "P_GPU_load_MW"]].copy()
    gpu_capacity_mw = (
        run_config["facility"]["facility_mw"]
        * run_config["facility"]["average_utilization"]
        * run_config["facility"]["it_fraction"]
        * run_config["background"]["gpu_fraction_of_it"]
    )
    gpu_export["power_pu"] = gpu_export["P_GPU_load_MW"] / max(gpu_capacity_mw, 1e-9)
    gpu_export = gpu_export[["time_s", "power_pu"]]

    st.download_button(
        "Download GPU Workload PSS/E CSV",
        gpu_export.to_csv(index=False, float_format="%.6f"),
        file_name="gpu_workload_reference.csv",
        mime="text/csv",
    )
else:
    # Before a simulation has been run, show guidance instead of empty results.
    st.info(
        "Choose either a single measured workload or a mixed facility "
        "composition, configure the facility, then run the simulation."
    )
