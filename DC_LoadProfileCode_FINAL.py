"""Core simulation engine for database-backed AI data-center load profiles."""

import sqlite3
from pathlib import Path
import numpy as np # numerical arrays
import pandas as pd # CSV/table output

# ============================================================
# Utilities
# ============================================================

# Smooths a signal.  Smoothes random background load variation.
# Makes cooling respond slowly instead of instantly

def first_order_filter(x, dt, tau):
    if tau <= 0:
        return x.copy()

    y = np.zeros_like(x)
    y[0] = x[0]
    alpha = dt / (tau + dt)

    for k in range(1, len(x)):
        y[k] = y[k - 1] + alpha * (x[k] - y[k - 1])

    return y


def reflect_query_time(query_time, duration):
    """Map query times onto a finite measured trace without a wrap discontinuity.

    Circular modulo wrapping jumps directly from the final measured sample back
    to the first sample. If those endpoint powers differ, the jump occurs over
    one simulation step and can create an artificial extreme ramp.

    Reflection extends the finite trace continuously:
        0 -> T -> 0 -> T -> ...

    This preserves measured values and local slopes while removing the artificial
    end-to-start seam.
    """
    duration = float(duration)
    if duration <= 0:
        raise ValueError("Trace duration must be positive.")

    query = np.asarray(query_time, dtype=float)
    period = 2.0 * duration
    phase = np.mod(query, period)

    return np.where(
        phase <= duration,
        phase,
        period - phase,
    )


# This converts real power P into reactive power Q using power factor

def power_to_q_from_pf(p_mw, pf):
    pf = np.clip(pf, 0.01, 1.0)
    return p_mw * np.tan(np.arccos(pf))



# ============================================================
# Database-backed reference waveform support
# ============================================================

def _resolve_path(path_value):
    """Resolve a configured path relative to this module when necessary."""
    path = Path(path_value)
    if not path.is_absolute():
        path = Path(__file__).resolve().parent / path
    return path


def get_database_ui_options(database_file):
    """Return the simplified workload options exposed to the Streamlit UI."""
    database_path = _resolve_path(database_file)
    if not database_path.exists():
        raise FileNotFoundError(f"Workload database not found: {database_path}")

    query = """
        SELECT
            dataset_id,
            source_name,
            application_family,
            operating_mode,
            inference_type,
            dataset_name,
            measured_node_count,
            measured_gpus_per_node,
            configuration_id,
            representative_trace_id,
            trace_count,
            display_label
        FROM ui_workload_options
        ORDER BY source_name, application_family, operating_mode, dataset_name
    """

    with sqlite3.connect(database_path) as connection:
        return pd.read_sql_query(query, connection)


def select_database_reference(
    database_file,
    source_name,
    application_family,
    operating_mode,
    requested_nodes,
    requested_gpus_per_node,
):
    """Select the closest compatible representative trace.

    The user chooses only source, application family, operating mode, node count,
    and GPUs per node. Detailed experiment settings remain hidden in the database.

    Hardware distance is used when measured hardware is available. Options with
    unspecified hardware remain eligible but receive a small penalty. If multiple
    datasets remain tied, the option backed by the largest number of traces wins.
    """
    options = get_database_ui_options(database_file)

    candidates = options[
        (options["source_name"] == source_name)
        & (options["application_family"] == application_family)
        & (options["operating_mode"] == operating_mode)
    ].copy()

    if candidates.empty:
        raise ValueError(
            "No database waveform matches "
            f"{source_name} / {application_family} / {operating_mode}."
        )

    requested_nodes = max(1, int(requested_nodes))
    requested_gpus_per_node = max(1, int(requested_gpus_per_node))

    def hardware_score(row):
        measured_nodes = row["measured_node_count"]
        measured_gpus = row["measured_gpus_per_node"]

        score = 0.0
        if pd.isna(measured_nodes):
            score += 2.0
        else:
            score += abs(float(measured_nodes) - requested_nodes) / requested_nodes

        if pd.isna(measured_gpus):
            score += 2.0
        else:
            score += (
                abs(float(measured_gpus) - requested_gpus_per_node)
                / requested_gpus_per_node
            )
        return score

    candidates["_hardware_score"] = candidates.apply(hardware_score, axis=1)
    candidates = candidates.sort_values(
        by=["_hardware_score", "trace_count", "dataset_id"],
        ascending=[True, False, True],
    )

    selected = candidates.iloc[0].drop(labels=["_hardware_score"]).to_dict()
    return selected


def load_database_trace(database_file, trace_id):
    """Load one representative trace and its identifying metadata."""
    database_path = _resolve_path(database_file)

    metadata_query = """
        SELECT
            t.trace_id,
            t.dataset_id,
            t.file_name,
            t.measured_node_count,
            t.measured_gpus_per_node,
            t.sample_count,
            t.duration_s,
            t.sampling_interval_s,
            t.mean_power_W,
            t.min_power_W,
            t.max_power_W,
            t.std_power_W,
            t.coefficient_of_variation,
            t.dominant_frequency_Hz,
            t.dominant_period_s,
            d.dataset_name,
            d.operating_mode,
            d.power_scope,
            s.source_name,
            w.class_name AS application_family
        FROM traces t
        JOIN datasets d ON d.dataset_id = t.dataset_id
        JOIN sources s ON s.source_id = d.source_id
        JOIN workload_classes w ON w.workload_class_id = d.workload_class_id
        WHERE t.trace_id = ?
    """

    samples_query = """
        SELECT time_s, power_W, normalized_power
        FROM waveform_samples
        WHERE trace_id = ?
        ORDER BY sample_index
    """

    with sqlite3.connect(database_path) as connection:
        metadata_row = connection.execute(metadata_query, (int(trace_id),)).fetchone()
        if metadata_row is None:
            raise ValueError(f"Trace ID {trace_id} was not found in the database.")

        metadata_columns = [
            description[0]
            for description in connection.execute(
                metadata_query, (int(trace_id),)
            ).description
        ]
        metadata = dict(zip(metadata_columns, metadata_row))
        samples = pd.read_sql_query(samples_query, connection, params=(int(trace_id),))

    if len(samples) < 2:
        raise ValueError(f"Trace ID {trace_id} contains fewer than two samples.")

    samples = samples.replace([np.inf, -np.inf], np.nan).dropna(
        subset=["time_s", "power_W"]
    )
    samples = samples.sort_values("time_s").drop_duplicates("time_s")

    if len(samples) < 2:
        raise ValueError(f"Trace ID {trace_id} has insufficient valid samples.")

    if samples["normalized_power"].isna().any():
        power = samples["power_W"].to_numpy(dtype=float)
        span = power.max() - power.min()
        if span <= 0:
            samples["normalized_power"] = 0.0
        else:
            samples["normalized_power"] = (power - power.min()) / span

    return samples.reset_index(drop=True), metadata


def generate_database_template_load(
    t,
    dt,
    params,
    rng=None,
    requested_nodes=1,
    requested_gpus_per_node=1,
    cluster_sync=1.0,
):
    """Generate a normalized GPU-loading waveform from the SQLite database."""
    database_file = params["database_file"]

    selected = select_database_reference(
        database_file=database_file,
        source_name=params["source_name"],
        application_family=params["application_family"],
        operating_mode=params["operating_mode"],
        requested_nodes=requested_nodes,
        requested_gpus_per_node=requested_gpus_per_node,
    )

    samples, trace_metadata = load_database_trace(
        database_file, selected["representative_trace_id"]
    )

    raw_time = samples["time_s"].to_numpy(dtype=float)
    raw_time = raw_time - raw_time[0]
    raw_norm = samples["normalized_power"].to_numpy(dtype=float)
    raw_norm = np.clip(raw_norm, 0.0, 1.0)

    template_duration = raw_time[-1] - raw_time[0]
    if template_duration <= 0:
        raise ValueError("Database trace must span a positive duration.")

    p_base = float(params.get("P_base", 0.05))
    p_amplitude = float(params.get("P_amplitude", 0.95))
    frequency_scale = float(params.get("frequency_scale", 1.0))
    t_start = float(params.get("Tstart_s", 1.0))

    requested_nodes = max(1, int(requested_nodes))
    requested_gpus_per_node = max(1, int(requested_gpus_per_node))
    requested_total_gpus = requested_nodes * requested_gpus_per_node

    measured_nodes = trace_metadata.get("measured_node_count")
    measured_gpus_per_node = trace_metadata.get("measured_gpus_per_node")
    if measured_nodes is None or pd.isna(measured_nodes):
        measured_nodes = 1
    if measured_gpus_per_node is None or pd.isna(measured_gpus_per_node):
        measured_gpus_per_node = 1

    measured_total_gpus = max(
        1, int(measured_nodes) * int(measured_gpus_per_node)
    )

    # Replicas affect phase diversity, not installed MW capacity. Facility and
    # GPU capacity calculations elsewhere in the model determine absolute power.
    num_replicas = max(
        1, int(np.ceil(requested_total_gpus / measured_total_gpus))
    )

    cluster_sync = float(np.clip(cluster_sync, 0.0, 1.0))
    if rng is None:
        rng = np.random.default_rng(0)

    n_sync = int(round(num_replicas * cluster_sync))
    n_sync = min(max(n_sync, 0), num_replicas)

    phase_offsets = np.zeros(num_replicas, dtype=float)
    if n_sync < num_replicas:
        phase_offsets[n_sync:] = rng.uniform(
            0.0, template_duration, size=num_replicas - n_sync
        )
        rng.shuffle(phase_offsets)

    # -----------------------------------------
    # Random point where this simulation begins
    # -----------------------------------------

    startup_offset = rng.uniform(
        0.0,
        template_duration
    )

# ------------------------------------------------------------
# Initialize at the measured reference operating state
# ------------------------------------------------------------

    initial_aggregate = 0.0

    for phase_offset in phase_offsets:

        initial_query_time = reflect_query_time(
            startup_offset + phase_offset,
            template_duration,
        )

        initial_aggregate += np.interp(
            initial_query_time,
            raw_time,
            raw_norm
        )

    initial_aggregate /= num_replicas

    initial_power_pu = p_base + p_amplitude * initial_aggregate
    initial_power_pu = np.clip(initial_power_pu, 0.0, 1.0)

    p_out = np.full_like(
        t,
        initial_power_pu,
        dtype=float
    )

    active = t >= t_start

    if np.any(active):
        active_time = (t[active] - t_start) * frequency_scale
        aggregate = np.zeros(np.count_nonzero(active), dtype=float)

        for phase_offset in phase_offsets:
            query_time = reflect_query_time(
                startup_offset + active_time + phase_offset,
                template_duration,
            )
            aggregate += np.interp(query_time, raw_time, raw_norm)

        aggregate /= num_replicas
        p_out[active] = p_base + p_amplitude * aggregate

    p_out = np.clip(p_out, 0.0, 1.0)

    tau = float(params.get("Tload_s", 0.0))
    if tau > 0:
        p_out = first_order_filter(p_out, dt, tau)

    diagnostics = {
        **selected,
        **trace_metadata,
        "requested_nodes": requested_nodes,
        "requested_gpus_per_node": requested_gpus_per_node,
        "requested_total_gpus": requested_total_gpus,
        "measured_total_gpus": measured_total_gpus,
        "replica_count": num_replicas,
        "trace_extension_mode": "reflection",
    }

    return p_out, diagnostics



# ============================================================
# Mixed independent-cluster workload support
# ============================================================

def get_database_mix_profiles(database_file):
    """Return selectable measured workload profiles for mixed-facility modeling."""
    options = get_database_ui_options(database_file).copy()

    keep = [
        "dataset_id",
        "source_name",
        "application_family",
        "operating_mode",
        "inference_type",
        "dataset_name",
        "measured_node_count",
        "measured_gpus_per_node",
        "configuration_id",
        "representative_trace_id",
        "trace_count",
        "display_label",
    ]
    options = options[keep].drop_duplicates().reset_index(drop=True)

    def clean(value):
        if value is None or pd.isna(value):
            return ""
        return str(value).strip()

    labels = []
    for _, row in options.iterrows():
        parts = [
            clean(row["source_name"]),
            clean(row["application_family"]),
            clean(row["operating_mode"]),
        ]

        inference_type = clean(row["inference_type"])
        if inference_type:
            parts.append(inference_type)

        dataset_name = clean(row["dataset_name"])
        if dataset_name:
            parts.append(dataset_name)

        labels.append(" | ".join(part for part in parts if part))

    options["mix_profile_label"] = labels
    return options


def get_dataset_trace_ids(database_file, dataset_id):
    """Return all trace IDs associated with one dataset."""
    database_path = _resolve_path(database_file)

    query = """
        SELECT trace_id
        FROM traces
        WHERE dataset_id = ?
        ORDER BY trace_id
    """

    with sqlite3.connect(database_path) as connection:
        rows = connection.execute(
            query,
            (int(dataset_id),)
        ).fetchall()

    return [int(row[0]) for row in rows]


def choose_mixed_profile_trace(database_file, profile_row, rng):
    """Randomly choose one measured trace from the selected workload dataset."""
    trace_ids = get_dataset_trace_ids(
        database_file=database_file,
        dataset_id=profile_row["dataset_id"],
    )

    if trace_ids:
        trace_id = int(rng.choice(trace_ids))
    else:
        representative = profile_row["representative_trace_id"]
        if representative is None or pd.isna(representative):
            raise ValueError(
                f"No trace is available for dataset {profile_row['dataset_id']}."
            )
        trace_id = int(representative)

    return load_database_trace(database_file, trace_id)


def resample_independent_cluster_trace(
    t,
    samples,
    p_base,
    p_amplitude,
    frequency_scale,
    t_start,
    rng,
):
    """Resample one intact measured workload as one independent facility cluster.

    The internal shape of the measured job is preserved. Each workload group
    begins at a random point in its measured trace. If the simulation extends
    beyond an endpoint, reflected-time extension is used instead of circular
    wrapping so that no artificial end-to-start power step is introduced.
    """
    raw_time = samples["time_s"].to_numpy(dtype=float)
    raw_time = raw_time - raw_time[0]

    raw_norm = samples["normalized_power"].to_numpy(dtype=float)
    raw_norm = np.clip(raw_norm, 0.0, 1.0)

    template_duration = raw_time[-1] - raw_time[0]
    if template_duration <= 0:
        raise ValueError("Measured trace must span a positive duration.")

    startup_offset = float(rng.uniform(0.0, template_duration))

    p_out = np.full_like(t, p_base, dtype=float)
    active = t >= t_start

    if np.any(active):
        elapsed = (t[active] - t_start) * frequency_scale
        query_time = reflect_query_time(
            startup_offset + elapsed,
            template_duration,
        )
        measured = np.interp(query_time, raw_time, raw_norm)
        p_out[active] = p_base + p_amplitude * measured

    return np.clip(p_out, 0.0, 1.0), startup_offset


def allocate_cluster_counts(total_clusters, shares):
    """Convert workload percentages into integer cluster counts that sum exactly."""
    total_clusters = max(1, int(total_clusters))

    shares = np.asarray(shares, dtype=float)
    shares = np.clip(shares, 0.0, None)

    if shares.sum() <= 0:
        raise ValueError("At least one workload share must be greater than zero.")

    normalized = shares / shares.sum()
    ideal = normalized * total_clusters
    counts = np.floor(ideal).astype(int)

    remaining = total_clusters - int(counts.sum())

    if remaining > 0:
        fractional = ideal - counts
        order = np.argsort(-fractional)

        for index in order[:remaining]:
            counts[index] += 1

    return counts, normalized


def generate_mixed_database_load(
    t,
    dt,
    params,
    mixed_config,
    rng=None,
):
    """Aggregate synchronized workload groups into one facility GPU waveform.

    Each workload percentage represents one internally synchronized workload
    group. For every active workload group, the model:
      1. randomly selects one measured trace from the chosen dataset,
      2. randomly selects one startup position within that trace,
      3. applies that same trace and timing to all clusters assigned to the group,
      4. weights the group by its requested fraction of facility GPU capacity.

    Different workload groups remain independent from one another, so facility-
    level diversity comes from the mixture of training/inference workload groups,
    not from artificial desynchronization inside a workload group.
    """
    if rng is None:
        rng = np.random.default_rng(0)

    database_file = params["database_file"]
    profiles = get_database_mix_profiles(database_file)

    total_clusters = max(
        1,
        int(mixed_config.get("num_clusters", 16))
    )

    components = mixed_config.get("components", [])
    if not components:
        raise ValueError("Mixed facility mode has no workload components.")

    active_components = [
        component
        for component in components
        if float(component.get("share_percent", 0.0)) > 0.0
    ]

    if not active_components:
        raise ValueError("At least one workload share must be greater than zero.")

    shares = [
        float(component["share_percent"])
        for component in active_components
    ]

    cluster_counts, normalized_shares = allocate_cluster_counts(
        total_clusters,
        shares,
    )

    p_base = float(params.get("P_base", 0.05))
    p_amplitude = float(params.get("P_amplitude", 0.95))
    frequency_scale = float(params.get("frequency_scale", 1.0))
    t_start = float(params.get("Tstart_s", 1.0))

    group_waveforms = []
    group_records = []
    cluster_waveforms = []
    cluster_records = []

    for component_number, (component, cluster_count) in enumerate(
        zip(active_components, cluster_counts),
        start=1,
    ):
        profile_index = int(component["profile_index"])

        if profile_index < 0 or profile_index >= len(profiles):
            raise ValueError(
                f"Mixed-workload profile index {profile_index} is invalid."
            )

        profile = profiles.iloc[profile_index].to_dict()

        # One measured trace and one timing offset for the entire workload group.
        samples, metadata = choose_mixed_profile_trace(
            database_file=database_file,
            profile_row=profile,
            rng=rng,
        )

        waveform, startup_offset = resample_independent_cluster_trace(
            t=t,
            samples=samples,
            p_base=p_base,
            p_amplitude=p_amplitude,
            frequency_scale=frequency_scale,
            t_start=t_start,
            rng=rng,
        )

        capacity_share = float(normalized_shares[component_number - 1])

        group_waveforms.append(waveform)
        group_records.append({
            "group_id": component_number,
            "profile_index": profile_index,
            "profile_label": profile["mix_profile_label"],
            "source_name": profile["source_name"],
            "application_family": profile["application_family"],
            "operating_mode": profile["operating_mode"],
            "inference_type": profile.get("inference_type"),
            "dataset_name": profile["dataset_name"],
            "trace_id": metadata.get("trace_id"),
            "file_name": metadata.get("file_name"),
            "startup_offset_s": startup_offset,
            "allocated_clusters": int(cluster_count),
            "capacity_share_fraction": capacity_share,
        })

        # Repeat the same synchronized group waveform for correlation reporting
        # and cluster-level diagnostics.
        for _ in range(int(cluster_count)):
            cluster_waveforms.append(waveform.copy())
            cluster_records.append({
                "cluster_id": len(cluster_records) + 1,
                "group_id": component_number,
                "profile_label": profile["mix_profile_label"],
                "source_name": profile["source_name"],
                "application_family": profile["application_family"],
                "operating_mode": profile["operating_mode"],
                "inference_type": profile.get("inference_type"),
                "dataset_name": profile["dataset_name"],
                "trace_id": metadata.get("trace_id"),
                "file_name": metadata.get("file_name"),
                "startup_offset_s": startup_offset,
                "capacity_share_fraction": (
                    capacity_share / int(cluster_count)
                    if int(cluster_count) > 0
                    else 0.0
                ),
            })

    if not group_waveforms:
        raise ValueError("No mixed workload groups were generated.")

    group_matrix = np.vstack(group_waveforms)
    weights = np.asarray(normalized_shares, dtype=float)
    weights = weights / weights.sum()

    aggregate = np.average(
        group_matrix,
        axis=0,
        weights=weights,
    )
    aggregate = np.clip(aggregate, 0.0, 1.0)

    tau = float(params.get("Tload_s", 0.0))
    if tau > 0:
        aggregate = first_order_filter(aggregate, dt, tau)

    # Observed correlation across all modeled clusters. Clusters within the same
    # workload group are identical by construction; correlation between groups
    # emerges from the measured traces and independent timing offsets.
    cluster_matrix = np.vstack(cluster_waveforms)

    if cluster_matrix.shape[0] >= 2:
        valid = np.std(cluster_matrix, axis=1) > 1e-12
        if np.count_nonzero(valid) >= 2:
            corr = np.corrcoef(cluster_matrix[valid])
            upper = corr[np.triu_indices_from(corr, k=1)]
            mean_pairwise_corr = float(np.nanmean(upper))
        else:
            mean_pairwise_corr = float("nan")
    else:
        mean_pairwise_corr = 1.0

    # Also report correlation between the workload groups themselves.
    if group_matrix.shape[0] >= 2:
        valid_groups = np.std(group_matrix, axis=1) > 1e-12
        if np.count_nonzero(valid_groups) >= 2:
            group_corr = np.corrcoef(group_matrix[valid_groups])
            upper_group = group_corr[np.triu_indices_from(group_corr, k=1)]
            mean_group_corr = float(np.nanmean(upper_group))
        else:
            mean_group_corr = float("nan")
    else:
        mean_group_corr = 1.0

    diagnostics = {
        "mode": "mixed_database",
        "num_clusters": int(cluster_matrix.shape[0]),
        "num_workload_groups": int(group_matrix.shape[0]),
        "normalized_component_shares": normalized_shares.tolist(),
        "capacity_share_fractions": normalized_shares.tolist(),
        "allocated_cluster_counts": cluster_counts.tolist(),
        "mean_pairwise_cluster_correlation": mean_pairwise_corr,
        "mean_pairwise_group_correlation": mean_group_corr,
        "trace_extension_mode": "reflection",
        "groups": group_records,
        "clusters": cluster_records,
    }

    return aggregate, diagnostics


def simulate_from_config(config):
    sim = config["simulation"]
    facility = config["facility"]
    background = config["background"]
    cooling = config["cooling"]
    ups = config["ups_event"]
    clusters = config["clusters"]

    # Determines different random sequences

    rng = np.random.default_rng(sim["random_seed"])

    duration_s = sim["duration_s"]
    dt = sim["dt"]
    t = np.arange(0.0, duration_s + dt, dt)

    facility_rating_mw = facility["facility_mw"]
    average_utilization = facility.get("average_utilization", 0.82)

    facility_operating_mw = facility_rating_mw * average_utilization

    it_fraction = facility["it_fraction"]
    cooling_fraction = facility["cooling_fraction"]

    # Facility load split between IT, cooling and site support

    p_it_nom = facility_operating_mw * it_fraction
    p_cooling_nom = facility_operating_mw * cooling_fraction
    p_site_support = facility_operating_mw * (1.0 - it_fraction - cooling_fraction)


    # Baseline IT load
    # Splits IT into GPU-related load and static IT load

    p_gpu_capacity = p_it_nom * background["gpu_fraction_of_it"]
    p_static_it = p_it_nom * (1.0 - background["gpu_fraction_of_it"])




    # AI workload generation
    mode = config["ai_model"]["mode"]

    p_ai_workload_delta = np.zeros_like(t)
    q_ai_workload_delta = np.zeros_like(t)
    database_diagnostics = None
    mixed_cluster_diagnostics = None

    if mode == "database_template":
        requested_nodes = clusters.get(
            "requested_nodes", clusters.get("num_clusters", 1)
        )
        requested_gpus_per_node = clusters.get("gpus_per_node", 1)

        p_ai_workload_pu, database_diagnostics = generate_database_template_load(
            t=t,
            dt=dt,
            params=config["ai_model"],
            rng=rng,
            requested_nodes=requested_nodes,
            requested_gpus_per_node=requested_gpus_per_node,
            cluster_sync=clusters["cluster_synchronization"],
        )

        p_ai_workload_delta = (
            p_ai_workload_pu - background["gpu_idle_fraction"]
        ) * p_gpu_capacity

    elif mode == "mixed_database":
        p_ai_workload_pu, mixed_cluster_diagnostics = generate_mixed_database_load(
            t=t,
            dt=dt,
            params=config["ai_model"],
            mixed_config=config["mixed_facility"],
            rng=rng,
        )

        p_ai_workload_delta = (
            p_ai_workload_pu - background["gpu_idle_fraction"]
        ) * p_gpu_capacity

    else:
        raise ValueError(
            f"Unsupported ai_model mode '{mode}'. "
            "Expected 'database_template' or 'mixed_database'."
        )


    # IT load before UPS
    p_gpu_min = p_gpu_capacity * background["gpu_idle_fraction"]

    # Measured database waveform directly commands total GPU loading.
    p_gpu_load = np.clip(
        p_ai_workload_pu * p_gpu_capacity,
        p_gpu_min,
        p_gpu_capacity,
    )


    p_static_it_profile = np.ones_like(t) * p_static_it
    p_it_before_ups = p_static_it_profile + p_gpu_load

    # UPS losses
    # If UPS efficiency is 97%, the grid has to supply slightly more power than the IT equipment actually consumes

    p_it_grid = p_it_before_ups / background["ups_efficiency"]
    p_ups_losses = p_it_grid - p_it_before_ups

    it_loading_pu = p_it_grid / max(p_it_nom, 1e-9)


    # Cooling response
    # Cooling follows IT load, but slowly.

    p_cooling_target = (
        p_cooling_nom * cooling["base_fraction"]
        + p_cooling_nom * cooling["sensitivity_to_it"] * it_loading_pu
    )

    p_cooling = first_order_filter(
        p_cooling_target,
        dt,
        cooling["response_tau_s"]
    )

    p_chiller = p_cooling * cooling["chiller_fraction"]
    p_fan = p_cooling * (1.0 - cooling["chiller_fraction"])


    # Builds data center's reactive power profile

    q_site_support = power_to_q_from_pf(
        p_site_support,
        facility["site_support_pf"]
    )

    q_cooling = power_to_q_from_pf(
        p_cooling,
        cooling["cooling_pf"]
    )

    # Grid-seen facility power

    q_internal = q_site_support + q_cooling + q_ai_workload_delta
    p_internal = p_it_grid + p_cooling + p_site_support

    facility_rating_mw = facility["facility_mw"]

    p_grid = np.minimum(p_internal, facility_rating_mw)

    limit_scale = np.ones_like(p_internal)
    over_limit = p_internal > facility_rating_mw
    limit_scale[over_limit] = facility_rating_mw / p_internal[over_limit]

    q_grid = q_internal * limit_scale


    # Optional undervoltage cessation
    # If enabled, the model drops the load to zero during a voltage event, then ramps it back after recovery

    if ups["enable_uv_cessation"]:
        uv_mask = (
            (t >= ups["uv_event_start_s"])
            & (t < ups["uv_event_end_s"])
        )

        p_grid[uv_mask] = 0.0
        q_grid[uv_mask] = 0.0

        reconnect_mask = t >= ups["uv_event_end_s"]
        ramp = np.clip(
            (t - ups["uv_event_end_s"]) / ups["reconnect_ramp_s"],
            0.0,
            1.0
        )

        p_grid[reconnect_mask] = p_internal[reconnect_mask] * ramp[reconnect_mask]
        q_grid[reconnect_mask] = q_internal[reconnect_mask] * ramp[reconnect_mask]

    
    # DataFrames to store every signal

    df = pd.DataFrame({
        "time_s": t,

        "P_AI_workload_delta_MW": p_ai_workload_delta,
        "P_AI_workload_PU": p_ai_workload_delta,
        "P_static_IT_MW": p_static_it_profile,
        "P_GPU_load_MW": p_gpu_load,
        "P_IT_before_UPS_MW": p_it_before_ups,
        "P_UPS_losses_MW": p_ups_losses,
        "P_ITE_grid_side_MW": p_it_grid,
        "P_cooling_MW": p_cooling,
        "P_chiller_MW": p_chiller,
        "P_fan_MW": p_fan,
        "P_site_support_MW": p_site_support,
        "P_internal_MW": p_internal,
        "P_grid_seen_MW": p_grid,

        "Q_AI_workload_delta_MVAR": q_ai_workload_delta,
        "Q_cooling_MVAR": q_cooling,
        "Q_site_support_MVAR": q_site_support,
        "Q_internal_MVAR": q_internal,
        "Q_grid_seen_MVAR": q_grid
    })

    # Legacy second return value retained for UI compatibility.
    event_log = pd.DataFrame()

    if mode == "database_template":
        df.attrs["database_reference"] = database_diagnostics

    if mode == "mixed_database":
        df.attrs["mixed_facility_reference"] = mixed_cluster_diagnostics

    return df, event_log


# ============================================================
# Metrics
# ============================================================

def summarize_profile(df, analysis_start_s=0.0):
    """Summarize the grid-seen profile after an optional startup exclusion.

    ``analysis_start_s`` is useful for steady-state power-system studies because
    simulation initialization can otherwise dominate maximum-ramp and
    peak-to-peak metrics.
    """
    analysis_start_s = max(0.0, float(analysis_start_s))

    analysis = df[df["time_s"] >= analysis_start_s]
    if len(analysis) < 2:
        analysis = df

    t = analysis["time_s"].to_numpy(dtype=float)
    p = analysis["P_grid_seen_MW"].to_numpy(dtype=float)
    q = analysis["Q_grid_seen_MVAR"].to_numpy(dtype=float)

    dt_values = np.diff(t)
    dp = np.diff(p)
    valid = dt_values > 0
    ramp = dp[valid] / dt_values[valid] if np.any(valid) else np.array([0.0])

    return {
        "analysis_start_s": analysis_start_s,
        "mean_P_MW": float(np.mean(p)),
        "min_P_MW": float(np.min(p)),
        "max_P_MW": float(np.max(p)),
        "std_P_MW": float(np.std(p)),
        "peak_to_peak_P_MW": float(np.max(p) - np.min(p)),
        "max_ramp_up_MW_per_s": float(np.max(ramp)),
        "max_ramp_down_MW_per_s": float(np.min(ramp)),
        "p95_abs_ramp_MW_per_s": float(np.percentile(np.abs(ramp), 95)),
        "mean_Q_MVAR": float(np.mean(q)),
        "std_Q_MVAR": float(np.std(q)),
    }


# Creates the APA-ready file
