import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import requests
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from preprocessing import (
    SENSOR_COLS,
    TARGET_COLS,
    fit_iqr_bounds,
    apply_iqr_filter,
    add_ema_features,
    prepare_datasets,
)
from models import train_and_evaluate, predict_sequential_pipeline
from llm_advisor import generate_farmer_advice

# Page Configuration
st.set_page_config(
    page_title="Nasgh Graduation Project",
    page_icon="🌱",
    layout="wide",
)

st.title("🌱 Nasgh Graduation Project")
st.caption(
    "Interactive Step-by-Step AI Pipeline: 30-Reading Sensor Batch ➔ IQR ➔ EMA ➔ Linear Regression ➔ Decision Tree ➔ LLM"
)

SENSOR_UNITS = {
    "N": "mg/kg",
    "P": "mg/kg",
    "K": "mg/kg",
    "pH": "pH",
    "T": "°C",
    "M": "%",
    "S": "dS/m",
}

SENSOR_DISPLAY_LABELS = {
    col: f"{col} ({unit})" for col, unit in SENSOR_UNITS.items()
}


@st.cache_resource
def load_pipeline(ema_span: int, _version: int = 2):
    train_raw = pd.read_csv("training_data.csv")
    iqr_bounds = fit_iqr_bounds(train_raw, SENSOR_COLS)
    train_df, test_df, feature_cols, target_cols, stats = prepare_datasets(
        train_path="training_data.csv",
        test_path="test_data.csv",
        span=ema_span,
    )
    artifacts = train_and_evaluate(train_df, test_df, feature_cols, target_cols)
    return train_df, test_df, feature_cols, target_cols, stats, artifacts, iqr_bounds


def generate_30_sensor_readings(seed: int = 10) -> tuple[pd.DataFrame, str]:
    """
    Generate realistic 30-reading sensor bursts across 6 distinct Omani soil scenarios
    with realistic variation, slight time drift, and 2 to 6 randomized sensor glitches.
    """
    rng = np.random.default_rng(seed)
    n = 30
    scenarios = [
        (
            "High pH + Potassium (K) Deficiency → Class 4 (Potassium Sulfate SOP)",
            {"N": 65.0, "P": 25.0, "K": 140.0, "pH": 7.72, "T": 33.5, "M": 24.0, "S": 1.75},
        ),
        (
            "High Salinity Stress (EC > 2.4) → Class 1 (Leaching Irrigation First)",
            {"N": 54.0, "P": 22.0, "K": 175.0, "pH": 7.42, "T": 34.5, "M": 21.0, "S": 2.95},
        ),
        (
            "Extreme Heat + Dry Soil → Class 2 (Split Night/Dawn Drip + Seaweed)",
            {"N": 58.0, "P": 24.0, "K": 180.0, "pH": 7.28, "T": 41.2, "M": 16.5, "S": 1.65},
        ),
        (
            "High pH + Dual N & K Deficiency → Class 3 (Dual Acidifying N-K Blend)",
            {"N": 38.0, "P": 25.0, "K": 135.0, "pH": 7.78, "T": 32.0, "M": 25.5, "S": 1.55},
        ),
        (
            "High pH + Phosphorus (P) Deficiency → Class 6 (MAP + Chelated Fe/Zn)",
            {"N": 68.0, "P": 12.5, "K": 195.0, "pH": 7.66, "T": 30.8, "M": 27.0, "S": 1.48},
        ),
        (
            "Balanced Soil Conditions → Class 10 (Standard Balanced NPK Fertigation)",
            {"N": 61.0, "P": 24.0, "K": 188.0, "pH": 7.10, "T": 28.5, "M": 31.0, "S": 1.30},
        ),
    ]

    scenario_name, base = scenarios[seed % len(scenarios)]
    drift = np.linspace(-1.0, 1.0, n)

    df = pd.DataFrame(
        {
            "Reading #": range(1, n + 1),
            "N": np.clip(np.round(base["N"] + rng.uniform(-3, 3) + rng.normal(0, 1.8, n) + drift * 1.2, 1), 5, 150),
            "P": np.clip(np.round(base["P"] + rng.uniform(-1.5, 1.5) + rng.normal(0, 0.8, n) + drift * 0.5, 1), 2, 80),
            "K": np.clip(np.round(base["K"] + rng.uniform(-5, 5) + rng.normal(0, 3.0, n) + drift * 2.0, 1), 40, 350),
            "pH": np.clip(np.round(base["pH"] + rng.uniform(-0.08, 0.08) + rng.normal(0, 0.06, n), 2), 5.0, 9.5),
            "T": np.clip(np.round(base["T"] + rng.uniform(-1.5, 1.5) + rng.normal(0, 1.1, n) + drift * 0.8, 1), 10.0, 55.0),
            "M": np.clip(np.round(base["M"] + rng.uniform(-2.0, 2.0) + rng.normal(0, 1.2, n) - drift * 1.0, 1), 5.0, 65.0),
            "S": np.clip(np.round(base["S"] + rng.uniform(-0.1, 0.1) + rng.normal(0, 0.07, n), 2), 0.3, 6.0),
        }
    )

    num_glitches = int(rng.integers(2, 7))
    glitch_rows = rng.choice(range(1, n - 1), size=num_glitches, replace=False)

    glitch_generators = {
        "T": lambda: round(float(rng.uniform(75.0, 98.0)), 1),
        "M": lambda: round(float(rng.uniform(88.0, 99.5)), 1),
        "S": lambda: round(float(rng.uniform(7.5, 12.5)), 2),
        "pH": lambda: round(float(rng.choice([rng.uniform(1.5, 3.2), rng.uniform(11.0, 13.8)])), 2),
        "N": lambda: round(float(rng.uniform(220.0, 350.0)), 1),
        "P": lambda: round(float(rng.uniform(130.0, 220.0)), 1),
        "K": lambda: round(float(rng.uniform(420.0, 600.0)), 1),
    }

    for row_idx in glitch_rows:
        col = str(rng.choice(["T", "M", "S", "pH", "N", "P", "K"]))
        df.loc[row_idx, col] = glitch_generators[col]()

    return df, scenario_name


def fetch_sensor_batch(endpoint_url: str) -> pd.DataFrame:
    response = requests.get(endpoint_url, timeout=6)
    response.raise_for_status()
    data = response.json()

    if isinstance(data, list):
        records = [item for item in data if isinstance(item, dict)]
    elif isinstance(data, dict):
        if all(k in data for k in SENSOR_COLS):
            records = [data]
        else:
            records = [v for v in data.values() if isinstance(v, dict)]
    else:
        raise ValueError("Unsupported JSON structure from sensor endpoint.")

    if not records:
        raise ValueError("No valid sensor records found in endpoint response.")

    df = pd.DataFrame(records)[SENSOR_COLS].astype(float).tail(30).reset_index(drop=True)
    df.insert(0, "Reading #", range(1, len(df) + 1))
    return df


def inspect_iqr_anomalies(raw_df: pd.DataFrame, bounds: dict):
    annotated = raw_df.copy()
    reasons = []
    cell_flags = pd.DataFrame(False, index=annotated.index, columns=annotated.columns)

    for idx, row in annotated.iterrows():
        row_reasons = []
        for col, (low, high) in bounds.items():
            if col in annotated.columns:
                val = float(row[col])
                if val < low or val > high:
                    cell_flags.loc[idx, col] = True
                    row_reasons.append(f"{col}={val:.2f} (Valid: {low:.2f}–{high:.2f})")
        if row_reasons:
            reasons.append("❌ DROPPED: " + ", ".join(row_reasons))
        else:
            reasons.append("✅ Valid")

    annotated["IQR Status & Reason"] = reasons

    def highlight_outliers(df_view):
        styles = pd.DataFrame("", index=df_view.index, columns=df_view.columns)
        for idx in df_view.index:
            is_bad_row = cell_flags.loc[idx].any()
            if is_bad_row:
                styles.loc[idx, :] = "background-color: #fee2e2; color: #991b1b;"
                for col in SENSOR_COLS:
                    if cell_flags.loc[idx, col]:
                        styles.loc[idx, col] = (
                            "background-color: #ef4444; color: #ffffff; font-weight: bold;"
                        )
        return styles

    styled_df = annotated.style.apply(highlight_outliers, axis=None).format(
        {col: "{:.2f}" for col in SENSOR_COLS}
    )
    return annotated, styled_df


def render_decision_tree_visual(dt_classifier, dt_feature_cols, sensor_dict, pipeline_pred):
    sample_df = pd.DataFrame(
        [
            {
                "pH": float(sensor_dict["pH"]),
                "S": float(sensor_dict["S"]),
                "T": float(sensor_dict["T"]),
                "M": float(sensor_dict["M"]),
                "pred_irrigation_L": float(pipeline_pred["irrigation_liters"]),
                "pred_N_g": float(pipeline_pred["fertilizer_N_g"]),
                "pred_P_g": float(pipeline_pred["fertilizer_P_g"]),
                "pred_K_g": float(pipeline_pred["fertilizer_K_g"]),
            }
        ]
    )[dt_feature_cols]

    tree_ = dt_classifier.tree_
    node_indicator = dt_classifier.decision_path(sample_df)
    active_path = list(node_indicator.indices[node_indicator.indptr[0] : node_indicator.indptr[1]])

    def subtree_classes(nid):
        l_c, r_c = tree_.children_left[nid], tree_.children_right[nid]
        if l_c == r_c:
            return {int(np.argmax(tree_.value[nid][0]))}
        return subtree_classes(l_c) | subtree_classes(r_c)

    effective_active_path = []
    visible_nodes = set()

    for nid in active_path:
        effective_active_path.append(nid)
        visible_nodes.add(nid)
        l_child, r_child = tree_.children_left[nid], tree_.children_right[nid]
        if l_child != r_child:
            if len(subtree_classes(nid)) == 1:
                break
            visible_nodes.add(l_child)
            visible_nodes.add(r_child)

    active_set = set(effective_active_path)

    path_steps = []
    for node_id in effective_active_path:
        l_c, r_c = tree_.children_left[node_id], tree_.children_right[node_id]
        if l_c != r_c and (l_c in visible_nodes and r_c in visible_nodes):
            feat_name = dt_feature_cols[tree_.feature[node_id]]
            threshold = tree_.threshold[node_id]
            val = float(sample_df.iloc[0][feat_name])
            if val <= threshold:
                sign, branch = "<=", "True (Left)"
            else:
                sign, branch = ">", "False (Right)"
            path_steps.append(
                f"Node {node_id}: `{feat_name}` ({val:.2f}) <= {threshold:.2f}  ➔  **{branch}** ({val:.2f} {sign} {threshold:.2f})"
            )
        else:
            path_steps.append(f"Leaf Node {node_id}: **Final Decision Reached**")

    positions = {}
    leaf_slot = [0]

    def assign_positions(nid, depth):
        l_child, r_child = tree_.children_left[nid], tree_.children_right[nid]
        has_visible_children = (l_child in visible_nodes) and (r_child in visible_nodes)
        if not has_visible_children:
            positions[nid] = (leaf_slot[0] * 4.2, -depth * 2.5)
            leaf_slot[0] += 1
        else:
            assign_positions(l_child, depth + 1)
            assign_positions(r_child, depth + 1)
            positions[nid] = ((positions[l_child][0] + positions[r_child][0]) / 2.0, -depth * 2.5)

    assign_positions(0, 0)

    short_classes = [c.split("(")[0].strip()[:32] for c in dt_classifier.classes_]
    max_depth_reached = max(0, len(effective_active_path) - 1)
    fig_width = max(12, leaf_slot[0] * 3.4)
    fig_height = max(5.5, (max_depth_reached + 1) * 1.9)

    fig, ax = plt.subplots(figsize=(fig_width, fig_height), dpi=140)
    box_w, box_h = 3.5, 1.35

    for nid in visible_nodes:
        l_child, r_child = tree_.children_left[nid], tree_.children_right[nid]
        if l_child in visible_nodes and r_child in visible_nodes:
            px, py = positions[nid]
            for child_id, branch_label in [(l_child, "True"), (r_child, "False")]:
                cx, cy = positions[child_id]
                is_active_edge = (nid in active_set) and (child_id in active_set)
                edge_color = "#16a34a" if is_active_edge else "#000000"
                edge_width = 3.2 if is_active_edge else 1.3

                arrow = FancyArrowPatch(
                    (px, py - box_h / 2),
                    (cx, cy + box_h / 2),
                    arrowstyle="-|>,head_length=7,head_width=4",
                    color=edge_color,
                    linewidth=edge_width,
                    zorder=5 if is_active_edge else 2,
                )
                ax.add_patch(arrow)

                mid_x = px * 0.65 + cx * 0.35
                mid_y = (py - box_h / 2) * 0.65 + (cy + box_h / 2) * 0.35
                ax.text(
                    mid_x,
                    mid_y,
                    branch_label,
                    fontsize=8.5,
                    fontweight="bold" if is_active_edge else "normal",
                    color="#15803d" if is_active_edge else "#000000",
                    ha="center",
                    va="center",
                    bbox=dict(
                        boxstyle="round,pad=0.15",
                        facecolor="white",
                        edgecolor="none",
                        alpha=0.85,
                    ),
                    zorder=6,
                )

    for nid, (x, y) in positions.items():
        l_child, r_child = tree_.children_left[nid], tree_.children_right[nid]
        has_visible_children = (l_child in visible_nodes) and (r_child in visible_nodes)
        is_active = nid in active_set
        is_final_decision = is_active and (not has_visible_children)
        is_pruned_sibling = (not is_active) and (l_child != r_child)

        class_idx = int(np.argmax(tree_.value[nid][0]))
        class_name = short_classes[class_idx]
        n_samples = int(tree_.n_node_samples[nid])

        if not has_visible_children and is_active:
            label_text = f"Leaf Decision\nsamples = {n_samples}\nclass = {class_name}"
        elif l_child == r_child:
            label_text = f"Leaf Decision\nsamples = {n_samples}\nclass = {class_name}"
        else:
            feat_name = dt_feature_cols[tree_.feature[nid]]
            thresh = tree_.threshold[nid]
            suffix = "\n(Subtree collapsed)" if is_pruned_sibling else ""
            label_text = (
                f"{feat_name} <= {thresh:.2f}\nsamples = {n_samples}\nclass = {class_name}{suffix}"
            )

        if is_final_decision:
            fc, ec, lw, tc = "#bbf7d0", "#16a34a", 3.0, "#0f172a"
        elif is_active:
            fc, ec, lw, tc = "#dcfce7", "#16a34a", 2.4, "#0f172a"
        else:
            fc, ec, lw, tc = "#f8fafc", "#000000", 1.2, "#334155"

        box = FancyBboxPatch(
            (x - box_w / 2, y - box_h / 2),
            box_w,
            box_h,
            boxstyle="round,pad=0.08,rounding_size=0.15",
            facecolor=fc,
            edgecolor=ec,
            linewidth=lw,
            zorder=4 if is_active else 3,
        )
        ax.add_patch(box)
        ax.text(
            x,
            y,
            label_text,
            ha="center",
            va="center",
            fontsize=8.5,
            fontweight="bold" if is_active else "normal",
            color=tc,
            zorder=7,
        )

    xs = [p[0] for p in positions.values()]
    ys = [p[1] for p in positions.values()]
    ax.set_xlim(min(xs) - box_w * 0.7, max(xs) + box_w * 0.7)
    ax.set_ylim(min(ys) - box_h * 0.8, max(ys) + box_h * 0.8)
    ax.axis("off")
    ax.set_title(
        "Pruned Decision Path View (Green = Active Path | Black = Unchosen Immediate Sibling Branch)",
        fontsize=12,
        fontweight="bold",
        pad=10,
    )
    plt.tight_layout()
    return fig, path_steps


def compute_dt_benchmark_metrics(artifacts, test_df, feature_cols):
    dt_metrics = artifacts.get("dt_metrics", {})
    acc = float(dt_metrics.get("accuracy", 0.0))
    precision = dt_metrics.get("precision")
    recall = dt_metrics.get("recall")
    f1 = dt_metrics.get("f1") or dt_metrics.get("f1_score")

    if any(v is None for v in (precision, recall, f1)):
        label_candidates = [
            "recommendation",
            "final_recommendation",
            "action",
            "policy",
            "label",
            "class",
            "target",
            "decision",
        ]
        label_col = next((c for c in label_candidates if c in test_df.columns), None)
        if label_col is not None:
            y_true = test_df[label_col].astype(str).tolist()
            y_pred = []
            for _, row in test_df.iterrows():
                sensor_dict = {c: float(row[c]) for c in SENSOR_COLS}
                for c in SENSOR_COLS:
                    sensor_dict[f"{c}_EMA"] = float(row[f"{c}_EMA"])
                pred = predict_sequential_pipeline(artifacts, sensor_dict, feature_cols)
                y_pred.append(str(pred["final_recommendation"]))

            acc = float(accuracy_score(y_true, y_pred))
            precision = float(precision_score(y_true, y_pred, average="weighted", zero_division=0))
            recall = float(recall_score(y_true, y_pred, average="weighted", zero_division=0))
            f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))

    return {
        "accuracy": acc,
        "precision": float(precision) if precision is not None else None,
        "recall": float(recall) if recall is not None else None,
        "f1": float(f1) if f1 is not None else None,
    }


def reset_step_states():
    for k in ["step1_done", "step2_done", "step3_done", "step4_done", "step5_done"]:
        st.session_state[k] = False


# ==========================================
# Sidebar Navigation & Settings
# ==========================================
with st.sidebar:
    st.header("Navigation")
    page = st.radio(
        "Go to:",
        options=["🎛️ Interactive Pipeline Walkthrough", "🧪 Full Dataset Benchmarks"],
        index=0,
    )

    st.divider()
    st.header("Pipeline & LLM Settings")
    ema_span = st.slider("EMA Smoothing Window (Span)", min_value=2, max_value=15, value=5)
    gemini_api_key = st.text_input(
        "Gemini API Key (LLM Stage)", type="password", placeholder="AIzaSy..."
    )
    advice_lang = st.selectbox("LLM Output Language", options=["English", "Arabic"], index=0)

    if st.button("🔄 Reset All Demo Steps", use_container_width=True):
        reset_step_states()
        st.rerun()

train_df, test_df, feature_cols, target_cols, stats, artifacts, iqr_bounds = load_pipeline(
    ema_span
)

for key in ["step1_done", "step2_done", "step3_done", "step4_done", "step5_done"]:
    if key not in st.session_state:
        st.session_state[key] = False

if "sim_counter" not in st.session_state:
    st.session_state.sim_counter = 10

if "sensor_buffer" not in st.session_state:
    st.session_state.sensor_buffer, st.session_state.scenario_name = generate_30_sensor_readings(
        seed=st.session_state.sim_counter
    )


# ==========================================
# PAGE 1: INTERACTIVE STEP-BY-STEP WALKTHROUGH
# ==========================================
if page == "🎛️ Interactive Pipeline Walkthrough":

    st.subheader(
        f"📡 Stage 0: Raw Soil Sensor Batch ({len(st.session_state.sensor_buffer)} Readings)"
    )

    col_src, col_act1, col_act2 = st.columns([2, 1, 1])
    source_mode = col_src.selectbox(
        "Sensor Source:",
        options=["Simulated 30-Reading Sensor Stream", "Live Firebase / ESP32 Endpoint"],
        label_visibility="collapsed",
    )

    if source_mode == "Live Firebase / ESP32 Endpoint":
        c_url, c_fetch = st.columns([4, 1])
        sensor_url = c_url.text_input(
            "Endpoint URL:",
            value="https://your-project-id-default-rtdb.firebaseio.com/sensor_batch.json",
            label_visibility="collapsed",
        )
        if c_fetch.button("📥 Pull Batch (~30)", use_container_width=True):
            try:
                batch_df = fetch_sensor_batch(sensor_url)
                st.session_state.sensor_buffer = batch_df
                st.session_state.scenario_name = "Live Firebase / ESP32 Telemetry"
                st.session_state.sim_counter += 1
                reset_step_states()
                st.success(f"Fetched {len(batch_df)} readings from sensor endpoint!")
                st.rerun()
            except Exception as e:
                st.error(f"Sensor fetch error: {e}")
    else:
        if col_act1.button("🎲 Generate New 30 Readings", use_container_width=True):
            st.session_state.sim_counter += 1
            st.session_state.sensor_buffer, st.session_state.scenario_name = (
                generate_30_sensor_readings(seed=st.session_state.sim_counter)
            )
            reset_step_states()
            st.rerun()

        if col_act2.button("⚠️ Inject Random Glitches", use_container_width=True):
            buf = st.session_state.sensor_buffer.copy()
            rng_btn = np.random.default_rng()
            num_g = int(rng_btn.integers(2, 7))
            rows = rng_btn.choice(range(len(buf)), size=num_g, replace=False)
            for r in rows:
                col = str(rng_btn.choice(["T", "M", "S", "pH"]))
                if col == "T":
                    buf.loc[r, "T"] = round(float(rng_btn.uniform(75.0, 98.0)), 1)
                elif col == "M":
                    buf.loc[r, "M"] = round(float(rng_btn.uniform(88.0, 99.5)), 1)
                elif col == "S":
                    buf.loc[r, "S"] = round(float(rng_btn.uniform(7.5, 12.5)), 2)
                else:
                    buf.loc[r, "pH"] = round(float(rng_btn.uniform(11.0, 13.8)), 2)
            st.session_state.sensor_buffer = buf
            st.session_state.sim_counter += 1
            reset_step_states()
            st.rerun()

    st.caption(
        f"**Active Scenario:** {st.session_state.scenario_name} — scrollable & editable:"
    )
    edited_buffer = st.data_editor(
        st.session_state.sensor_buffer,
        use_container_width=True,
        hide_index=True,
        height=230,
        key=f"raw_editor_{st.session_state.sim_counter}",
        column_config={
            col: st.column_config.NumberColumn(SENSOR_DISPLAY_LABELS[col])
            for col in SENSOR_COLS
        },
    )
    st.session_state.sensor_buffer = edited_buffer

    st.divider()

    st.subheader("🧹 Stage 1: IQR (Interquartile Range) — Outlier Detection & Removal")
    if st.button("▶️ Run Stage 1: Execute IQR Filter", type="primary"):
        st.session_state.step1_done = True

    if st.session_state.step1_done:
        raw_df = st.session_state.sensor_buffer.copy()
        clean_df = apply_iqr_filter(raw_df, iqr_bounds)
        removed_count = len(raw_df) - len(clean_df)
        st.session_state.clean_buffer = clean_df

        c1, c2, c3 = st.columns(3)
        c1.metric("Raw Readings Received", f"{len(raw_df)}")
        c2.metric(
            "Outliers Highlighted & Dropped",
            f"{removed_count}",
            delta=f"-{removed_count} faulty" if removed_count > 0 else "Clean",
            delta_color="inverse",
        )
        c3.metric("Valid Readings Passed to EMA", f"{len(clean_df)}")

        _, styled_iqr_table = inspect_iqr_anomalies(raw_df, iqr_bounds)
        st.markdown(
            "**IQR Inspection Table (Anomalous Values Highlighted in Red with Removal Reason):**"
        )

        iqr_col_config = {
            col: st.column_config.NumberColumn(SENSOR_DISPLAY_LABELS[col], format="%.2f")
            for col in SENSOR_COLS
        }

        st.dataframe(
            styled_iqr_table,
            use_container_width=True,
            hide_index=True,
            height=300,
            column_config=iqr_col_config,
        )

        with st.expander(f"View Final Cleaned Dataset ({len(clean_df)} Valid Rows Passed to Stage 2)"):
            st.dataframe(
                clean_df,
                use_container_width=True,
                hide_index=True,
                column_config=iqr_col_config,
            )
    else:
        st.info(
            "Click **Run Stage 1: Execute IQR Filter** above to highlight anomalous readings in red and remove them."
        )

    st.divider()

    st.subheader("📈 Stage 2: EMA (Exponential Moving Average) — Noise Smoothing")
    if st.button(
        "▶️ Run Stage 2: Execute EMA Smoothing",
        type="primary",
        disabled=not st.session_state.step1_done,
    ):
        st.session_state.step2_done = True

    if st.session_state.step2_done:
        clean_df = st.session_state.clean_buffer
        ema_df = add_ema_features(clean_df, SENSOR_COLS, span=ema_span)
        st.session_state.ema_buffer = ema_df

        latest_row = ema_df.iloc[-1]
        st.session_state.latest_ema_row = latest_row

        ema_summary = pd.DataFrame(
            {
                "Sensor": SENSOR_COLS,
                "Unit": [SENSOR_UNITS[c] for c in SENSOR_COLS],
                "Latest Clean": [round(float(latest_row[c]), 2) for c in SENSOR_COLS],
                f"EMA (span={ema_span})": [
                    round(float(latest_row[f"{c}_EMA"]), 2) for c in SENSOR_COLS
                ],
            }
        )
        st.markdown("**Stabilized Output (Fed to Stage 3):**")
        st.dataframe(ema_summary, use_container_width=True, hide_index=True)
    else:
        st.info("Complete Stage 1 first, then click **Run Stage 2: Execute EMA Smoothing**.")

    st.divider()

    st.subheader("📐 Stage 3: Linear Regression — Exact Water & Fertilizer Calculation")
    if st.button(
        "▶️ Run Stage 3: Execute Linear Regression",
        type="primary",
        disabled=not st.session_state.step2_done,
    ):
        st.session_state.step3_done = True

    if st.session_state.step3_done:
        latest_row = st.session_state.latest_ema_row
        sensor_dict = {c: float(latest_row[c]) for c in SENSOR_COLS}
        for c in SENSOR_COLS:
            sensor_dict[f"{c}_EMA"] = float(latest_row[f"{c}_EMA"])

        pipeline_pred = predict_sequential_pipeline(artifacts, sensor_dict, feature_cols)
        st.session_state.pipeline_pred = pipeline_pred
        st.session_state.final_sensor_dict = sensor_dict

        st.caption("Estimated resource demand per square meter (m²):")
        o1, o2, o3, o4 = st.columns(4)
        o1.metric("💧 Irrigation Water / m²", f"{pipeline_pred['irrigation_liters']} L/m²")
        o2.metric("🌿 Nitrogen Demand (N) / m²", f"{pipeline_pred['fertilizer_N_g']} g/m²")
        o3.metric("🧪 Phosphorus Demand (P) / m²", f"{pipeline_pred['fertilizer_P_g']} g/m²")
        o4.metric("⚡ Potassium Demand (K) / m²", f"{pipeline_pred['fertilizer_K_g']} g/m²")
    else:
        st.info("Complete Stage 2 first, then click **Run Stage 3: Execute Linear Regression**.")

    st.divider()

    st.subheader("🌳 Stage 4: Decision Tree — Highlighted Decision Path & Safe Alternative")
    if st.button(
        "▶️ Run Stage 4: Execute Decision Tree",
        type="primary",
        disabled=not st.session_state.step3_done,
    ):
        st.session_state.step4_done = True

    if st.session_state.step4_done:
        pred = st.session_state.pipeline_pred
        s_in = st.session_state.final_sensor_dict

        st.warning(f"**Decision Tree Classification Output:** {pred['final_recommendation']}")

        tree_fig, path_steps = render_decision_tree_visual(
            artifacts["dt_classifier"],
            artifacts["dt_feature_cols"],
            s_in,
            pred,
        )

        st.markdown("#### 🔍 Exact Decision Path Traversed:")
        for step_str in path_steps:
            st.markdown(f"- {step_str}")

        st.markdown("#### 🌲 Decision Tree Diagram (Pruned to Active Path & Immediate Siblings):")
        st.pyplot(tree_fig, use_container_width=True)
        plt.close(tree_fig)
    else:
        st.info("Complete Stage 3 first, then click **Run Stage 4: Execute Decision Tree**.")

    st.divider()

    st.subheader("🤖 Stage 5: LLM Advisor — Final Farmer-Friendly Action Plan")
    if st.button(
        "▶️ Run Stage 5: Generate Final LLM Recommendation",
        type="primary",
        disabled=not st.session_state.step4_done,
    ):
        st.session_state.step5_done = True

    if st.session_state.step5_done:
        with st.spinner("Translating ML outputs into clear field guidance via LLM..."):
            advice_text, source_badge = generate_farmer_advice(
                sensor_readings=st.session_state.final_sensor_dict,
                pipeline_result=st.session_state.pipeline_pred,
                api_key=gemini_api_key,
                language=advice_lang,
            )
        st.success(advice_text)
        st.caption(f"Generated via: {source_badge}")
    else:
        st.info("Complete Stage 4 first, then click **Run Stage 5: Generate Final LLM Recommendation**.")


# ==========================================
# PAGE 2: FULL DATASET BENCHMARKS
# ==========================================
elif page == "🧪 Full Dataset Benchmarks":
    st.subheader("1. Outlier Filtering (IQR) & Signal Smoothing (EMA) on Datasets")

    overall_lr_r2_pct = artifacts["lr_metrics"]["overall_R2"] * 100
    dt_bench = compute_dt_benchmark_metrics(artifacts, test_df, feature_cols)
    overall_dt_acc_pct = dt_bench["accuracy"] * 100
    total_system_pct = (overall_lr_r2_pct + overall_dt_acc_pct) / 2.0

    sensor_to_plot = st.selectbox(
        "Select Sensor to Inspect EMA Signal Smoothing (on test_data.csv):",
        options=SENSOR_COLS,
        index=4,
    )

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=test_df["timestamp"],
            y=test_df[sensor_to_plot],
            mode="lines+markers",
            name=f"Clean Reading ({SENSOR_DISPLAY_LABELS[sensor_to_plot]})",
            line=dict(color="#94a3b8", width=1.5),
            marker=dict(size=4),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=test_df["timestamp"],
            y=test_df[f"{sensor_to_plot}_EMA"],
            mode="lines",
            name=f"EMA Smoothed ({sensor_to_plot}_EMA)",
            line=dict(color="#16a34a", width=3),
        )
    )
    fig.update_layout(
        title=f"IQR-Cleaned Signal vs. EMA Trend ({SENSOR_DISPLAY_LABELS[sensor_to_plot]})",
        xaxis_title="Timestamp (2026)",
        yaxis_title=SENSOR_DISPLAY_LABELS[sensor_to_plot],
        height=350,
        margin=dict(l=20, r=20, t=45, b=20),
    )
    st.plotly_chart(fig, use_container_width=True)

    st.divider()

    # ------------------------------------------
    # STAGE 3 BENCHMARK: LINEAR REGRESSION
    # ------------------------------------------
    st.subheader("2. Stage 3 Evaluation: Linear Regression (Quantity Estimation)")

    st.markdown(
        f"**Overall Multi-Output $R^2$ Score:** **`{overall_lr_r2_pct:.2f}%`**"
    )

    st.markdown("**How Each Test Was Done:**")
    st.markdown(
        """
- The model was trained on the cleaned and EMA-smoothed **`training_data.csv`** (`N = {train_n}` rows) using the soil sensor features (`N, P, K, pH, T, M, S` and their corresponding EMA values).
- Predictions were generated on the unseen **`test_data.csv`** (`N = {test_n}` rows) after applying the same IQR filter and EMA smoothing.
- Each predicted output ($\\hat{{y}}_i$) for Irrigation Water, Nitrogen, Phosphorus, and Potassium was compared against the actual ground-truth value ($y_i$) using three standard regression tests:
  - **$R^2$ (Coefficient of Determination):** Measures the percentage of variance explained by the model (higher is better; 100% = exact match).
  - **MAE (Mean Absolute Error):** Measures the average absolute difference between predicted and actual demand in the output's unit (L/m² or g/m²).
  - **MSE (Mean Squared Error):** Squares each error before averaging, heavily penalizing large prediction errors.
""".format(
            train_n=stats["train_after"], test_n=stats["test_after"]
        )
    )

    eq_c1, eq_c2, eq_c3 = st.columns(3)
    with eq_c1:
        st.markdown("**R² Score Equation**")
        st.latex(r"R^2 = 1 - \frac{\sum_{i=1}^{n}(y_i - \hat{y}_i)^2}{\sum_{i=1}^{n}(y_i - \bar{y})^2}")
    with eq_c2:
        st.markdown("**MAE Equation**")
        st.latex(r"\text{MAE} = \frac{1}{n}\sum_{i=1}^{n}|y_i - \hat{y}_i|")
    with eq_c3:
        st.markdown("**MSE Equation**")
        st.latex(r"\text{MSE} = \frac{1}{n}\sum_{i=1}^{n}(y_i - \hat{y}_i)^2")

    target_labels = {
        "irrigation_liters": "Irrigation Water (Liters / m²)",
        "fertilizer_N_g": "Nitrogen Fertilizer N (g / m²)",
        "fertilizer_P_g": "Phosphorus Fertilizer P (g / m²)",
        "fertilizer_K_g": "Potassium Fertilizer K (g / m²)",
    }

    lr_rows = []
    for t_key, t_label in target_labels.items():
        m = artifacts["lr_metrics"]["per_target"][t_key]
        lr_rows.append(
            {
                "Target Output": t_label,
                "R² Score": f"{m['R2']:.4f}",
                "R² Percentage (%)": f"{m['R2'] * 100:.2f}%",
                "MAE (Mean Absolute Error)": f"{m['MAE']:.4f}",
                "MSE (Mean Squared Error)": f"{m['MSE']:.4f}",
            }
        )
    st.dataframe(pd.DataFrame(lr_rows), use_container_width=True, hide_index=True)

    # 4 Interactive Linear Regression Graphs (X = Measured Value, Y = Needed Amount)
    st.markdown("#### 📈 Linear Regression Graphs (Click Legend Items to Show Test Samples & Best-Fit Line)")
    st.caption(
        "By default only **Training Samples** are shown. Click **Test Samples** or **Best-Fit Line** in each graph's legend to display them. "
        "Each chart is a 2D projection of the **multivariate** Linear Regression model, which uses all 7 sensors and their EMA values."
    )

    x_sensor_map = {
        "irrigation_liters": ("M", "Measured Soil Moisture M (%)"),
        "fertilizer_N_g": ("N", "Measured Soil Nitrogen N (mg/kg)"),
        "fertilizer_P_g": ("P", "Measured Soil Phosphorus P (mg/kg)"),
        "fertilizer_K_g": ("K", "Measured Soil Potassium K (mg/kg)"),
    }
    y_amount_map = {
        "irrigation_liters": "Needed Water (L/m²)",
        "fertilizer_N_g": "Needed Nitrogen (g/m²)",
        "fertilizer_P_g": "Needed Phosphorus (g/m²)",
        "fertilizer_K_g": "Needed Potassium (g/m²)",
    }

    target_keys = list(target_labels.keys())

    y_test_pred_all = np.maximum(0.0, artifacts["lr_model"].predict(test_df[feature_cols]))
    y_test_pred_df = pd.DataFrame(y_test_pred_all, columns=target_cols, index=test_df.index)

    lr_coefs = artifacts["lr_model"].coef_

    for row_idx in range(0, len(target_keys), 2):
        g_col1, g_col2 = st.columns(2)
        for col_widget, t_key in zip([g_col1, g_col2], target_keys[row_idx : row_idx + 2]):
            x_col, x_label = x_sensor_map[t_key]
            y_label = y_amount_map[t_key]

            x_train_val = train_df[x_col].astype(float).values
            y_train_needed = train_df[t_key].astype(float).values

            x_test_val = test_df[x_col].astype(float).values
            y_test_actual = test_df[t_key].astype(float).values
            y_test_pred = y_test_pred_df[t_key].astype(float).values
            r2_pct = artifacts["lr_metrics"]["per_target"][t_key]["R2"] * 100

            slope, intercept = np.polyfit(x_test_val, y_test_pred, 1)
            x_min = min(x_train_val.min(), x_test_val.min())
            x_max = max(x_train_val.max(), x_test_val.max())
            x_line = np.linspace(x_min, x_max, 100)
            y_line = slope * x_line + intercept

            fig_lr = go.Figure()
            fig_lr.add_trace(
                go.Scatter(
                    x=x_train_val,
                    y=y_train_needed,
                    mode="markers",
                    name="Training Samples",
                    marker=dict(color="#16a34a", size=6, opacity=0.55),
                    visible=True,
                )
            )
            fig_lr.add_trace(
                go.Scatter(
                    x=x_test_val,
                    y=y_test_actual,
                    mode="markers",
                    name="Test Samples",
                    marker=dict(color="#2563eb", size=6, opacity=0.75),
                    visible="legendonly",
                )
            )
            fig_lr.add_trace(
                go.Scatter(
                    x=x_line,
                    y=y_line,
                    mode="lines",
                    name=f"Best-Fit Line (y={slope:.2f}x+{intercept:.2f})",
                    line=dict(color="#dc2626", width=2.5),
                    visible="legendonly",
                )
            )
            fig_lr.update_layout(
                title=f"{target_labels[t_key]} — R² = {r2_pct:.2f}%",
                xaxis_title=x_label,
                yaxis_title=y_label,
                height=350,
                margin=dict(l=20, r=20, t=45, b=20),
                legend=dict(orientation="h", yanchor="bottom", y=-0.38, xanchor="center", x=0.5),
            )
            col_widget.plotly_chart(fig_lr, use_container_width=True)

            # Show multivariate clarification + top 3 learned feature weights
            t_idx = target_cols.index(t_key)
            weights = sorted(
                zip(feature_cols, lr_coefs[t_idx]),
                key=lambda item: abs(item[1]),
                reverse=True,
            )[:3]
            weights_str = ", ".join([f"`{name}`: {w:+.3f}" for name, w in weights])
            col_widget.caption(
                f"2D marginal trend line of the multivariate model (all {len(feature_cols)} features). "
                f"**Top weights:** {weights_str}"
            )

    st.divider()

    # ------------------------------------------
    # STAGE 4 BENCHMARK: DECISION TREE
    # ------------------------------------------
    st.subheader("3. Stage 4 Evaluation: Decision Tree (Classification Tests)")

    st.markdown(
        f"**Total Classification Accuracy:** **`{overall_dt_acc_pct:.2f}%`**"
    )

    st.markdown("**How Each Test Was Done:**")
    st.markdown(
        """
- Each cleaned row in **`test_data.csv`** (`N = {test_n}` rows) was passed through the full sequential pipeline (Stage 3 Linear Regression outputs combined with `pH`, `S`, `T`, `M`).
- The predicted agronomic recommendation class was compared against the ground-truth label using four standard classification metrics:
  - **Accuracy:** Total percentage of correctly classified soil recommendations out of all test rows.
  - **Precision:** Out of all times the tree predicted a class, the percentage that was actually correct.
  - **Recall:** Out of all actual instances of a class, the percentage the tree correctly identified.
  - **F1-Score:** The harmonic mean of Precision and Recall, balancing false positives and false negatives.
""".format(
            test_n=stats["test_after"]
        )
    )

    dt_eq1, dt_eq2, dt_eq3, dt_eq4 = st.columns(4)
    with dt_eq1:
        st.markdown("**Accuracy**")
        st.latex(r"\text{Acc} = \frac{TP + TN}{TP + TN + FP + FN}")
    with dt_eq2:
        st.markdown("**Precision**")
        st.latex(r"\text{Prec} = \frac{TP}{TP + FP}")
    with dt_eq3:
        st.markdown("**Recall**")
        st.latex(r"\text{Rec} = \frac{TP}{TP + FN}")
    with dt_eq4:
        st.markdown("**F1-Score**")
        st.latex(r"F_1 = 2 \cdot \frac{\text{Prec} \cdot \text{Rec}}{\text{Prec} + \text{Rec}}")

    dt_rows = [
        {
            "Metric": "Overall Accuracy (Total %)",
            "Score": f"{dt_bench['accuracy']:.4f}",
            "Percentage (%)": f"{dt_bench['accuracy'] * 100:.2f}%",
        }
    ]
    if dt_bench["precision"] is not None:
        dt_rows.append(
            {
                "Metric": "Weighted Precision",
                "Score": f"{dt_bench['precision']:.4f}",
                "Percentage (%)": f"{dt_bench['precision'] * 100:.2f}%",
            }
        )
    if dt_bench["recall"] is not None:
        dt_rows.append(
            {
                "Metric": "Weighted Recall",
                "Score": f"{dt_bench['recall']:.4f}",
                "Percentage (%)": f"{dt_bench['recall'] * 100:.2f}%",
            }
        )
    if dt_bench["f1"] is not None:
        dt_rows.append(
            {
                "Metric": "Weighted F1-Score",
                "Score": f"{dt_bench['f1']:.4f}",
                "Percentage (%)": f"{dt_bench['f1'] * 100:.2f}%",
            }
        )
    st.dataframe(pd.DataFrame(dt_rows), use_container_width=True, hide_index=True)

    st.divider()

    # ------------------------------------------
    # SECTION 4: OVERALL SYSTEM SCORE & COMPARISON
    # ------------------------------------------
    st.subheader("4. Overall System Score & Comparison with Industry Systems")

    sc1, sc2, sc3 = st.columns(3)
    sc1.metric("Stage 3: Linear Regression (Overall R²)", f"{overall_lr_r2_pct:.2f}%")
    sc2.metric("Stage 4: Decision Tree (Accuracy)", f"{overall_dt_acc_pct:.2f}%")
    sc3.metric("⭐ Total System Performance Score", f"{total_system_pct:.2f}%")

    st.latex(
        r"\text{Total System Score} = \frac{R^2_{\text{LR}} + \text{Accuracy}_{\text{DT}}}{2}"
    )

    st.markdown(
        "**Comparison with Well-Known Smart Agriculture & Irrigation Platforms (by Workflow & Capabilities):**"
    )
    comparison_df = pd.DataFrame(
        [
            {
                "System / Platform": "Nasgh (This System)",
                "Primary Focus": "Soil NPK + pH/EC/T/M sensing, exact water & NPK demand per m², 10-class safe fertilizer policy & LLM advice",
                "Key Inputs": "ESP32 Soil Sensors (N, P, K, pH, T, M, S)",
                "AI / Analytics Approach": "IQR + EMA ➔ Linear Regression ➔ Decision Tree ➔ LLM Advisor",
                "Local Suitability (Oman)": "Built specifically for Omani high-pH & saline soil conditions",
                "Reported Score / Note": f"{total_system_pct:.2f}% composite (test_data.csv)",
            },
            {
                "System / Platform": "Orbia Netafim (GrowSphere FLEX / NetBeat)",
                "Primary Focus": "Automated precision drip irrigation & fertigation control",
                "Key Inputs": "Soil moisture, weather & field sensors (e.g., Arable)",
                "AI / Analytics Approach": "Closed-loop controller & agronomic scheduling",
                "Local Suitability (Oman)": "Global commercial hardware; requires Netafim ecosystem",
                "Reported Score / Note": "No single public % benchmark (field-specific)",
            },
            {
                "System / Platform": "CropX",
                "Primary Focus": "AI-driven irrigation scheduling & soil management",
                "Key Inputs": "In-ground soil sensors, weather forecasts & crop cycles",
                "AI / Analytics Approach": "Predictive analytics & automated irrigation insights",
                "Local Suitability (Oman)": "Commercial subscription & proprietary probes",
                "Reported Score / Note": "No single public % benchmark (field-specific)",
            },
            {
                "System / Platform": "Sentek (Drill & Drop)",
                "Primary Focus": "Hyper-localized soil moisture, salinity & temperature profiling",
                "Key Inputs": "Multi-depth capacitance soil probes",
                "AI / Analytics Approach": "Sensor telemetry & root-zone tracking",
                "Local Suitability (Oman)": "Hardware probe focus; no built-in NPK policy LLM",
                "Reported Score / Note": "No single public % benchmark (sensor hardware)",
            },
            {
                "System / Platform": "Climate FieldView",
                "Primary Focus": "Equipment-linked field data collection, mapping & record analysis",
                "Key Inputs": "Machinery telemetry, planting & harvest records",
                "AI / Analytics Approach": "Field visualization & historical data analytics",
                "Local Suitability (Oman)": "Designed mainly for large mechanized farms",
                "Reported Score / Note": "No single public % benchmark (platform tool)",
            },
            {
                "System / Platform": "WiseYield",
                "Primary Focus": "Yield forecasting, crop suitability & disease checks from photos",
                "Key Inputs": "Soil, weather, crop history & satellite canopy imagery",
                "AI / Analytics Approach": "ML forecasting, Vision AI & multi-provider AI cross-check",
                "Local Suitability (Oman)": "Software-only SaaS (€22+/mo); no custom soil hardware",
                "Reported Score / Note": "No single public % benchmark (223-crop library)",
            },
        ]
    )
    st.dataframe(comparison_df, use_container_width=True, hide_index=True)
    st.caption(
        "Note: Commercial platforms do not publish a single standardized accuracy percentage because performance varies by crop, climate, and soil setup. Their entries compare workflows and capabilities rather than head-to-head field trials."
    )
