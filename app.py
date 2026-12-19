import time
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

# Firebase Default URL (no trailing slash)
DEFAULT_FIREBASE_BASE = "https://graduation-d7fb6-default-rtdb.firebaseio.com"

# Page Configuration
st.set_page_config(
    page_title="Nasgh",
    page_icon="🌱",
    layout="wide",
)

# Subtle, warm earthy styling (light background, crisp cards, natural greens)
st.markdown(
    """
    <style>
        .stApp {
            background: linear-gradient(180deg, #f6f8f5 0%, #eef3ec 100%);
            color: #1f2937;
        }
        section[data-testid="stSidebar"] {
            background-color: #eaf1e8;
            border-right: 1px solid #d5e2d2;
        }
        .block-container {
            padding-top: 2rem;
            padding-bottom: 3rem;
        }
        h1, h2, h3 {
            color: #1b4332 !important;
            font-weight: 700 !important;
        }
        div[data-testid="stMetric"] {
            background-color: #ffffff;
            border: 1px solid #dbe6d8;
            border-radius: 12px;
            padding: 14px 18px;
            box-shadow: 0 2px 6px rgba(27, 67, 50, 0.04);
            transition: transform 0.15s ease, box-shadow 0.15s ease;
        }
        div[data-testid="stMetric"]:hover {
            transform: translateY(-2px);
            box-shadow: 0 6px 14px rgba(27, 67, 50, 0.08);
        }
        div.stButton > button[kind="primary"] {
            background-color: #2d6a4f;
            color: #ffffff;
            border: none;
            border-radius: 8px;
            padding: 0.45rem 1.2rem;
            font-weight: 600;
            transition: background-color 0.15s ease;
        }
        div.stButton > button[kind="primary"]:hover {
            background-color: #1b4332;
            color: #ffffff;
        }
        div.stButton > button {
            border-radius: 8px;
            border: 1px solid #c9dac6;
            background-color: #ffffff;
            color: #1b4332;
            font-weight: 500;
        }
        div.stButton > button:hover {
            border-color: #2d6a4f;
            color: #1b4332;
        }
        .stage-card {
            background-color: #ffffff;
            border: 1px solid #dbe6d8;
            border-radius: 14px;
            padding: 18px 22px;
            margin-bottom: 14px;
            box-shadow: 0 2px 8px rgba(27, 67, 50, 0.04);
        }
        .progress-row {
            display: flex;
            gap: 8px;
            flex-wrap: wrap;
            margin: 8px 0 22px 0;
        }
        .step-pill {
            padding: 6px 14px;
            border-radius: 999px;
            font-size: 0.85rem;
            font-weight: 600;
            border: 1px solid #cfdcd0;
            background-color: #ffffff;
            color: #6b7280;
        }
        .step-pill-done {
            background-color: #d8f3dc;
            border-color: #74c69d;
            color: #1b4332;
        }
        hr {
            border-top: 1px solid #dce6da;
            margin: 1.5rem 0;
        }
    </style>
    """,
    unsafe_allow_html=True,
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
    rng = np.random.default_rng(seed)
    n = 30
    scenarios = [
        (
            "High pH + Potassium (K) Deficiency",
            {"N": 65.0, "P": 25.0, "K": 140.0, "pH": 7.72, "T": 33.5, "M": 24.0, "S": 1.75},
        ),
        (
            "High Salinity Stress (EC > 2.4)",
            {"N": 54.0, "P": 22.0, "K": 175.0, "pH": 7.42, "T": 34.5, "M": 21.0, "S": 2.95},
        ),
        (
            "Extreme Heat + Dry Soil",
            {"N": 58.0, "P": 24.0, "K": 180.0, "pH": 7.28, "T": 41.2, "M": 16.5, "S": 1.65},
        ),
        (
            "High pH + Dual N & K Deficiency",
            {"N": 38.0, "P": 25.0, "K": 135.0, "pH": 7.78, "T": 32.0, "M": 25.5, "S": 1.55},
        ),
        (
            "High pH + Phosphorus (P) Deficiency",
            {"N": 68.0, "P": 12.5, "K": 195.0, "pH": 7.66, "T": 30.8, "M": 27.0, "S": 1.48},
        ),
        (
            "Balanced Soil Conditions",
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


def fetch_firebase_status(base_url: str) -> dict:
    try:
        r = requests.get(f"{base_url.rstrip('/')}/nasgh/status.json", timeout=5)
        r.raise_for_status()
        data = r.json()
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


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

    raw_df = pd.DataFrame(records)
    if "idx" in raw_df.columns:
        raw_df = raw_df.sort_values("idx").reset_index(drop=True)

    df = raw_df[SENSOR_COLS].astype(float).tail(30).reset_index(drop=True)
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
            reasons.append("Dropped: " + ", ".join(row_reasons))
        else:
            reasons.append("Valid")

    annotated["Status"] = reasons

    def highlight_outliers(df_view):
        styles = pd.DataFrame("", index=df_view.index, columns=df_view.columns)
        for idx in df_view.index:
            is_bad_row = cell_flags.loc[idx].any()
            if is_bad_row:
                styles.loc[idx, :] = "background-color: #fee2e2; color: #991b1b;"
                for col in SENSOR_COLS:
                    if cell_flags.loc[idx, col]:
                        styles.loc[idx, col] = (
                            "background-color: #dc2626; color: #ffffff; font-weight: bold;"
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
                sign, branch = "<=", "True"
            else:
                sign, branch = ">", "False"
            path_steps.append(
                f"`{feat_name}` ({val:.2f}) <= {threshold:.2f} → **{branch}** ({val:.2f} {sign} {threshold:.2f})"
            )
        else:
            path_steps.append(f"Leaf {node_id}: **Final Policy**")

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
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#ffffff")
    box_w, box_h = 3.5, 1.35

    for nid in visible_nodes:
        l_child, r_child = tree_.children_left[nid], tree_.children_right[nid]
        if l_child in visible_nodes and r_child in visible_nodes:
            px, py = positions[nid]
            for child_id, branch_label in [(l_child, "True"), (r_child, "False")]:
                cx, cy = positions[child_id]
                is_active_edge = (nid in active_set) and (child_id in active_set)
                edge_color = "#2d6a4f" if is_active_edge else "#94a3b8"
                edge_width = 3.0 if is_active_edge else 1.2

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
                    color="#1b4332" if is_active_edge else "#475569",
                    ha="center",
                    va="center",
                    bbox=dict(
                        boxstyle="round,pad=0.15",
                        facecolor="white",
                        edgecolor="none",
                        alpha=0.9,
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
            label_text = f"Leaf Decision\nsamples = {n_samples}\n{class_name}"
        elif l_child == r_child:
            label_text = f"Leaf Decision\nsamples = {n_samples}\n{class_name}"
        else:
            feat_name = dt_feature_cols[tree_.feature[nid]]
            thresh = tree_.threshold[nid]
            suffix = "\n(collapsed)" if is_pruned_sibling else ""
            label_text = f"{feat_name} <= {thresh:.2f}\nsamples = {n_samples}\n{class_name}{suffix}"

        if is_final_decision:
            fc, ec, lw, tc = "#b7e4c7", "#1b4332", 2.8, "#0f172a"
        elif is_active:
            fc, ec, lw, tc = "#d8f3dc", "#2d6a4f", 2.2, "#0f172a"
        else:
            fc, ec, lw, tc = "#f8fafc", "#cbd5e1", 1.2, "#475569"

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
# Sidebar
# ==========================================
with st.sidebar:
    st.markdown("## 🌱 Nasgh")
    page = st.radio(
        "View",
        options=["Pipeline Demo", "Model Benchmarks"],
        index=0,
        label_visibility="collapsed",
    )

    st.divider()
    st.markdown("### Settings")
    ema_span = st.slider("EMA Window", min_value=2, max_value=15, value=5)
    gemini_api_key = st.text_input(
        "Gemini API Key", type="password", placeholder="Optional"
    )
    advice_lang = st.selectbox("Advice Language", options=["English", "Arabic"], index=0)

    st.divider()
    is_scanning_sidebar = bool(fetch_firebase_status(DEFAULT_FIREBASE_BASE).get("scanning", False))
    if st.button(
        "▶ Run All Stages",
        type="primary",
        use_container_width=True,
        disabled=st.session_state.get("sensor_buffer", pd.DataFrame()).empty or is_scanning_sidebar,
    ):
        for k in ["step1_done", "step2_done", "step3_done", "step4_done", "step5_done"]:
            st.session_state[k] = True
        st.rerun()

    if st.button("↺ Reset Steps", use_container_width=True):
        reset_step_states()
        st.rerun()

train_df, test_df, feature_cols, target_cols, stats, artifacts, _ = load_pipeline(
    ema_span
)

for key in ["step1_done", "step2_done", "step3_done", "step4_done", "step5_done"]:
    if key not in st.session_state:
        st.session_state[key] = False

if "sim_counter" not in st.session_state:
    st.session_state.sim_counter = 10

if "sensor_buffer" not in st.session_state:
    st.session_state.sensor_buffer = pd.DataFrame(columns=["Reading #"] + SENSOR_COLS)
    st.session_state.scenario_name = "Live Sensor Telemetry"


# ==========================================
# PAGE 1: PIPELINE DEMO
# ==========================================
if page == "Pipeline Demo":
    st.title("Nasgh Soil Analysis")

    # Compact status pills
    pills = [
        ("1. IQR Filter", st.session_state.step1_done),
        ("2. EMA Smoothing", st.session_state.step2_done),
        ("3. Linear Regression", st.session_state.step3_done),
        ("4. Decision Tree", st.session_state.step4_done),
        ("5. Advisor", st.session_state.step5_done),
    ]
    pills_html = "".join(
        [
            f'<span class="step-pill {"step-pill-done" if done else ""}">{"✓ " if done else ""}{label}</span>'
            for label, done in pills
        ]
    )
    st.markdown(f'<div class="progress-row">{pills_html}</div>', unsafe_allow_html=True)

    # Stage 0: Sensor Batch
    st.subheader(f"Sensor Batch · {st.session_state.scenario_name}")

    col_src, col_act1, col_act2 = st.columns([2.2, 1, 1])
    source_mode = col_src.selectbox(
        "Source",
        options=["Live Firebase / ESP32", "Simulated Stream (30 Readings)"],
        index=0,
        label_visibility="collapsed",
    )

    is_scanning_live = False

    if source_mode == "Live Firebase / ESP32":
        c_url, c_fetch = st.columns([4, 1])
        firebase_base = c_url.text_input(
            "Firebase Base URL",
            value=DEFAULT_FIREBASE_BASE,
            label_visibility="collapsed",
        ).rstrip("/")

        status = fetch_firebase_status(firebase_base)
        is_scanning_live = bool(status.get("scanning", False))
        progress = int(status.get("progress", 0))
        total = int(status.get("total", 30)) or 30
        ts = status.get("timestamp", "—")

        if is_scanning_live:
            reset_step_states()

        pct = min(progress / total, 1.0)
        if is_scanning_live:
            st.info(f"Live scan in progress: **{progress}/{total}** samples (Last update: `{ts}`)")
        else:
            st.success(f"Ready — last cycle: **{progress}/{total}** samples (`{ts}`)")
        st.progress(pct, text=f"{progress} / {total} samples")

        if c_fetch.button("Pull Batch", use_container_width=True) or is_scanning_live:
            try:
                batch_df = fetch_sensor_batch(f"{firebase_base}/sensor_batch.json")
                st.session_state.sensor_buffer = batch_df
                st.session_state.scenario_name = f"Live Sensor Telemetry ({len(batch_df)}/30)"
                st.session_state.sim_counter += 1
                if not is_scanning_live:
                    reset_step_states()
                    st.rerun()
            except Exception as e:
                if not is_scanning_live:
                    st.error(f"Could not fetch data: {e}")
    else:
        if col_act1.button("New Batch", use_container_width=True):
            st.session_state.sim_counter += 1
            st.session_state.sensor_buffer, st.session_state.scenario_name = (
                generate_30_sensor_readings(seed=st.session_state.sim_counter)
            )
            reset_step_states()
            st.rerun()

        if col_act2.button(
            "Add Glitches",
            use_container_width=True,
            disabled=st.session_state.sensor_buffer.empty,
        ):
            buf = st.session_state.sensor_buffer.copy()
            rng_btn = np.random.default_rng()
            num_g = int(rng_btn.integers(2, min(7, len(buf) + 1)))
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

    # Stage 1: IQR
    c_h1, c_b1 = st.columns([4, 1.2])
    c_h1.subheader("1. Outlier Filter (IQR)")
    if c_b1.button(
        "Run IQR Filter",
        type="primary",
        disabled=st.session_state.sensor_buffer.empty or is_scanning_live,
        use_container_width=True,
    ):
        st.session_state.step1_done = True

    if is_scanning_live:
        st.caption("Waiting for the current 30-sample cycle to finish before running IQR...")

    if st.session_state.step1_done and not is_scanning_live:
        raw_df = st.session_state.sensor_buffer.copy()
        # Compute Q1, Q3, and IQR bounds from the CURRENT table (not training_data.csv)
        current_iqr_bounds = fit_iqr_bounds(raw_df, SENSOR_COLS)
        clean_df = apply_iqr_filter(raw_df, current_iqr_bounds)
        removed_count = len(raw_df) - len(clean_df)
        st.session_state.clean_buffer = clean_df

        c1, c2, c3 = st.columns(3)
        c1.metric("Raw Readings", f"{len(raw_df)}")
        c2.metric(
            "Outliers Removed",
            f"{removed_count}",
            delta=f"-{removed_count}" if removed_count > 0 else "Clean",
            delta_color="inverse",
        )
        c3.metric("Valid Readings", f"{len(clean_df)}")

        _, styled_iqr_table = inspect_iqr_anomalies(raw_df, current_iqr_bounds)
        iqr_col_config = {
            col: st.column_config.NumberColumn(SENSOR_DISPLAY_LABELS[col], format="%.2f")
            for col in SENSOR_COLS
        }

        st.dataframe(
            styled_iqr_table,
            use_container_width=True,
            hide_index=True,
            height=260,
            column_config=iqr_col_config,
        )

        with st.expander(f"Cleaned Readings ({len(clean_df)} rows)"):
            st.dataframe(
                clean_df,
                use_container_width=True,
                hide_index=True,
                column_config=iqr_col_config,
            )

    st.divider()

    # Stage 2: EMA
    c_h2, c_b2 = st.columns([4, 1.2])
    c_h2.subheader("2. Signal Smoothing (EMA)")
    if c_b2.button(
        "Run EMA",
        type="primary",
        disabled=not st.session_state.step1_done or is_scanning_live,
        use_container_width=True,
    ):
        st.session_state.step2_done = True

    if st.session_state.step2_done and not is_scanning_live:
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
        st.dataframe(ema_summary, use_container_width=True, hide_index=True)

    st.divider()

    # Stage 3: Linear Regression
    c_h3, c_b3 = st.columns([4, 1.2])
    c_h3.subheader("3. Water & Nutrient Demand")
    if c_b3.button(
        "Calculate Demand",
        type="primary",
        disabled=not st.session_state.step2_done or is_scanning_live,
        use_container_width=True,
    ):
        st.session_state.step3_done = True

    if st.session_state.step3_done and not is_scanning_live:
        latest_row = st.session_state.latest_ema_row
        sensor_dict = {c: float(latest_row[c]) for c in SENSOR_COLS}
        for c in SENSOR_COLS:
            sensor_dict[f"{c}_EMA"] = float(latest_row[f"{c}_EMA"])

        pipeline_pred = predict_sequential_pipeline(artifacts, sensor_dict, feature_cols)
        st.session_state.pipeline_pred = pipeline_pred
        st.session_state.final_sensor_dict = sensor_dict

        o1, o2, o3, o4 = st.columns(4)
        o1.metric("💧 Water", f"{pipeline_pred['irrigation_liters']} L/m²")
        o2.metric("🌿 Nitrogen (N)", f"{pipeline_pred['fertilizer_N_g']} g/m²")
        o3.metric("🧪 Phosphorus (P)", f"{pipeline_pred['fertilizer_P_g']} g/m²")
        o4.metric("⚡ Potassium (K)", f"{pipeline_pred['fertilizer_K_g']} g/m²")

    st.divider()

    # Stage 4: Decision Tree
    c_h4, c_b4 = st.columns([4, 1.2])
    c_h4.subheader("4. Agronomic Policy")
    if c_b4.button(
        "Find Policy",
        type="primary",
        disabled=not st.session_state.step3_done or is_scanning_live,
        use_container_width=True,
    ):
        st.session_state.step4_done = True

    if st.session_state.step4_done and not is_scanning_live:
        pred = st.session_state.pipeline_pred
        s_in = st.session_state.final_sensor_dict

        st.success(f"**Recommended Policy:** {pred['final_recommendation']}")

        tree_fig, path_steps = render_decision_tree_visual(
            artifacts["dt_classifier"],
            artifacts["dt_feature_cols"],
            s_in,
            pred,
        )

        with st.expander("Decision Path Details"):
            for step_str in path_steps:
                st.markdown(f"- {step_str}")

        st.pyplot(tree_fig, use_container_width=True)
        plt.close(tree_fig)

    st.divider()

    # Stage 5: Advisor
    c_h5, c_b5 = st.columns([4, 1.2])
    c_h5.subheader("5. Field Recommendation")
    if c_b5.button(
        "Generate Advice",
        type="primary",
        disabled=not st.session_state.step4_done or is_scanning_live,
        use_container_width=True,
    ):
        st.session_state.step5_done = True

    if st.session_state.step5_done and not is_scanning_live:
        with st.spinner("Preparing recommendation..."):
            advice_text, _ = generate_farmer_advice(
                sensor_readings=st.session_state.final_sensor_dict,
                pipeline_result=st.session_state.pipeline_pred,
                api_key=gemini_api_key,
                language=advice_lang,
            )
        st.success(advice_text)

    # Auto-refresh every 2 seconds while ESP32 is actively scanning
    if source_mode == "Live Firebase / ESP32" and is_scanning_live:
        time.sleep(2)
        st.rerun()


# ==========================================
# PAGE 2: MODEL BENCHMARKS
# ==========================================
elif page == "Model Benchmarks":
    st.title("Model Benchmarks")

    overall_lr_r2_pct = artifacts["lr_metrics"]["overall_R2"] * 100
    dt_bench = compute_dt_benchmark_metrics(artifacts, test_df, feature_cols)
    overall_dt_acc_pct = dt_bench["accuracy"] * 100
    total_system_pct = (overall_lr_r2_pct + overall_dt_acc_pct) / 2.0

    # 1. EMA Signal Smoothing
    st.subheader("1. EMA Signal Smoothing")
    sensor_to_plot = st.selectbox(
        "Sensor",
        options=SENSOR_COLS,
        index=4,
    )

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=test_df["timestamp"],
            y=test_df[sensor_to_plot],
            mode="lines+markers",
            name=f"Clean ({SENSOR_DISPLAY_LABELS[sensor_to_plot]})",
            line=dict(color="#94a3b8", width=1.5),
            marker=dict(size=4),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=test_df["timestamp"],
            y=test_df[f"{sensor_to_plot}_EMA"],
            mode="lines",
            name=f"EMA ({sensor_to_plot}_EMA)",
            line=dict(color="#2d6a4f", width=3),
        )
    )
    fig.update_layout(
        plot_bgcolor="#ffffff",
        paper_bgcolor="#ffffff",
        xaxis_title="Timestamp",
        yaxis_title=SENSOR_DISPLAY_LABELS[sensor_to_plot],
        height=340,
        margin=dict(l=20, r=20, t=25, b=20),
    )
    st.plotly_chart(fig, use_container_width=True)

    st.divider()

    # 2. Linear Regression Evaluation
    st.subheader("2. Linear Regression")

    target_labels = {
        "irrigation_liters": "Irrigation Water (L/m²)",
        "fertilizer_N_g": "Nitrogen N (g/m²)",
        "fertilizer_P_g": "Phosphorus P (g/m²)",
        "fertilizer_K_g": "Potassium K (g/m²)",
    }

    lr_rows = []
    for t_key, t_label in target_labels.items():
        m = artifacts["lr_metrics"]["per_target"][t_key]
        lr_rows.append(
            {
                "Target": t_label,
                "R²": f"{m['R2']:.4f}",
                "R² (%)": f"{m['R2'] * 100:.2f}%",
                "MAE": f"{m['MAE']:.4f}",
                "MSE": f"{m['MSE']:.4f}",
            }
        )
    st.dataframe(pd.DataFrame(lr_rows), use_container_width=True, hide_index=True)

    x_sensor_map = {
        "irrigation_liters": ("M", "Measured Moisture M (%)"),
        "fertilizer_N_g": ("N", "Measured Nitrogen N (mg/kg)"),
        "fertilizer_P_g": ("P", "Measured Phosphorus P (mg/kg)"),
        "fertilizer_K_g": ("K", "Measured Potassium K (mg/kg)"),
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
                    marker=dict(color="#2d6a4f", size=6, opacity=0.55),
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
                plot_bgcolor="#ffffff",
                paper_bgcolor="#ffffff",
                xaxis_title=x_label,
                yaxis_title=y_label,
                height=340,
                margin=dict(l=20, r=20, t=45, b=20),
                legend=dict(orientation="h", yanchor="bottom", y=-0.38, xanchor="center", x=0.5),
            )
            col_widget.plotly_chart(fig_lr, use_container_width=True)

            t_idx = target_cols.index(t_key)
            weights = sorted(
                zip(feature_cols, lr_coefs[t_idx]),
                key=lambda item: abs(item[1]),
                reverse=True,
            )[:3]
            weights_str = ", ".join([f"`{name}`: {w:+.3f}" for name, w in weights])
            col_widget.caption(f"Top weights (all {len(feature_cols)} features): {weights_str}")

    st.divider()

    # 3. Decision Tree Evaluation
    st.subheader("3. Decision Tree")

    dt_rows = [
        {
            "Metric": "Accuracy",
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

    # 4. Overall Score & Comparison
    st.subheader("4. Overall Score & System Comparison")

    sc1, sc2, sc3 = st.columns(3)
    sc1.metric("Linear Regression (R²)", f"{overall_lr_r2_pct:.2f}%")
    sc2.metric("Decision Tree (Accuracy)", f"{overall_dt_acc_pct:.2f}%")
    sc3.metric("Total System Score", f"{total_system_pct:.2f}%")

    comparison_df = pd.DataFrame(
        [
            {
                "System": "Nasgh",
                "Focus": "Soil NPK + pH/EC/T/M, exact water & NPK demand, 10-class policy & advisor",
                "Inputs": "ESP32 Soil Sensors (N, P, K, pH, T, M, S)",
                "Approach": "IQR + EMA → Linear Regression → Decision Tree → LLM",
                "Oman Fit": "Tailored for high-pH & saline soil",
                "Score": f"{total_system_pct:.2f}%",
            },
            {
                "System": "Orbia Netafim (GrowSphere / NetBeat)",
                "Focus": "Automated precision drip irrigation & fertigation control",
                "Inputs": "Soil moisture, weather & field sensors",
                "Approach": "Closed-loop controller & scheduling",
                "Oman Fit": "Requires Netafim ecosystem",
                "Score": "Field-specific",
            },
            {
                "System": "CropX",
                "Focus": "Irrigation scheduling & soil management",
                "Inputs": "In-ground soil probes & weather forecasts",
                "Approach": "Predictive analytics & alerts",
                "Oman Fit": "Commercial subscription & probes",
                "Score": "Field-specific",
            },
            {
                "System": "Sentek (Drill & Drop)",
                "Focus": "Multi-depth moisture, salinity & temperature profiling",
                "Inputs": "Capacitance soil probes",
                "Approach": "Sensor telemetry & root-zone tracking",
                "Oman Fit": "Hardware focus; no NPK policy advisor",
                "Score": "Sensor hardware",
            },
            {
                "System": "Climate FieldView",
                "Focus": "Equipment-linked field data & yield mapping",
                "Inputs": "Machinery telemetry & harvest records",
                "Approach": "Historical mapping & analytics",
                "Oman Fit": "Best for large mechanized farms",
                "Score": "Platform tool",
            },
            {
                "System": "WiseYield",
                "Focus": "Yield forecasting & disease checks from photos",
                "Inputs": "Soil, weather & satellite imagery",
                "Approach": "ML forecasting & Vision AI",
                "Oman Fit": "Software-only SaaS; no custom hardware",
                "Score": "223-crop library",
            },
        ]
    )
    st.dataframe(comparison_df, use_container_width=True, hide_index=True)
