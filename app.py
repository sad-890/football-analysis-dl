"""
Football Analysis System — Interactive Streamlit Dashboard
Fast-loading dark-mode sports analytics UI (lazy-loads PyTorch only on inference).
"""

import json
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
OUT_DIR = BASE_DIR / "outputs"
IMG_DATASET_DIR = (
    BASE_DIR / "processed_data" / "images_dataset"
    if (BASE_DIR / "processed_data" / "images_dataset").exists()
    else BASE_DIR / "demo_samples"
)

st.set_page_config(
    page_title="Football Analysis System",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# High-contrast dark sports-analytics theme
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
        color: #F2F5F3;
    }

    .stApp {
        background-color: #0E1210;
    }

    .block-container {
        padding-top: 4.5rem;
        padding-bottom: 3rem;
        max-width: 1180px;
    }

    /* Masthead */
    .masthead {
        border-bottom: 1px solid #26312B;
        padding-bottom: 1.2rem;
        margin-bottom: 1.6rem;
    }
    .masthead-kicker {
        font-family: 'IBM Plex Mono', monospace;
        font-size: 0.78rem;
        letter-spacing: 0.06em;
        text-transform: uppercase;
        color: #3ECF77;
        margin-bottom: 0.35rem;
    }
    .masthead-title {
        font-size: 2rem;
        font-weight: 700;
        line-height: 1.15;
        color: #F2F5F3;
        margin: 0 0 0.4rem 0;
    }
    .masthead-sub {
        font-size: 0.96rem;
        color: #A3B2AA;
        margin: 0;
        max-width: 740px;
    }

    /* Metric strip */
    .metric-row {
        display: grid;
        grid-template-columns: repeat(4, 1fr);
        gap: 14px;
        margin-bottom: 1.75rem;
    }
    .metric-box {
        background: #161C19;
        border: 1px solid #26312B;
        border-radius: 8px;
        padding: 1rem 1.15rem;
    }
    .metric-label {
        font-size: 0.8rem;
        color: #A3B2AA;
        margin-bottom: 0.35rem;
        font-weight: 500;
    }
    .metric-value {
        font-family: 'IBM Plex Mono', monospace;
        font-size: 1.55rem;
        font-weight: 600;
        color: #F2F5F3;
        line-height: 1.15;
    }
    .metric-note {
        font-size: 0.78rem;
        color: #3ECF77;
        margin-top: 0.3rem;
    }

    /* Section headers */
    .section-head {
        font-size: 1.18rem;
        font-weight: 600;
        color: #F2F5F3;
        margin: 0.25rem 0 0.5rem 0;
    }
    .section-desc {
        font-size: 0.9rem;
        color: #A3B2AA;
        margin-bottom: 1.1rem;
    }

    /* Prediction badge */
    .pred-panel {
        background: #161C19;
        border: 1px solid #2E9E5B;
        border-radius: 8px;
        padding: 1.1rem 1.25rem;
    }
    .pred-class {
        font-family: 'IBM Plex Mono', monospace;
        font-size: 1.45rem;
        font-weight: 600;
        color: #3ECF77;
    }

    /* Tabs styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        border-bottom: 1px solid #26312B;
    }
    .stTabs [data-baseweb="tab"] {
        background-color: transparent;
        border: none;
        padding: 0.6rem 1.1rem;
        font-weight: 500;
        color: #A3B2AA;
    }
    .stTabs [aria-selected="true"] {
        color: #3ECF77 !important;
        border-bottom: 2px solid #3ECF77 !important;
        font-weight: 600;
    }

    @media (max-width: 900px) {
        .metric-row {
            grid-template-columns: repeat(2, 1fr);
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load_reports():
    report = json.loads((OUT_DIR / "final_system_report.json").read_text(encoding="utf-8"))
    distances = pd.read_csv(OUT_DIR / "statistics" / "game1_player_distances.csv")
    events_team = pd.read_csv(OUT_DIR / "statistics" / "game1_events_by_team.csv", index_col=0)
    return report, distances, events_team


@st.cache_resource
def load_cnn_model():
    """Lazy-loads PyTorch and the trained CNN weights only when inference is requested."""
    import torch
    import torch.nn as nn

    class FootballSceneCNN(nn.Module):
        def __init__(self, num_classes: int = 3):
            super().__init__()
            self.features = nn.Sequential(
                nn.Conv2d(3, 16, kernel_size=3, padding=1),
                nn.ReLU(),
                nn.MaxPool2d(2, 2),
                nn.Conv2d(16, 32, kernel_size=3, padding=1),
                nn.ReLU(),
                nn.MaxPool2d(2, 2),
                nn.Conv2d(32, 64, kernel_size=3, padding=1),
                nn.ReLU(),
                nn.MaxPool2d(2, 2),
            )
            self.classifier = nn.Sequential(
                nn.Flatten(),
                nn.Dropout(0.3),
                nn.Linear(64 * 16 * 16, 128),
                nn.ReLU(),
                nn.Linear(128, num_classes),
            )

        def forward(self, x):
            return self.classifier(self.features(x))

    ckpt = torch.load(MODELS_DIR / "cnn_scene_classifier.pth", map_location="cpu", weights_only=True)
    classes = ckpt["classes"]
    model = FootballSceneCNN(num_classes=len(classes))
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, classes


@st.cache_resource
def load_lstm_model():
    """Lazy-loads the trained LSTM trajectory model."""
    import torch
    import torch.nn as nn

    class PlayerTrajectoryLSTM(nn.Module):
        def __init__(self, input_size: int = 2, hidden_size: int = 64, num_layers: int = 2):
            super().__init__()
            self.lstm = nn.LSTM(
                input_size=input_size,
                hidden_size=hidden_size,
                num_layers=num_layers,
                batch_first=True,
                dropout=0.1,
            )
            self.fc = nn.Linear(hidden_size, 2)

        def forward(self, x):
            out, _ = self.lstm(x)
            return self.fc(out[:, -1, :])

    model = PlayerTrajectoryLSTM()
    state = torch.load(MODELS_DIR / "lstm_trajectory_model.pth", map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return model


def predict_next_position(coords_10x2):
    import numpy as np
    import torch

    model = load_lstm_model()
    arr = np.asarray(coords_10x2, dtype=np.float32)[-10:]
    tensor = torch.from_numpy(arr).unsqueeze(0)
    with torch.no_grad():
        pred = model(tensor).squeeze(0).numpy()
    return float(pred[0]), float(pred[1])


def predict_image(img: Image.Image):
    import torch
    from torchvision.transforms import v2

    model, classes = load_cnn_model()
    transform = v2.Compose([
        v2.ToImage(),
        v2.Resize((128, 128)),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    tensor = transform(img.convert("RGB")).unsqueeze(0)
    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1).squeeze(0).numpy()
    best_idx = int(probs.argmax())
    return classes[best_idx], {cls: float(p) for cls, p in zip(classes, probs)}


# Load precomputed reports instantly (no training, no PyTorch import on startup)
report, distances_df, events_team_df = load_reports()
cnn_m = report["track_1_cnn_scene_classification"]
lstm_m = report["track_2_lstm_trajectory_prediction"]
stats_m = report["track_3_match_statistics"]
top_p = stats_m["top_distance_player"]

# Masthead
st.markdown(
    """
    <div class="masthead">
        <div class="masthead-kicker">Deep Learning &amp; Sports Analytics</div>
        <h1 class="masthead-title">Football match analysis system</h1>
        <p class="masthead-sub">
            Scene classification (CNN), player trajectory forecasting (LSTM), and physical match telemetry
            built on Metrica Sports tracking data and match imagery.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# Top real metrics strip
st.markdown(
    f"""
    <div class="metric-row">
        <div class="metric-box">
            <div class="metric-label">CNN scene test accuracy</div>
            <div class="metric-value">{cnn_m['test_acc'] * 100:.1f}%</div>
            <div class="metric-note">3 classes: Normal, Pass, Shot</div>
        </div>
        <div class="metric-box">
            <div class="metric-label">LSTM trajectory error</div>
            <div class="metric-value">{lstm_m['mean_error_meters']:.2f} m</div>
            <div class="metric-note">{lstm_m['total_sequences']:,} tracking sequences</div>
        </div>
        <div class="metric-box">
            <div class="metric-label">Top distance covered</div>
            <div class="metric-value">{top_p['Distance_km']} km</div>
            <div class="metric-note">{top_p['Player']} ({top_p['Minutes']} min)</div>
        </div>
        <div class="metric-box">
            <div class="metric-label">Match events analyzed</div>
            <div class="metric-value">{stats_m['total_events']:,}</div>
            <div class="metric-note">{stats_m['passes_total']} passes, {stats_m['shots_total']} shots</div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

tab_cnn, tab_lstm, tab_stats, tab_overview = st.tabs(
    ["Scene classifier (CNN)", "Trajectory model (LSTM)", "Match statistics & heatmaps", "Overview"]
)

with tab_overview:
    st.markdown('<div class="section-head">System pipeline summary</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-desc">All three analytical tracks are pre-trained on CUDA; this interface loads saved weights and results instantly.</div>',
        unsafe_allow_html=True,
    )

    summary_rows = pd.DataFrame(
        [
            {
                "Track": "1. Scene classification",
                "Model / Method": "PyTorch CNN (3x Conv2d + MaxPool + Linear)",
                "Dataset": f"{cnn_m['train_size'] + cnn_m['val_size'] + cnn_m['test_size']} football match images",
                "Primary result": f"{cnn_m['test_acc'] * 100:.2f}% test accuracy",
            },
            {
                "Track": "2. Movement forecasting",
                "Model / Method": "2-layer PyTorch LSTM (hidden=64, seq_len=10)",
                "Dataset": f"Metrica Game 1 ({lstm_m['total_sequences']:,} sequences)",
                "Primary result": f"{lstm_m['mean_error_meters']:.3f} m mean next-frame error",
            },
            {
                "Track": "3. Match telemetry",
                "Model / Method": "Euclidean distance (105x68m), 2D pitch heatmaps, event aggregation",
                "Dataset": "Metrica Game 1 tracking + events (145,006 frames)",
                "Primary result": f"Top runner: {top_p['Player']} ({top_p['Distance_km']} km)",
            },
        ]
    )
    st.dataframe(summary_rows, use_container_width=True, hide_index=True)

    st.download_button(
        label="Download full JSON report",
        data=json.dumps(report, indent=2),
        file_name="final_system_report.json",
        mime="application/json",
    )

with tab_cnn:
    st.markdown('<div class="section-head">Live scene classification</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-desc">Upload a football match frame or pick a sample image, then click Classify to run the saved CNN model.</div>',
        unsafe_allow_html=True,
    )

    col_in, col_res = st.columns([1.1, 1], gap="large")

    with col_in:
        uploaded = st.file_uploader("Upload match frame (JPG / PNG)", type=["jpg", "jpeg", "png"])
        sample_cls = st.selectbox("Or choose a sample class from the dataset", ["Shot", "Pass", "Normal"])
        sample_files = sorted((IMG_DATASET_DIR / sample_cls).glob("*.*"))[:15]
        sample_choice = st.selectbox("Sample image", sample_files, format_func=lambda p: p.name)

        if uploaded is not None:
            active_img = Image.open(uploaded)
            caption = f"Uploaded: {uploaded.name}"
        else:
            active_img = Image.open(sample_choice)
            caption = f"Dataset sample ({sample_cls}): {sample_choice.name}"

        st.image(active_img, caption=caption, use_container_width=True)

    with col_res:
        should_run = (uploaded is not None) or st.button(
            "Classify sample frame", type="primary", use_container_width=True
        )
        if should_run:
            with st.spinner("Running saved CNN model..."):
                pred_label, probs = predict_image(active_img)
            st.markdown(
                f"""
                <div class="pred-panel">
                    <div class="metric-label">Predicted match scene</div>
                    <div class="pred-class">{pred_label}</div>
                    <div class="metric-note">Confidence: {probs[pred_label] * 100:.1f}%</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.write("")
            prob_df = pd.DataFrame(
                {"Class": list(probs.keys()), "Probability (%)": [round(v * 100, 1) for v in probs.values()]}
            ).set_index("Class")
            st.bar_chart(prob_df, color="#2E9E5B")
        else:
            st.info("Upload any football match image above for automatic classification, or click 'Classify sample frame'.")

    st.divider()
    st.markdown('<div class="section-head">Training diagnostics</div>', unsafe_allow_html=True)
    c1, c2 = st.columns([1.4, 1], gap="large")
    with c1:
        st.image(str(OUT_DIR / "cnn" / "cnn_training_curves.png"), use_container_width=True)
    with c2:
        st.image(str(OUT_DIR / "cnn" / "cnn_confusion_matrix.png"), use_container_width=True)

with tab_lstm:
    st.markdown('<div class="section-head">Live trajectory forecasting (LSTM)</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-desc">Upload a CSV with X and Y columns (at least 10 normalized rows in [0, 1]) to predict the player\'s next position, or test with a sample sequence.</div>',
        unsafe_allow_html=True,
    )

    l_in, l_out = st.columns([1.1, 1], gap="large")
    with l_in:
        csv_file = st.file_uploader("Upload player tracking CSV (columns: X, Y)", type=["csv"])
        run_sample_lstm = st.button("Run on sample 10-frame sequence", type="primary")

    with l_out:
        coords_input = None
        if csv_file is not None:
            up_df = pd.read_csv(csv_file)
            if {"X", "Y"}.issubset(up_df.columns) and len(up_df) >= 10:
                coords_input = up_df[["X", "Y"]].dropna().tail(10).to_numpy()
            else:
                st.error("CSV must contain 'X' and 'Y' columns with at least 10 rows.")
        elif run_sample_lstm:
            coords_input = [
                [0.42, 0.48], [0.43, 0.485], [0.44, 0.49], [0.45, 0.495], [0.46, 0.50],
                [0.47, 0.505], [0.48, 0.51], [0.49, 0.515], [0.50, 0.52], [0.51, 0.525],
            ]

        if coords_input is not None:
            with st.spinner("Running saved LSTM model..."):
                px, py = predict_next_position(coords_input)
            st.markdown(
                f"""
                <div class="pred-panel">
                    <div class="metric-label">Predicted next position (normalized / meters)</div>
                    <div class="pred-class">X = {px:.4f} ({px * 105:.1f} m) | Y = {py:.4f} ({py * 68:.1f} m)</div>
                    <div class="metric-note">Based on last 10 frames on a 105m x 68m pitch</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.info("Upload a tracking CSV or click 'Run on sample 10-frame sequence' to test the LSTM model.")

    st.divider()
    st.markdown('<div class="section-head">LSTM training diagnostics</div>', unsafe_allow_html=True)
    c1, c2 = st.columns([1.3, 1], gap="large")
    with c1:
        st.image(str(OUT_DIR / "lstm" / "lstm_trajectory_comparison.png"), use_container_width=True)
    with c2:
        st.image(str(OUT_DIR / "lstm" / "lstm_loss_curve.png"), use_container_width=True)

with tab_stats:
    st.markdown('<div class="section-head">Physical load &amp; pitch coverage (Game 1)</div>', unsafe_allow_html=True)

    team_filter = st.radio("Filter players by team", ["All", "Home", "Away"], horizontal=True)
    filtered_df = distances_df if team_filter == "All" else distances_df[distances_df["Team"] == team_filter]

    c1, c2 = st.columns([1, 1.2], gap="large")
    with c1:
        st.dataframe(filtered_df, use_container_width=True, hide_index=True, height=360)
    with c2:
        st.image(str(OUT_DIR / "statistics" / "top10_distance_covered.png"), use_container_width=True)

    st.divider()
    st.markdown('<div class="section-head">Player heatmaps</div>', unsafe_allow_html=True)
    h1, h2 = st.columns(2, gap="large")
    with h1:
        st.image(str(OUT_DIR / "statistics" / "heatmap_Home_Player8.png"), use_container_width=True)
    with h2:
        st.image(str(OUT_DIR / "statistics" / "heatmap_Away_Player18.png"), use_container_width=True)

    st.divider()
    st.markdown('<div class="section-head">Match events breakdown</div>', unsafe_allow_html=True)
    e1, e2 = st.columns([1.2, 1], gap="large")
    with e1:
        st.image(str(OUT_DIR / "statistics" / "game1_events_comparison.png"), use_container_width=True)
    with e2:
        st.dataframe(events_team_df, use_container_width=True)
