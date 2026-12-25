# Football Match Analysis System (Deep Learning Project)

A deep learning and sports analytics system that analyzes football match imagery and tracking data across three integrated tracks:

1. **Match Scene Classification (CNN):** Classifies football match frames into `Shot`, `Pass`, and `Normal` using a PyTorch Convolutional Neural Network (`77.78%` test accuracy).
2. **Player Trajectory Forecasting (LSTM):** Predicts a player's next `(X, Y)` pitch position from 10-frame movement sequences using Metrica Sports tracking data (`0.682 m` mean next-frame error).
3. **Match Statistics & Heatmaps:** Computes total distance covered in meters (`105m x 68m` pitch), generates 2D player pitch heatmaps, and summarizes match events (`passes`, `shots`, `recoveries`, etc.).
4. **Interactive Web GUI (Streamlit):** Loads the trained models and precomputed telemetry for live image classification, live LSTM trajectory prediction, and interactive match analytics.

---

## Team Members & Logical Code Structure

Each team member owns a dedicated, modular Python file inside `src/` ordered logically from data preparation to evaluation, sequence modeling, and analytics:

| Order | Member | Role / Task | File |
|---|---|---|---|
| 1 | **Said Elabd** | Dataset Preparation | `src/01_dataset_preparation.py` (+ `src/helpers/`) |
| 2 | **Amr Awad** | Image Preprocessing (`transforms.v2`) | `src/02_image_preprocessing.py` |
| 3 | **Said Elgnaini** | DataLoader & Train/Val/Test Splitting | `src/03_dataloader_splitting.py` |
| 4 | **Amr Omran** | CNN Architecture (`FootballSceneCNN`) | `src/04_cnn_architecture.py` |
| 5 | **Abdo Bassem** | CNN Model Training & Curves | `src/05_model_training.py` |
| 6 | **Ahmed Yehia** | Evaluation, Confusion Matrix & Prediction | `src/06_evaluation_prediction.py` |
| 7 | **Youssef Ehab** | RNN / LSTM / GRU Trajectory Model | `src/07_rnn_lstm_gru.py` |
| 8 | **Omar Ahmed** | Match Statistics, Distances & Heatmaps | `src/08_match_statistics.py` |

- **Unified Pipeline Runner:** `src/main.py`
- **Interactive GUI:** `app.py` (Streamlit)

---

## Project Structure

```text
Deep Learning Project/
├── README.md
├── app.py                              # Interactive Streamlit GUI
├── requirements.txt
├── .streamlit/config.toml              # Dark-mode theme config
├── src/
│   ├── 01_dataset_preparation.py       # Member 1: Said Elabd
│   ├── 02_image_preprocessing.py       # Member 2: Amr Awad
│   ├── 03_dataloader_splitting.py      # Member 3: Said Elgnaini
│   ├── 04_cnn_architecture.py          # Member 4: Amr Omran
│   ├── 05_model_training.py            # Member 5: Abdo Bassem
│   ├── 06_evaluation_prediction.py     # Member 6: Ahmed Yehia
│   ├── 07_rnn_lstm_gru.py              # Member 7: Youssef Ehab
│   ├── 08_match_statistics.py          # Member 8: Omar Ahmed
│   ├── main.py                         # Runs the full pipeline end-to-end
│   └── helpers/                        # Data cleaning & frame extraction helpers
├── models/
│   ├── cnn_scene_classifier.pth        # Trained CNN weights
│   └── lstm_trajectory_model.pth       # Trained LSTM weights
├── outputs/
│   ├── cnn/                            # Loss/accuracy curves, confusion matrix, metrics
│   ├── lstm/                           # Trajectory comparison, loss curve, metrics
│   ├── statistics/                     # Distance CSVs, player heatmaps, events chart
│   └── final_system_report.json        # Combined metrics report
└── demo_samples/                       # Lightweight sample images for GUI demo
```

---

## Key Results

| Track | Metric | Result |
|---|---|---|
| **CNN Scene Classifier** | Test Accuracy (3 classes: `Normal`, `Pass`, `Shot`) | **77.78%** (Val Acc: `82.9%`) |
| **LSTM Trajectory Predictor** | Mean Next-Frame Position Error (54,978 sequences) | **0.682 meters** (`Test MSE = 0.000037`) |
| **Match Statistics (Game 1)** | Top Distance Covered | `Home_Player8` & `Away_Player18` (**11.30 km** in 96.7 min) |
| **Match Events (Game 1)** | Total Events Analyzed | **1,745** (`799` passes, `24` shots) |

---

## How to Run

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Launch the Interactive Streamlit GUI
```bash
streamlit run app.py
```

### 3. Run Individual Member Scripts (or Full Pipeline)
```bash
python src/06_evaluation_prediction.py
python src/main.py
```

---

## Repository
- **GitHub:** https://github.com/sad-890/football-analysis-dl
