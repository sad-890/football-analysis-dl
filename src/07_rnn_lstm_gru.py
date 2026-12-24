"""
Stage 7: RNN / LSTM Player Trajectory Prediction on Metrica Sports Tracking Data.
Takes sequences of past (X, Y) positions and predicts the player's next (X, Y) position.
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

BASE_DIR = Path(__file__).resolve().parent.parent
TRAJ_CSV = BASE_DIR / "processed_data" / "metrica" / "lstm_ready_trajectories_game1.csv"
MODELS_DIR = BASE_DIR / "models"
OUT_DIR = BASE_DIR / "outputs" / "lstm"

PITCH_LENGTH_M = 105.0
PITCH_WIDTH_M = 68.0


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


def build_sequences(df: pd.DataFrame, seq_len: int = 10, step: int = 5):
    """Build (X_seq, y_next) pairs per player without crossing player boundaries."""
    xs, ys = [], []
    for _, grp in df.groupby("Player"):
        coords = grp.sort_values("Frame")[["X", "Y"]].to_numpy(dtype=np.float32)
        if len(coords) <= seq_len:
            continue
        for i in range(0, len(coords) - seq_len, step):
            xs.append(coords[i : i + seq_len])
            ys.append(coords[i + seq_len])
    return np.asarray(xs, dtype=np.float32), np.asarray(ys, dtype=np.float32)


def main():
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[LSTM] Using device: {device}")

    df = pd.read_csv(TRAJ_CSV)
    X_all, y_all = build_sequences(df, seq_len=10, step=5)
    print(f"[LSTM] Built {len(X_all):,} sequences of shape {X_all.shape[1:]}")

    # 80% Train / 20% Test split (chronological per dataset)
    split_idx = int(0.8 * len(X_all))
    X_train, X_test = X_all[:split_idx], X_all[split_idx:]
    y_train, y_test = y_all[:split_idx], y_all[split_idx:]

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train)),
        batch_size=128,
        shuffle=True,
    )
    test_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_test), torch.from_numpy(y_test)),
        batch_size=256,
        shuffle=False,
    )

    model = PlayerTrajectoryLSTM(input_size=2, hidden_size=64, num_layers=2).to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    epochs = 12
    train_losses, test_losses = [], []

    for epoch in range(1, epochs + 1):
        model.train()
        tr_loss, tr_n = 0.0, 0
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            pred = model(bx)
            loss = criterion(pred, by)
            loss.backward()
            optimizer.step()
            tr_loss += loss.item() * bx.size(0)
            tr_n += bx.size(0)

        model.eval()
        te_loss, te_n = 0.0, 0
        with torch.no_grad():
            for bx, by in test_loader:
                bx, by = bx.to(device), by.to(device)
                pred = model(bx)
                loss = criterion(pred, by)
                te_loss += loss.item() * bx.size(0)
                te_n += bx.size(0)

        train_losses.append(tr_loss / tr_n)
        test_losses.append(te_loss / te_n)
        if epoch in {1, 4, 8, 12}:
            print(f"  Epoch {epoch:02d}/{epochs} | Train MSE: {train_losses[-1]:.6f} | Test MSE: {test_losses[-1]:.6f}")

    # Compute error in meters on Test Set
    model.eval()
    with torch.no_grad():
        preds = model(torch.from_numpy(X_test).to(device)).cpu().numpy()

    dx_m = (preds[:, 0] - y_test[:, 0]) * PITCH_LENGTH_M
    dy_m = (preds[:, 1] - y_test[:, 1]) * PITCH_WIDTH_M
    mean_err_m = float(np.mean(np.sqrt(dx_m**2 + dy_m**2)))
    print(f"[LSTM] Mean Next-Frame Position Error on Test Set: {mean_err_m:.3f} meters")

    model_path = MODELS_DIR / "lstm_trajectory_model.pth"
    torch.save(model.state_dict(), model_path)

    # Plot Loss Curve
    plt.figure(figsize=(6, 4))
    plt.plot(train_losses, label="Train MSE")
    plt.plot(test_losses, label="Test MSE")
    plt.title("LSTM Trajectory Prediction Loss")
    plt.xlabel("Epoch")
    plt.ylabel("MSE Loss")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "lstm_loss_curve.png", dpi=150)
    plt.close()

    # Plot Sample Actual vs Predicted Trajectory (in meters)
    sample_n = 150
    actual_x = y_test[:sample_n, 0] * PITCH_LENGTH_M
    actual_y = y_test[:sample_n, 1] * PITCH_WIDTH_M
    pred_x = preds[:sample_n, 0] * PITCH_LENGTH_M
    pred_y = preds[:sample_n, 1] * PITCH_WIDTH_M

    plt.figure(figsize=(8, 5))
    plt.plot(actual_x, actual_y, label="Actual Path", linewidth=2, color="#1f77b4")
    plt.plot(pred_x, pred_y, "--", label="LSTM Predicted Path", linewidth=2, color="#d62728")
    plt.xlim(0, PITCH_LENGTH_M)
    plt.ylim(0, PITCH_WIDTH_M)
    plt.xlabel("Pitch X (meters)")
    plt.ylabel("Pitch Y (meters)")
    plt.title(f"LSTM Actual vs Predicted Player Movement (Mean Error: {mean_err_m:.2f} m)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "lstm_trajectory_comparison.png", dpi=150)
    plt.close()

    summary = {
        "device": str(device),
        "total_sequences": int(len(X_all)),
        "seq_len": 10,
        "epochs": epochs,
        "final_train_mse": round(train_losses[-1], 6),
        "final_test_mse": round(test_losses[-1], 6),
        "mean_error_meters": round(mean_err_m, 4),
        "model_path": str(model_path),
    }
    (OUT_DIR / "lstm_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[LSTM] Saved model & plots to {OUT_DIR}")


if __name__ == "__main__":
    main()
