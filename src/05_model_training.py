"""
Member 5 — Model Training
Imports DataLoaders (Member 3) and FootballSceneCNN (Member 4),
trains the CNN using CrossEntropyLoss and Adam, saves weights and loss/acc curves.
"""

import importlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn

dl_mod = importlib.import_module("03_dataloader_splitting")
cnn_mod = importlib.import_module("04_cnn_architecture")

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"
OUT_DIR = BASE_DIR / "outputs" / "cnn"


def train_cnn(epochs: int = 12, lr: float = 1e-3):
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Train] Using device: {device}")

    train_loader, val_loader, _, info = dl_mod.get_dataloaders()
    class_names = info["classes"]

    model = cnn_mod.FootballSceneCNN(num_classes=len(class_names)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss, correct, seen = 0.0, 0, 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)
            correct += (outputs.argmax(dim=1) == labels).sum().item()
            seen += images.size(0)

        train_loss, train_acc = running_loss / seen, correct / seen

        model.eval()
        v_loss, v_correct, v_seen = 0.0, 0, 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                v_loss += loss.item() * images.size(0)
                v_correct += (outputs.argmax(dim=1) == labels).sum().item()
                v_seen += images.size(0)

        val_loss, val_acc = v_loss / v_seen, v_correct / v_seen
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        if epoch in {1, 4, 8, epochs}:
            print(
                f"  Epoch {epoch:02d}/{epochs} | "
                f"Train Loss: {train_loss:.4f}, Acc: {train_acc:.3f} | "
                f"Val Loss: {val_loss:.4f}, Acc: {val_acc:.3f}"
            )

    model_path = MODELS_DIR / "cnn_scene_classifier.pth"
    torch.save({"model_state_dict": model.state_dict(), "classes": class_names}, model_path)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(history["train_loss"], label="Train Loss")
    axes[0].plot(history["val_loss"], label="Val Loss")
    axes[0].set_title("CNN Loss Curve")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(history["train_acc"], label="Train Acc")
    axes[1].plot(history["val_acc"], label="Val Acc")
    axes[1].set_title("CNN Accuracy Curve")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "cnn_training_curves.png", dpi=150)
    plt.close()

    (OUT_DIR / "train_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"[Train] Saved model to {model_path}")


if __name__ == "__main__":
    train_cnn()
