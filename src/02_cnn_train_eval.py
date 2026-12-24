"""
Stages 3–6: Image Preprocessing (transforms.v2), Dataset & DataLoader,
CNN Architecture, Training, and Evaluation & Prediction.
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from torchvision import datasets
from torchvision.transforms import v2

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "processed_data" / "images_dataset"
MODELS_DIR = BASE_DIR / "models"
OUT_DIR = BASE_DIR / "outputs" / "cnn"


class FootballSceneCNN(nn.Module):
    """Matches the course CNN architecture: Conv2d -> ReLU -> MaxPool2d x2 -> Flatten -> Linear."""

    def __init__(self, num_classes: int = 3):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),  # 128 -> 64
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),  # 64 -> 32
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),  # 32 -> 16
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(64 * 16 * 16, 128),
            nn.ReLU(),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)


def main():
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[CNN] Using device: {device}")

    # Stage 3: Preprocessing with torchvision.transforms.v2
    transform = v2.Compose([
        v2.ToImage(),
        v2.Resize((128, 128)),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    # Stage 4: Dataset & DataLoader (70% train / 15% val / 15% test)
    full_dataset = datasets.ImageFolder(root=str(DATA_DIR), transform=transform)
    class_names = full_dataset.classes
    total = len(full_dataset)
    train_size = int(0.70 * total)
    val_size = int(0.15 * total)
    test_size = total - train_size - val_size

    train_ds, val_ds, test_ds = random_split(
        full_dataset,
        [train_size, val_size, test_size],
        generator=torch.Generator().manual_seed(42),
    )

    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=32, shuffle=False)

    print(f"[CNN] Classes: {class_names} | Split: Train={train_size}, Val={val_size}, Test={test_size}")

    # Stage 5 & 6: Model, Loss, Optimizer, Training Loop
    model = FootballSceneCNN(num_classes=len(class_names)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    epochs = 12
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

        train_loss = running_loss / seen
        train_acc = correct / seen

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

        val_loss = v_loss / v_seen
        val_acc = v_correct / v_seen

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        if epoch in {1, 4, 8, 12}:
            print(
                f"  Epoch {epoch:02d}/{epochs} | "
                f"Train Loss: {train_loss:.4f}, Acc: {train_acc:.3f} | "
                f"Val Loss: {val_loss:.4f}, Acc: {val_acc:.3f}"
            )

    # Save trained model
    model_path = MODELS_DIR / "cnn_scene_classifier.pth"
    torch.save({"model_state_dict": model.state_dict(), "classes": class_names}, model_path)

    # Test Evaluation
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            preds = model(images).argmax(dim=1).cpu().numpy()
            all_preds.extend(preds.tolist())
            all_labels.extend(labels.numpy().tolist())

    test_acc = float(np.mean(np.array(all_preds) == np.array(all_labels)))
    n_cls = len(class_names)
    cm = np.zeros((n_cls, n_cls), dtype=int)
    for t, p in zip(all_labels, all_preds):
        cm[t, p] += 1
    print(f"\n[CNN] Test Accuracy: {test_acc * 100:.2f}%")
    print("[CNN] Confusion Matrix:\n", cm)

    # Plot Training Curves
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(history["train_loss"], label="Train Loss")
    axes[0].plot(history["val_loss"], label="Val Loss")
    axes[0].set_title("CNN Loss Curve")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("CrossEntropy Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(history["train_acc"], label="Train Acc")
    axes[1].plot(history["val_acc"], label="Val Acc")
    axes[1].set_title("CNN Accuracy Curve")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "cnn_training_curves.png", dpi=150)
    plt.close()

    # Plot Confusion Matrix
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names)
    ax.set_yticklabels(class_names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"CNN Confusion Matrix (Test Acc: {test_acc*100:.1f}%)")
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="black")
    plt.colorbar(im, ax=ax)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "cnn_confusion_matrix.png", dpi=150)
    plt.close()

    summary = {
        "device": str(device),
        "classes": class_names,
        "train_size": train_size,
        "val_size": val_size,
        "test_size": test_size,
        "epochs": epochs,
        "final_train_acc": round(history["train_acc"][-1], 4),
        "final_val_acc": round(history["val_acc"][-1], 4),
        "test_acc": round(test_acc, 4),
        "model_path": str(model_path),
    }
    (OUT_DIR / "cnn_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[CNN] Saved model & plots to {OUT_DIR}")


if __name__ == "__main__":
    main()
