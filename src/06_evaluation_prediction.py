"""
Member 6 — Evaluation & Prediction
Loads the trained CNN model (Member 5), evaluates it on the Test DataLoader (Member 3),
computes accuracy & confusion matrix, and provides single-image prediction.
"""

import importlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

prep_mod = importlib.import_module("02_image_preprocessing")
dl_mod = importlib.import_module("03_dataloader_splitting")
cnn_mod = importlib.import_module("04_cnn_architecture")

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"
OUT_DIR = BASE_DIR / "outputs" / "cnn"


def evaluate_cnn():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    _, _, test_loader, info = dl_mod.get_dataloaders()
    ckpt = torch.load(MODELS_DIR / "cnn_scene_classifier.pth", map_location=device, weights_only=True)
    class_names = ckpt["classes"]

    model = cnn_mod.FootballSceneCNN(num_classes=len(class_names)).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    all_preds, all_labels = [], []
    with torch.no_grad():
        for images, labels in test_loader:
            preds = model(images.to(device)).argmax(dim=1).cpu().numpy()
            all_preds.extend(preds.tolist())
            all_labels.extend(labels.numpy().tolist())

    test_acc = float(np.mean(np.array(all_preds) == np.array(all_labels)))
    n_cls = len(class_names)
    cm = np.zeros((n_cls, n_cls), dtype=int)
    for t, p in zip(all_labels, all_preds):
        cm[t, p] += 1

    print(f"[Eval] Test Accuracy: {test_acc * 100:.2f}%")
    print("[Eval] Confusion Matrix:\n", cm)

    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(n_cls))
    ax.set_yticks(range(n_cls))
    ax.set_xticklabels(class_names)
    ax.set_yticklabels(class_names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"CNN Confusion Matrix (Test Acc: {test_acc * 100:.1f}%)")
    for i in range(n_cls):
        for j in range(n_cls):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="black")
    plt.colorbar(im, ax=ax)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "cnn_confusion_matrix.png", dpi=150)
    plt.close()

    return test_acc, cm


def predict_single_image(image_path: str):
    ckpt = torch.load(MODELS_DIR / "cnn_scene_classifier.pth", map_location="cpu", weights_only=True)
    class_names = ckpt["classes"]
    model = cnn_mod.FootballSceneCNN(num_classes=len(class_names))
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    transform = prep_mod.get_transforms()
    img = Image.open(image_path).convert("RGB")
    tensor = transform(img).unsqueeze(0)
    with torch.no_grad():
        probs = torch.softmax(model(tensor), dim=1).squeeze(0).numpy()
    best_idx = int(probs.argmax())
    return class_names[best_idx], {c: round(float(p), 4) for c, p in zip(class_names, probs)}


if __name__ == "__main__":
    evaluate_cnn()
