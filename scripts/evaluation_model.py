"""
evaluate_model.py
-----------------
Phase 3 — Evaluate the trained YOLO26 classification model.

Generates:
  - Accuracy, Precision, Recall, F1 per class
  - Confusion matrix (saved as confusion_matrix.png)
  - Full classification report (saved as report.txt)

Usage:
  python evaluate_model.py

  python evaluate_model.py \
      --weights cricket_classifier_runs/shot_classification/weights/best.pt \
      --data dataset/test \
      --output evaluation/
"""

import os
import argparse
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
)
from ultralytics import YOLO
from tqdm import tqdm


# ── Class names in the order YOLO sees them (alphabetical by default) ─────────
CLASS_NAMES = ["drive", "flick", "pull", "sweep"]


def evaluate(
    weights_path: str,
    test_data_dir: str,
    output_dir: str,
    img_size: int = 224,
    conf_threshold: float = 0.1,
):
    """
    Run inference on every image in test_data_dir, collect predictions,
    then generate evaluation metrics and plots.
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # ── Load trained model ────────────────────────────────────────────────────
    print(f"\nLoading model from: {weights_path}")
    model = YOLO(weights_path)

    # ── Collect predictions ───────────────────────────────────────────────────
    test_path = Path(test_data_dir)
    class_folders = sorted([f for f in test_path.iterdir() if f.is_dir()])

    if not class_folders:
        raise ValueError(f"No class subfolders found in {test_data_dir}")

    # Use whatever classes exist in the test folder
    classes = [f.name for f in class_folders]
    print(f"Classes found: {classes}\n")

    y_true = []
    y_pred = []
    failed = 0

    for class_folder in class_folders:
        class_name = class_folder.name
        image_files = (
            list(class_folder.glob("*.jpg")) +
            list(class_folder.glob("*.jpeg")) +
            list(class_folder.glob("*.png"))
        )

        print(f"Evaluating '{class_name}' — {len(image_files)} images")

        for img_path in tqdm(image_files, desc=f"  {class_name}", unit="img"):
            results = model.predict(
                source=str(img_path),
                imgsz=img_size,
                verbose=False,
                conf=conf_threshold,
            )

            if not results or results[0].probs is None:
                failed += 1
                continue

            pred_idx = int(results[0].probs.top1)
            pred_class = results[0].names[pred_idx]

            y_true.append(class_name)
            y_pred.append(pred_class)

    if not y_true:
        print("No predictions collected. Check your test folder and weights path.")
        return

    # ── Overall accuracy ──────────────────────────────────────────────────────
    accuracy = accuracy_score(y_true, y_pred)
    print(f"\n{'─'*50}")
    print(f"  Overall Accuracy : {accuracy*100:.2f}%")
    print(f"  Total evaluated  : {len(y_true)} images")
    if failed:
        print(f"  Failed/skipped   : {failed} images")
    print(f"{'─'*50}\n")

    # ── Classification report ─────────────────────────────────────────────────
    report = classification_report(y_true, y_pred, target_names=sorted(set(y_true)))
    print("Classification Report:")
    print(report)

    report_path = output_path / "report.txt"
    with open(report_path, "w") as f:
        f.write(f"Overall Accuracy: {accuracy*100:.2f}%\n\n")
        f.write("Classification Report:\n")
        f.write(report)
    print(f"Report saved: {report_path}")

    # ── Confusion matrix ──────────────────────────────────────────────────────
    cm_path = _plot_confusion_matrix(y_true, y_pred, output_path)
    print(f"Confusion matrix saved: {cm_path}")

    # ── Per-class accuracy bar chart ──────────────────────────────────────────
    bar_path = _plot_per_class_accuracy(y_true, y_pred, output_path)
    print(f"Per-class accuracy chart saved: {bar_path}")

    print(f"\nAll evaluation outputs saved to: {output_dir}/")


def _plot_confusion_matrix(y_true, y_pred, output_path: Path) -> Path:
    """Plot and save a clean confusion matrix."""
    labels = sorted(set(y_true))
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    plt.colorbar(im, ax=ax)

    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=11)
    ax.set_yticklabels(labels, fontsize=11)

    # Annotate each cell
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j, i, str(cm[i, j]),
                ha="center", va="center", fontsize=13,
                color="white" if cm[i, j] > thresh else "black",
            )

    ax.set_xlabel("Predicted label", fontsize=12)
    ax.set_ylabel("True label", fontsize=12)
    ax.set_title("Confusion matrix — cricket shot classification", fontsize=13)

    plt.tight_layout()
    out = output_path / "confusion_matrix.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    return out


def _plot_per_class_accuracy(y_true, y_pred, output_path: Path) -> Path:
    """Bar chart showing per-class accuracy."""
    labels = sorted(set(y_true))
    per_class_acc = []

    for label in labels:
        indices = [i for i, t in enumerate(y_true) if t == label]
        correct = sum(1 for i in indices if y_pred[i] == label)
        per_class_acc.append(correct / len(indices) * 100)

    colors = ["#1D9E75" if acc >= 80 else "#EF9F27" if acc >= 60 else "#E24B4A"
              for acc in per_class_acc]

    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(labels, per_class_acc, color=colors, width=0.5, edgecolor="white")

    # Add value labels on bars
    for bar, acc in zip(bars, per_class_acc):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 1,
            f"{acc:.1f}%",
            ha="center", va="bottom", fontsize=11,
        )

    ax.set_ylim(0, 110)
    ax.set_ylabel("Accuracy (%)", fontsize=11)
    ax.set_title("Per-class accuracy", fontsize=13)
    ax.axhline(y=80, color="gray", linestyle="--", linewidth=0.8, alpha=0.6)

    legend = [
        mpatches.Patch(color="#1D9E75", label="Good (≥80%)"),
        mpatches.Patch(color="#EF9F27", label="Average (60–80%)"),
        mpatches.Patch(color="#E24B4A", label="Needs work (<60%)"),
    ]
    ax.legend(handles=legend, fontsize=9, loc="upper right")

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    out = output_path / "per_class_accuracy.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    return out


# ─────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Evaluate trained YOLO26 cricket shot classifier."
    )
    parser.add_argument(
        "--weights", type=str,
        default="C:\\Users\\batla\\Desktop\\coding\\cricket_classifier\\runs\\classify\\cricket_classifier_runs\\shot_classification\\weights\\best.pt",
        help="Path to trained weights file (default: best.pt in runs folder)"
    )
    parser.add_argument(
        "--data", type=str, default="C:\\Users\\batla\\Desktop\\coding\\cricket_classifier\\dataset\\test",
        help="Path to test folder with class subfolders (default: dataset/test)"
    )
    parser.add_argument(
        "--output", type=str, default="C:\\Users\\batla\\Desktop\\coding\\cricket_classifier\\evaluation",
        help="Folder to save evaluation outputs (default: \evaluation)"
    )
    parser.add_argument(
        "--imgsz", type=int, default=224,
        help="Image size used during training (default: 224)"
    )

    args = parser.parse_args()

    evaluate(
        weights_path=args.weights,
        test_data_dir=args.data,
        output_dir=args.output,
        img_size=args.imgsz,
    )