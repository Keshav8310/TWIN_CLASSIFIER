#!/usr/bin/env python3
"""
Generate Training Figures
Reads training_epochs.log and generates the following figures:

Fig.3. Training and validation accuracy
Fig.4. Training and validation loss
Fig.5. Precision trend during validation
Fig.6. Recall trend during validation
Fig.7. F1-score progression

Each figure is saved as a separate file with the figure number in the filename.
"""

import json
import os
import sys
import matplotlib.pyplot as plt


def load_training_log(path: str = "training_epochs.log"):
    if not os.path.exists(path):
        print(f"❌ Training log not found: {path}")
        sys.exit(1)
    try:
        with open(path, "r") as f:
            data = json.load(f)
        if not isinstance(data, list) or len(data) == 0:
            print("❌ Training log is empty or malformed")
            sys.exit(1)
        return data
    except Exception as e:
        print(f"❌ Failed to read training log: {e}")
        sys.exit(1)


def extract_series(log):
    epochs = [entry.get("epoch", i + 1) for i, entry in enumerate(log)]
    train_acc = [float(entry.get("train_acc", 0.0)) for entry in log]
    val_acc = [float(entry.get("val_acc", 0.0)) for entry in log]
    train_loss = [float(entry.get("train_loss", 0.0)) for entry in log]
    val_loss = [float(entry.get("val_loss", 0.0)) for entry in log]
    val_precision = [float(entry.get("val_precision", 0.0)) for entry in log]
    val_recall = [float(entry.get("val_recall", 0.0)) for entry in log]
    val_f1 = [float(entry.get("val_f1", 0.0)) for entry in log]
    return epochs, train_acc, val_acc, train_loss, val_loss, val_precision, val_recall, val_f1


def style_plot():
    plt.grid(True, which="both", linestyle="--", linewidth=0.5, alpha=0.6)
    plt.tight_layout()


def plot_accuracy(epochs, train_acc, val_acc, out_path="Fig3_Accuracy.png"):
    plt.figure(figsize=(10, 6))
    plt.plot(epochs, train_acc, label="Train Accuracy", linewidth=2)
    plt.plot(epochs, val_acc, label="Validation Accuracy", linewidth=2)
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Fig.3 Training and Validation Accuracy")
    plt.legend()
    style_plot()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


def plot_loss(epochs, train_loss, val_loss, out_path="Fig4_Loss.png"):
    plt.figure(figsize=(10, 6))
    plt.plot(epochs, train_loss, label="Train Loss", linewidth=2)
    plt.plot(epochs, val_loss, label="Validation Loss", linewidth=2)
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Fig.4 Training and Validation Loss")
    plt.legend()
    style_plot()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


def plot_precision(epochs, val_precision, out_path="Fig5_Precision.png"):
    plt.figure(figsize=(10, 6))
    plt.plot(epochs, val_precision, label="Validation Precision", color="#1f77b4", linewidth=2)
    plt.xlabel("Epoch")
    plt.ylabel("Precision")
    plt.title("Fig.5 Precision Trend During Validation")
    plt.legend()
    style_plot()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


def plot_recall(epochs, val_recall, out_path="Fig6_Recall.png"):
    plt.figure(figsize=(10, 6))
    plt.plot(epochs, val_recall, label="Validation Recall", color="#ff7f0e", linewidth=2)
    plt.xlabel("Epoch")
    plt.ylabel("Recall")
    plt.title("Fig.6 Recall Trend During Validation")
    plt.legend()
    style_plot()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


def plot_f1(epochs, val_f1, out_path="Fig7_F1.png"):
    plt.figure(figsize=(10, 6))
    plt.plot(epochs, val_f1, label="Validation F1-Score", color="#2ca02c", linewidth=2)
    plt.xlabel("Epoch")
    plt.ylabel("F1-Score")
    plt.title("Fig.7 F1-Score Progression")
    plt.legend()
    style_plot()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


def main():
    log = load_training_log()
    epochs, train_acc, val_acc, train_loss, val_loss, val_precision, val_recall, val_f1 = extract_series(log)

    plot_accuracy(epochs, train_acc, val_acc)
    plot_loss(epochs, train_loss, val_loss)
    plot_precision(epochs, val_precision)
    plot_recall(epochs, val_recall)
    plot_f1(epochs, val_f1)

    print("✅ Figures saved:")
    print(" - Fig3_Accuracy.png")
    print(" - Fig4_Loss.png")
    print(" - Fig5_Precision.png")
    print(" - Fig6_Recall.png")
    print(" - Fig7_F1.png")


if __name__ == "__main__":
    main()




