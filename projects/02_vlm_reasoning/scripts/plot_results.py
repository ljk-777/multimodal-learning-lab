
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path("outputs/vlm_reasoning/session1")
REPORT_DIR = Path("projects/02_vlm_reasoning/reports")
FIG_DIR = REPORT_DIR / "figures"


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save_figure(fig, name):
    path = FIG_DIR / name
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("Saved:", path)


def plot_training():

    train_dir = ROOT / "sft_lora_2048"

    records = [
        json.loads(line)
        for line in (
            train_dir / "train_log.json"
        ).read_text().splitlines()
        if line.strip()
    ]

    steps = np.array([r["step"] for r in records])
    losses = np.array([r["train_loss"] for r in records])

    validation = [
        r for r in records if "val_loss" in r
    ]

    val_steps = [r["step"] for r in validation]
    val_losses = [r["val_loss"] for r in validation]

    best = min(validation, key=lambda r: r["val_loss"])

    # Trailing moving average
    window = 32

    smooth = np.convolve(
        losses,
        np.ones(window) / window,
        mode="valid",
    )

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.plot(
        steps, losses,
        alpha=0.18,
        label="Raw training loss",
        color="steelblue",
    )

    ax.plot(
        steps[window - 1:], smooth,
        label="Training loss (32-step average)",
        color="steelblue",
        linewidth=2,
    )

    ax.plot(
        val_steps, val_losses,
        marker="o",
        color="darkorange",
        label="Validation loss",
    )

    ax.axvline(
        best["step"],
        linestyle="--",
        color="gray",
        label=f"Best adapter: step {best['step']}",
    )

    ax.set_xlabel("Optimizer step")
    ax.set_ylabel("Cross-entropy loss")
    ax.set_title("Qwen3-VL LoRA Training")
    ax.legend()
    ax.grid(alpha=0.2)

    save_figure(fig, "training_curves.png")


def plot_accuracy():

    base = load_json(
        ROOT / "test_base_full/summary.json"
    )

    sft = load_json(
        ROOT / "test_sft_full/summary.json"
    )

    modes = ["multimodal", "text_only"]

    base_acc = [
        base[m]["accuracy"] * 100 for m in modes
    ]

    sft_acc = [
        sft[m]["accuracy"] * 100 for m in modes
    ]

    x = np.arange(len(modes))
    width = 0.32

    fig, ax = plt.subplots(figsize=(7, 5))

    bars1 = ax.bar(
        x - width / 2, base_acc, width,
        label="Base", color="steelblue",
    )

    bars2 = ax.bar(
        x + width / 2, sft_acc, width,
        label="LoRA SFT", color="darkorange",
    )

    ax.bar_label(bars1, fmt="%.2f%%", padding=3)
    ax.bar_label(bars2, fmt="%.2f%%", padding=3)

    ax.set_xticks(x, ["Multimodal", "Text-only"])
    ax.set_ylim(0, 105)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("ScienceQA-IMG Test Accuracy")
    ax.legend()
    ax.grid(axis="y", alpha=0.2)

    save_figure(fig, "accuracy_comparison.png")


def plot_transitions():

    analysis = load_json(
        REPORT_DIR / "error_analysis.json"
    )

    transitions = analysis["finetuning_transitions"]

    fig, axes = plt.subplots(
        1, 2, figsize=(9, 4)
    )

    for ax, mode in zip(
        axes, ["multimodal", "text_only"]
    ):

        counts = transitions[mode]

        matrix = np.array([
            [
                counts["correct_to_correct"],
                counts["correct_to_wrong"],
            ],
            [
                counts["wrong_to_correct"],
                counts["wrong_to_wrong"],
            ],
        ])

        ax.imshow(
            matrix,
            cmap="Blues",
            vmin=0,
            vmax=analysis["total_samples"],
        )

        for i in range(2):
            for j in range(2):

                value = matrix[i, j]

                ax.text(
                    j, i, str(value),
                    ha="center",
                    va="center",
                    fontsize=15,
                    color=(
                        "white"
                        if value > 1000
                        else "black"
                    ),
                )

        ax.set_xticks([0, 1], ["Correct", "Wrong"])
        ax.set_yticks([0, 1], ["Correct", "Wrong"])
        ax.set_xlabel("LoRA SFT")
        ax.set_ylabel("Base")
        ax.set_title(mode.replace("_", " ").title())

    fig.suptitle("Paired Prediction Transitions")

    save_figure(fig, "prediction_transitions.png")


def main():

    FIG_DIR.mkdir(parents=True, exist_ok=True)

    plot_training()
    plot_accuracy()
    plot_transitions()

    print("Visualization: SUCCESS")


if __name__ == "__main__":
    main()
