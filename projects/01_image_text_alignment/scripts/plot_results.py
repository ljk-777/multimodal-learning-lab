import re
from pathlib import Path

import matplotlib.pyplot as plt

def parse_training_log(log_path):

    history = {
        "epochs": [],
        "losses": [],
        "times": [],
        "val_epochs": [],
        "mean_recalls": [],
    }

    pattern = (
        r"Epoch:\s*(\d+)/\d+\s*\|\s*"
        r"Loss:\s*([\d.]+)\s*\|\s*"
        r"Time:\s*([\d.]+)s"
    )

    current_epoch = None

    with open(log_path,"r",encoding = "utf-8") as f:

        for line in f:

            match = re.search(pattern,line)

            if(match):
                current_epoch = int (match.group(1))
                loss = float(match.group(2))
                elapsed = float(match.group(3))

                history["epochs"].append(current_epoch)
                history["losses"].append(loss)
                history["times"].append(elapsed)

            recall_match = re.search(
                r"Mean Recall:\s*([\d.]+)%",
                line,
            )

            if recall_match and current_epoch is not None:

                history["val_epochs"].append(current_epoch)
                history["mean_recalls"].append(
                    float(recall_match.group(1))
                )

    return history

def main():

    single = parse_training_log(
        "outputs/logs/clip_single_controlled.log"
    )

    multi = parse_training_log(
        "outputs/logs/clip_multi_controlled.log"
    )

    output_dir = Path(
        "projects/01_image_text_alignment/reports/figures"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    histories = {
        "Single-positive": single,
        "Multi-positive": multi,
    }

    #Validate parsed results
    for name,history in histories.items():

        assert history["epochs"] == list(range(1, 21))
        assert history["val_epochs"] == [1, 5, 10, 15, 20]

        print(name)
        print("Epochs:", len(history["epochs"]))
        print("Training time:", sum(history["times"]))
        print("Best Recall:", max(history["mean_recalls"]))

    #1.Training loss
    plt.figure(figsize=(8,5))

    for name,history in histories.items():

        plt.plot(
            history["epochs"],
            history["losses"],
            label=name,
        )

    plt.xlabel("Epoch")
    plt.ylabel("Contrastive Loss")
    plt.title("Training Loss")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        output_dir / "training_loss.png",
        dpi=200,
    )

    plt.close()

    #2.Validation recall
    plt.figure(figsize=(8,5))

    for name,history in histories.items():
        plt.plot(
            history["val_epochs"],
            history["mean_recalls"],
            marker = "o",
            label=name,
        )

    plt.xlabel("Epoch")
    plt.ylabel("Mean Recall (%)")
    plt.title("Validation Retrieval Performance")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        output_dir / "Validation_recall.png",
        dpi=200,
    )

    plt.close()
    
    print("Figures saved to:", output_dir)

if __name__ == "__main__":
    main()
