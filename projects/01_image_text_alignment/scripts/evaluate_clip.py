import argparse

import torch

from mmlab.data.cached_features import CachedFeatureDataset
from mmlab.models.clip import CLIPAlignment

from train_clip import validate

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--cache",
        default="outputs/features_cache/flickr8k_test.pt",
    )

    parser.add_argument(
        "--checkpoints",
        nargs="+",
        required=True,
    )

    args = parser.parse_args()

    torch.set_num_threads(2)

    device = torch.device("cpu")

    #Load test features
    dataset = CachedFeatureDataset(args.cache)

    assert dataset.split == "test"
    assert len(dataset) == 1000

    print("Test samples:", len(dataset))

    for checkpoint_path in args.checkpoints:

        #Load checkpoints 
        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=True,
        )

        #Restore model
        model = CLIPAlignment().to(device)

        model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        model.eval()
        print("\nCheckpoint:", checkpoint_path)
        print("Best epoch:", checkpoint["epoch"])

        #Evaluate
        metrics = validate(
            model,
            dataset,
            device,
        )

        scores = []
        for direction ,results in metrics.items():

            print(direction.upper())

            for name,score in results.items():

                print(f"    {name}: {score*100:.2f}%")

                scores.append(score)

        mean_recall = sum(scores)/len(scores)

        print(f"Mean Recall: {mean_recall * 100:.2f}%")

    print("\nTest evaluation: SUCCESS")

if __name__ == "__main__":
    main()
