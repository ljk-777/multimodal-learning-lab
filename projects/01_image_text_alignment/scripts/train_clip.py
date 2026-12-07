import argparse
import math
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from mmlab.data.cached_features import CachedFeatureDataset
from mmlab.models.clip import CLIPAlignment
from mmlab.losses.contrastive import (
    symmetric_info_nce,
    multi_positive_info_nce,
)

from mmlab.evaluation.retrieval import evaluate_retrieval

def train_one_epoch(model,loader,optimizer,device,mode):

    model.train()

    total_loss=0.0
    total_samples = 0

    for batch in loader:

        image_features = batch["image_features"]
        text_features = batch["text_features"]

        b = image_features.shape[0]
        num_captions = text_features.shape[1]

        if b<2 :
            continue

        if mode == "single":
            # Randomly select one caption per image
            caption_indices = torch.randint(
                0,num_captions,(b,)
            )

            text_features = text_features[
                torch.arange(b),
                caption_indices,
            ]

        else:
            text_features = text_features.flatten(0, 1)

        image_features = image_features.to(device)
        text_features = text_features.to(device)

        #forward
        optimizer.zero_grad()

        logits = model(image_features,text_features)

        # Contrastive loss
        if mode == "single":
            loss = symmetric_info_nce(logits)

        else:
            image_indices = torch.arange(
                b,device=device
            )

            caption_owner = image_indices.repeat_interleave(
                num_captions,
            )

            positive_mask = (
                image_indices.unsqueeze(1)
                == caption_owner.unsqueeze(0)
            )

            loss = multi_positive_info_nce(
                logits,positive_mask
            )
        #bachward
        loss.backward()

        #Update parameters
        optimizer.step()

        with torch.no_grad():
            model.logit_scale.clamp_(max=math.log(100))

        #record loss
        total_loss += loss.item() * b
        total_samples += b

    return total_loss / total_samples

@torch.no_grad()
def validate(model,dataset,device):

    model.eval()

    image_features = dataset.image_features.to(device)

    text_features = dataset.text_features.flatten(
        start_dim=0,
        end_dim=1,
    ).to(device)

    image_embeddings = model.encode_image(
        image_features,
    )
    text_embeddings = model.encode_text(
        text_features,
    )

    similarity = (
        image_embeddings @ text_embeddings.T
    ).cpu()

    #curstruct positive mask
    image_indices = torch.arange(len(dataset))

    caption_owner = image_indices.repeat_interleave(
        dataset.text_features.shape[1]
    )
    positive_mask = (
        image_indices.unsqueeze(1)
        == caption_owner.unsqueeze(0)
    )
    metrics = evaluate_retrieval(
        similarity,
        positive_mask,
    )
    return metrics

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--epochs",type=int,default=1)
    parser.add_argument("--batch-size",type=int,default=64)
    parser.add_argument("--lr",type=float,default=1e-3)

    parser.add_argument(
        "--device",
        choices=["cpu","mps","cuda"],
        default="cpu",
    )

    parser.add_argument(
        "--threads",
        type=int,
        default=2,
    )

    parser.add_argument(
        "--eval_every",
        type=int,
        default=5,
    )

    parser.add_argument(
        "--output",
         default="outputs/checkpoints/clip_single_best.pt",
    )

    parser.add_argument(
        "--mode",
        choices=["single","multi"],
        default="single",
    )
    args = parser.parse_args()

    torch.manual_seed(42)
    torch.set_num_threads(args.threads)

    device = torch.device(args.device)

    #Load feature caches
    train_dataset = CachedFeatureDataset(
        "outputs/features_cache/flickr8k_train.pt"
    )
    val_dataset = CachedFeatureDataset(
        "outputs/features_cache/flickr8k_validation.pt"
    )

    assert train_dataset.split == "train"
    assert val_dataset.split == "validation"

    assert len(train_dataset) ==6000
    assert len(val_dataset) == 1000

    train_loader = DataLoader(
        train_dataset,
        batch_size = args.batch_size,
        shuffle = True,
        num_workers = 0,
        generator=torch.Generator().manual_seed(42),

    )

    model = CLIPAlignment().to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr = args.lr,
    )

    best_score = -1.0

    output_path = Path(args.output)

    output_path.parent.mkdir(
        parents=True,
        exist_ok = True,
    )

    print("Device:", device)
    print("Training samples:", len(train_dataset))
    print("Validation samples:", len(val_dataset))

    #Training loop

    for epoch in range(1,args.epochs + 1):

        start = time.perf_counter()

        train_loss = train_one_epoch(
            model,
            train_loader,
            optimizer,
            device,
            args.mode,
        )

        print("Training mode:", args.mode)

        elapsed = time.perf_counter() - start

        print(
            f"Epoch: {epoch}/{args.epochs} |"
            f"Loss: {train_loss:.4f} | "
            f"Time: {elapsed:.2f}s"
        )

        #Validation

        if(
            epoch == 1
            or epoch % args.eval_every == 0
            or epoch == args.epochs
        ):

            metrics = validate(
                model,val_dataset,device
            )

            scores = []

            for direction,results in metrics.items():
                print(direction.upper())

                for name,score in results.items():
                    print(f"  {name}: {score * 100:.2f}%")
                    scores.append(score)  

            mean_recall = sum(scores) / len(scores)

            print(
                f"Mean Recall: {mean_recall * 100:.2f}%"
            )

            if mean_recall > best_score:

                best_score = mean_recall

                torch.save(
                    {
                        "epoch": epoch,
                        "model_state_dict": model.state_dict(),
                        "metrics": metrics,
                        "config": vars(args),
                    },
                    output_path,
                )

                print("Saved best checkpoint:", output_path)

    print("Training: SUCCESS")

if __name__ == "__main__":
    main()