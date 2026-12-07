import argparse
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader,Subset
from tqdm import tqdm

from mmlab.data.flickr8k import (
    Flickr8kDataset,
    flickr8k_collate_fn,    
)

from mmlab.encoders.text_encoder import DistilBERTTextEncoder
from mmlab.encoders.image_encoder import ViTImageEncoder

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--split",
        choices=["train", "validation", "test"],
        default="train",
    )

    parser.add_argument(
        "--batch-size",type=int,default=16
    )

    parser.add_argument(
        "--limit", type=int, default=None
    )

    parser.add_argument(
        "--sleep",type=float,default=0.5
    )

    args = parser.parse_args()

    device = torch.device(
        "mps" if torch.backends.mps.is_available()
        else "cpu"
    )

    #1.load dataset
    dataset = Flickr8kDataset(split=args.split)

    if args.limit is not None:
        dataset = Subset(dataset, range(min(args.limit,len(dataset))))

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=flickr8k_collate_fn
    )

    #2.Load frozen encoders
    image_encoder = ViTImageEncoder().to(device)
    text_encoder = DistilBERTTextEncoder().to(device)

    image_encoder.eval()
    text_encoder.eval()

    all_image_features = []
    all_text_features = []
    all_image_ids = []

    #3.Extract features batch by batch
    with torch.no_grad():

        for batch in tqdm(loader,desc = args.split):
            
            images = image_encoder.preprocess(batch["images"]).to(device)

            image_features = image_encoder(images)

            captions = []

            for group in batch["captions"]:
                assert len(group) == 5
                captions.extend(group)

            inputs = text_encoder.preprocess(captions).to(device)

            text_features = text_encoder(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"]
            )

            batch_size = image_features.shape[0]

            text_features = text_features.reshape(
                batch_size, 5, -1
            )    

            all_image_features.append(image_features.cpu().float())
            all_text_features.append(text_features.cpu().float())
            all_image_ids.extend(batch["image_ids"])

            if args.sleep > 0:
                time.sleep(args.sleep)           

    #4.Merge batches
    image_features = torch.cat(all_image_features, dim=0)
    text_features = torch.cat(all_text_features, dim=0)

    cache = {
        "split": args.split,
        "image_features": image_features,
        "text_features": text_features,
        "image_ids": all_image_ids,
    }

    #5.Validate cache
    assert image_features.shape == (len(all_image_ids), 768)
    assert text_features.shape == (len(all_image_ids), 5, 768)

    assert torch.isfinite(image_features).all()
    assert torch.isfinite(text_features).all()

    assert len(set(all_image_ids)) == len(dataset)

    #6.Save features
    output_dir = Path("outputs/features_cache")
    output_dir.mkdir(parents=True, exist_ok=True)

    suffix = (
        f"{args.limit}"
        if args.limit is not None
        else ""
    )

    output_path = output_dir/(
        f"flickr8k_{args.split}{suffix}.pt"
    )

    torch.save(cache,output_path)

    print("Image features:", image_features.shape)
    print("Text features:", text_features.shape)
    print("Saved to:", output_path)
    print("Feature caching: SUCCESS")


if __name__ == "__main__":
    main()
