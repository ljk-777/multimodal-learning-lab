import torch 
import torch.nn.functional as F

from torch.utils.data import DataLoader

from mmlab.data.flickr8k import (
    Flickr8kDataset,
    flickr8k_collate_fn,
)

from mmlab.encoders.text_encoder import DistilBERTTextEncoder
from mmlab.encoders.image_encoder import ViTImageEncoder
from mmlab.evaluation.retrieval import evaluate_retrieval

def main():

    device = torch.device(
        "mps" if torch.backends.mps.is_available()
        else "cpu"
    )

    dataset = Flickr8kDataset(split="train")

    loader = DataLoader(
        dataset,
        batch_size=8,
        shuffle=False,
        collate_fn = flickr8k_collate_fn,
        num_workers=0,
    )
    batch = next(iter(loader))

    image_encoder = ViTImageEncoder().to(device)
    text_encoder = DistilBERTTextEncoder().to(device)

    #image features
    images = image_encoder.preprocess(batch["images"]).to(device)
    image_features = image_encoder(images)

    #text features
    captions = []
    for group in batch["captions"]:
        captions.extend(group)
    inputs = text_encoder.preprocess(captions).to(device)

    text_features = text_encoder(
        input_ids=inputs["input_ids"],
        attention_mask=inputs["attention_mask"]
    )

    print("Image features:", image_features.shape)
    print("Text features:", text_features.shape)

    #Normalize features
    image_features = F.normalize(image_features, dim=-1).cpu()
    text_features = F.normalize(text_features, dim=-1).cpu()
    #intra-model similarity
    image_similarity = (
        image_features @ image_features.T
    )
    text_similarity = (
        text_features @ text_features.T
    )
    #cross-model similarity
    cross_similarity = (
        image_features @ text_features.T
    )
    print("Image similarity:", image_similarity.shape)
    print("Text similarity:", text_similarity.shape)
    print("Cross similarity:", cross_similarity.shape)

    print("Image self-similarity:")
    print(image_similarity.diag())

    print("Text similarity (first 5 captions):")
    print(text_similarity[:5, :5])

    print("Cross-modal similarity:")
    print(cross_similarity[:3, :10])

    #build positive mask
    num_images = len(batch["image_ids"])

    image_indices = torch.arange(num_images)

    caption_counts = torch.tensor(
        [len(captions) for captions in batch["captions"]]
    )
    caption_owner = image_indices.repeat_interleave(caption_counts)

    positive_mask = (
        caption_owner.unsqueeze(0)
        == image_indices.unsqueeze(1)
    )
    negative_mask = ~positive_mask
    assert positive_mask.shape == cross_similarity.shape

    #select positive and negative similarities
    positive_scores = cross_similarity[positive_mask]
    negative_scores = cross_similarity[negative_mask]

    print("\n--- Positive / Negative Analysis ---")

    print("Positive mask shape:", positive_mask.shape)

    print("Positive mask (first 3 rows):")
    print(positive_mask[:3].int())

    print("Positive count:", positive_scores.numel())
    print("Negative count:", negative_scores.numel())

    print("Positive mean:", positive_scores.mean().item())
    print("Negative mean:", negative_scores.mean().item())

    print("Positive std:", positive_scores.std().item())
    print("Negative std:", negative_scores.std().item())

    print(
        "Similarity gap:",
        (positive_scores.mean() - negative_scores.mean()).item()
    )

    metrics = evaluate_retrieval(
        cross_similarity,
        positive_mask,
        i2t_ks=(1,5,10),
        t2i_ks=(1,5),
    )
    print("\n--- Retrieval Evaluation ---")
    for direction,scores in metrics.items():
        print(f"\n{direction.upper()}")

        for name, score in scores.items():
            print(f"{name}: {score * 100:.2f}%")
    
if __name__ == "__main__":
    main()
