import math

import torch
from torch.utils.data import DataLoader

from mmlab.data.flickr8k import (
    Flickr8kDataset,
    flickr8k_collate_fn,
)

from mmlab.encoders.text_encoder import DistilBERTTextEncoder
from mmlab.encoders.image_encoder import ViTImageEncoder

from mmlab.models.clip import CLIPAlignment
from mmlab.losses.contrastive import symmetric_info_nce


def main():

    torch.manual_seed(42)
    device = torch.device(
        "mps" if torch.backends.mps.is_available()
        else "cpu"
    )

    #1.Load data
    dataset = Flickr8kDataset(split="train")

    loader =DataLoader(
        dataset,
        batch_size=8,
        shuffle=False,
        num_workers=0,
        collate_fn=flickr8k_collate_fn,
    )

    batch = next(iter(loader))

    #2.Load frozen encoders
    image_encoder = ViTImageEncoder().to(device)
    text_encoder = DistilBERTTextEncoder().to(device)

    #3. Extract image features
    images = image_encoder.preprocess(batch["images"]).to(device)
    image_features = image_encoder(images)

    #4.Select one caption per image
    captions = [group[0] for group in batch["captions"]]

    inputs = text_encoder.preprocess(captions).to(device)

    text_features = text_encoder(
        input_ids=inputs["input_ids"],
        attention_mask=inputs["attention_mask"]
    )

    #5.Initialize trainable alignment model
    model = CLIPAlignment().to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=1e-3,
    )

    model.train()

    #save parameters before training
    weight_before = (
        model.image_projection.weight.detach().clone()
    )

    #6.Forward
    optimizer.zero_grad()

    logits = model(
        image_features,
        text_features
    )

    loss = symmetric_info_nce(logits)

    #7.Backward
    loss.backward()

    print("Image features:", image_features.shape)
    print("Text features:", text_features.shape)
    print("Logits:", logits.shape)

    print("Loss before update:", loss.item())

    print("Image projection gradient:",
          model.image_projection.weight.grad.norm().item()
    )

    print("Text projection gradient:",
            model.text_projection.weight.grad.norm().item()
    )
    print("Logit scale gradient:",
          model.logit_scale.grad.item()
    )
    #8.Update parameters
    optimizer.step()

    #limit maximum logit scale to prevent overflow
    with torch.no_grad():
        model.logit_scale.clamp_(0, math.log(100))

    #9.Verify that parameters have been updated
    weight_after = model.image_projection.weight

    weight_changed = not torch.equal(
        weight_before,
        weight_after,
    )

    with torch.no_grad():
        new_logits = model(
            image_features,
            text_features,
        )

        new_loss = symmetric_info_nce(new_logits)

    print("Loss after update:", new_loss.item())
    print("Weight changed:", weight_changed)

    assert logits.shape == (8, 8)
    assert torch.isfinite(loss)
    assert weight_changed

    print("CLIP training step: SUCCESS")


if __name__ == "__main__":
    main()