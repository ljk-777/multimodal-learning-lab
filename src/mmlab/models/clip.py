import math

import torch
from torch import nn
import torch.nn.functional as F

class CLIPAlignment(nn.Module):

    def __init__(
        self,
        image_dim=768,
        text_dim=768,
        embed_dim=256,
    ):
        super().__init__()

        self.image_projection = nn.Linear(image_dim,embed_dim,bias=False)
        self.text_projection = nn.Linear(text_dim,embed_dim,bias=False)

        self.logit_scale = nn.Parameter(
            torch.tensor(math.log(1/0.07))
        )

    def encode_image(self,features):
        z=self.image_projection(features)
        return F.normalize(z,dim=-1)

    def encode_text(self,features):
        z=self.text_projection(features)
        return F.normalize(z,dim=-1)

    def forward(self,image_features,text_features):
        image_embeddings = self.encode_image(image_features)
        text_embeddings = self.encode_text(text_features)
        similarity = (
            image_embeddings @ text_embeddings.T
        )
        scale = self.logit_scale.exp()
        logits = similarity * scale
        return logits