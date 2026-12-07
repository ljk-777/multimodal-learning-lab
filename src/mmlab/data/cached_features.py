import torch 
from torch.utils.data import Dataset

class CachedFeatureDataset(Dataset):

    def __init__(self,chche_path):

        cache = torch.load(
            chche_path,
            map_location="cpu",
            weights_only=True,
        )

        self.image_features = cache["image_features"]
        self.text_features = cache["text_features"]
        self.image_ids = cache["image_ids"]

        self.split = cache["split"]

        n = len(self.image_ids)

        assert self.image_features.shape == (n,768)
        assert self.text_features.shape == (n,5,768)
        assert len(set(self.image_ids)) == n

    def __len__(self):
        return len(self.image_ids)

    def __getitem__(self,index):

        return {
            "image_features": self.image_features[index],
            "text_features": self.text_features[index],
            "image_id": self.image_ids[index],
        }
