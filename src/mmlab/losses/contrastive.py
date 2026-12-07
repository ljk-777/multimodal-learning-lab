import torch 
import torch.nn.functional as F

def symmetric_info_nce(logits):
    if logits.ndim != 2:
        raise ValueError("Logits must be a matrix")

    if logits.shape[0]!= logits.shape[1]:
        raise ValueError("Logits must be a square matrix")

    batch_size = logits.shape[0]

    if batch_size < 2:
        raise ValueError("Batch size must be at least 2")

    labels = torch.arange(batch_size, device=logits.device)

    loss_i2t = F.cross_entropy(logits, labels)
    loss_t2i = F.cross_entropy(logits.T, labels)

    loss = (loss_i2t + loss_t2i) / 2

    return loss