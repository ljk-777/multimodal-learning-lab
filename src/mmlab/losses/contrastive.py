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

def multi_positive_direction(logits,positive_mask):

    #log probabilities
    log_probs = F.log_softmax(logits,dim=1)

    #keep positive log probabilities only
    positive_log_probs = log_probs.masked_fill(
        ~positive_mask,0.0
    )

    # Number of positives per query
    positive_counts = positive_mask.sum(dim=1)

    # Average negative log probability
    loss = -(
        positive_log_probs.sum(dim=1)
        /positive_counts
    )

    return loss.mean()

def multi_positive_info_nce(logits,positive_mask):

    if logits.ndim != 2:
        raise ValueError("Logits must be a matrix")

    if logits.shape != positive_mask.shape:
        raise ValueError("Logits and mask shapes must match")

    if positive_mask.dtype != torch.bool:
        raise TypeError("Positive mask must be boolean")

    if not positive_mask.any(dim=1).all():
        raise ValueError("Every image must have a positive")

    if not positive_mask.any(dim=0).all():
        raise ValueError("Every text must have a positive")

    loss_i2t = multi_positive_direction(
        logits,
        positive_mask,
    )

    loss_t2i = multi_positive_direction(
        logits.T,
        positive_mask.T,
    )

    return (loss_i2t + loss_t2i) / 2