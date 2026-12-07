import torch 
def recall_at_k(
        similarity: torch.Tensor,
        positive_mask: torch.Tensor,
        ks=(1,5,10),
):
    if similarity.shape!= positive_mask.shape:
        raise ValueError(
            f"Similarity shape {similarity.shape} does not match positive mask shape {positive_mask.shape}"
        )
    if not positive_mask.any(dim=1).all():
        raise ValueError(
            "Each row of the positive mask must contain at least one positive sample"
        )
    results = {}
    for k in ks:
        if not 1<= k <= similarity.shape[1]:
            raise ValueError(f"Invalid k={k} for similarity shape {similarity.shape}")

        #retrieve top-k candidates
        indices = similarity.topk(
            k=k,
            dim=1,
        ).indices

        #check if any of the top-k candidates are positive
        retrieved = positive_mask.gather(
            dim=1,
            index=indices
        )

        # Check whether each query has at least one hit
        hits=retrieved.any(dim=1)

        #calculate recall
        recall = hits.float().mean().item()

        results[f"R@{k}"] = recall

    return results

def evaluate_retrieval(
        similarity,
        positive_mask,
        i2t_ks=(1,5,10),
        t2i_ks=(1,5,10)
):
    i2t = recall_at_k(
        similarity,
        positive_mask,
        ks=i2t_ks
    )

    t2i = recall_at_k(
        similarity.T,
        positive_mask.T,
        ks=t2i_ks
    )
    return {
        "i2t": i2t,
        "t2i": t2i
    }