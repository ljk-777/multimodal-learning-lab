# CLIP-style Image-Text Alignment

A multimodal learning project inspired by CMU 11-777 and CLIP, exploring image-text representation learning, contrastive learning, and cross-modal retrieval.

## 1. Overview

This project implements a lightweight CLIP-style dual-encoder framework using independently pretrained vision and language models.

The main objective is to investigate whether multi-positive contrastive learning can improve image-text alignment by leveraging multiple captions associated with each image.

## 2. Architecture

- **Vision Encoder:** Frozen ViT-B/16, 768-dimensional image representations.
- **Text Encoder:** Frozen DistilBERT with masked mean pooling, 768-dimensional text representations.
- **Projection Heads:** Two trainable linear projections into a shared 256-dimensional embedding space.
- **Similarity:** L2 normalization and cosine similarity.
- **Temperature:** Learnable logit scale.
- **Training Objective:** Symmetric InfoNCE and multi-positive contrastive loss.

The alignment module contains only 393,217 trainable parameters.

## 3. Dataset

Flickr8k contains 8,000 images, each associated with five captions.

| Split      | Images | Captions |
| ---------- | -----: | -------: |
| Train      |  6,000 |   30,000 |
| Validation |  1,000 |    5,000 |
| Test       |  1,000 |    5,000 |

## 4. Implementation Highlights

- Custom PyTorch Dataset and DataLoader pipeline.
- Frozen pretrained vision and language encoders.
- Offline feature caching to eliminate repeated backbone computation.
- Single-positive and multi-positive contrastive learning.
- Bidirectional image-text retrieval evaluation using Recall@1/5/10.
- Validation-based checkpoint selection and independent test evaluation.

## 5. Experimental Setup

| Configuration       | Value              |
| ------------------- | ------------------ |
| Epochs              | 20                 |
| Batch size (images) | 64                 |
| Learning rate       | 1e-3               |
| Optimizer           | Adam               |
| Embedding dimension | 256                |
| Initial temperature | 0.07               |
| Random seed         | 42                 |
| Feature extraction  | Apple M4 GPU (MPS) |
| Alignment training  | CPU                |

Single-positive training randomly selects one caption per image at each training step. Multi-positive training uses all five captions with equal positive supervision weights.

## 6. Experimental Results

### Validation Performance

| Method          | Best Epoch | Mean Recall |
| --------------- | ---------: | ----------: |
| Single-positive |         20 |      41.78% |
| Multi-positive  |          5 |  **42.62%** |

### Test Performance

| Metric      | Single-positive | Multi-positive |
| ----------- | --------------: | -------------: |
| I2T R@1     |          20.20% |     **23.70%** |
| I2T R@5     |          48.30% |     **48.50%** |
| I2T R@10    |      **61.70%** |         61.30% |
| T2I R@1     |          15.52% |     **15.58%** |
| T2I R@5     |      **40.14%** |         39.76% |
| T2I R@10    |          53.06% |     **54.02%** |
| Mean Recall |          39.82% |     **40.48%** |

### Key Findings

- Multi-positive contrastive learning achieves better early-stage retrieval performance.
- Test Mean Recall improves by 0.66 percentage points.
- Image-to-text Recall@1 improves by 3.50 percentage points, corresponding to a relative improvement of approximately 17.3%.
- Offline feature caching makes repeated alignment experiments computationally lightweight.

### Limitations

The experiments use a single random seed. Multi-positive training processes more captions per optimization step, so the comparison controls image batches and optimization steps rather than total computational cost. The results do not establish consistent improvements across all retrieval metrics.

## 7. References

- An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale.
- DistilBERT, a distilled version of BERT.
- Learning Transferable Visual Models From Natural Language Supervision.
- CMU 11-777: Multimodal Machine Learning, Fall 2023.

## Training Curves

![Training Loss](reports/figures/training_loss.png)

![Validation Recall](reports/figures/Validation_recall.png)
