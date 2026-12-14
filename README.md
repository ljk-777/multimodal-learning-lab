# Multimodal Learning Lab

Hands-on implementations and controlled experiments in multimodal machine learning, inspired by CMU 11-777 (Fall 2023).

This repository explores two fundamental problems in multimodal learning: aligning representations across modalities and performing vision-language reasoning with pretrained multimodal models.

## Projects

### Project A — CLIP-style Image-Text Alignment

A dual-encoder image-text alignment system built with frozen ViT-B/16 and DistilBERT backbones.

- Custom symmetric InfoNCE and multi-positive contrastive learning.
- Offline feature caching and lightweight projection-head training.
- Bidirectional image-text retrieval on Flickr8k.
- Controlled comparison of single-positive and multi-positive supervision.

**Results:** Test Mean Recall improves from 39.82% to 40.48%, while image-to-text Recall@1 improves from 20.20% to 23.70%.

[Project details and experiments](projects/01_image_text_alignment/README.md)

### Project B — Qwen3-VL Reasoning and LoRA Fine-Tuning

An end-to-end vision-language model adaptation pipeline for ScienceQA.

- Dynamic-resolution multimodal preprocessing and batched generation.
- Assistant-only SFT and language-model attention LoRA.
- Custom PyTorch training loop with BF16 and gradient accumulation.
- Controlled image-input ablation and paired error analysis.

**Results:** Updating only 0.1507% of model parameters improves multimodal accuracy from 87.11% to 90.43% on 2,017 image-containing test questions.

Visual gain increases from 18.39 to 20.53 percentage points, and paired evaluation throughput improves by 2.14x.

[Project details and experiments](projects/02_vlm_reasoning/README.md)

![ScienceQA Evaluation](projects/02_vlm_reasoning/reports/figures/accuracy_comparison.png)

## Repository Structure

- `src/mmlab/`: Reusable datasets, encoders, models, losses, and evaluation utilities.
- `projects/01_image_text_alignment/`: Contrastive learning and retrieval experiments.
- `projects/02_vlm_reasoning/`: Vision-language reasoning and parameter-efficient fine-tuning experiments.

## Technical Stack

Python · PyTorch · Torchvision · Transformers · PEFT · Hugging Face Datasets · NumPy · Matplotlib

## Learning Objectives

- Multimodal representation learning and alignment.
- Vision Transformer and language-model architectures.
- Contrastive learning and cross-modal retrieval.
- Visual tokenization and autoregressive generation.
- Supervised fine-tuning and parameter-efficient adaptation.
- Reproducible experimentation and fine-grained evaluation.

## Acknowledgements

Inspired by CMU 11-777: Multimodal Machine Learning, Fall 2023, and research on CLIP, Qwen3-VL, LoRA, and ScienceQA.

This repository is an independent learning and engineering project.
