# Qwen3-VL Reasoning and Parameter-Efficient Fine-Tuning

A multimodal learning project inspired by CMU 11-777, exploring vision-language reasoning, supervised fine-tuning, parameter-efficient adaptation, and controlled multimodal evaluation.

## 1. Overview

This project implements an end-to-end training and evaluation pipeline for Qwen3-VL-2B-Instruct on ScienceQA image-containing questions.

The main objectives are to investigate:

- Whether LoRA fine-tuning improves multimodal question-answering performance.
- Whether fine-tuning changes the performance gain provided by visual inputs.
- How answer-format supervision affects generation behavior and inference throughput.

## 2. Model Architecture

- **Base model:** Qwen3-VL-2B-Instruct.
- **Vision encoder:** Vision Transformer with dynamic-resolution image processing.
- **Multimodal fusion:** Visual token merging and DeepStack feature integration.
- **Language model:** Autoregressive Transformer with grouped-query attention and multimodal rotary position embeddings.
- **Adaptation:** LoRA applied to the Q, K, V, and O projections of all 28 language-model layers.

The vision encoder, visual merger, and original language-model parameters remain frozen.

| Parameter configuration   |         Value |
| ------------------------- | ------------: |
| Base model parameters     | 2,127,532,032 |
| LoRA target modules       |           112 |
| Trainable parameters      |     3,211,264 |
| Trainable parameter ratio |       0.1507% |
| LoRA rank                 |             8 |
| LoRA alpha                |            16 |

## 3. Dataset

The experiments use the image-containing subset of ScienceQA.

| Split      | Available samples | Used samples |
| ---------- | ----------------: | -----------: |
| Training   |             6,218 |        2,048 |
| Validation |             2,097 |          128 |
| Test       |             2,017 |        2,017 |

Each sample is evaluated under two input conditions:

- **Multimodal:** Image, question, available textual hint, and answer choices.
- **Text-only:** Identical textual inputs without the image.

## 4. Implementation Highlights

- Custom ScienceQA dataset and multimodal preprocessing pipeline.
- Dynamic-resolution visual token processing and batched autoregressive generation.
- Assistant-only supervised fine-tuning with prompt and padding label masking.
- Custom PyTorch training loop without Hugging Face Trainer.
- Token-normalized gradient accumulation, gradient clipping, BF16 computation, and gradient checkpointing.
- Linear learning-rate warmup and cosine decay.
- Validation-based LoRA adapter selection.
- Resumable evaluation with deterministic sample selection and JSONL prediction logging.
- Paired prediction analysis and subject-level evaluation.
- Optional QLoRA support in the codebase.

## 5. Experimental Setup

| Configuration             | Value     |
| ------------------------- | --------- |
| Training method           | BF16 LoRA |
| GPU                       | NVIDIA L4 |
| Epochs                    | 2         |
| Micro batch size          | 2         |
| Gradient accumulation     | 4         |
| Effective batch size      | 8         |
| Optimizer                 | AdamW     |
| Learning rate             | 1e-4      |
| Optimizer steps           | 512       |
| Warmup steps              | 51        |
| Evaluation interval       | 64 steps  |
| Random seed               | 42        |
| Peak allocated GPU memory | 6.08 GiB  |

The best adapter is selected at step 256 according to the minimum validation loss of 0.144507.

## 6. Experimental Results

### Overall Test Performance

All four conditions are evaluated on the same 2,017 test samples using identical decoding and answer-parsing settings.

| Metric                       |     Base model |           LoRA SFT | Improvement |
| ---------------------------- | -------------: | -----------------: | ----------: |
| Multimodal accuracy          |         87.11% |         **90.43%** |    +3.32 pp |
| Text-only accuracy           |         68.72% |         **69.91%** |    +1.19 pp |
| Visual gain                  |       18.39 pp |       **20.53 pp** |    +2.13 pp |
| Multimodal invalid rate      |          0.05% |          **0.00%** |    -0.05 pp |
| Text-only invalid rate       |          0.05% |          **0.00%** |    -0.05 pp |
| Paired evaluation throughput | 3.92 samples/s | **8.37 samples/s** |       2.14x |

Visual gain is defined as multimodal accuracy minus text-only accuracy. Differences are calculated using unrounded values.

![Accuracy Comparison](reports/figures/accuracy_comparison.png)

### Training Dynamics

The first epoch achieves the lowest validation loss. During the second epoch, training loss continues to decrease while validation loss increases slightly, suggesting mild overfitting.

![Training Curves](reports/figures/training_curves.png)

### Paired Error Analysis

| Prediction transition | Multimodal | Text-only |
| --------------------- | ---------: | --------: |
| Correct to correct    |      1,714 |     1,307 |
| Correct to wrong      |         43 |        79 |
| Wrong to correct      |        110 |       103 |
| Wrong to wrong        |        150 |       528 |
| Net correct gain      |     **67** |    **24** |

Multimodal fine-tuning reduces the total number of incorrect predictions from 260 to 193, corresponding to a relative error reduction of 25.77%.

![Prediction Transitions](reports/figures/prediction_transitions.png)

### Subject-Level Analysis

| Subject          | Samples | Multimodal gain | Text-only gain |
| ---------------- | ------: | --------------: | -------------: |
| Language science |      44 |         0.00 pp |        0.00 pp |
| Natural science  |   1,209 |        +4.14 pp |       +0.58 pp |
| Social science   |     764 |        +2.23 pp |       +2.23 pp |

Natural science accounts for the observed increase in overall visual gain.

### Generation Behavior

| Metric                  | Base multimodal | SFT multimodal | Base text-only | SFT text-only |
| ----------------------- | --------------: | -------------: | -------------: | ------------: |
| Mean output characters  |            6.79 |           1.00 |          17.86 |          1.00 |
| Letter-only output rate |          65.25% |           100% |         30.84% |          100% |

The fine-tuned model consistently generates a single option letter. Shorter outputs likely contribute to the observed 2.14x improvement in paired evaluation throughput.

## 7. Key Findings

- Task-specific LoRA adaptation improves ScienceQA multimodal accuracy while updating only 0.1507% of model parameters.
- Visual inputs provide a larger marginal accuracy benefit after fine-tuning.
- Natural science questions show the strongest additional multimodal benefit.
- Assistant-only supervision substantially improves answer-format compliance and reduces output length.
- Validation-based checkpoint selection helps avoid selecting a potentially overfitted final checkpoint.

## 8. Limitations

- Experiments use a single random seed and a subset of the available training data.
- Visual gain measures behavioral differences between input conditions rather than internal visual attention mechanisms.
- Character length is a proxy for generation length, not a direct measurement of generated tokens.
- Evaluation throughput includes preprocessing and generation; the improvement does not imply faster per-token model computation.
- QLoRA is implemented as an optional path but was not benchmarked in the reported experiments.

## 9. References

- Qwen3-VL.
- Learn to Explain: Multimodal Reasoning via Thought Chains for Science Question Answering.
- LoRA: Low-Rank Adaptation of Large Language Models.
- QLoRA: Efficient Finetuning of Quantized LLMs.
- CMU 11-777: Multimodal Machine Learning, Fall 2023.

## 10. Reproduction

Install a compatible PyTorch environment for the target GPU,
then install the project dependencies:

```bash
pip install -r projects/02_vlm_reasoning/requirements.txt
pip install matplotlib numpy

export PYTHONPATH=src
RUN_DIR=outputs/vlm_reasoning/session1
```

### Training

```bash
python projects/02_vlm_reasoning/scripts/train_sft.py \
    --mode lora \
    --train-limit 2048 \
    --val-limit 128 \
    --epochs 2 \
    --batch-size 2 \
    --grad-accum 4 \
    --lr 1e-4 \
    --eval-every 64 \
    --max-pixels 1048576 \
    --seed 42 \
    --output-dir "$RUN_DIR/sft_lora_2048"
```

### Evaluation

```bash
python projects/02_vlm_reasoning/scripts/evaluate_scienceqa.py \
    --split test \
    --limit 2017 \
    --batch-size 4 \
    --seed 42 \
    --max-pixels 1048576 \
    --max-new-tokens 32 \
    --output-dir "$RUN_DIR/test_base_full"
```

```bash
python projects/02_vlm_reasoning/scripts/evaluate_scienceqa.py \
    --split test \
    --limit 2017 \
    --batch-size 4 \
    --seed 42 \
    --max-pixels 1048576 \
    --max-new-tokens 32 \
    --adapter "$RUN_DIR/sft_lora_2048/step_000256" \
    --output-dir "$RUN_DIR/test_sft_full"
```

For a new training run, select the adapter recorded in
the training summary instead of assuming step 256 is optimal.

### Analysis and Visualization

```bash
python projects/02_vlm_reasoning/scripts/analyze_results.py

python projects/02_vlm_reasoning/scripts/plot_results.py
```

Datasets, model weights, cached features, and raw experiment
outputs are excluded from version control.
