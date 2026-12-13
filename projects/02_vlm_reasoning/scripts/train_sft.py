import argparse
import json
import math
import random
import time

from pathlib import Path

import torch

from torch.utils.data import DataLoader,Subset

from transformers import (
    AutoProcessor,
    get_cosine_schedule_with_warmup,
)

from mmlab.data.scienceqa import ScienceQAImageDataset
from mmlab.data.sft import SFTCollator

from mmlab.models.qwen3_vl_finetune import (
    MODEL_NAME,
    load_trainable_model,
)

def select_subset(dataset,limit,seed):

    if not 0<=limit<=len(dataset):
        raise ValueError("Invalid sample limit")

    if limit == 0:
        indices = list(range(len(dataset)))

    else:
        rng = random.Random(seed)

        indices = rng.sample(
            range(len(dataset)),
            limit,
        )

    return Subset(dataset,indices)

def build_loaders(args,processor):

    train_dataset = ScienceQAImageDataset(
        split="train"
    )
    val_dataset = ScienceQAImageDataset(
        split="validation"
    )

    train_subset = select_subset(
        train_dataset,
        args.train_limit,
        args.seed,
    )

    val_subset = select_subset(
        val_dataset,
        args.val_limit,
        args.seed,
    )

    collator = SFTCollator(processor)

    train_loader = DataLoader(
        train_subset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        collate_fn=collator,
        generator=torch.Generator().manual_seed(args.seed),
    )

    val_loader = DataLoader(
        val_subset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collator,
    )

    return train_loader,val_loader

def count_supervised_tokens(batch):

    count = (
        batch["labels"][:,1:] != -100
    ).sum().item()

    if count == 0:
        raise ValueError("No supervised tokens")

    return count

def forward_loss(model,batch):

    num_tokens = count_supervised_tokens(batch)

    batch = batch.to("cuda")

    with torch.autocast(
        device_type="cuda",
        dtype=torch.bfloat16,
    ):

        loss=model(
            **batch,
            use_cache=False,
        ).loss

    return loss,num_tokens

@torch.no_grad()
def evaluate(model,loader):

    model.eval()

    total_loss=0.0
    total_tokens = 0

    for batch in loader:

        loss,num_tokens = forward_loss(
            model,
            batch,
        )

        loss_value = loss.item()

        if not math.isfinite(loss.item()):
            raise RuntimeError("Non-finite validation loss")

        total_loss += loss_value * num_tokens
        total_tokens += num_tokens

    model.train()

    return total_loss / total_tokens

def inspect_loader(name, loader, processor, max_pixels):

    batch = next(iter(loader))

    print(f"\n--- {name} ---")

    print("Samples:", len(loader.dataset))
    print("Micro batches:", len(loader))

    print("Input IDs:", batch["input_ids"].shape)
    print("Labels:", batch["labels"].shape)
    print("Pixel values:", batch["pixel_values"].shape)

    grid = batch["image_grid_thw"]

    image_pixels = (
        grid[:, 1] * grid[:, 2] * 16**2
    )

    print("Processed image pixels:", image_pixels.tolist())

    assert (image_pixels <= max_pixels).all()

    print(
        "Supervised tokens:",
        count_supervised_tokens(batch),
    )

    for i in range(batch["labels"].shape[0]):

        labels = batch["labels"][i]

        supervised = labels[labels != -100]

        text = processor.tokenizer.decode(
            supervised,
            skip_special_tokens=False,
        )

        print("Supervised text:", repr(text))

    assert batch["input_ids"].shape == batch["labels"].shape

    assert (
        batch["labels"][batch["attention_mask"] == 0]
        == -100
    ).all()

def train(
        model,
        train_loader,
        val_loader,
        args,
        output_dir,
):

    trainable_params = [
        param
        for param in model.parameters()
        if param.requires_grad
    ]

    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=args.lr,
        weight_decay=0.01,
    )

    updates_per_epoch = math.ceil(
        len(train_loader) / args.grad_accum
    )

    total_steps = updates_per_epoch * args.epochs

    warmup_steps = int(total_steps * 0.1)

    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )

    global_step=0

    best_val_loss=float("inf")
    best_adapter = None

    optimizer.zero_grad(set_to_none=True)

    torch.cuda.reset_peak_memory_stats()

    start_time = time.perf_counter()

    log_path = output_dir / "train_log.json"

    with log_path.open("w",encoding="utf-8") as log_file:

        for epoch in range(1,args.epochs + 1):

            model.train()

            accumulated_tokens = 0
            accumulated_loss = 0.0

            for micro_step,batch in enumerate(
                train_loader,
                start=1,
            ):

                #forward
                loss,num_tokens = forward_loss(
                    model,
                    batch,
                )

                loss_value = loss.item()

                if not math.isfinite(loss_value):
                    raise RuntimeError("Non-finite training loss")

                # Accumulate token-level gradient sums
                (loss * num_tokens).backward()

                accumulated_tokens += num_tokens
                accumulated_loss += loss_value * num_tokens

                should_update = (
                    micro_step % args.grad_accum == 0
                    or micro_step == len(train_loader)
                )

                if not should_update:
                    continue

                # Normalize accumulated gradients
                for param in trainable_params:

                    if param.grad is not None:
                        param.grad.div_(accumulated_tokens)

                # Gradient clipping
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    trainable_params,
                    max_norm=1.0,
                    error_if_nonfinite=True
                )

                # Learning rate used for this update
                current_lr = optimizer.param_groups[0]["lr"]

                optimizer.step()
                scheduler.step()

                optimizer.zero_grad(set_to_none=True)

                global_step+=1

                mean_loss = (
                    accumulated_loss / accumulated_tokens
                )

                peak_memory = (
                    torch.cuda.max_memory_allocated()
                    /1024 ** 3
                )

                elapsed = time.perf_counter() - start_time

                record = {
                    "step": global_step,
                    "epoch": epoch,
                    "train_loss": mean_loss,
                    "supervised_tokens": accumulated_tokens,
                    "grad_norm": grad_norm.item(),
                    "learning_rate": current_lr,
                    "peak_memory_gib": peak_memory,
                    "elapsed_seconds": elapsed,
                }

                print(
                    f"Epoch {epoch}/{args.epochs}"
                    f" | Step {global_step}/{total_steps}"
                    f" | Loss: {mean_loss:.4f}"
                    f" | LR: {current_lr:.2e}"
                    f" | Grad: {grad_norm.item():.4f}"
                    f" | Peak: {peak_memory:.2f} GiB",
                    flush=True,
                )

                # Reset accumulation group
                accumulated_tokens = 0
                accumulated_loss = 0.0

                # Validation and adapter saving
                should_evaluate = (
                    global_step % args.eval_every == 0
                    or global_step == total_steps
                )

                if should_evaluate:

                    val_loss = evaluate(
                        model,
                        val_loader,
                    )

                    record["val_loss"] = val_loss

                    print(
                        f"Validation loss: {val_loss:.4f}"
                    )

                    adapter_dir = (
                        output_dir
                        / f"step_{global_step:06d}"
                    )

                    model.save_pretrained(
                        adapter_dir,
                        safe_serialization=True,
                    )

                    if val_loss < best_val_loss:

                        best_val_loss = val_loss
                        best_adapter = adapter_dir.name

                        print(
                            "New best adapter:",
                            adapter_dir,
                        )

                summary = {
                    "completed_steps": global_step,
                    "planned_steps": total_steps,
                    "best_val_loss": best_val_loss,
                    "best_adapter": best_adapter,
                }

                (output_dir / "summary.json").write_text(
                    json.dumps(summary,indent=2),
                    encoding="utf-8",
                )

                log_file.write(
                    json.dumps(record) + "\n"
                )

                log_file.flush()

    print("\nBest validation loss:", best_val_loss)
    print("Best adapter:", best_adapter)
    print("SFT training: SUCCESS")


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--mode",
        choices=["lora","qlora"],
        default="lora",
    )

    parser.add_argument("--train-limit", type=int, default=512)
    parser.add_argument("--val-limit", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=1)

    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=8)

    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval-every", type=int, default=32)

    parser.add_argument(
        "--max-pixels",
        type=int,
        default=1024 * 1024,
    )

    parser.add_argument(
        "--output-dir",
        default="outputs/vlm_reasoning/sft_lora",
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
    )

    args = parser.parse_args()

    if min(
        args.epochs,
        args.batch_size,
        args.grad_accum,
        args.eval_every,
    ) < 1:
        raise ValueError("Invalid training settings")

    if args.lr <= 0:
        raise ValueError("Learning rate must be positive")

    if args.max_pixels < 65536:
        raise ValueError("Image pixel limit is too small")

    torch.manual_seed(args.seed)

    if not args.dry_run:

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required for training")

        if not torch.cuda.is_bf16_supported():
            raise RuntimeError("BF16 is not supported")

    processor = AutoProcessor.from_pretrained(
        MODEL_NAME,
        size={
            "shortest_edge": 65536,
            "longest_edge": args.max_pixels,
        },
    )

    train_loader, val_loader = build_loaders(
        args,
        processor,
    )

    if not len(train_loader) or not len(val_loader):
        raise ValueError("Empty training or validation set")

    total_steps = (
        math.ceil(
            len(train_loader) / args.grad_accum
        )
        * args.epochs
    )

    print("Training samples:", len(train_loader.dataset))
    print("Validation samples:", len(val_loader.dataset))

    print("Training mode:", args.mode)

    print(
        "Effective batch size:",
        args.batch_size * args.grad_accum,
    )

    print("Optimizer steps:", total_steps)
    print("Image processor size:", processor.image_processor.size)

    # Local verification without model weights
    if args.dry_run:

        inspect_loader(
            "Training batch",
            train_loader,
            processor,
            args.max_pixels,
        )

        inspect_loader(
            "Validation batch",
            val_loader,
            processor,
            args.max_pixels,
        )

        print("\nSFT dry run: SUCCESS")

        return

    output_dir = Path(args.output_dir)

    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(
            "Output directory is not empty. "
            "Choose a new output directory."
        )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    config = {
        **vars(args),
        "model_name": MODEL_NAME,
        "rank": 8,
        "alpha": 16,
        "dropout": 0.05,
        "optimizer": "AdamW",
        "optimizer_steps": total_steps,
        "train_sample_ids": [
            f"train:{train_loader.dataset.dataset.indices[i]}"
            for i in train_loader.dataset.indices
        ],
        "val_sample_ids": [
            f"validation:{val_loader.dataset.dataset.indices[i]}"
            for i in val_loader.dataset.indices
        ],
    }

    (output_dir / "config.json").write_text(
        json.dumps(config, indent=2),
        encoding="utf-8",
    )

    processor.save_pretrained(
        output_dir / "processor"
    )

    model = load_trainable_model(
        model_name=MODEL_NAME,
        mode=args.mode,
        rank=8,
        alpha=16,
        dropout=0.05,
        gradient_checkpointing=True,
    )

    train(
        model,
        train_loader,
        val_loader,
        args,
        output_dir,
    )

if __name__ == "__main__":
    main()


    