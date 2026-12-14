import argparse
import json
import random
import time

from pathlib import Path

from mmlab.data.scienceqa import (
    ScienceQAImageDataset,
    build_messages,
)

from mmlab.models.qwen3_vl import Qwen3VLRunner

from mmlab.evaluation.qa import (
    parse_choice_answer,
    compute_accuracy,
)

def load_records(path):

    if not path.exists():
        return []

    records = []

    # Remove an unfinished final line after interruption
    data = path.read_bytes()

    if data and not data.endswith(b"\n"):
        end = data.rfind(b"\n") + 1

        with path.open("r+b") as f:
            f.truncate(end)

        data = data[:end]

    for line in data.splitlines():

        if line.strip():
            records.append(json.loads(line))

    return records

def save_record(file,record):

    file.write(
        json.dumps(record,ensure_ascii=False)
        +"\n"
    )

    file.flush()

def summarize(records):

    answers = [
        record["answer"]
        for record in records
    ]

    results = {}

    for mode in ["multimodal","text_only"]:

        predictions = [
            record[mode]["predictions"]
            for record in records
        ]

        metrics = compute_accuracy(
            predictions,
            answers,
        )

        results[mode] = metrics

        print(f"\n--- {mode} ---")

        print("Total:", metrics["total"])
        print("Correct:", metrics["correct"])
        print("Invalid:", metrics["invalid"])

        print(
            f"Accuracy: "
            f"{metrics['accuracy'] * 100:.2f}%"
        )

        print(
            f"Invalid rate: "
            f"{metrics['invalid_rate'] * 100:.2f}%"
        )

    visual_gain = (
        results["multimodal"]["accuracy"]
        - results["text_only"]["accuracy"]
    )

    results["visual_gain"] = visual_gain

    print(
        f"\nVisual gain: "
        f"{visual_gain * 100:+.2f} pp"
    )

    return results

def inspect_batch(runner,samples):

    for use_image in [True,False]:

        messages_batch = [
            build_messages(sample,
            use_image=use_image
            )
            for sample in samples
        ]

        inputs = runner.prepare_batch_inputs(
            messages_batch
        )

        mode = (
            "Multimodal"
            if use_image
            else "Text-only"
        )

        print(f"\n--- {mode} ---")

        print(
            "Input IDs:",
            inputs["input_ids"].shape,
        )

        mask = inputs["attention_mask"]

        print(
            "Attention mask:",
            mask.shape,
        )

        print(
            "Valid sequence lengths:",
            mask.sum(dim=1).tolist(),
        )

        print(
            "Padding lengths:",
            (mask == 0).sum(dim=1).tolist(),
        )

        # Every sequence ends with a valid token
        assert mask[:, -1].all()

        # Padding should only appear on the left
        assert (mask[:, 1:] >= mask[:, :-1]).all()

        image_counts = (
            inputs["input_ids"]
            == runner.config.image_token_id
        ).sum(dim=1)

        print(
            "Image tokens per sample:",
            image_counts.tolist(),
        )

        if use_image:

            grid = inputs["image_grid_thw"]

            merge_size = (
                runner.config.vision_config
                .spatial_merge_size
            )

            expected = (
                grid.prod(dim=1)
                // merge_size**2
            )

            assert image_counts.tolist() == expected.tolist()

            assert (
                inputs["pixel_values"].shape[0]
                == grid.prod(dim=1).sum().item()
            )

            print(
                "Pixel values:",
                inputs["pixel_values"].shape,
            )

            print("Image grid:", grid)

        else:

            assert image_counts.sum().item() == 0
            assert inputs.get("pixel_values") is None

    print("\nBatch preprocessing: SUCCESS")

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--split",
        choices=["validation","test"],
        default="validation",
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=100,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=4,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=8,
    )

    parser.add_argument(
        "--output-dir",
        default="outputs/vlm_reasoning/validation_100",
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
    )

    parser.add_argument(
        "--adapter",
        type=str,
        default=None,
    )

    parser.add_argument(
        "--quantized",
        action="store_true",
    )

    parser.add_argument(
        "--max-pixels",
        type=int,
        default=1024 * 1024,
    )
    args = parser.parse_args()

    dataset = ScienceQAImageDataset(
        split=args.split
    )

    if not 0<=args.limit<=len(dataset):
        raise ValueError("Invalid sample limit")

    if args.batch_size < 1 or args.max_new_tokens < 1:
        raise ValueError("Invalid inference settings")

    # Select a reproducible subset
    if args.limit ==0:
        indices = list(range(len(dataset)))

    if args.max_pixels < 65536:
        raise ValueError("Image pixel limit is too small")

    else:

        rng = random.Random(args.seed)

        indices = rng.sample(
            range(len(dataset)),
            args.limit,
        )

        print("Available samples:", len(dataset))
        print("Selected samples:", len(indices))

        runner=Qwen3VLRunner(
            adapter_path=args.adapter,
            quantized=args.quantized,
            max_pixels=args.max_pixels,
        )

        print("Adapter:", args.adapter)
        print("Quantized:", args.quantized)

        print(
            "Image processor size:",
            runner.processor.image_processor.size,
        )

        # Local preprocessing only
        if args.dry_run:

            samples = [
                dataset[i]
                for i in indices[:args.batch_size]
            ]

            inspect_batch(runner,samples)

            return

        output_dir = Path(args.output_dir)

        output_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        result_path = output_dir / "predictions.jsonl"
        config_path = output_dir / "config.json"

        sample_ids = [
            f"{args.split}:{dataset.indices[i]}"
            for i in indices    
        ]

        # Save experiment configuration
        config = {
            "model": runner.model_name,
            "adapter": args.adapter,
            "quantized": args.quantized,
            "max_pixels": args.max_pixels,
            "split": args.split,
            "limit": args.limit,
            "seed": args.seed,
            "batch_size": args.batch_size,
            "max_new_tokens": args.max_new_tokens,
            "sample_ids": sample_ids,
        }

        if config_path.exists():

            previous_config = json.loads(
                config_path.read_text()
            )

            if previous_config != config:
                raise ValueError(
                    "Experiment configuration changed. "
                    "Use a new output directory."
                )

        else:

            if result_path.exsits():
                raise RuntimeError(
                    "Predictions exist without config"
            )

            config_path.write_text(
                json.dumps(config, indent=2),
                encoding="utf-8",
            )

        records = load_records(result_path)

        completed_ids = [
            record["sample_id"]
            for record in records
        ]

        if completed_ids != sample_ids[:len(records)]:
            raise RuntimeError(
                "Saved sample IDs do not match experiment"
            )

        pending = indices[len(records):]

        print("Completed:", len(records))
        print("Remaining:", len(pending))

        if pending:
            runner.load_model()

        start_time = time.perf_counter()

        with result_path.open("a",encoding="utf-8") as f:

            for start in range(
                0,
                len(pending),
                args.batch_size,
            ):
                batch_indices = pending[
                    start:start+args.batch_size
                ]

                samples = [
                    dataset[i]
                    for i in batch_indices
                ]

                # Multimodal inference
                full_messages = [
                    build_messages(s,use_image=True)
                    for s in samples
                ]

                full_outputs = runner.predict_batch(
                    full_messages,
                    max_new_tokens=args.max_new_tokens,
                )

                # Text-only inference
                text_messages = [
                    build_messages(s, use_image=False)
                    for s in samples
                ]

                text_outputs = runner.predict_batch(
                    text_messages,
                    max_new_tokens=args.max_new_tokens,
                )

                for sample,full,text in zip(
                    samples,
                    full_outputs,
                    text_outputs,
                    strict=True,
                ):

                    n = len(sample["choices"])

                    record = {
                        "sample_id": sample["sample_id"],
                        "question": sample["question"],
                        "choices": sample["choices"],
                        "answer": sample["answer"],
                        "subject": sample["subject"],
                        "grade": sample["grade"],
                        "topic": sample["topic"],
                        "multimodal": {
                            "raw": full,
                            "prediction": parse_choice_answer(
                                full, sample["choices"]
                            ),
                        },
                        "text_only": {
                            "raw": text,
                            "prediction": parse_choice_answer(
                                text, sample["choices"]
                            ),
                        },
                    }

                    save_record(f,record)

                    records.append(record)

                elapsed = time.perf_counter() - start_time

                processed = (
                    len(records) - len(completed_ids)
                )

                speed = processed / max(elapsed, 1e-8)

                print(
                    f"Progress: {len(records)}/{len(indices)}"
                    f" | Speed: {speed:.2f} paired samples/s",
                    flush=True,
                )

        results = summarize(records)

        results = summarize(records)

        summary_path = output_dir / "summary.json"

        summary_path.write_text(
            json.dumps(results, indent=2),
            encoding="utf-8",
        )

        print("\nResults saved to:", output_dir)
        print("ScienceQA evaluation: SUCCESS")


if __name__ == "__main__":
    main()


