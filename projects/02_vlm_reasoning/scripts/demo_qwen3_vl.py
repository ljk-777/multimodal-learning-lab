
import argparse

from mmlab.data.scienceqa import (
    ScienceQAImageDataset,
    build_messages,
)

from mmlab.models.qwen3_vl import Qwen3VLRunner


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--run-model",
        action="store_true",
    )

    parser.add_argument(
        "--index",
        type=int,
        default=0,
    )

    args = parser.parse_args()

    dataset = ScienceQAImageDataset(
        split="validation"
    )

    sample = dataset[args.index]

    runner = Qwen3VLRunner()

    print("Sample ID:", sample["sample_id"])
    print("Question:", sample["question"])
    print("Choices:", sample["choices"])

    answer = chr(ord("A") + sample["answer"])

    print("Ground truth:", answer)

    if args.run_model:
        runner.load_model()

    for use_image in [True, False]:

        mode = (
            "Multimodal"
            if use_image
            else "Text-only"
        )

        messages = build_messages(
            sample,
            use_image=use_image,
        )

        inputs = runner.prepare_inputs(messages)

        print(f"\n--- {mode} ---")

        input_ids = inputs["input_ids"]

        print("Input IDs:", input_ids.shape)
        print(
            "Attention mask:",
            inputs["attention_mask"].shape,
        )

        image_token_count = (
            input_ids == runner.config.image_token_id
        ).sum().item()

        print("Image tokens:", image_token_count)

        if use_image:

            grid = inputs["image_grid_thw"]

            print(
                "Pixel values:",
                inputs["pixel_values"].shape,
            )

            print("Image grid:", grid)

            merge_size = (
                runner.config
                .vision_config
                .spatial_merge_size
            )

            expected_tokens = (
                grid.prod(dim=1).sum().item()
                // merge_size**2
            )

            assert image_token_count == expected_tokens
            assert image_token_count > 0

        else:

            assert image_token_count == 0

            assert inputs.get("pixel_values") is None

        if args.run_model:

            prediction = runner.generate(inputs)

            print("Prediction:", repr(prediction))

    print("\nVLM pipeline: SUCCESS")


if __name__ == "__main__":
    main()
