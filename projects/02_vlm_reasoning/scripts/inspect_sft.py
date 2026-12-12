from transformers import AutoProcessor

from mmlab.data.scienceqa import ScienceQAImageDataset
from mmlab.data.sft import SFTCollator

def main():

    processor = AutoProcessor.from_pretrained(
        "Qwen/Qwen3-VL-2B-Instruct"
    )

    dataset = ScienceQAImageDataset(
        split="train",
    )

    samples = [
        dataset [i]
        for i in range(4)
    ]

    collator = SFTCollator(processor)

    inputs = collator(samples)

    input_ids = inputs["input_ids"]
    labels = inputs["labels"]

    print("Training samples:", len(dataset))

    print("\n--- Model Inputs ---")

    print("Input IDs:", input_ids.shape)
    print("Labels:", labels.shape)
    print("Pixel values:", inputs["pixel_values"].shape)

    print(
        "Attention mask:",
        inputs["attention_mask"].shape,
    )

    print("\n--- Label Masking ---")

    for i,sample in enumerate(samples):

        supervised_mask = labels[i] != -100

        supervised_ids = labels[i][supervised_mask]

        supervised_text = processor.tokenizer.decode(
            supervised_ids,
            skip_special_tokens=False,
        )

        answer = chr(ord("A") + sample["answer"])

        print("\nSample:", sample["sample_id"])
        print("Ground truth:", answer)

        print(
            "Valid tokens:",
            inputs["attention_mask"][i].sum().item(),
        )

        print(
            "Supervised tokens:",
            supervised_mask.sum().item(),
        )

        print("Supervised text:", repr(supervised_text))

        assert (
            processor.tokenizer.decode(
                supervised_ids,
                skip_special_tokens=True,
            ).strip() == answer
        )

        assert (
            labels[i][inputs["attention_mask"][i] == 0]
            == -100
        ).all()

    print("\nSFT data pipeline: SUCCESS")


if __name__ == "__main__":
    main()

        