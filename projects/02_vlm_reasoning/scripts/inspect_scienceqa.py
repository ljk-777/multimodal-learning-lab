from mmlab.data.scienceqa import (
    ScienceQAImageDataset,
    build_prompt,
    build_messages,
)

def main():

    dataset = ScienceQAImageDataset(
        split="validation"
    )

    print("Original samples:", len(dataset.samples))
    print("Image samples:", len(dataset))
    print("Columns:", dataset.samples.column_names)

    sample = dataset[0]
    print("\n--- Sample ---")
    print("Sample ID:", sample["sample_id"])
    print("Image size:", sample["image"].size)
    print("Subject:", sample["subject"])
    print("Grade:", sample["grade"])

    print("\n--- Prompt ---")
    print(build_prompt(sample))

    answer_letter = chr(ord("A") + sample["answer"])

    print("\nGround truth:", answer_letter)
    print("Correct choice:",
          sample["choices"][sample["answer"]])

    full_messages = build_messages(
        sample, use_image=True
    )

    text_messages = build_messages(
        sample, use_image=False
    )

    print("\n--- Multimodal messages ---")
    print(full_messages)

    print("\n--- Text-only messages ---")
    print(text_messages)

    assert 0 <= sample["answer"] < len(sample["choices"])

    assert (
        full_messages[0]["content"][-1]["text"]
        == text_messages[0]["content"][-1]["text"]
    )

    print("\nScienceQA data pipeline: SUCCESS")


if __name__ == "__main__":
    main()