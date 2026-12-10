
from datasets import load_dataset, Image
from torch.utils.data import Dataset


class ScienceQAImageDataset(Dataset):

    def __init__(
        self,
        split="validation",
        cache_dir="data/hf_cache",
    ):
        self.split = split

        self.samples = load_dataset(
            "derek-thomas/ScienceQA",
            split=split,
            cache_dir=cache_dir,
        )

        # Inspect images without decoding pixels
        raw_samples = self.samples.select_columns(
            ["image"]
        ).cast_column(
            "image",
            Image(decode=False),
        )

        # Keep indices of samples containing images
        self.indices = []

        for index, sample in enumerate(raw_samples):

            image = sample["image"]

            if image is not None and (
                image["bytes"] is not None
                or image["path"] is not None
            ):
                self.indices.append(index)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):

        original_index = self.indices[index]

        sample = self.samples[original_index]

        return {
            "sample_id": f"{self.split}:{original_index}",
            "image": sample["image"].convert("RGB"),
            "question": sample["question"],
            "choices": sample["choices"],
            "answer": int(sample["answer"]),
            "hint": sample["hint"] or "",
            "subject": sample["subject"],
            "grade": sample["grade"],
            "topic": sample["topic"],
        }


def build_prompt(sample):

    lines = []

    if sample["hint"]:
        lines.append(f"Context: {sample['hint']}")

    lines.append(f"Question: {sample['question']}")
    lines.append("Options:")

    for i, choice in enumerate(sample["choices"]):

        letter = chr(ord("A") + i)

        lines.append(f"{letter}. {choice}")

    lines.append(
        "Answer with the option letter only."
    )

    return "\n".join(lines)


def build_messages(sample, use_image=True):

    prompt = build_prompt(sample)

    content = []

    if use_image:
        content.append({
            "type": "image",
            "image": sample["image"],
        })

    content.append({
        "type": "text",
        "text": prompt,
    })

    return [
        {
            "role": "user",
            "content": content,
        }
    ]
