import json
from pathlib import Path
from collections import Counter, defaultdict


ROOT = Path("outputs/vlm_reasoning/session1")

REPORT_DIR = Path(
    "projects/02_vlm_reasoning/reports"
)

MODES = ["multimodal", "text_only"]


def load_json(path):

    return json.loads(
        path.read_text(encoding="utf-8")
    )


def load_predictions(directory):

    path = directory / "predictions.jsonl"

    return [
        json.loads(line)
        for line in path.read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip()
    ]


def load_experiments():

    base_dir = ROOT / "test_base_full"
    sft_dir = ROOT / "test_sft_full"

    base_config = load_json(
        base_dir / "config.json"
    )

    sft_config = load_json(
        sft_dir / "config.json"
    )

    # Check controlled settings
    for key in [
        "model",
        "split",
        "sample_ids",
        "quantized",
        "max_pixels",
        "max_new_tokens",
        "batch_size",
        "seed",
    ]:
        assert base_config[key] == sft_config[key], key

    base = load_predictions(base_dir)
    sft = load_predictions(sft_dir)

    ids = base_config["sample_ids"]

    assert len(ids) == len(set(ids)) == 2017

    assert [r["sample_id"] for r in base] == ids
    assert [r["sample_id"] for r in sft] == ids

    for b, s in zip(base, sft, strict=True):

        assert b["answer"] == s["answer"]
        assert b["choices"] == s["choices"]
        assert b["question"] == s["question"]
        assert b["subject"] == s["subject"]

    print("Controlled evaluation: VERIFIED")
    print("Paired samples:", len(base))

    return base, sft

def correct_flags(records,mode):

    return [
        record[mode]["prediction"] == record["answer"]
        for record in records
    ]

def accuracy(flags):

    return sum(flags) / len(flags)

def transition(before, after):

    counts = Counter(
        zip(before, after, strict=True)
    )

    return {
        "correct_to_correct": counts[(True, True)],
        "correct_to_wrong": counts[(True, False)],
        "wrong_to_correct": counts[(False, True)],
        "wrong_to_wrong": counts[(False, False)],
    }

def analyze_subjects(base,sft):

    groups = defaultdict(list)

    for b, s in zip(base, sft, strict=True):

        groups[b["subject"]].append((b, s))

    results = {}

    for subject, pairs in sorted(groups.items()):

        b_records, s_records = zip(*pairs)

        result = {
            "total": len(pairs)
        }

        for mode in MODES:

            base_acc = accuracy(
                correct_flags(b_records, mode)
            )

            sft_acc = accuracy(
                correct_flags(s_records, mode)
            )

            result[mode] = {
                "base_accuracy": base_acc,
                "sft_accuracy": sft_acc,
                "gain": sft_acc - base_acc,
            }

        results[subject] = result

    return results

def analyze_outputs(records, mode):

    outputs = [
        record[mode]["raw"].strip()
        for record in records
    ]

    lengths = [
        len(text)
        for text in outputs
    ]

    letter_only = sum(
        len(text) == 1
        and text.upper() in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
        for text in outputs
    )

    return {
        "mean_characters": (
            sum(lengths) / len(lengths)
        ),
        "max_characters": max(lengths),
        "letter_only_rate": (
            letter_only / len(outputs)
        ),
    }

def main():

    base, sft = load_experiments()

    results = {
        "total_samples": len(base),
        "finetuning_transitions": {},
        "visual_transitions": {},
        "subject_analysis": {},
        "output_analysis": {},
    }

    # 1. Before vs. after fine-tuning
    for mode in MODES:

        counts = transition(
            correct_flags(base, mode),
            correct_flags(sft, mode),
        )

        results["finetuning_transitions"][mode] = counts

        print(f"\n--- Fine-tuning: {mode} ---")

        for name, value in counts.items():

            print(name, ":", value)

        net_gain = (
            counts["wrong_to_correct"]
            - counts["correct_to_wrong"]
        )

        print("Net correct gain:", net_gain)

    # 2. Effect of visual input
    for name, records in [
        ("base", base),
        ("sft", sft),
    ]:

        counts = transition(
            correct_flags(records, "text_only"),
            correct_flags(records, "multimodal"),
        )

        results["visual_transitions"][name] = counts

        print(f"\n--- Visual input: {name} ---")

        for key, value in counts.items():

            print(key, ":", value)

    # 3. Subject-level analysis
    subjects = analyze_subjects(base, sft)

    results["subject_analysis"] = subjects

    print("\n--- Subject Analysis ---")

    for subject, result in subjects.items():

        print(
            f"\n{subject}"
            f" | Samples: {result['total']}"
        )

        for mode in MODES:

            stats = result[mode]

            print(
                f"{mode}: "
                f"{stats['base_accuracy'] * 100:.2f}%"
                f" -> "
                f"{stats['sft_accuracy'] * 100:.2f}%"
                f" | Gain: {stats['gain'] * 100:+.2f} pp"
            )

    # 4. Output length and format
    print("\n--- Output Analysis ---")

    for name, records in [
        ("base", base),
        ("sft", sft),
    ]:

        results["output_analysis"][name] = {}

        for mode in MODES:

            stats = analyze_outputs(records, mode)

            results["output_analysis"][name][mode] = stats

            print(f"\n{name} | {mode}")

            print(
                "Mean characters:",
                round(stats["mean_characters"], 2),
            )

            print(
                "Letter-only rate:",
                f"{stats['letter_only_rate'] * 100:.2f}%",
            )

    # 5. Save structured analysis
    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = REPORT_DIR / "error_analysis.json"

    output_path.write_text(
        json.dumps(
            results,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print("\nResults saved to:", output_path)
    print("Error analysis: SUCCESS")


if __name__ == "__main__":
    main()

