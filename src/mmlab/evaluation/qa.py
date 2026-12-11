import re

def parse_answer(text,num_choices):

    if not 1<=num_choices<=26:
        raise ValueError("Invalid number of choices")

    text = text.strip().upper()

    pattern = (
        r"(?:ANSWER\s*:\s*)?"
        r"(?:([A-Z])|\(([A-Z])\))"
        r"[.!]?"
    )

    match = re.fullmatch(pattern,text)

    if match is None:
        return None

    letter = match.group(1) or match.group(2)

    index = ord(letter) - ord("A")

    if 0 <= index <num_choices:
        return index

    return None

def compute_accuracy(predictions,answers):

    if len(predictions) != len(answers):

        raise ValueError(
            "Predictions and answers must have equal length"
        )

    total = len(answers)

    if total == 0:
        raise ValueError("No samples to evaluate")

    correct = 0
    invalid = 0

    for prediction, answer in zip(predictions, answers):

        if prediction is None:
            invalid+=1

        elif prediction == answer:
            correct+=1

    return {
        "total": total,
        "correct": correct,
        "invalid": invalid,
        "accuracy": correct / total,
        "invalid_rate": invalid / total,
    }