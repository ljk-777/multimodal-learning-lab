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

def parse_choice_answer(text, choices):

    # First try the original strict parser
    prediction = parse_answer(text, len(choices))

    if prediction is not None:
        return prediction

    # Accept "B. armored catfish" format
    match = re.fullmatch(
        r"(?:Answer\s*:\s*)?([A-Z])\.\s*(.+)",
        text.strip(),
        flags=re.IGNORECASE | re.DOTALL,
    )

    if match is None:
        return None

    index = ord(match.group(1).upper()) - ord("A")

    if not 0 <= index < len(choices):
        return None

    generated_choice = " ".join(
        match.group(2).split()
    ).casefold()

    expected_choice = " ".join(
        choices[index].split()
    ).casefold()

    if generated_choice == expected_choice:
        return index

    return None